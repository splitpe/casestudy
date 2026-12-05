"""LangGraph state machines for Hybrid RAG and Graph RAG, with per-node timing and live bypass."""
import itertools
import operator
import time
from typing import Annotated, Any, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph

from . import guardrails, index, llm
from .prompts import build_system_prompt


def _merge(a, b):
    return {**(a or {}), **(b or {})}


class State(TypedDict, total=False):
    query: str
    area: str
    params: dict
    disabled: list
    sel_nodes: list      # deselected KG nodes
    sel_edges: list      # deselected KG edges
    dense_docs: list
    bm25_docs: list
    vec_docs: list
    fused: list
    context: list        # final [(Document, score)]
    seeds: list
    sub_nodes: dict
    sub_edges: list
    cypher: str
    facts: list
    blocked: bool
    reason: str
    answer: str
    error: str
    timings: Annotated[dict, _merge]
    trace: Annotated[list, operator.add]


HYBRID_NODES = [("router", "Query Router"), ("dense", "Dense Search"), ("bm25", "BM25 Sparse Search"),
                ("rrf", "RRF Fusion"), ("rerank", "Cross-Encoder Reranker"),
                ("guardrail", "Guardrail Check"), ("synthesize", "Synthesizer"), ("refuse", "Refusal")]
HYBRID_EDGES = [("router", "dense", False), ("router", "bm25", False), ("dense", "rrf", False),
                ("bm25", "rrf", False), ("rrf", "rerank", False), ("rerank", "guardrail", False),
                ("guardrail", "synthesize", True), ("guardrail", "refuse", True),
                ("synthesize", "end", False), ("refuse", "end", False)]
GRAPH_NODES = [("router", "Query Router"), ("entity_extract", "Query Entity Extraction"),
               ("traverse", "Cypher Multi-hop Traversal"), ("vector", "Vector Search"),
               ("link", "Subgraph → Chunk Linking"), ("guardrail", "Guardrail Check"),
               ("synthesize", "Subgraph Synthesizer"), ("refuse", "Refusal")]
GRAPH_EDGES = [("router", "entity_extract", False), ("router", "vector", False),
               ("entity_extract", "traverse", False), ("traverse", "link", False), ("vector", "link", False),
               ("link", "guardrail", False), ("guardrail", "synthesize", True), ("guardrail", "refuse", True),
               ("synthesize", "end", False), ("refuse", "end", False)]


def describe(mode):
    nodes, edges = (HYBRID_NODES, HYBRID_EDGES) if mode == "hybrid" else (GRAPH_NODES, GRAPH_EDGES)
    return {"mode": mode,
            "nodes": [{"id": i, "label": l} for i, l in nodes],
            "edges": [{"id": f"{a}->{b}" + ("?pass" if c and b == "synthesize" else "?block" if c else ""),
                       "source": a, "target": b, "conditional": c} for a, b, c in edges]}


def _text(msg):
    c = msg.content
    return c if isinstance(c, str) else "".join(p.get("text", "") for p in c if isinstance(p, dict))


def _label(d):
    return f"[Source: {d.metadata['doc_id']}, {d.metadata['section']}]"


def build_graph(mode, corpus, kg):
    """Compile the LangGraph state machine for `mode` ('hybrid' | 'graph')."""

    def stage(name, fn):
        def run(state):
            if name in state.get("disabled", []):
                return {"trace": [{"node": name, "status": "bypassed", "ms": 0}]}
            t0 = time.perf_counter()
            out = fn(state) or {}
            ms = (time.perf_counter() - t0) * 1000
            return {**out, "timings": {name: ms}, "trace": [{"node": name, "status": "ok", "ms": round(ms, 2)}]}
        return run

    # ---------------- shared nodes ----------------
    def router(s):
        q = s["query"]
        return {"query": guardrails.redact_phi(q) if s["area"] == "privacy" else q}

    def guardrail(s):
        blocked, reason = guardrails.check_query(s["query"], s["area"])
        return {"blocked": blocked, "reason": reason}

    def route_guard(s):
        d = s.get("disabled", [])
        if s.get("blocked") and "guardrail->refuse?block" not in d:
            return "refuse"
        return END if "guardrail->synthesize?pass" in d else "synthesize"

    def refuse(s):
        return {"answer": s.get("reason") or "Request refused by guardrail.", "context": []}

    def synthesize(s):
        ctx = s.get("context", [])
        k = s["params"]["top_k"]
        blocks = [f"{_label(d)}\n{d.page_content}" for d, _ in ctx[:k]]
        facts = s.get("facts") or []
        user = "Retrieved context chunks:\n\n" + ("\n\n".join(blocks) or "(none)")
        if facts:
            user += "\n\nKnowledge-graph facts (cite as [Source: Document, Node ID]):\n" + "\n".join(facts)
        user += f"\n\nQuestion: {s['query']}"
        try:
            msg = llm.get_llm().invoke([SystemMessage(build_system_prompt(s["area"])), HumanMessage(user)])
            ans = _text(msg)
        except Exception as e:  # surfaced to the UI, never fabricated
            return {"answer": "", "error": f"LLM call failed: {e}"}
        if "guardrail" not in s.get("disabled", []):
            ans = guardrails.postprocess(ans, s["area"], s["query"], user)
        return {"answer": ans}

    g = StateGraph(State)
    g.add_node("router", stage("router", router))
    g.add_node("synthesize", stage("synthesize", synthesize))
    g.add_node("refuse", stage("refuse", refuse))
    g.add_edge(START, "router")
    g.add_conditional_edges("guardrail", route_guard, ["synthesize", "refuse", END])
    g.add_edge("synthesize", END)
    g.add_edge("refuse", END)

    if mode == "hybrid":
        def dense(s):
            return {"dense_docs": corpus.dense(s["query"], max(s["params"]["top_k"] * 3, 10))}

        def bm25(s):
            return {"bm25_docs": corpus.sparse(s["query"], max(s["params"]["top_k"] * 3, 10))}

        def rrf_node(s):
            lists = [l for l in (s.get("dense_docs"), s.get("bm25_docs")) if l]
            return {"fused": index.rrf(lists, s["params"]["rrf_k"])}

        def rerank_node(s):
            pool = [d for d, _ in s.get("fused", [])][:max(s["params"]["top_k"] * 2, 10)]
            return {"context": index.rerank(s["query"], pool)[:s["params"]["top_k"]]}

        # a bypassed RRF/rerank must still hand candidates downstream
        def rrf_fallback(s):
            if s.get("fused"):
                return {}
            seen, out = set(), []
            for pair in itertools.zip_longest(s.get("dense_docs") or [], s.get("bm25_docs") or []):
                for d in pair:
                    if d is not None and d.metadata["chunk_id"] not in seen:
                        seen.add(d.metadata["chunk_id"])
                        out.append((d, 0.0))
            return {"fused": out}

        def guard_h(s):
            if not s.get("context"):  # rerank bypassed -> use fused order
                s = {**s, "context": s.get("fused", [])[:s["params"]["top_k"]]}
            return {**guardrail(s), "context": s["context"]}

        for n, f in (("dense", dense), ("bm25", bm25), ("rrf", rrf_node), ("rerank", rerank_node)):
            g.add_node(n, stage(n, f))
        g.add_node("rrf_fb", lambda s: rrf_fallback(s))
        guard_impl = guard_h
        g.add_edge("router", "dense")
        g.add_edge("router", "bm25")
        g.add_edge(["dense", "bm25"], "rrf")
        g.add_edge("rrf", "rrf_fb")
        g.add_edge("rrf_fb", "rerank")
        g.add_edge("rerank", "guardrail")
    else:
        def entity_extract(s):
            seeds = []
            try:
                from .kg import Extraction
                ex = llm.get_llm(300).with_structured_output(Extraction).invoke(
                    "List the healthcare entities (drugs, ICD-10/CPT codes, protocols, clauses, policies) "
                    "mentioned in this question; no relations needed.\n\n" + s["query"])
                lab = {n: n for n in kg.g.nodes}
                from .kg import norm
                seeds = [norm(e) for e in ex.entities if norm(e) in lab]
            except Exception:
                pass
            return {"seeds": list(dict.fromkeys(seeds + kg.match_entities(s["query"])))}

        def traverse(s):
            hops = s["params"]["graph_hops"]
            dist, edges = kg.traverse(s.get("seeds", []), hops, s.get("sel_nodes", []), s.get("sel_edges", []))
            return {"sub_nodes": dist, "sub_edges": edges, "cypher": kg.cypher_text(s.get("seeds", []), hops)}

        def vector(s):
            return {"vec_docs": corpus.dense(s["query"], max(s["params"]["top_k"] * 3, 10))}

        def link(s):
            dist, edges = s.get("sub_nodes", {}), s.get("sub_edges", [])
            sec_score = {}
            for n, h in dist.items():
                for key in kg.g.nodes[n]["sections"]:
                    sec_score[key] = sec_score.get(key, 0) + 1 / (1 + h)
            for a, k, b, doc, sec, _ in edges:
                key = (doc, sec)
                sec_score[key] = sec_score.get(key, 0) + 0.5
            graph_chunks = sorted(corpus.chunks_for_sections(set(sec_score)),
                                  key=lambda c: -sec_score[(c.metadata["doc_id"], c.metadata["section"])])
            vec = s.get("vec_docs") or []
            lists = [l for l in (graph_chunks[:s["params"]["top_k"] * 3], vec) if l]
            fused = index.rrf(lists, s["params"]["rrf_k"], weights=[1.5, 1.0][:len(lists)] if len(lists) == 2 else None)
            facts = [f"({kg.g.nodes[a]['label']})-[{k}]->({kg.g.nodes[b]['label']}) "
                     f"[Source: {doc}, Node {kg.g.nodes[a]['label']} / {sec}]" for a, k, b, doc, sec, _ in edges][:40]
            return {"context": fused[:s["params"]["top_k"]], "facts": facts}

        guard_impl = guardrail

        g.add_node("entity_extract", stage("entity_extract", entity_extract))
        g.add_node("traverse", stage("traverse", traverse))
        g.add_node("vector", stage("vector", vector))
        g.add_node("link", stage("link", link))
        g.add_edge("router", "entity_extract")
        g.add_edge("router", "vector")
        g.add_edge("entity_extract", "traverse")
        g.add_edge(["traverse", "vector"], "link")
        g.add_edge("link", "guardrail")
    g.add_node("guardrail", stage("guardrail", guard_impl))
    return g.compile()
