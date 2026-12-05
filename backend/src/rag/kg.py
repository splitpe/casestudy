"""LLM-based entity/relation extraction, knowledge graph, multi-hop traversal, sphere layout."""
import math
import re
import time
from concurrent.futures import ThreadPoolExecutor

import networkx as nx
from pydantic import BaseModel, Field

from . import llm


class Rel(BaseModel):
    source: str
    relation: str = Field(description="UPPER_SNAKE_CASE verb phrase, e.g. CONTRAINDICATED_WITH, REQUIRES, GOVERNED_BY")
    target: str


class Extraction(BaseModel):
    entities: list[str] = Field(description="Named entities: drugs, ICD-10/CPT codes, protocols, clauses, policies, rules, organizations")
    relations: list[Rel]


EXTRACT_PROMPT = ("Extract a healthcare knowledge graph from the passage. Entities are drugs, ICD-10/CPT codes, "
                  "protocols (e.g. 'Protocol CP-22'), clauses (e.g. 'Clause 4.2'), policies, legal rules, "
                  "provider types. Use short canonical names; keep codes verbatim. Relations connect entities "
                  "with an UPPER_SNAKE_CASE label. Document: {doc} Section: {sec}\n\nPassage:\n{text}")

CODE_RX = re.compile(r"\b(?:I\d{2}\.\d+|E\d{2}\.\d+|CP-\d+|[A-Z]{3}-\d{3}|(?:Clause|Section)\s+\d+(?:\.\d+)?)\b")


def norm(name: str) -> str:
    return re.sub(r"\s+", " ", name.strip().lower())


def etype(name: str) -> str:
    n = name.strip()
    if re.match(r"^(I|E)\d{2}\.\d+", n) or re.match(r"(?i)^(icd-10|cpt)\b", n):
        return "Code"
    if re.search(r"(?i)protocol|\bCP-\d+", n):
        return "Protocol"
    if re.search(r"(?i)clause|section|rule|act\b|policy|agreement|consent|audit|pre-?auth", n):
        return "Policy"
    if re.search(r"(?i)provider|network|officer|team|HHS", n):
        return "Organization"
    return "Entity"


def fallback_extract(text: str):
    """Rule-based extraction used only when the LLM is unavailable."""
    ents, rels = set(), []
    for sent in re.split(r"(?<=[.])\s+", text):
        found = set(m.group(0) for m in CODE_RX.finditer(sent))
        found |= set(re.findall(r"\b([A-Z][a-z]{3,}(?:in|ol|le|one|rone|farin|statin))\b", sent))
        found = list(found)
        ents |= set(found)
        for i in range(len(found)):
            for j in range(i + 1, len(found)):
                rels.append((found[i], "RELATED_TO", found[j]))
    return list(ents), rels


class KnowledgeGraph:
    def __init__(self):
        self.g = nx.MultiDiGraph()
        self.extract_ms = 0.0
        self.llm_ok = True

    def reset(self):
        self.g = nx.MultiDiGraph()

    def _extract_one(self, sec):
        try:
            ex = llm.get_llm(800).with_structured_output(Extraction).invoke(
                EXTRACT_PROMPT.format(doc=sec["doc_id"], sec=sec["section"], text=sec["text"][:3000]))
            return sec, ex.entities, [(r.source, r.relation, r.target) for r in ex.relations], True
        except Exception:
            e, r = fallback_extract(sec["text"])
            return sec, e, r, False

    def build(self, sections):
        t0 = time.perf_counter()
        self.reset()
        with ThreadPoolExecutor(max_workers=6) as ex:
            results = list(ex.map(self._extract_one, sections))
        self.llm_ok = all(r[3] for r in results) if results else True
        for sec, ents, rels, _ in results:
            key = (sec["doc_id"], sec["section"])
            for e in ents:
                self._node(e, key)
            for s, r, t in rels:
                self._node(s, key)
                self._node(t, key)
                self.g.add_edge(norm(s), norm(t), key=r, relation=r, doc_id=sec["doc_id"], section=sec["section"])
        self.extract_ms = (time.perf_counter() - t0) * 1000
        return self.extract_ms

    def _node(self, name, key):
        n = norm(name)
        if not n:
            return
        if n not in self.g:
            self.g.add_node(n, label=name.strip(), type=etype(name), sections=set())
        self.g.nodes[n]["sections"].add(key)

    # ---- views ----
    def export(self):
        """Nodes with sphere coordinates + edges for the 3D explorer."""
        ids = sorted(self.g.nodes)
        n = max(len(ids), 1)
        nodes = []
        for i, nid in enumerate(ids):
            y = 1 - 2 * (i + 0.5) / n                  # Fibonacci sphere
            r = math.sqrt(max(0.0, 1 - y * y))
            th = math.pi * (3 - math.sqrt(5)) * i
            d = self.g.nodes[nid]
            nodes.append({"id": nid, "label": d["label"], "type": d["type"], "degree": self.g.degree(nid),
                          "docs": sorted({k[0] for k in d["sections"]}),
                          "x": 100 * r * math.cos(th), "y": 100 * y, "z": 100 * r * math.sin(th)})
        edges = [{"id": edge_id(u, k, v), "source": u, "target": v, "relation": k, "doc": d["doc_id"]}
                 for u, v, k, d in self.g.edges(keys=True, data=True)]
        return {"nodes": nodes, "edges": edges}

    def match_entities(self, query: str, limit=6):
        """Fallback query entity linking by name/token overlap."""
        q = norm(query)
        qt = set(re.findall(r"[a-z0-9.\-]+", q))
        scored = []
        for nid, d in self.g.nodes(data=True):
            if nid in q:
                scored.append((len(nid) + 10, nid))
            else:
                nt = set(re.findall(r"[a-z0-9.\-]+", nid))
                ov = len(nt & qt - {"the", "of", "and", "for", "a", "to", "with"})
                if ov and ov / len(nt) >= 0.5:
                    scored.append((ov, nid))
        return [n for _, n in sorted(scored, reverse=True)[:limit]]

    def traverse(self, seeds, hops, disabled_nodes=(), disabled_edges=()):
        """BFS up to `hops` over the active subgraph (undirected). Returns (nodes_with_hop, edges)."""
        dn, de = set(disabled_nodes), set(disabled_edges)
        dist = {s: 0 for s in seeds if s in self.g and s not in dn}
        frontier, edges = list(dist), []
        for h in range(1, hops + 1):
            nxt = []
            for u in frontier:
                for a, b, k, d in list(self.g.out_edges(u, keys=True, data=True)) + \
                        list(self.g.in_edges(u, keys=True, data=True)):
                    v = b if a == u else a
                    eid = edge_id(a, k, b)
                    if v in dn or eid in de:
                        continue
                    edges.append((a, k, b, d["doc_id"], d["section"], eid))
                    if v not in dist:
                        dist[v] = h
                        nxt.append(v)
            frontier = nxt
        seen, uniq = set(), []
        for e in edges:
            if e[5] not in seen:
                seen.add(e[5])
                uniq.append(e)
        return dist, uniq

    def cypher_text(self, seeds, hops):
        s = ", ".join(f"'{x}'" for x in seeds) or "<none>"
        return f"MATCH p=(e)-[*1..{hops}]-(n) WHERE toLower(e.name) IN [{s}] RETURN p"


def edge_id(u, k, v):
    return f"{u}|{k}|{v}"
