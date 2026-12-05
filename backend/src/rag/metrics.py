"""KPIs: retrieval accuracy, multi-hop accuracy, faithfulness (+completeness), latency."""
import json
import re

from langchain_core.messages import HumanMessage

from . import llm

CITE_RX = re.compile(r"\[Source:\s*([^,\]]+),\s*([^\]]+)\]")


def _norm(s):
    return re.sub(r"\s+", " ", s.lower())


def _coverage(terms, text):
    terms = [t for t in terms if t]
    return sum(_norm(t) in text for t in terms) / len(terms) if terms else None


def salient_terms(query):
    """Codes / numbers / capitalised terms in the query (used when no gold labels exist)."""
    return list(dict.fromkeys(re.findall(r"\b(?:[A-Z]\d{2}\.\d+|CP-\d+|CPT \d+|\d{4,5}|[A-Z][a-z]{4,}(?:in|ol|le|one|rone))\b", query)))


def citation_validity(answer, context):
    cites = CITE_RX.findall(answer or "")
    if not cites:
        return None
    ids = {(d.metadata["doc_id"].lower(), d.metadata["section"].lower()) for d, _ in context}
    docs = {i[0] for i in ids}
    ok = sum(1 for d, sec in cites if d.strip().lower() in docs or (d.strip().lower(), sec.strip().lower()) in ids
             or any(d.strip().lower() in x for x in docs))
    return ok / len(cites)


def judge(query, answer, context_text):
    """LLM-as-judge → (faithfulness, completeness) in [0,1] or (None, None)."""
    if not answer:
        return None, None
    prompt = ("Grade the answer against the context. Return ONLY JSON: "
              '{"faithfulness": 0-1 (fraction of claims supported by the context), '
              '"completeness": 0-1 (how fully the answer addresses all parts of the question)}\n\n'
              f"Question: {query}\n\nContext:\n{context_text[:6000]}\n\nAnswer:\n{answer}")
    try:
        txt = llm.get_llm(200).invoke([HumanMessage(prompt)]).content
        txt = txt if isinstance(txt, str) else "".join(p.get("text", "") for p in txt)
        j = json.loads(re.search(r"\{.*\}", txt, re.S).group(0))
        return float(j["faithfulness"]), float(j["completeness"])
    except Exception:
        return None, None


def compute(query, context, answer, timings, gold=None, mode="hybrid", sub_nodes=None):
    text = _norm(" ".join(d.page_content + " " + d.metadata["doc_id"] for d, _ in context))
    docs = {d.metadata["doc_id"] for d, _ in context}
    if gold:
        terms, gdocs = gold.get("gold_terms", []), gold.get("gold_docs", [])
        retr = _coverage(terms, text)
        hop = None
        if gold.get("type") == "multi":
            dc = sum(g in docs for g in gdocs) / len(gdocs) if gdocs else 1
            hop = (dc + (retr or 0)) / 2
        kw = _coverage(gold.get("answer_keywords", []), _norm(answer or ""))
    else:
        terms = salient_terms(query)
        retr = _coverage(terms, text)
        hop = min(1.0, len(docs) / 2) if len(docs) else 0.0   # proxy: cross-document evidence assembled
        kw = None
    ctx_text = "\n\n".join(d.page_content for d, _ in context)
    f_llm, comp = judge(query, answer, ctx_text)
    cv = citation_validity(answer, context)
    faith = f_llm if f_llm is not None else cv
    total = timings.get("total_ms", sum(v for v in timings.values()))
    return {"retrieval_accuracy": retr, "multi_hop_accuracy": hop, "faithfulness": faith,
            "citation_validity": cv, "completeness": comp if kw is None else (kw if comp is None else (kw + comp) / 2),
            "latency_ms": total, "docs": sorted(docs)}
