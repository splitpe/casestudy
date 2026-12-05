"""FastAPI backend for the Hybrid RAG vs Graph RAG healthcare case study."""
import asyncio
import json
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from src.rag import config, prompts, workflow
from src.rag.engine import Engine

app = FastAPI(title="Healthcare RAG Case Study")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
engine = Engine()
BENCH = Path(__file__).parent / "eval" / "benchmark.jsonl"


class Query(BaseModel):
    query: str
    mode: str = "hybrid"
    area: str = "claims"
    params: Optional[dict] = None


class Toggle(BaseModel):
    mode: str
    disabled: list[str]


class Selection(BaseModel):
    nodes: list[str] = []
    edges: list[str] = []


class Params(BaseModel):
    params: dict


@app.get("/api/status")
def status():
    return {"ready": bool(engine.corpus.chunks), "ingest": engine.ingest_stats, "params": engine.params,
            "bounds": config.PARAM_BOUNDS, "llm": config.LLM_MODEL,
            "areas": {k: v["label"] for k, v in prompts.AREAS.items()}}


@app.post("/api/ingest")
async def ingest(files: list[UploadFile] = File(...)):
    data = [(f.filename, await f.read()) for f in files]
    return await asyncio.to_thread(engine.ingest, data)


@app.post("/api/ingest/samples")
async def ingest_samples():
    return await asyncio.to_thread(engine.ingest_samples)


@app.get("/api/prompt/{area}")
def prompt(area: str):
    return {"prompt": prompts.build_system_prompt(area)}


@app.get("/api/graph")
def graph():
    out = engine.kg.export()
    out["deselected_nodes"], out["deselected_edges"] = engine.sel_nodes, engine.sel_edges
    return out


@app.post("/api/graph/selection")
def selection(s: Selection):
    engine.sel_nodes, engine.sel_edges = s.nodes, s.edges
    return {"deselected_nodes": len(s.nodes), "deselected_edges": len(s.edges)}


@app.get("/api/workflow/{mode}")
def wf(mode: str):
    if mode not in engine.disabled:
        raise HTTPException(404)
    return {**workflow.describe(mode), "disabled": engine.disabled[mode]}


@app.post("/api/workflow/toggle")
def toggle(t: Toggle):
    if t.mode not in engine.disabled:
        raise HTTPException(404)
    engine.disabled[t.mode] = t.disabled
    return {"disabled": t.disabled}


@app.post("/api/params")
def set_params(p: Params):
    engine.params = config.clean_params({**engine.params, **p.params})
    return engine.params


@app.post("/api/query")
async def query(q: Query):
    if q.mode not in ("hybrid", "graph"):
        raise HTTPException(400, "mode must be hybrid|graph")
    try:
        return await asyncio.to_thread(engine.run, q.mode, q.query, q.area, q.params)
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.post("/api/compare")
async def compare(q: Query):
    """Run the same query through both pipelines simultaneously."""
    try:
        h, g = await asyncio.gather(asyncio.to_thread(engine.run, "hybrid", q.query, q.area, q.params),
                                    asyncio.to_thread(engine.run, "graph", q.query, q.area, q.params))
    except ValueError as e:
        raise HTTPException(400, str(e))
    return {"hybrid": h, "graph": g}


@app.post("/api/benchmark")
async def benchmark():
    """Run the labelled eval set on both pipelines and aggregate per query type."""
    if not engine.corpus.chunks:
        raise HTTPException(400, "No documents ingested yet.")
    cases = [json.loads(l) for l in BENCH.read_text().splitlines() if l.strip()]

    def work():
        rows = []
        for c in cases:
            for mode in ("hybrid", "graph"):
                r = engine.run(mode, c["query"], c["area"], None, gold=c)
                rows.append({"id": c["id"], "type": c["type"], "mode": mode, "query": c["query"], "kpis": r["kpis"]})
        return rows

    rows = await asyncio.to_thread(work)
    summary = {}
    for mode in ("hybrid", "graph"):
        for typ in ("single", "multi"):
            sel = [r["kpis"] for r in rows if r["mode"] == mode and r["type"] == typ]
            def avg(k, sel=sel):
                v = [x[k] for x in sel if x.get(k) is not None]
                return sum(v) / len(v) if v else None
            summary[f"{mode}:{typ}"] = {k: avg(k) for k in ("retrieval_accuracy", "multi_hop_accuracy", "faithfulness",
                                                           "completeness", "latency_ms")}
    return {"rows": rows, "summary": summary, "ingest": engine.ingest_stats}
