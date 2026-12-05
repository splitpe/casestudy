"""Application engine: owns corpus, KG, compiled graphs, selections and bypass state."""
import threading
import time
from pathlib import Path

from . import config, index, kg as kgmod, metrics, workflow

SAMPLES = Path(__file__).resolve().parents[2] / "data" / "samples"


class Engine:
    def __init__(self):
        self.corpus = index.Corpus()
        self.kg = kgmod.KnowledgeGraph()
        self.params = dict(config.DEFAULT_PARAMS)
        self.disabled = {"hybrid": [], "graph": []}
        self.sel_nodes, self.sel_edges = [], []
        self.ingest_stats = {}
        self.history = []
        self._graphs = {}
        self._lock = threading.Lock()

    # ----- ingestion -----
    def ingest(self, files):
        """files: [(filename, bytes)]. Builds the hybrid index and the knowledge graph, timing each."""
        with self._lock:
            for name, data in files:
                self.corpus.add_file(name, data)
            return self._rebuild()

    def ingest_samples(self):
        return self.ingest([(p.name, p.read_bytes()) for p in sorted(SAMPLES.glob("*.txt"))])

    def _rebuild(self):
        h_ms = self.corpus.build(self.params["chunk_size"])
        g_ms = self.kg.build(self.corpus.sections)
        self._graphs = {}
        self.sel_nodes, self.sel_edges = [], []
        self.ingest_stats = {"documents": len({s["doc_id"] for s in self.corpus.sections}),
                             "sections": len(self.corpus.sections), "chunks": len(self.corpus.chunks),
                             "hybrid_index_ms": h_ms, "graph_index_ms": h_ms + g_ms, "kg_extract_ms": g_ms,
                             "nodes": self.kg.g.number_of_nodes(), "edges": self.kg.g.number_of_edges(),
                             "kg_llm_extraction": self.kg.llm_ok}
        return self.ingest_stats

    def reindex(self, chunk_size):
        with self._lock:
            self.params["chunk_size"] = chunk_size
            self.corpus.build(chunk_size)
            self.ingest_stats["chunks"] = len(self.corpus.chunks)
            self.ingest_stats["hybrid_index_ms"] = self.corpus.index_ms
            self._graphs = {}

    # ----- querying -----
    def _graph(self, mode):
        if mode not in self._graphs:
            self._graphs[mode] = workflow.build_graph(mode, self.corpus, self.kg)
        return self._graphs[mode]

    def run(self, mode, query, area="claims", params=None, disabled=None, gold=None, evaluate=True):
        if not self.corpus.chunks:
            raise ValueError("No documents ingested yet.")
        p = config.clean_params({**self.params, **(params or {})})
        if p["chunk_size"] != self.corpus.chunk_size:
            self.reindex(p["chunk_size"])
        t0 = time.perf_counter()
        st = self._graph(mode).invoke({
            "query": query, "area": area, "params": p,
            "disabled": self.disabled[mode] if disabled is None else disabled,
            "sel_nodes": self.sel_nodes, "sel_edges": self.sel_edges, "timings": {}, "trace": []})
        timings = dict(st.get("timings", {}))
        timings["total_ms"] = (time.perf_counter() - t0) * 1000   # wall-clock (parallel branches overlap)
        ctx = st.get("context", [])
        kpis = metrics.compute(query, ctx, st.get("answer", ""), timings, gold, mode) if evaluate else {}
        res = {
            "mode": mode, "query": st["query"], "area": area, "answer": st.get("answer", ""),
            "error": st.get("error"), "blocked": st.get("blocked", False), "params": p,
            "context": [{"doc_id": d.metadata["doc_id"], "section": d.metadata["section"], "text": d.page_content,
                         "score": s} for d, s in ctx],
            "timings": timings, "trace": st.get("trace", []), "kpis": kpis,
        }
        if mode == "graph":
            res["graph"] = {"seeds": st.get("seeds", []), "cypher": st.get("cypher", ""),
                            "nodes": st.get("sub_nodes", {}),
                            "edges": [{"source": a, "relation": k, "target": b} for a, k, b, *_ in st.get("sub_edges", [])]}
        self.history.append({"mode": mode, "query": query, "kpis": kpis, "timings": timings})
        self.history = self.history[-50:]
        return res
