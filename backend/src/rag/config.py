"""Runtime configuration: model ids, hyperparameters and their bounds."""
import os

LLM_MODEL = os.environ.get("RAG_LLM_MODEL", "claude-haiku-5-5")
EMBED_MODEL = os.environ.get("RAG_EMBED_MODEL", "BAAI/bge-small-en-v1.5")
RERANK_MODEL = os.environ.get("RAG_RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "

# The 4 tunable hyperparameters exposed in Tab 4.
DEFAULT_PARAMS = {"top_k": 5, "rrf_k": 60, "graph_hops": 2, "chunk_size": 400}
PARAM_BOUNDS = {
    "top_k": (1, 15, 1),
    "rrf_k": (1, 120, 1),
    "graph_hops": (1, 3, 1),
    "chunk_size": (100, 1200, 50),
}


def clean_params(p):
    out = dict(DEFAULT_PARAMS)
    for k, v in (p or {}).items():
        if k in PARAM_BOUNDS and v is not None:
            lo, hi, _ = PARAM_BOUNDS[k]
            out[k] = int(max(lo, min(hi, int(v))))
    return out
