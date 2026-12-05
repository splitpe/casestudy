# Healthcare RAG case study: Hybrid RAG vs Graph RAG (LangChain + LangGraph)

Standalone project (independent of `../hybridrag`).

```
backend/   FastAPI + LangChain + LangGraph   (port 8000)
frontend/  static 5-tab SPA                   (port 5173)
```

## Run
```bash
cd backend && pip install -r requirements.txt
# LLM: ANTHROPIC_API_KEY (or ANTHROPIC_AUTH_TOKEN/ANTHROPIC_BASE_URL); model via RAG_LLM_MODEL (default claude-haiku-5-5)
uvicorn server:app --port 8000
cd ../frontend && python3 -m http.server 5173     # open http://localhost:5173
```
Click **Load sample corpus** in Tab 1 (or upload PDF/DOCX/TXT). Tests: `cd backend && pytest` (uses a fake LLM).

## Design notes
- Hybrid graph: router → dense ∥ BM25 → RRF → cross-encoder rerank → guardrail → synthesizer (LangGraph).
- Graph graph: router → query-entity extraction → multi-hop traversal ∥ vector search → subgraph→chunk linking → guardrail → synthesizer.
- Graph store is in-memory networkx; "Cypher" is the equivalent query text shown in the trace, not a Neo4j call.
- Vectors use LangChain `InMemoryVectorStore` with local bge-small embeddings; reranker is a MiniLM cross-encoder.
- Hyperparameters: top_k, rrf_k, graph_hops, chunk_size. KPIs: retrieval accuracy, multi-hop accuracy, faithfulness (LLM judge), latency.
- Without gold labels (ad-hoc chat) retrieval/multi-hop accuracy are proxies (query-term coverage, cross-document evidence); `/api/benchmark` uses labelled cases in `backend/eval/benchmark.jsonl`.
