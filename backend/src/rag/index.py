"""Document loading, chunking, and the hybrid (BM25 + dense) index built from LangChain components."""
import io
import re
import time

import numpy as np
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter

from . import config

HEADING_RX = re.compile(r"^((?:Section|Clause)\s+[\d.]+)\s*(.*)$", re.M)
DOCID_RX = re.compile(r"\(Doc\s+([A-Z]+-\d+)\)")


def load_text(filename: str, data: bytes) -> str:
    ext = filename.lower().rsplit(".", 1)[-1]
    if ext == "pdf":
        from pypdf import PdfReader
        return "\n".join((p.extract_text() or "") for p in PdfReader(io.BytesIO(data)).pages)
    if ext == "docx":
        import docx
        return "\n".join(p.text for p in docx.Document(io.BytesIO(data)).paragraphs)
    return data.decode("utf-8", errors="ignore")


def split_sections(filename: str, text: str):
    """Return (doc_id, title, [(section_id, section_text)])."""
    m = DOCID_RX.search(text[:300])
    doc_id = m.group(1) if m else filename.rsplit(".", 1)[0].upper()
    title = text.strip().splitlines()[0].strip() if text.strip() else filename
    heads = list(HEADING_RX.finditer(text))
    if not heads:
        return doc_id, title, [("Full", text.strip())]
    secs = []
    for i, h in enumerate(heads):
        end = heads[i + 1].start() if i + 1 < len(heads) else len(text)
        secs.append((h.group(1), text[h.start():end].strip()))
    return doc_id, title, secs


class LocalEmbeddings(Embeddings):
    _model = None

    @classmethod
    def model(cls):
        if cls._model is None:
            from sentence_transformers import SentenceTransformer
            cls._model = SentenceTransformer(config.EMBED_MODEL)
        return cls._model

    def embed_documents(self, texts):
        return self.model().encode(texts, normalize_embeddings=True).tolist()

    def embed_query(self, text):
        return self.model().encode(config.QUERY_INSTRUCTION + text, normalize_embeddings=True).tolist()


_reranker = None


def cross_encoder():
    global _reranker
    if _reranker is None:
        from sentence_transformers import CrossEncoder
        _reranker = CrossEncoder(config.RERANK_MODEL)
    return _reranker


def tokenize(text: str):
    # keep codes such as I48.91 / CP-22 / 93000 intact for exact lexical matching
    return [t for t in re.findall(r"[a-z0-9]+(?:[.\-][a-z0-9]+)*", text.lower())]


class Corpus:
    """Holds raw sections, chunks, the hybrid index and timing of its construction."""

    def __init__(self):
        self.sections = []   # {doc_id,title,section,text,filename}
        self.chunks = []     # Documents
        self.embeddings = LocalEmbeddings()
        self.vs = None
        self.bm25 = None
        self.chunk_size = config.DEFAULT_PARAMS["chunk_size"]
        self.index_ms = 0.0

    def add_file(self, filename, data):
        text = load_text(filename, data)
        doc_id, title, secs = split_sections(filename, text)
        self.sections = [s for s in self.sections if s["doc_id"] != doc_id]
        new = [{"doc_id": doc_id, "title": title, "section": sid, "text": t, "filename": filename} for sid, t in secs]
        self.sections += new
        return new

    def build(self, chunk_size=None):
        """(Re)build chunks, BM25 and the dense vector store. Returns elapsed ms."""
        t0 = time.perf_counter()
        self.chunk_size = chunk_size or self.chunk_size
        splitter = RecursiveCharacterTextSplitter(chunk_size=self.chunk_size * 4,
                                                  chunk_overlap=int(self.chunk_size * 0.6))
        self.chunks = []
        for s in self.sections:
            for j, part in enumerate(splitter.split_text(s["text"])):
                self.chunks.append(Document(page_content=part, metadata={
                    "doc_id": s["doc_id"], "title": s["title"], "section": s["section"],
                    "chunk_id": f'{s["doc_id"]}#{s["section"]}#{j}'}))
        if not self.chunks:
            self.vs = self.bm25 = None
            return 0.0
        self.bm25 = BM25Retriever.from_documents(self.chunks, preprocess_func=tokenize, k=30)
        self.vs = InMemoryVectorStore(self.embeddings)
        self.vs.add_documents(self.chunks, ids=[c.metadata["chunk_id"] for c in self.chunks])
        self.index_ms = (time.perf_counter() - t0) * 1000
        return self.index_ms

    def dense(self, query, k):
        if not self.vs:
            return []
        return [d for d, _ in self.vs.similarity_search_with_score(query, k=k)]

    def sparse(self, query, k):
        if not self.bm25:
            return []
        self.bm25.k = k
        return self.bm25.invoke(query)

    def chunks_for_sections(self, keys):
        return [c for c in self.chunks if (c.metadata["doc_id"], c.metadata["section"]) in keys]


def rrf(lists, k=60, weights=None):
    """Reciprocal Rank Fusion over lists of Documents; returns [(Document, score)] sorted."""
    score, docs = {}, {}
    for li, lst in enumerate(lists):
        w = (weights or [1.0] * len(lists))[li]
        for rank, d in enumerate(lst, 1):
            cid = d.metadata["chunk_id"]
            docs[cid] = d
            score[cid] = score.get(cid, 0.0) + w / (k + rank)
    return sorted(((docs[c], s) for c, s in score.items()), key=lambda x: -x[1])


def rerank(query, docs):
    if not docs:
        return []
    sc = cross_encoder().predict([(query, d.page_content) for d in docs])
    return sorted(zip(docs, [float(x) for x in np.atleast_1d(sc)]), key=lambda x: -x[1])
