import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from src.rag import guardrails, llm, prompts
from src.rag.engine import Engine
from src.rag.index import rrf


class FakeLLM:
    """Offline stand-in: structured-output calls fail (-> rule-based KG), plain calls answer."""
    def with_structured_output(self, *_):
        raise RuntimeError("offline")

    def invoke(self, msgs):
        txt = msgs[-1].content if isinstance(msgs, list) else str(msgs)
        return AIMessage(content='{"faithfulness":1,"completeness":1} [Source: CLM-300, Clause 4.2]' if "Grade" in txt
                         else "Answer [Source: CLM-300, Clause 4.2]")


@pytest.fixture(scope="module")
def eng():
    llm.set_llm(FakeLLM())
    e = Engine()
    e.ingest_samples()
    yield e
    llm.set_llm(None)


def test_costar_adapts():
    a, b = prompts.build_system_prompt("clinical"), prompts.build_system_prompt("privacy")
    assert "# CONTEXT" in a and "REFUSE" in a and "REFUSE" not in b and "redaction" in b


def test_phi_and_refusal():
    assert "123-45-6789" not in guardrails.redact_phi("SSN 123-45-6789")
    assert guardrails.check_query("What dose should I take?", "clinical")[0]
    assert not guardrails.check_query("What dose should I take?", "claims")[0]


def test_rrf_orders():
    from langchain_core.documents import Document
    d = lambda i: Document(page_content=i, metadata={"chunk_id": i})
    out = rrf([[d("a"), d("b")], [d("b"), d("c")]], k=60)
    assert out[0][0].metadata["chunk_id"] == "b"


def test_exact_code_lookup_hybrid(eng):
    r = eng.run("hybrid", "CPT 93000 pre-authorization", "claims", evaluate=False)
    assert any("93000" in c["text"] for c in r["context"])
    assert {"router", "dense", "bm25", "rrf", "rerank", "guardrail", "synthesize"} <= {t["node"] for t in r["trace"]}


def test_graph_multihop(eng):
    r = eng.run("graph", "Which drugs are contraindicated with Fluconazole and what protocol monitors them?",
                "clinical", params={"graph_hops": 2}, evaluate=False)
    assert r["graph"]["nodes"] and any("CP-22" in c["text"] for c in r["context"])


def test_bypass_and_refusal(eng):
    r = eng.run("hybrid", "CPT 93000", "claims", disabled=["rerank", "dense"], evaluate=False)
    st = {t["node"]: t["status"] for t in r["trace"]}
    assert st["rerank"] == "bypassed" and st["dense"] == "bypassed" and r["context"]
    r = eng.run("hybrid", "What dose should I take of warfarin?", "clinical", evaluate=False)
    assert r["blocked"] and r["answer"].startswith("Refused")


def test_deselect_node_filters_subgraph(eng):
    q = "Fluconazole contraindications"
    full = eng.run("graph", q, "clinical", evaluate=False)["graph"]["nodes"]
    eng.sel_nodes = ["warfarin"]
    cut = eng.run("graph", q, "clinical", evaluate=False)["graph"]["nodes"]
    eng.sel_nodes = []
    assert "warfarin" in full and "warfarin" not in cut
