"""Tests for v2 reranker, document management, multi-turn agent, and self-correction."""

import json
from typing import Any

from proofagent.agent import ResearchAgent
from proofagent.auditor import HallucinationAuditor
from proofagent.models import MockLLMBackend
from proofagent.rag import (
    DocumentChunk,
    HashEmbedder,
    HybridRetriever,
    LexicalOverlapReranker,
)


def test_lexical_reranker_and_two_stage_retriever() -> None:
    reranker = LexicalOverlapReranker()
    retriever = HybridRetriever(embedder=HashEmbedder(), reranker=reranker, candidate_pool=10)
    chunks = [
        DocumentChunk(
            chunk_id="a.md::chunk_0",
            source="a.md",
            page_or_line="L1-L2",
            text="RRF smoothing constant and general retrieval notes.",
        ),
        DocumentChunk(
            chunk_id="b.md::chunk_0",
            source="b.md",
            page_or_line="L1-L2",
            text="Apple Silicon unified memory and MPS empty cache rules.",
        ),
        DocumentChunk(
            chunk_id="c.md::chunk_0",
            source="c.md",
            page_or_line="L1-L2",
            text="Exact phrase: Cross-Encoder reranker improves retrieval precision.",
        ),
    ]
    retriever.add_chunks(chunks)

    hits = retriever.search("Cross-Encoder reranker retrieval precision", top_k=2)
    assert len(hits) == 2
    assert hits[0].chunk.source == "c.md"
    assert hits[0].rerank_score is not None


def test_retriever_list_remove_and_clear_documents() -> None:
    retriever = HybridRetriever(embedder=HashEmbedder())
    retriever.add_chunks(
        [
            DocumentChunk(chunk_id="a0", source="alpha.md", page_or_line="L1", text="alpha text"),
            DocumentChunk(chunk_id="a1", source="alpha.md", page_or_line="L2", text="alpha more"),
            DocumentChunk(chunk_id="b0", source="beta.md", page_or_line="L1", text="beta text"),
        ]
    )

    docs = retriever.list_documents()
    assert docs == [
        {"source": "alpha.md", "chunk_count": 2},
        {"source": "beta.md", "chunk_count": 1},
    ]

    assert retriever.remove_document("alpha.md") == 2
    assert retriever.list_documents() == [{"source": "beta.md", "chunk_count": 1}]
    assert retriever.remove_document("missing.md") == 0

    hits = retriever.search("beta text", top_k=2)
    assert len(hits) == 1
    assert hits[0].chunk.source == "beta.md"

    retriever.clear()
    assert retriever.list_documents() == []
    assert retriever.search("beta", top_k=2) == []


def test_agent_multi_turn_history_and_event_callback() -> None:
    retriever = HybridRetriever(embedder=HashEmbedder())
    retriever.add_chunks(
        [
            DocumentChunk(
                chunk_id="01.md::c0",
                source="01.md",
                page_or_line="L1-L5",
                text="RRF smoothing constant k is 60.",
            )
        ]
    )
    llm = MockLLMBackend(
        responses=[
            json.dumps(
                {
                    "thought": "Answer from context.",
                    "action": "final_answer",
                    "answer": "k equals 60.",
                    "abstained": False,
                }
            )
        ]
    )
    events: list[dict[str, Any]] = []
    agent = ResearchAgent(llm=llm, retriever=retriever)
    resp = agent.run(
        "What is k?",
        chat_history=[
            {"role": "user", "content": "Tell me about RRF."},
            {"role": "assistant", "content": "RRF combines BM25 and dense vectors."},
        ],
        on_event=events.append,
    )

    assert resp.answer == "k equals 60."
    assert len(events) == 1
    assert events[0]["type"] == "step"
    sent_contents = [m["content"] for m in llm.history[0]]
    assert "Tell me about RRF." in sent_contents


def test_auditor_self_correction_strips_unsupported_and_rewrites() -> None:
    retriever = HybridRetriever(embedder=HashEmbedder())
    retriever.add_chunks(
        [
            DocumentChunk(
                chunk_id="01.md::c0",
                source="01_hybrid_rag_architecture.md",
                page_or_line="L10-L20",
                text="Reciprocal Rank Fusion uses smoothing constant k = 60.",
            )
        ]
    )
    evidence = retriever.search("smoothing constant k = 60", top_k=1)

    initial_audit = {
        "claims": [
            {
                "claim": "Reciprocal Rank Fusion uses smoothing constant k = 60.",
                "status": "SUPPORTED",
                "evidence_quote": "smoothing constant k = 60",
                "source": "01_hybrid_rag_architecture.md",
            },
            {
                "claim": "ProofAgent requires a paid Redis cluster.",
                "status": "UNSUPPORTED",
                "evidence_quote": None,
                "source": None,
            },
        ]
    }
    rewrite_payload = {"answer": "Reciprocal Rank Fusion uses smoothing constant k = 60."}
    second_audit = {
        "claims": [
            {
                "claim": "Reciprocal Rank Fusion uses smoothing constant k = 60.",
                "status": "SUPPORTED",
                "evidence_quote": "smoothing constant k = 60",
                "source": "01_hybrid_rag_architecture.md",
            }
        ]
    }

    events: list[dict[str, Any]] = []
    auditor = HallucinationAuditor(
        llm=MockLLMBackend(
            responses=[
                json.dumps(initial_audit),
                json.dumps(rewrite_payload),
                json.dumps(second_audit),
            ]
        )
    )
    corrected_ans, abstained, report = auditor.audit_and_correct(
        answer="Reciprocal Rank Fusion uses k = 60. ProofAgent requires a paid Redis cluster.",
        evidence_chunks=evidence,
        enable_correction=True,
        on_event=events.append,
    )

    assert abstained is False
    assert "Redis" not in corrected_ans
    assert report.was_self_corrected is True
    assert report.initial_faithfulness_score == 50.0
    assert report.faithfulness_score == 100.0
    assert report.removed_claims == ["ProofAgent requires a paid Redis cluster."]
    assert any(e["type"] == "self_correcting" for e in events)


def test_auditor_self_correction_abstains_when_zero_claims_supported() -> None:
    all_bad = {
        "claims": [
            {
                "claim": "Fabricated claim.",
                "status": "UNSUPPORTED",
                "evidence_quote": None,
                "source": None,
            }
        ]
    }
    auditor = HallucinationAuditor(llm=MockLLMBackend(responses=[json.dumps(all_bad)]))
    corrected_ans, abstained, report = auditor.audit_and_correct(
        answer="Fabricated claim.",
        evidence_chunks=[],
        enable_correction=True,
    )

    assert abstained is True
    assert "Insufficient verified evidence" in corrected_ans
    assert report.was_self_corrected is True
    assert report.initial_faithfulness_score == 0.0
    assert report.faithfulness_score == 100.0
    assert report.removed_claims == ["Fabricated claim."]
