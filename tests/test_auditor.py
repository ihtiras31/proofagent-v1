"""Tests for claim-level HallucinationAuditor and anti-rubber-stamping guardrails."""

import json

import pytest

from proofagent.auditor import AuditReport, HallucinationAuditor
from proofagent.models import MockLLMBackend
from proofagent.rag import DocumentChunk, RetrievalResult


def _make_evidence() -> list[RetrievalResult]:
    return [
        RetrievalResult(
            chunk=DocumentChunk(
                chunk_id="01.md::chunk_0",
                source="01_hybrid_rag_architecture.md",
                page_or_line="L15-L25",
                text=(
                    "Reciprocal Rank Fusion uses a smoothing constant k = 60 "
                    "and splits documents into 600-character chunks."
                ),
            ),
            score=0.032,
            bm25_rank=1,
            dense_rank=1,
        )
    ]


def test_auditor_mixed_supported_contradicted_unsupported() -> None:
    payload = {
        "claims": [
            {
                "claim": "RRF uses a smoothing constant k = 60.",
                "status": "SUPPORTED",
                "evidence_quote": "smoothing constant k = 60",
                "source": "01_hybrid_rag_architecture.md",
            },
            {
                "claim": "Documents are split into 2000-character chunks.",
                "status": "CONTRADICTED",
                "evidence_quote": "600-character chunks",
                "source": "01_hybrid_rag_architecture.md",
            },
            {
                "claim": "ProofAgent supports GraphQL subscriptions.",
                "status": "UNSUPPORTED",
                "evidence_quote": None,
                "source": None,
            },
        ]
    }
    auditor = HallucinationAuditor(llm=MockLLMBackend(responses=[json.dumps(payload)]))
    report = auditor.audit(
        answer="RRF uses k=60. Chunks are 2000 chars. It supports GraphQL.",
        evidence_chunks=_make_evidence(),
    )

    assert isinstance(report, AuditReport)
    assert report.total_claims == 3
    assert report.supported_count == 1
    assert report.faithfulness_score == pytest.approx(33.33, rel=1e-2)
    assert report.claims[0].status == "SUPPORTED"
    assert report.claims[1].status == "CONTRADICTED"
    assert report.claims[2].status == "UNSUPPORTED"


def test_auditor_downgrades_rubber_stamped_fabricated_claim() -> None:
    # Verifier LLM falsely marks a fabricated claim as SUPPORTED with a fake quote
    bad_llm_judgment = {
        "claims": [
            {
                "claim": "Anthropic Q4 2026 enterprise API revenue reached 900 million.",
                "status": "SUPPORTED",
                "evidence_quote": "revenue reached 900 million",
                "source": "01_hybrid_rag_architecture.md",
            }
        ]
    }
    auditor = HallucinationAuditor(llm=MockLLMBackend(responses=[json.dumps(bad_llm_judgment)]))
    report = auditor.audit(
        answer="Anthropic Q4 2026 enterprise API revenue reached 900 million.",
        evidence_chunks=_make_evidence(),
    )

    assert report.total_claims == 1
    assert report.supported_count == 0
    assert report.faithfulness_score == 0.0
    assert report.claims[0].status == "UNSUPPORTED"
    assert report.claims[0].evidence_quote is None


def test_auditor_clean_abstention_scores_100_percent() -> None:
    llm = MockLLMBackend()
    auditor = HallucinationAuditor(llm=llm)
    report = auditor.audit(
        answer="Insufficient evidence in the knowledge base.",
        evidence_chunks=[],
        abstained=True,
    )

    assert report.faithfulness_score == 100.0
    assert report.total_claims == 0
    assert report.claims == []
    assert llm.call_count == 0


def test_auditor_handles_empty_evidence_with_non_abstained_answer() -> None:
    payload = {
        "claims": [
            {
                "claim": "The sky is green.",
                "status": "SUPPORTED",
                "evidence_quote": "The sky is green",
                "source": "fake.md",
            }
        ]
    }
    auditor = HallucinationAuditor(llm=MockLLMBackend(responses=[json.dumps(payload)]))
    report = auditor.audit(answer="The sky is green.", evidence_chunks=[], abstained=False)

    assert report.total_claims == 1
    assert report.supported_count == 0
    assert report.claims[0].status == "UNSUPPORTED"
