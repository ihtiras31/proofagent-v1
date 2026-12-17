"""Tests for v1.0.0 accuracy boost, content-word overlap, and live LoRA classifier hook."""

import json

from proofagent.agent import ResearchAgent
from proofagent.auditor import HallucinationAuditor
from proofagent.auditor.verifier import _token_overlap
from proofagent.models import MockLLMBackend
from proofagent.rag import DocumentChunk, HashEmbedder, HybridRetriever, RetrievalResult


def test_stopword_aware_content_overlap() -> None:
    claim = "The smoothing constant is 60 in the hybrid retrieval setup."
    chunk = "Reciprocal Rank Fusion sets smoothing constant k = 60 across hybrid retrieval."
    # Without stopwords ('the', 'is', 'in'), content words match strongly
    assert _token_overlap(claim, chunk) >= 0.7


def test_agent_final_step_synthesis_when_evidence_retrieved() -> None:
    retriever = HybridRetriever(embedder=HashEmbedder())
    retriever.add_chunks(
        [
            DocumentChunk(
                chunk_id="01.md::c0",
                source="01.md",
                page_or_line="L1-L5",
                text="RRF uses smoothing constant k = 60.",
            )
        ]
    )
    llm = MockLLMBackend(
        responses=[
            json.dumps(
                {
                    "thought": "Search docs.",
                    "action": "search_docs",
                    "args": {"query": "RRF constant"},
                }
            ),
            json.dumps(
                {
                    "thought": "Search again.",
                    "action": "search_docs",
                    "args": {"query": "RRF smoothing"},
                }
            ),
            json.dumps(
                {
                    "thought": "Synthesize.",
                    "action": "final_answer",
                    "answer": "RRF uses smoothing constant k = 60.",
                    "abstained": False,
                }
            ),
        ]
    )

    agent = ResearchAgent(llm=llm, retriever=retriever, max_steps=2)
    resp = agent.run("What smoothing constant does RRF use?")

    assert resp.abstained is False
    assert "60" in resp.answer
    assert len(resp.steps) == 3
    assert resp.steps[-1].tool_name == "final_answer"


def test_auditor_uses_custom_claim_classifier_with_zero_overlap_guard() -> None:
    evidence = [
        RetrievalResult(
            chunk=DocumentChunk(
                chunk_id="01.md::c0",
                source="01.md",
                page_or_line="L1-L5",
                text="RRF uses smoothing constant k = 60.",
            ),
            score=0.03,
        )
    ]
    llm = MockLLMBackend(
        responses=[
            json.dumps(
                {
                    "claims": [
                        {
                            "claim": "RRF uses k = 45.",
                            "status": "SUPPORTED",
                            "evidence_quote": None,
                            "source": "01.md",
                        }
                    ]
                }
            )
        ]
    )
    # LoRA classifier catches contradiction even when draft auditor rubber-stamped it
    auditor = HallucinationAuditor(
        llm=llm,
        claim_classifier=lambda _ev, _cl: "CONTRADICTED",
    )
    report = auditor.audit("RRF uses k = 45.", evidence_chunks=evidence)
    assert report.claims[0].status == "CONTRADICTED"
    assert report.faithfulness_score == 0.0
