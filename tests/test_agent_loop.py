"""Tests for bounded pure-Python ResearchAgent loop and JSON recovery."""

import json

from proofagent.agent import ResearchAgent, extract_json_object
from proofagent.models import MockLLMBackend
from proofagent.rag import DocumentChunk, HashEmbedder, HybridRetriever


def test_extract_json_object_handles_fences_and_chatter() -> None:
    raw = (
        'Sure! Here is the plan:\n```json\n'
        '{"thought": "search", "action": "search_docs"}\n'
        '```\nHope that helps.'
    )
    parsed = extract_json_object(raw)
    assert parsed == {"thought": "search", "action": "search_docs"}
    assert extract_json_object("no json at all") is None


def test_agent_multi_step_search_calc_and_final_answer() -> None:
    retriever = HybridRetriever(embedder=HashEmbedder())
    retriever.add_chunks(
        [
            DocumentChunk(
                chunk_id="01.md::chunk_0",
                source="01_hybrid_rag_architecture.md",
                page_or_line="L10-L20",
                text="RRF uses smoothing constant k=60 across rankers.",
            )
        ]
    )

    llm = MockLLMBackend(
        responses=[
            json.dumps(
                {
                    "thought": "Search docs for k constant.",
                    "action": "search_docs",
                    "args": {"query": "RRF smoothing constant"},
                }
            ),
            json.dumps(
                {
                    "thought": "Compute exact RRF score.",
                    "action": "python_calc",
                    "args": {"expression": "round(1/61 + 1/62, 5)"},
                }
            ),
            json.dumps(
                {
                    "thought": "Synthesize grounded answer.",
                    "action": "final_answer",
                    "answer": "RRF uses k=60 and yields 0.03252 [01_hybrid_rag_architecture.md].",
                    "abstained": False,
                }
            ),
        ]
    )

    agent = ResearchAgent(llm=llm, retriever=retriever, max_steps=4)
    response = agent.run("What is k and the RRF score for ranks 1 and 2?")

    assert response.abstained is False
    assert "0.03252" in response.answer
    assert len(response.steps) == 3
    assert response.steps[0].tool_name == "search_docs"
    assert response.steps[1].tool_name == "python_calc"
    assert "0.03252" in (response.steps[1].observation or "")
    assert len(response.retrieved_chunks) == 1
    assert response.telemetry["tokens_generated"] > 0


def test_agent_recovers_from_malformed_json_with_single_retry() -> None:
    retriever = HybridRetriever(embedder=HashEmbedder())
    llm = MockLLMBackend(
        responses=[
            "I think I should just answer without JSON!",
            (
                '```json\n{"thought": "fixed", "action": "final_answer", '
                '"answer": "Insufficient evidence.", "abstained": true}\n```'
            ),
        ]
    )

    agent = ResearchAgent(llm=llm, retriever=retriever, max_steps=4)
    response = agent.run("Unknown question")

    assert llm.call_count == 2
    assert response.abstained is True
    assert len(response.steps) == 1


def test_agent_enforces_max_steps_and_empty_index_abstention() -> None:
    retriever = HybridRetriever(embedder=HashEmbedder())
    infinite_search = json.dumps(
        {
            "thought": "Keep searching forever.",
            "action": "search_docs",
            "args": {"query": "missing topic"},
        }
    )
    llm = MockLLMBackend(responses=[infinite_search] * 10)

    agent = ResearchAgent(llm=llm, retriever=retriever, max_steps=3)
    response = agent.run("What was Q4 revenue?")

    assert len(response.steps) == 3
    assert response.abstained is True
    assert response.retrieved_chunks == []
