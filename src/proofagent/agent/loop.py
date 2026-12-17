"""Pure-Python bounded tool-calling agent loop with resilient JSON extraction."""

import json
from collections.abc import Callable
from typing import Any

from pydantic import BaseModel, Field

from proofagent.agent.tools import ToolRegistry
from proofagent.models.base import GenerationResult, LLMBackend
from proofagent.rag.retriever import HybridRetriever, RetrievalResult

SYSTEM_PROMPT = """You are ProofAgent, a strict evidence-grounded research assistant.
You MUST respond with a single valid JSON object and nothing else.

Available actions:
1. Search local documents:
   {"thought": "...", "action": "search_docs", "args": {"query": "search keywords"}}
2. Evaluate a math expression safely:
   {"thought": "...", "action": "python_calc", "args": {"expression": "1/61 + 1/62"}}
3. Read a public web page or raw GitHub file:
   {"thought": "...", "action": "fetch_url", "args": {"url": "https://..."}}
4. Finish with your final answer:
   {"thought": "...", "action": "final_answer", "answer": "...", "abstained": false}

Rules:
- Always search the knowledge base before answering factual questions.
- Never repeat the exact same tool call twice; once you have an observation, answer directly.
- In final_answer, "answer" MUST be a concise plain-text sentence (never a nested JSON object),
  quoting exact numbers, identifiers, and terms from the retrieved text, with "abstained": false.
- Never invent facts, numbers, or citations not present in tool observations.
- Only set "abstained": true when the retrieved documents truly lack the answer.

Examples:
- Question: "What smoothing constant k does RRF use?"
  Step 1: {"thought": "Search docs.", "action": "search_docs", "args": {"query": "RRF k"}}
  Observation: "[01_hybrid_rag_architecture.md | L18-L24] ... smoothing constant k = 60 ..."
  Step 2: {"thought": "Found k = 60.", "action": "final_answer",
           "answer": "RRF uses smoothing constant k = 60.", "abstained": false}
- Question: "What was Acme Corp's 2029 revenue?"
  Step 1: {"thought": "Search Acme.", "action": "search_docs", "args": {"query": "Acme 2029"}}
  Observation: "No matching documents found..."
  Step 2: {"thought": "Not in docs.", "action": "final_answer",
           "answer": "Insufficient evidence in the knowledge base.", "abstained": true}"""


class AgentStep(BaseModel):
    """Recorded reasoning and tool invocation step in an agent run."""

    step_num: int
    thought: str
    tool_name: str | None = None
    tool_args: dict[str, Any] = Field(default_factory=dict)
    observation: str | None = None


class AgentResponse(BaseModel):
    """Final output, trace, retrieved evidence, and aggregated hardware telemetry."""

    answer: str
    abstained: bool
    steps: list[AgentStep]
    retrieved_chunks: list[RetrievalResult]
    telemetry: dict[str, float]


def extract_json_object(text: str) -> dict[str, Any] | None:
    """Extract the first valid JSON object from raw or markdown-fenced model output."""
    cleaned = text.strip()
    if not cleaned:
        return None

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    if "```" in cleaned:
        parts = cleaned.split("```")
        for segment in parts:
            candidate = segment.strip()
            if candidate.lower().startswith("json"):
                candidate = candidate[4:].strip()
            if candidate.startswith("{"):
                try:
                    parsed = json.loads(candidate)
                    if isinstance(parsed, dict):
                        return parsed
                except json.JSONDecodeError:
                    pass

    start = cleaned.find("{")
    while start != -1:
        depth = 0
        in_string = False
        escape = False
        for idx in range(start, len(cleaned)):
            ch = cleaned[idx]
            if escape:
                escape = False
                continue
            if ch == "\\" and in_string:
                escape = True
                continue
            if ch == '"':
                in_string = not in_string
                continue
            if not in_string:
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        snippet = cleaned[start : idx + 1]
                        try:
                            parsed = json.loads(snippet)
                            if isinstance(parsed, dict):
                                return parsed
                        except json.JSONDecodeError:
                            break
        start = cleaned.find("{", start + 1)

    return None


class ResearchAgent:
    """Bounded ReAct/JSON tool-calling loop over HybridRetriever and safe tools."""

    def __init__(
        self,
        llm: LLMBackend,
        retriever: HybridRetriever,
        max_steps: int = 4,
        top_k: int = 4,
    ) -> None:
        if max_steps <= 0:
            raise ValueError(f"max_steps must be positive, got {max_steps}")
        self.llm = llm
        self.retriever = retriever
        self.max_steps = max_steps
        self.tools = ToolRegistry(retriever=retriever, top_k=top_k)

    def _generate_parsed(
        self, messages: list[dict[str, str]], telemetry_acc: list[GenerationResult]
    ) -> dict[str, Any] | None:
        gen = self.llm.generate(messages)
        telemetry_acc.append(gen)
        parsed = extract_json_object(gen.text)
        if parsed is not None:
            return parsed

        repair_messages = messages + [
            {"role": "assistant", "content": gen.text},
            {
                "role": "user",
                "content": (
                    "Your previous output was not valid JSON. "
                    "Reply ONLY with a single valid JSON object matching the schema."
                ),
            },
        ]
        retry_gen = self.llm.generate(repair_messages)
        telemetry_acc.append(retry_gen)
        return extract_json_object(retry_gen.text)

    @staticmethod
    def _aggregate_telemetry(results: list[GenerationResult]) -> dict[str, float]:
        if not results:
            return {
                "latency_sec": 0.0,
                "tokens_generated": 0.0,
                "tokens_per_sec": 0.0,
                "peak_memory_mb": 0.0,
            }
        total_latency = sum(r.latency_sec for r in results)
        total_tokens = sum(r.tokens_generated for r in results)
        peak_mem = max(r.peak_memory_mb for r in results)
        tps = round(total_tokens / total_latency, 2) if total_latency > 0 else 0.0
        return {
            "latency_sec": round(total_latency, 4),
            "tokens_generated": float(total_tokens),
            "tokens_per_sec": tps,
            "peak_memory_mb": round(peak_mem, 2),
        }

    def run(
        self,
        question: str,
        chat_history: list[dict[str, str]] | None = None,
        on_event: Callable[[dict[str, Any]], None] | None = None,
    ) -> AgentResponse:
        """Execute the bounded agent loop with optional multi-turn memory & event callback."""
        messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]

        if chat_history:
            for turn in chat_history[-6:]:
                role = str(turn.get("role", "")).strip()
                content = str(turn.get("content", "")).strip()
                if role in {"user", "assistant"} and content:
                    messages.append({"role": role, "content": content})

        messages.append({"role": "user", "content": question})

        steps: list[AgentStep] = []
        retrieved_map: dict[str, RetrievalResult] = {}
        gen_results: list[GenerationResult] = []

        for step_num in range(1, self.max_steps + 1):
            parsed = self._generate_parsed(messages, gen_results)
            if parsed is None:
                step = AgentStep(
                    step_num=step_num,
                    thought="Model failed to produce valid JSON after repair retry.",
                    tool_name=None,
                    tool_args={},
                    observation=None,
                )
                steps.append(step)
                if on_event is not None:
                    on_event({"type": "step", "step": step.model_dump()})
                return AgentResponse(
                    answer=(
                        "Insufficient verified evidence: could not parse structured agent output."
                    ),
                    abstained=True,
                    steps=steps,
                    retrieved_chunks=list(retrieved_map.values()),
                    telemetry=self._aggregate_telemetry(gen_results),
                )

            thought = str(parsed.get("thought", "")).strip()
            action = str(parsed.get("action", "")).strip()

            if action == "final_answer":
                raw_ans = parsed.get("answer", "")
                if isinstance(raw_ans, dict):
                    answer = ", ".join(f"{k}: {v}" for k, v in raw_ans.items()).strip()
                elif isinstance(raw_ans, list):
                    answer = ", ".join(str(x) for x in raw_ans).strip()
                else:
                    answer = str(raw_ans).strip()
                abstained = bool(parsed.get("abstained", False))
                if not answer:
                    abstained = True
                    answer = "Insufficient evidence in the knowledge base to answer this question."
                step = AgentStep(
                    step_num=step_num,
                    thought=thought or "Prepared final answer.",
                    tool_name="final_answer",
                    tool_args={},
                    observation=None,
                )
                steps.append(step)
                if on_event is not None:
                    on_event({"type": "step", "step": step.model_dump()})
                return AgentResponse(
                    answer=answer,
                    abstained=abstained,
                    steps=steps,
                    retrieved_chunks=list(retrieved_map.values()),
                    telemetry=self._aggregate_telemetry(gen_results),
                )

            raw_args = parsed.get("args", {})
            tool_args = raw_args if isinstance(raw_args, dict) else {}
            call_sig = (action, json.dumps(tool_args, sort_keys=True))
            if any(
                (s.tool_name, json.dumps(s.tool_args, sort_keys=True)) == call_sig
                for s in steps
            ):
                observation = (
                    "Duplicate tool call skipped. Use your previous observation "
                    "to output final_answer as a plain-text sentence now."
                )
            else:
                observation, hits = self.tools.execute(action, tool_args)
                for hit in hits:
                    retrieved_map.setdefault(hit.chunk.chunk_id, hit)

            step = AgentStep(
                step_num=step_num,
                thought=thought or f"Calling tool {action}",
                tool_name=action,
                tool_args=tool_args,
                observation=observation,
            )
            steps.append(step)
            if on_event is not None:
                on_event({"type": "step", "step": step.model_dump()})
            messages.append({"role": "assistant", "content": json.dumps(parsed)})
            messages.append({"role": "user", "content": f"Tool observation:\n{observation}"})

        if retrieved_map:
            synth_messages = messages + [
                {
                    "role": "user",
                    "content": (
                        "You have reached the step limit. Synthesize a concise plain-text "
                        "final_answer JSON now using ONLY the retrieved observations above, "
                        'or set "abstained": true if the answer is absent.'
                    ),
                }
            ]
            parsed_synth = self._generate_parsed(synth_messages, gen_results)
            if parsed_synth and parsed_synth.get("action") == "final_answer":
                raw_ans = parsed_synth.get("answer", "")
                if isinstance(raw_ans, dict):
                    synth_answer = ", ".join(f"{k}: {v}" for k, v in raw_ans.items()).strip()
                elif isinstance(raw_ans, list):
                    synth_answer = ", ".join(str(x) for x in raw_ans).strip()
                else:
                    synth_answer = str(raw_ans).strip()
                synth_abstained = bool(parsed_synth.get("abstained", False))
                if synth_answer:
                    step = AgentStep(
                        step_num=self.max_steps + 1,
                        thought="Synthesizing grounded final answer from retrieved observations.",
                        tool_name="final_answer",
                        tool_args={},
                        observation=None,
                    )
                    steps.append(step)
                    if on_event is not None:
                        on_event({"type": "step", "step": step.model_dump()})
                    return AgentResponse(
                        answer=synth_answer,
                        abstained=synth_abstained,
                        steps=steps,
                        retrieved_chunks=list(retrieved_map.values()),
                        telemetry=self._aggregate_telemetry(gen_results),
                    )

        return AgentResponse(
            answer=(
                "Insufficient evidence: reached maximum reasoning step limit "
                "without a final answer."
            ),
            abstained=True,
            steps=steps,
            retrieved_chunks=list(retrieved_map.values()),
            telemetry=self._aggregate_telemetry(gen_results),
        )
