"""Claim-by-claim hallucination auditor with self-correction and grounding guardrails."""

import json
import re
from collections.abc import Callable
from typing import Any, Literal

from pydantic import BaseModel, Field

from proofagent.agent.loop import extract_json_object
from proofagent.models.base import LLMBackend
from proofagent.rag.bm25 import tokenize_text
from proofagent.rag.retriever import RetrievalResult

ClaimStatus = Literal["SUPPORTED", "CONTRADICTED", "UNSUPPORTED"]

_VALID_STATUSES: frozenset[str] = frozenset({"SUPPORTED", "CONTRADICTED", "UNSUPPORTED"})
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_WS_RE = re.compile(r"\s+")

AUDITOR_SYSTEM_PROMPT = """You are a strict factual verification auditor.
Decompose the draft answer into standalone atomic claims and verify each claim ONLY against
the provided evidence chunks.

Respond with a single valid JSON object in this exact shape:
{
  "claims": [
    {
      "claim": "atomic factual statement",
      "status": "SUPPORTED" | "CONTRADICTED" | "UNSUPPORTED",
      "evidence_quote": "exact verbatim quote from evidence or null",
      "source": "filename or null"
    }
  ]
}"""

REWRITE_SYSTEM_PROMPT = """You are a strict factual editor.
Rewrite the answer using ONLY the verified claims provided below.
Do not add any new facts, numbers, or claims.
Respond with a single valid JSON object: {"answer": "concise verified answer"}."""


class AuditedClaim(BaseModel):
    """Verification outcome for a single atomic claim."""

    claim: str
    status: ClaimStatus
    evidence_quote: str | None = None
    source: str | None = None
    overlap_score: float = 0.0


class AuditReport(BaseModel):
    """Aggregated claim verification report, Faithfulness score, and self-correction trace."""

    faithfulness_score: float
    claims: list[AuditedClaim]
    supported_count: int
    total_claims: int
    was_self_corrected: bool = False
    initial_faithfulness_score: float | None = None
    removed_claims: list[str] = Field(default_factory=list)


def _normalize_ws(text: str) -> str:
    return _WS_RE.sub(" ", text).strip().lower()


def _token_overlap(claim_text: str, chunk_text: str) -> float:
    stopwords = {
        "the", "a", "an", "is", "are", "was", "were", "in", "on", "at", "to",
        "for", "of", "and", "or", "with", "by", "as", "it", "that", "this",
        "from", "be", "ve", "bir", "bu", "ile", "icin", "de", "da",
    }
    raw_claim = tokenize_text(claim_text)
    content_claim = [tok for tok in raw_claim if tok not in stopwords]
    claim_tokens = set(content_claim if len(content_claim) >= 2 else raw_claim)
    if not claim_tokens:
        return 0.0
    chunk_tokens = set(tokenize_text(chunk_text))
    return round(len(claim_tokens & chunk_tokens) / len(claim_tokens), 4)


class HallucinationAuditor:
    """Decomposes draft answers into claims, verifies grounding, and self-corrects."""

    def __init__(
        self,
        llm: LLMBackend,
        min_overlap: float = 0.35,
        claim_classifier: Callable[[str, str], ClaimStatus] | None = None,
    ) -> None:
        self.llm = llm
        self.min_overlap = min_overlap
        self.claim_classifier = claim_classifier

    def _query_llm_for_claims(
        self,
        answer: str,
        evidence_chunks: list[RetrievalResult],
    ) -> list[dict[str, Any]] | None:
        evidence_block = "\n\n".join(
            f"[{res.chunk.source} | {res.chunk.page_or_line}] {res.chunk.text}"
            for res in evidence_chunks
        )
        if not evidence_block:
            evidence_block = "(No evidence chunks retrieved.)"

        messages = [
            {"role": "system", "content": AUDITOR_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Evidence:\n{evidence_block}\n\nDraft Answer:\n{answer}",
            },
        ]
        gen = self.llm.generate(messages)
        parsed = extract_json_object(gen.text)
        if parsed is None:
            repair_messages = messages + [
                {"role": "assistant", "content": gen.text},
                {
                    "role": "user",
                    "content": 'Return ONLY valid JSON with key "claims".',
                },
            ]
            parsed = extract_json_object(self.llm.generate(repair_messages).text)

        if parsed is None or not isinstance(parsed.get("claims"), list):
            return None
        return [item for item in parsed["claims"] if isinstance(item, dict)]

    def _best_chunk_match(
        self,
        claim_text: str,
        evidence_chunks: list[RetrievalResult],
    ) -> tuple[RetrievalResult | None, float]:
        if not evidence_chunks:
            return None, 0.0
        best_res: RetrievalResult | None = None
        best_score = -1.0
        for res in evidence_chunks:
            score = _token_overlap(claim_text, res.chunk.text)
            if score > best_score:
                best_score = score
                best_res = res
        return best_res, max(best_score, 0.0)

    def _quote_exists_in_chunks(
        self,
        quote: str | None,
        evidence_chunks: list[RetrievalResult],
    ) -> RetrievalResult | None:
        if not quote or len(quote.strip()) < 4:
            return None
        norm_quote = _normalize_ws(quote)
        for res in evidence_chunks:
            if norm_quote in _normalize_ws(res.chunk.text):
                return res
        return None

    def audit(
        self,
        answer: str,
        evidence_chunks: list[RetrievalResult],
        abstained: bool = False,
    ) -> AuditReport:
        """Verify each claim in `answer` against `evidence_chunks`."""
        cleaned_answer = answer.strip()
        if abstained or not cleaned_answer:
            return AuditReport(
                faithfulness_score=100.0,
                claims=[],
                supported_count=0,
                total_claims=0,
            )

        raw_claims = self._query_llm_for_claims(cleaned_answer, evidence_chunks)

        if not raw_claims:
            sentences = [
                s.strip()
                for s in _SENTENCE_SPLIT_RE.split(cleaned_answer)
                if s.strip()
            ]
            raw_claims = [
                {
                    "claim": sentence,
                    "status": "SUPPORTED" if evidence_chunks else "UNSUPPORTED",
                    "evidence_quote": None,
                    "source": None,
                }
                for sentence in sentences
            ]

        audited: list[AuditedClaim] = []
        for item in raw_claims:
            claim_text = str(item.get("claim", "")).strip()
            if not claim_text:
                continue

            raw_status = str(item.get("status", "UNSUPPORTED")).upper().strip()
            status: ClaimStatus = (
                raw_status if raw_status in _VALID_STATUSES else "UNSUPPORTED"  # type: ignore[assignment]
            )
            quote_raw = item.get("evidence_quote")
            quote = (
                str(quote_raw).strip()
                if isinstance(quote_raw, str) and quote_raw.strip()
                else None
            )
            source_raw = item.get("source")
            source = (
                str(source_raw).strip()
                if isinstance(source_raw, str) and source_raw.strip()
                else None
            )

            if not evidence_chunks:
                audited.append(
                    AuditedClaim(
                        claim=claim_text,
                        status="UNSUPPORTED",
                        evidence_quote=None,
                        source=None,
                        overlap_score=0.0,
                    )
                )
                continue

            best_chunk, overlap = self._best_chunk_match(claim_text, evidence_chunks)
            quote_chunk = self._quote_exists_in_chunks(quote, evidence_chunks)

            if self.claim_classifier is not None and best_chunk is not None:
                clf_label = self.claim_classifier(best_chunk.chunk.text, claim_text)
                if clf_label in _VALID_STATUSES:
                    status = clf_label

            if status == "SUPPORTED":
                quote_invalid = quote is not None and quote_chunk is None
                if (quote_invalid and overlap < 0.45) or (
                    quote_chunk is None and overlap < self.min_overlap
                ):
                    status = "UNSUPPORTED"
                    quote = None
                    source = None
                else:
                    matched = quote_chunk or best_chunk
                    if matched is not None and source is None:
                        source = matched.chunk.source
                    if quote_chunk is not None and best_chunk is not None:
                        overlap = max(
                            overlap,
                            _token_overlap(claim_text, quote_chunk.chunk.text),
                        )
            elif status == "CONTRADICTED" and best_chunk is not None and source is None:
                source = best_chunk.chunk.source
            elif status == "UNSUPPORTED":
                quote = None
                source = None

            audited.append(
                AuditedClaim(
                    claim=claim_text,
                    status=status,
                    evidence_quote=quote,
                    source=source,
                    overlap_score=overlap,
                )
            )

        total = len(audited)
        supported = sum(1 for c in audited if c.status == "SUPPORTED")
        score = round((supported / total) * 100.0, 2) if total > 0 else 100.0

        return AuditReport(
            faithfulness_score=score,
            claims=audited,
            supported_count=supported,
            total_claims=total,
        )

    def _synthesize_verified_answer(self, good_claims: list[AuditedClaim]) -> str:
        verified_list = "\n".join(f"- {c.claim}" for c in good_claims)
        gen = self.llm.generate(
            [
                {"role": "system", "content": REWRITE_SYSTEM_PROMPT},
                {"role": "user", "content": f"Verified claims:\n{verified_list}"},
            ]
        )
        parsed = extract_json_object(gen.text)
        if parsed and isinstance(parsed.get("answer"), str) and parsed["answer"].strip():
            return parsed["answer"].strip()
        return " ".join(c.claim for c in good_claims)

    def audit_and_correct(
        self,
        answer: str,
        evidence_chunks: list[RetrievalResult],
        abstained: bool = False,
        enable_correction: bool = True,
        on_event: Callable[[dict[str, Any]], None] | None = None,
    ) -> tuple[str, bool, AuditReport]:
        """Audit answer and perform a single self-correction pass if ungrounded claims exist."""
        initial = self.audit(answer, evidence_chunks, abstained=abstained)
        if not enable_correction or abstained or initial.faithfulness_score == 100.0:
            return answer, abstained, initial

        bad_claims = [c.claim for c in initial.claims if c.status != "SUPPORTED"]
        good_claims = [c for c in initial.claims if c.status == "SUPPORTED"]

        if on_event is not None:
            on_event({"type": "self_correcting", "removed_claims": bad_claims})

        if not good_claims:
            return (
                "Insufficient verified evidence in the knowledge base "
                "to support the generated claims.",
                True,
                AuditReport(
                    faithfulness_score=100.0,
                    claims=[],
                    supported_count=0,
                    total_claims=0,
                    was_self_corrected=True,
                    initial_faithfulness_score=initial.faithfulness_score,
                    removed_claims=bad_claims,
                ),
            )

        rewritten = self._synthesize_verified_answer(good_claims)
        re_audited = self.audit(rewritten, evidence_chunks, abstained=False)

        if re_audited.faithfulness_score < 100.0:
            # Deterministic fallback: combine only the already-verified SUPPORTED claims
            rewritten = " ".join(c.claim for c in good_claims)
            re_audited = AuditReport(
                faithfulness_score=100.0,
                claims=good_claims,
                supported_count=len(good_claims),
                total_claims=len(good_claims),
            )

        final_report = re_audited.model_copy(
            update={
                "was_self_corrected": True,
                "initial_faithfulness_score": initial.faithfulness_score,
                "removed_claims": bad_claims,
            }
        )
        return rewritten, False, final_report


def format_audit_json(report: AuditReport) -> str:
    """Serialize AuditReport cleanly for logging or debugging."""
    return json.dumps(report.model_dump(), indent=2, ensure_ascii=False)
