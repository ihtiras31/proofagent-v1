"""Claim-level hallucination verification and faithfulness scoring."""

from proofagent.auditor.verifier import (
    AuditedClaim,
    AuditReport,
    ClaimStatus,
    HallucinationAuditor,
)

__all__ = [
    "AuditReport",
    "AuditedClaim",
    "ClaimStatus",
    "HallucinationAuditor",
]
