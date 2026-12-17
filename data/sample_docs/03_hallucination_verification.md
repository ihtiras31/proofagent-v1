# Claim-Level Hallucination Verification

Even when a Retrieval-Augmented Generation (RAG) system retrieves the correct source documents, small and mid-sized language models (0.5B–3B parameters) frequently blend grounded facts with parametric guesswork or subtle numeric distortions. Document-level confidence scores are insufficient because a single response often mixes two accurate sentences with one fabricated claim.

## Atomic Claim Decomposition

To audit outputs rigorously, an **Auditor** stage decomposes the agent's draft answer into standalone **atomic claims**—single factual assertions that can be verified independently. Each claim is evaluated strictly against the retrieved evidence chunks rather than general world knowledge.

## Verification Taxonomy

Every extracted claim is assigned one of three mutually exclusive statuses:

- `SUPPORTED`: The retrieved evidence directly entails the claim, and an exact verbatim `evidence_quote` from a retrieved chunk backs it up.
- `CONTRADICTED`: The retrieved evidence explicitly states the opposite value, entity, or relationship.
- `UNSUPPORTED`: Neither supporting nor contradicting evidence exists in the retrieved chunks (a classic fabrication or unsupported extrapolation).

## Faithfulness Score & Guardrails

The response-level **Faithfulness Score** is defined as:

$$\text{Faithfulness (\%)} = \frac{\text{Number of SUPPORTED claims}}{\text{Total number of extracted claims}} \times 100$$

When an agent cleanly abstains on an unanswerable question (returning zero factual claims and acknowledging missing evidence), it must not be penalized as a hallucination; clean abstention preserves truthfulness.

A critical engineering guardrail when using small local LLMs as evaluators is preventing **self-rubber-stamping**. If the verifier LLM claims `SUPPORTED` and provides an `evidence_quote`, the deterministic post-processor verifies that the quote (or high lexical token overlap, e.g. >= 40% content-word overlap) actually exists inside the retrieved chunks. Any claim whose quote cannot be grounded in real source text is automatically downgraded to `UNSUPPORTED`.
