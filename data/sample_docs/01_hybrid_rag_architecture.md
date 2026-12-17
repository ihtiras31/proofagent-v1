# Hybrid RAG Architecture and Reciprocal Rank Fusion

Production Retrieval-Augmented Generation (RAG) systems rarely rely on dense vector search alone. While dense embeddings capture semantic similarity and paraphrasing, they often miss exact error codes, identifiers, acronyms, or domain-specific terminology. Conversely, lexical retrieval algorithms like **BM25** excel at exact token matching but fail when users phrase questions using synonyms.

## Dual-Path Retrieval Strategy

A robust Hybrid RAG pipeline executes two complementary retrieval paths over the same chunked corpus:

1. **BM25 Lexical Search:** Scores documents using term frequency saturation (`k1 = 1.5`) and length normalization (`b = 0.75`). Unicode-aware tokenization is essential for multilingual corpora—for instance, Turkish uppercase `"İ"` (`U+0130`) must fold to `"i"` rather than splitting into combining characters, and dotless `"I"` folds to `"ı"`.
2. **Dense Vector Search:** Encodes chunks and queries into normalized vector representations using a multilingual model such as `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (384 dimensions) and ranks candidates by cosine similarity.

## Reciprocal Rank Fusion (RRF)

Raw BM25 scores (unbounded positive floats) and cosine similarities (bounded in `[-1, 1]`) are not directly comparable. **Reciprocal Rank Fusion (RRF)** combines rankings without requiring score calibration:

$$\text{RRF}(d) = \sum_{r \in R} \frac{1}{k + \text{rank}_r(d)}$$

With the standard smoothing constant $k = 60$, a document ranked 1st by BM25 and 2nd by dense search receives a combined score of `1/61 + 1/62 = 0.03252`. Because RRF depends solely on rank positions, it remains stable across diverse document lengths and query types.

## Chunking Trade-offs

Splitting documents into **600-character chunks with a 100-character overlap** balances retrieval precision and context continuity. Overly large chunks (e.g., 2,500+ characters) dilute vector embeddings across multiple topics and waste limited local LLM context windows. Overly small chunks (under 150 characters) strip away surrounding qualifiers needed by downstream claim verification. Every stored chunk must preserve its exact `source` filename and `page_or_line` location so that citations remain auditable.
