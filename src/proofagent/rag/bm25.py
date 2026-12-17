"""Pure-Python BM25 lexical search with Turkish and Unicode-safe tokenization."""

import math
import re
from collections import Counter

_TOKEN_PATTERN = re.compile(r"[^\W_]+", flags=re.UNICODE)


def tokenize_text(text: str) -> list[str]:
    """Fold Turkish and English case variants consistently and extract alphanumeric tokens."""
    folded = text.replace("\u0130", "i").replace("\u0307", "").lower().replace("\u0131", "i")
    return _TOKEN_PATTERN.findall(folded)


class BM25Index:
    """Okapi BM25 lexical ranking index."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._doc_freqs: list[Counter[str]] = []
        self._doc_lengths: list[int] = []
        self._avgdl: float = 0.0
        self._idf: dict[str, float] = {}
        self._num_docs: int = 0

    def fit(self, corpus: list[str]) -> "BM25Index":
        """Build BM25 term statistics over a list of document strings."""
        self._doc_freqs = []
        self._doc_lengths = []
        self._idf = {}
        self._num_docs = len(corpus)

        if self._num_docs == 0:
            self._avgdl = 0.0
            return self

        df_counts: Counter[str] = Counter()
        total_length = 0

        for doc in corpus:
            tokens = tokenize_text(doc)
            tf = Counter(tokens)
            self._doc_freqs.append(tf)
            doc_len = len(tokens)
            self._doc_lengths.append(doc_len)
            total_length += doc_len
            for term in tf:
                df_counts[term] += 1

        self._avgdl = total_length / self._num_docs if self._num_docs > 0 else 0.0
        for term, df in df_counts.items():
            self._idf[term] = math.log((self._num_docs - df + 0.5) / (df + 0.5) + 1.0)

        return self

    def score(self, query: str) -> list[float]:
        """Compute BM25 relevance scores for all indexed documents."""
        if self._num_docs == 0:
            return []

        query_tokens = tokenize_text(query)
        if not query_tokens or self._avgdl == 0.0:
            return [0.0] * self._num_docs

        scores = [0.0] * self._num_docs
        for idx, (tf_map, doc_len) in enumerate(
            zip(self._doc_freqs, self._doc_lengths, strict=True)
        ):
            doc_score = 0.0
            norm = 1.0 - self.b + self.b * (doc_len / self._avgdl)
            for term in query_tokens:
                idf = self._idf.get(term)
                if idf is None:
                    continue
                tf = tf_map.get(term, 0)
                if tf == 0:
                    continue
                numerator = tf * (self.k1 + 1.0)
                denominator = tf + self.k1 * norm
                doc_score += idf * (numerator / denominator)
            scores[idx] = doc_score

        return scores

    def top_k(self, query: str, k: int = 4) -> list[tuple[int, float]]:
        """Return up to k (doc_index, score) pairs with positive BM25 scores."""
        if k <= 0 or self._num_docs == 0:
            return []

        scores = self.score(query)
        ranked = sorted(
            ((idx, sc) for idx, sc in enumerate(scores) if sc > 0.0),
            key=lambda item: item[1],
            reverse=True,
        )
        return ranked[:k]
