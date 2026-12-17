"""Tests for Turkish/Unicode-safe BM25 index."""

from proofagent.rag.bm25 import BM25Index, tokenize_text


def test_tokenize_turkish_and_english_case_folding() -> None:
    assert tokenize_text("İstanbul") == tokenize_text("istanbul")
    assert tokenize_text("IŞIK") == tokenize_text("ışık")
    assert tokenize_text("ÇĞÖŞÜ") == tokenize_text("çğöşü")
    assert tokenize_text("Inference") == ["inference"]
    assert tokenize_text("i\u0307stanbul") == ["istanbul"]


def test_bm25_english_ranking() -> None:
    corpus = [
        "Reciprocal Rank Fusion combines BM25 and dense vectors.",
        "Apple Silicon unified memory shares RAM across CPU and GPU.",
        "BM25 uses term frequency saturation and length normalization.",
    ]
    index = BM25Index().fit(corpus)
    top = index.top_k("BM25 length normalization", k=2)

    assert len(top) == 2
    assert top[0][0] == 2
    assert top[0][1] > top[1][1]


def test_bm25_turkish_matching() -> None:
    corpus = [
        "İstanbul hava durumu ve trafik raporu.",
        "Yapay zeka modellerinde ışık hızında çıkarım optimizasyonu.",
    ]
    index = BM25Index().fit(corpus)

    top_ist = index.top_k("istanbul trafik", k=1)
    assert top_ist[0][0] == 0

    top_isik = index.top_k("IŞIK optimizasyonu", k=1)
    assert top_isik[0][0] == 1


def test_bm25_empty_corpus_and_empty_query() -> None:
    empty_index = BM25Index().fit([])
    assert empty_index.score("anything") == []
    assert empty_index.top_k("anything", k=3) == []

    index = BM25Index().fit(["", "   "])
    assert index.score("test") == [0.0, 0.0]
    assert index.score("") == [0.0, 0.0]
    assert index.top_k("", k=3) == []
