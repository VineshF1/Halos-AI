"""Tests for hybrid fusion: merge, RRF, and weighted scoring."""

from rag_pipeline import RetrievedDoc, fuse


def doc(doc_id, url="u", bm25_rank=None, vec_rank=None, bm25_score=0.0, vec_score=0.0):
    return RetrievedDoc(id=doc_id, content=f"c{doc_id}", url=url, chunk_index=0,
                        bm25_rank=bm25_rank, vec_rank=vec_rank,
                        bm25_score=bm25_score, vec_score=vec_score)


def test_rrf_prefers_document_ranked_by_both():
    fused = fuse([doc(1, bm25_rank=1), doc(2, bm25_rank=2)],
                 [doc(2, vec_rank=1), doc(3, vec_rank=2)], method="rrf", limit=10)
    assert fused[0].id == 2
    assert {d.id for d in fused} == {1, 2, 3}


def test_rrf_score_value():
    fused = fuse([doc(1, bm25_rank=1)], [], method="rrf", rrf_k=60, limit=5)
    assert fused[0].score == 1 / 61


def test_weighted_alpha_prefers_vector():
    fused = fuse([doc(1, bm25_score=1.0)], [doc(2, vec_score=1.0)],
                 method="weighted", alpha=1.0, limit=5)
    assert fused[0].id == 2


def test_merge_keeps_both_scores():
    fused = fuse([doc(7, bm25_rank=1, bm25_score=0.5)],
                 [doc(7, vec_rank=1, vec_score=0.9)], method="rrf", limit=5)
    assert len(fused) == 1 and fused[0].bm25_rank == 1 and fused[0].vec_rank == 1


def test_empty_inputs():
    assert fuse([], [], method="rrf") == []
