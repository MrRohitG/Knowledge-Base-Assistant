from dataclasses import dataclass

from .bm25_search import BM25Hit
from .storage import StoredChunk
from .vector_search import VectorHit


RRF_K = 60


@dataclass
class _FusedEntry:
    chunk: StoredChunk
    rrf_score: float = 0.0
    bm25_rank: int | None = None
    vector_rank: int | None = None
    vector_score: float | None = None


@dataclass(frozen=True)
class HybridHit:
    chunk: StoredChunk
    rrf_score: float
    match_type: str
    bm25_rank: int | None
    vector_rank: int | None
    vector_score: float | None


def fuse_rankings(
    bm25_hits: list[BM25Hit],
    vector_hits: list[VectorHit],
    limit: int,
) -> list[HybridHit]:
    if limit <= 0:
        return []

    fused: dict[str, _FusedEntry] = {}

    for hit in bm25_hits:
        entry = fused.get(hit.chunk.id)
        if entry is None:
            entry = _FusedEntry(chunk=hit.chunk)
            fused[hit.chunk.id] = entry
        entry.bm25_rank = hit.rank
        entry.rrf_score += 1 / (RRF_K + hit.rank)

    for hit in vector_hits:
        entry = fused.get(hit.chunk.id)
        if entry is None:
            entry = _FusedEntry(chunk=hit.chunk)
            fused[hit.chunk.id] = entry
        entry.vector_rank = hit.rank
        entry.vector_score = hit.score
        entry.rrf_score += 1 / (RRF_K + hit.rank)

    ranked_entries = sorted(
        fused.values(),
        key=lambda entry: entry.rrf_score,
        reverse=True,
    )

    results = []
    for entry in ranked_entries[:limit]:
        if entry.bm25_rank is not None and entry.vector_rank is not None:
            match_type = "hybrid"
        elif entry.bm25_rank is not None:
            match_type = "bm25"
        else:
            match_type = "vector"

        results.append(
            HybridHit(
                chunk=entry.chunk,
                rrf_score=entry.rrf_score,
                match_type=match_type,
                bm25_rank=entry.bm25_rank,
                vector_rank=entry.vector_rank,
                vector_score=entry.vector_score,
            )
        )

    return results
