from dataclasses import dataclass
from math import sqrt

from .storage import StoredChunk
from .vectorization import embed_text_with_retry


@dataclass(frozen=True)
class VectorHit:
    chunk: StoredChunk
    score: float
    rank: int


def cosine_similarity(left: tuple[float, ...], right: list[float]) -> float:
    length = min(len(left), len(right))
    if length == 0:
        return 0.0

    dot_product = sum(left[index] * right[index] for index in range(length))
    left_norm = sqrt(sum(value * value for value in left[:length]))
    right_norm = sqrt(sum(value * value for value in right[:length]))
    denominator = left_norm * right_norm
    return dot_product / denominator if denominator else 0.0


def search_vector(
    query: str,
    chunks: list[StoredChunk],
    limit: int = 4,
) -> list[VectorHit]:
    vectorized_chunks = [
        chunk for chunk in chunks if chunk.embedding is not None
    ]
    if not vectorized_chunks or limit <= 0:
        return []

    query_vector = embed_text_with_retry(query)
    scored_chunks = [
        (
            chunk,
            cosine_similarity(chunk.embedding or (), query_vector),
        )
        for chunk in vectorized_chunks
    ]
    scored_chunks.sort(key=lambda item: item[1], reverse=True)

    return [
        VectorHit(chunk=chunk, score=score, rank=rank)
        for rank, (chunk, score) in enumerate(scored_chunks[:limit], start=1)
    ]
