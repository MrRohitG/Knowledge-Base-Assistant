from typing import Any, Literal

from .bm25_search import search_bm25
from .hybrid_search import fuse_rankings
from .storage import list_chunks
from .vector_search import search_vector


SearchMode = Literal["bm25", "vector", "hybrid"]


def search_documents(
    query: str,
    k: int = 4,
    mode: SearchMode = "hybrid",
) -> dict[str, Any]:
    chunks = list_chunks()
    if not chunks:
        return {
            "results": [],
            "effectiveMode": mode,
            "notice": None,
        }

    vectorized_chunks = [chunk for chunk in chunks if chunk.embedding is not None]
    if mode == "vector" and not vectorized_chunks:
        return {
            "results": [],
            "effectiveMode": "vector",
            "notice": (
                'No vector embeddings are generated yet. Click "Vectorize" on a '
                "document in the sidebar (or switch to BM25 / Hybrid search)."
            ),
        }

    if mode == "vector":
        hits = search_vector(query, chunks, k)
        return {
            "results": [
                {
                    "id": hit.chunk.id,
                    "content": hit.chunk.content,
                    "source": hit.chunk.source,
                    "page": hit.chunk.page,
                    "chunk": hit.chunk.chunk,
                    "score": max(0.0, min(1.0, hit.score)),
                    "matchType": "vector",
                    "bm25Rank": None,
                    "vectorRank": hit.rank,
                    "vectorScore": hit.score,
                }
                for hit in hits
            ],
            "effectiveMode": "vector",
            "notice": None,
        }

    candidate_limit = k if mode == "bm25" else max(k * 3, 12)
    bm25_hits = search_bm25(query, chunks, candidate_limit)
    max_bm25_score = bm25_hits[0].score if bm25_hits else 1.0
    bm25_results = [
        {
            "id": hit.chunk.id,
            "content": hit.chunk.content,
            "source": hit.chunk.source,
            "page": hit.chunk.page,
            "chunk": hit.chunk.chunk,
            "score": hit.score / max_bm25_score if max_bm25_score > 0 else 0,
            "matchType": "bm25",
            "bm25Rank": hit.rank,
            "vectorRank": None,
            "vectorScore": None,
        }
        for hit in bm25_hits
    ]

    if mode == "bm25":
        return {
            "results": bm25_results,
            "effectiveMode": "bm25",
            "notice": None,
        }

    if not vectorized_chunks:
        return {
            "results": bm25_results[:k],
            "effectiveMode": "bm25",
            "notice": (
                "Vector embeddings are not generated yet for your documents—showing "
                'BM25 keyword results. Click "Vectorize" in the sidebar to enable '
                "full Hybrid Search."
            ),
        }

    try:
        vector_hits = search_vector(query, chunks, candidate_limit)
    except Exception as error:
        return {
            "results": bm25_results[:k],
            "effectiveMode": "bm25",
            "notice": (
                f"Vector search unavailable ({error})—showing BM25 keyword results instead."
            ),
        }

    hybrid_hits = fuse_rankings(bm25_hits, vector_hits, k)
    max_rrf_score = hybrid_hits[0].rrf_score if hybrid_hits else 1.0
    return {
        "results": [
            {
                "id": hit.chunk.id,
                "content": hit.chunk.content,
                "source": hit.chunk.source,
                "page": hit.chunk.page,
                "chunk": hit.chunk.chunk,
                "score": hit.rrf_score / max_rrf_score if max_rrf_score > 0 else 0,
                "matchType": hit.match_type,
                "bm25Rank": hit.bm25_rank,
                "vectorRank": hit.vector_rank,
                "vectorScore": hit.vector_score,
            }
            for hit in hybrid_hits
        ],
        "effectiveMode": "hybrid",
        "notice": None,
    }
