import logging
from math import sqrt
from threading import Lock, Thread
import time

from .gemini_service import generate_embedding
from .storage import (
    StoredChunk,
    list_chunks,
    save_embedding,
    set_vectorization_status,
)


logger = logging.getLogger(__name__)
EMBEDDING_DELAY_SECONDS = 0.25
RETRY_DELAY_SECONDS = 2.5

_active_sources: set[str] = set()
_jobs_lock = Lock()


def _is_rate_limit_error(error: Exception) -> bool:
    return (
        getattr(error, "code", None) == 429
        or "RESOURCE_EXHAUSTED" in str(error)
    )


def _normalize_vector(values: list[float]) -> list[float]:
    norm = sqrt(sum(value * value for value in values))
    if norm == 0:
        raise ValueError("Gemini returned an empty or zero-length embedding.")
    return [value / norm for value in values]


def embed_text_with_retry(text: str) -> list[float]:
    for attempt in range(2):
        try:
            return _normalize_vector(generate_embedding(text))
        except Exception as error:
            if attempt == 0 and _is_rate_limit_error(error):
                time.sleep(RETRY_DELAY_SECONDS)
                continue
            raise

    raise RuntimeError("Embedding retry loop ended unexpectedly.")


def _vectorize_chunks(source: str, chunks: list[StoredChunk]) -> None:
    warning = None
    saved_count = 0

    try:
        missing_chunks = [chunk for chunk in chunks if chunk.embedding is None]
        for index, chunk in enumerate(missing_chunks):
            try:
                vector = embed_text_with_retry(chunk.content)
            except Exception as error:
                logger.exception("Vectorization failed for %s", source)
                warning = (
                    f"Vector indexing paused "
                    f"({saved_count}/{len(missing_chunks)} new vectors saved): {error}"
                )
                break

            if save_embedding(chunk.id, chunk.content, vector):
                saved_count += 1
            if index < len(missing_chunks) - 1:
                time.sleep(EMBEDDING_DELAY_SECONDS)
    finally:
        set_vectorization_status(source, vectorizing=False, warning=warning)
        with _jobs_lock:
            _active_sources.discard(source)
        if warning is None:
            start_vectorization(source)


def start_vectorization(source: str) -> bool:
    with _jobs_lock:
        if source in _active_sources:
            return False

        chunks = list_chunks(source)
        if not any(chunk.embedding is None for chunk in chunks):
            return False

        _active_sources.add(source)
        set_vectorization_status(source, vectorizing=True)
        worker = Thread(
            target=_vectorize_chunks,
            args=(source, chunks),
            daemon=True,
        )
        worker.start()
        return True
