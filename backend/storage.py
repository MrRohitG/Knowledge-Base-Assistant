from dataclasses import dataclass, replace
from datetime import datetime, timezone
from threading import Lock

from .chunking import TextChunk


@dataclass(frozen=True)
class StoredChunk:
    id: str
    content: str
    source: str
    file_type: str
    page: int | None
    chunk: int
    embedding: tuple[float, ...] | None = None


@dataclass(frozen=True)
class StoredDocument:
    source: str
    file_type: str
    page_count: int | None
    indexed_at: str
    vectorizing: bool = False
    vector_warning: str | None = None


_chunks_by_id: dict[str, StoredChunk] = {}
_documents_by_source: dict[str, StoredDocument] = {}
_storage_lock = Lock()


def add_document_chunks(
    source: str,
    chunks: list[TextChunk],
    page_count: int | None = None,
) -> int:
    if not chunks:
        return 0
    if any(chunk.source != source for chunk in chunks):
        raise ValueError("All chunks must belong to the specified source")

    stored_chunks = [
        StoredChunk(
            id=f"{source}_page_{chunk.page if chunk.page is not None else 'na'}_chunk_{index}",
            content=chunk.content,
            source=source,
            file_type=chunk.file_type,
            page=chunk.page,
            chunk=index,
        )
        for index, chunk in enumerate(chunks)
    ]

    with _storage_lock:
        for chunk_id, stored_chunk in list(_chunks_by_id.items()):
            if stored_chunk.source == source:
                del _chunks_by_id[chunk_id]

        for stored_chunk in stored_chunks:
            _chunks_by_id[stored_chunk.id] = stored_chunk

        _documents_by_source[source] = StoredDocument(
            source=source,
            file_type=chunks[0].file_type,
            page_count=page_count,
            indexed_at=datetime.now(timezone.utc).isoformat(),
        )

    return len(stored_chunks)


def list_chunks(source: str | None = None) -> list[StoredChunk]:
    with _storage_lock:
        chunks = list(_chunks_by_id.values())

    if source is not None:
        chunks = [chunk for chunk in chunks if chunk.source == source]
    return chunks


def save_embedding(
    chunk_id: str,
    expected_content: str,
    embedding: list[float],
) -> bool:
    with _storage_lock:
        chunk = _chunks_by_id.get(chunk_id)
        if chunk is None or chunk.content != expected_content:
            return False

        _chunks_by_id[chunk_id] = replace(chunk, embedding=tuple(embedding))
        return True


def set_vectorization_status(
    source: str,
    vectorizing: bool,
    warning: str | None = None,
) -> bool:
    with _storage_lock:
        document = _documents_by_source.get(source)
        if document is None:
            return False

        _documents_by_source[source] = replace(
            document,
            vectorizing=vectorizing,
            vector_warning=warning,
        )
        return True


def list_documents() -> list[dict[str, str | int | bool | None]]:
    with _storage_lock:
        documents = list(_documents_by_source.values())
        chunks = list(_chunks_by_id.values())

    summaries = []
    for document in documents:
        chunk_count = sum(chunk.source == document.source for chunk in chunks)
        vectorized_count = sum(
            chunk.source == document.source and chunk.embedding is not None
            for chunk in chunks
        )
        summaries.append(
            {
                "source": document.source,
                "fileType": document.file_type,
                "chunkCount": chunk_count,
                "vectorizedCount": vectorized_count,
                "vectorizing": document.vectorizing,
                "vectorWarning": document.vector_warning,
                "pageCount": document.page_count,
                "indexedAt": document.indexed_at,
            }
        )

    return sorted(summaries, key=lambda item: str(item["indexedAt"]), reverse=True)


def delete_document(source: str) -> int:
    with _storage_lock:
        matching_ids = [
            chunk_id
            for chunk_id, chunk in _chunks_by_id.items()
            if chunk.source == source
        ]
        for chunk_id in matching_ids:
            del _chunks_by_id[chunk_id]
        _documents_by_source.pop(source, None)

    return len(matching_ids)
