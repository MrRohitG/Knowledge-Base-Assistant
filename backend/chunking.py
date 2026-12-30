from dataclasses import dataclass

from langchain_text_splitters import RecursiveCharacterTextSplitter

from .document_loader import ExtractedPage

CHUNK_SIZE = 500
CHUNK_OVERLAP = 100
SEPARATORS = ["\n\n", "\n", " ", ""]


# Stores chunk content along with its document metadata.
@dataclass
class TextChunk:
    source: str
    file_type: str
    page: int | None
    content: str


# Converts extracted document pages into chunks with their original metadata.
def split_documents(extracted_pages: list[ExtractedPage], chunk_size: int = CHUNK_SIZE, chunk_overlap: int = CHUNK_OVERLAP) -> list[TextChunk]:
    all_chunks = []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=SEPARATORS,
    )

    for page in extracted_pages:
        # Skip empty document pages.
        if not page.content.strip():
            continue

        # Split the page content into smaller chunks.
        pieces = splitter.split_text(page.content)

        # Attach document metadata to every generated chunk.
        for piece in pieces:
            all_chunks.append(TextChunk(
                source=page.source,
                file_type=page.file_type,
                page=page.page,
                content=piece
            ))

    return all_chunks