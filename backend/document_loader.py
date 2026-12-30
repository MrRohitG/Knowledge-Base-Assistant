from dataclasses import dataclass
import io
from pathlib import Path

from pypdf import PdfReader


MAX_FILE_SIZE_BYTES = 15 * 1024 * 1024


@dataclass
class ExtractedPage:
    source: str
    file_type: str
    page: int | None
    content: str


def extract_pdf(file_bytes: bytes, file_name: str) -> list[ExtractedPage]:
    reader = PdfReader(io.BytesIO(file_bytes))
    pages: list[ExtractedPage] = []

    for page_number, page in enumerate(reader.pages, start=1):
        content = (page.extract_text() or "").strip()
        pages.append(
            ExtractedPage(
                source=file_name,
                file_type="pdf",
                page=page_number,
                content=content,
            )
        )

    return pages


def extract_txt(file_bytes: bytes, file_name: str) -> list[ExtractedPage]:
    try:
        content = file_bytes.decode("utf-8-sig").strip()
    except UnicodeDecodeError:
        content = file_bytes.decode("latin-1").strip()

    if not content:
        return []

    return [
        ExtractedPage(
            source=file_name,
            file_type="txt",
            page=None,
            content=content,
        )
    ]


def extract_document(file_bytes: bytes, file_name: str) -> list[ExtractedPage]:
    if len(file_bytes) > MAX_FILE_SIZE_BYTES:
        raise ValueError("File is too large. Maximum file size is 15 MB.")

    extension = Path(file_name).suffix.lower()

    if extension == ".pdf":
        return extract_pdf(file_bytes, file_name)
    if extension == ".txt":
        return extract_txt(file_bytes, file_name)

    raise ValueError("Only PDF and TXT files are supported")
