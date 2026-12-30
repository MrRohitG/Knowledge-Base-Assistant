from math import isfinite
from pathlib import Path
from typing import Any

from fastapi import Body, FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from pypdf.errors import PdfReadError

try:
    from .config import EMBEDDING_MODEL, LLM_MODEL
    from .chunking import split_documents
    from .document_loader import MAX_FILE_SIZE_BYTES, extract_document
    from .gemini_service import (
        format_gemini_error,
        generate_embedding,
        generate_text,
    )
    from .rag_service import ask_question
    from .search_service import SearchMode, search_documents
    from .vectorization import start_vectorization
    from .storage import (
        add_document_chunks,
        delete_document as delete_stored_document,
        list_documents,
    )
except ImportError:
    from config import EMBEDDING_MODEL, LLM_MODEL
    from chunking import split_documents
    from document_loader import MAX_FILE_SIZE_BYTES, extract_document
    from gemini_service import format_gemini_error, generate_embedding, generate_text
    from rag_service import ask_question
    from search_service import SearchMode, search_documents
    from vectorization import start_vectorization
    from storage import (
        add_document_chunks,
        delete_document as delete_stored_document,
        list_documents,
    )


app = FastAPI(
    title="Personal AI Knowledge Assistant",
    version="0.1.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Content-Type"],
)


@app.get("/api/health")
def health_check() -> dict:
    return {
        "status": "ok",
        "service": "rag-fastapi-react",
    }


@app.get("/api/documents")
def get_documents() -> dict:
    return {"documents": list_documents()}


@app.post("/api/documents/upload", response_model=None)
async def upload_document(file: UploadFile | None = File(default=None)):
    if file is None:
        return JSONResponse(
            status_code=400,
            content={"error": "No file uploaded. Please select a .pdf or .txt file."},
        )

    try:
        file_name = Path(file.filename or "").name
        if not file_name:
            return JSONResponse(
                status_code=400,
                content={"error": "The uploaded file must have a filename."},
            )

        file_bytes = await file.read(MAX_FILE_SIZE_BYTES + 1)
        if len(file_bytes) > MAX_FILE_SIZE_BYTES:
            return JSONResponse(
                status_code=400,
                content={
                    "error": "File is too large. Please upload a PDF or TXT file under 15 MB."
                },
            )

        extracted_pages = extract_document(file_bytes, file_name)
        chunks = split_documents(extracted_pages)
        if not chunks:
            return JSONResponse(
                status_code=400,
                content={"error": f'No readable text found in "{file_name}".'},
            )

        file_type = Path(file_name).suffix.lower().lstrip(".")
        page_count = len(extracted_pages) if file_type == "pdf" else None
        chunk_count = add_document_chunks(file_name, chunks, page_count)
        vectorizing = start_vectorization(file_name)

        return {
            "indexed": {
                "fileName": file_name,
                "fileType": file_type,
                "chunkCount": chunk_count,
                "vectorizing": vectorizing,
                "pageCount": page_count,
            },
            "documents": list_documents(),
        }
    except ValueError as error:
        return JSONResponse(status_code=400, content={"error": str(error)})
    except PdfReadError:
        return JSONResponse(
            status_code=400,
            content={"error": f'Could not read PDF file "{file_name}".'},
        )
    finally:
        await file.close()


@app.delete("/api/documents/{source:path}", response_model=None)
def remove_document(source: str):
    deleted_chunks = delete_stored_document(source)
    if deleted_chunks == 0:
        return JSONResponse(
            status_code=404,
            content={"error": f'Document "{source}" not found.'},
        )

    return {
        "deletedChunks": deleted_chunks,
        "documents": list_documents(),
    }


@app.post("/api/documents/vectorize")
def vectorize_documents(request: Any = Body(default=None)) -> dict:
    payload = request if isinstance(request, dict) else {}
    raw_source = payload.get("source")
    source = raw_source.strip() if isinstance(raw_source, str) else ""

    if source:
        started = start_vectorization(source)
    else:
        started = False
        for document in list_documents():
            document_source = document["source"]
            if isinstance(document_source, str):
                started = start_vectorization(document_source) or started

    return {
        "started": started,
        "documents": list_documents(),
    }


@app.post("/api/search", response_model=None)
def search_endpoint(request: Any = Body(default=None)):
    payload = request if isinstance(request, dict) else {}
    raw_query = payload.get("query")
    query = raw_query.strip() if isinstance(raw_query, str) else ""
    if not query:
        return JSONResponse(
            status_code=400,
            content={"error": "Search query is required."},
        )

    raw_mode = payload.get("mode")
    mode: SearchMode = (
        raw_mode
        if isinstance(raw_mode, str) and raw_mode in {"bm25", "vector", "hybrid"}
        else "hybrid"
    )

    raw_k = payload.get("k")
    if isinstance(raw_k, int) and not isinstance(raw_k, bool):
        k = min(max(raw_k, 1), 10)
    elif isinstance(raw_k, float) and isfinite(raw_k):
        k = min(max(int(raw_k), 1), 10)
    else:
        k = 4

    try:
        return search_documents(query, k, mode)
    except Exception as error:
        status, message = format_gemini_error(error)
        return JSONResponse(status_code=status, content={"error": message})


@app.post("/api/chat", response_model=None)
def chat_endpoint(request: Any = Body(default=None)):
    payload = request if isinstance(request, dict) else {}
    raw_question = payload.get("question")
    question = raw_question.strip() if isinstance(raw_question, str) else ""
    if not question:
        return JSONResponse(
            status_code=400,
            content={"error": "Question is required."},
        )

    use_rag = payload.get("useRag") is not False
    raw_search_mode = payload.get("searchMode")
    search_mode: SearchMode = (
        raw_search_mode
        if isinstance(raw_search_mode, str)
        and raw_search_mode in {"bm25", "vector", "hybrid"}
        else "hybrid"
    )

    raw_history = payload.get("history")
    history = []
    if isinstance(raw_history, list):
        for item in raw_history:
            if (
                isinstance(item, dict)
                and item.get("role") in {"user", "assistant"}
                and isinstance(item.get("content"), str)
            ):
                history.append(
                    {"role": item["role"], "content": item["content"]}
                )
    history = history[-12:]

    try:
        return ask_question(question, history, use_rag, search_mode)
    except Exception as error:
        status, message = format_gemini_error(error)
        return JSONResponse(status_code=status, content={"error": message})


@app.get("/api/gemini/models")
def gemini_models() -> dict:
    return {
        "llm": LLM_MODEL,
        "embedding": EMBEDDING_MODEL,
    }


class GeminiPrompt(BaseModel):
    prompt: str


@app.post("/api/gemini/test")
def test_gemini(request: GeminiPrompt) -> dict:
    try:
        answer = generate_text(request.prompt)
        embedding = generate_embedding(request.prompt)
        return {
            "answer": answer,
            "embeddingDimensions": len(embedding),
        }
    except RuntimeError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
