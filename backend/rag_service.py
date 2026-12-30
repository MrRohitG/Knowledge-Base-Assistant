from typing import Any

from .gemini_service import generate_text
from .search_service import SearchMode, search_documents
from .storage import list_chunks


RAG_SYSTEM_INSTRUCTION = """You are a helpful Personal Knowledge Assistant.

Answer the user's question using ONLY the provided context.

Instructions:
1. Give clear and accurate answers.
2. Explain in simple language.
3. Use examples when useful.
4. Do not invent information.
5. If the answer is not available in the context, clearly say that the uploaded documents do not contain enough information.
6. Use conversation history to understand follow-up questions, but use the document context as the factual source."""

CHAT_SYSTEM_INSTRUCTION = (
    "You are a helpful Personal AI Knowledge Assistant. "
    "Give clear, accurate, concise answers in simple language."
)


def _format_history(history: list[dict[str, str]]) -> str:
    if not history:
        return "None"

    return "\n".join(
        f'{"User" if turn["role"] == "user" else "Assistant"}: {turn["content"]}'
        for turn in history[-10:]
    )


def ask_question(
    question: str,
    history: list[dict[str, str]],
    use_rag: bool,
    search_mode: SearchMode,
) -> dict[str, Any]:
    history_text = _format_history(history)

    if use_rag and list_chunks():
        retrieval = search_documents(question, 4, search_mode)
        documents = retrieval["results"]
        effective_mode = retrieval["effectiveMode"]
        notice = retrieval["notice"]

        if not documents:
            return {
                "answer": notice
                or "I could not find relevant information in your uploaded documents for that question. Try rephrasing or switching to Hybrid/Vector search.",
                "sources": [],
                "retrievedDocuments": [],
                "mode": "rag",
                "searchMode": effective_mode,
                "notice": notice,
            }

        context_parts = []
        sources = []
        seen_sources: set[tuple[str, int | None]] = set()

        for document in documents:
            source = document.get("source") or "Unknown"
            page = document.get("page")
            page_label = page if page is not None else "N/A"
            context_parts.append(
                f"Document: {source}\n"
                f"Page: {page_label}\n"
                f"Content:\n{document['content']}\n\n"
                "--------------------"
            )

            source_key = (source, page)
            if source_key not in seen_sources:
                seen_sources.add(source_key)
                sources.append({"document": source, "page": page})

        prompt = (
            f"Conversation History:\n{history_text}\n\n"
            f"Retrieved Context:\n{'\n'.join(context_parts)}\n\n"
            f"User Question:\n{question}\n\n"
            "Answer:"
        )
        answer = generate_text(
            prompt,
            system_instruction=RAG_SYSTEM_INSTRUCTION,
        )

        return {
            "answer": answer or "I could not generate a response from the retrieved context.",
            "sources": sources,
            "retrievedDocuments": documents,
            "mode": "rag",
            "searchMode": effective_mode,
            "notice": notice,
        }

    prompt = (
        f"Conversation History:\n{history_text}\n\nUser Question:\n{question}"
        if history
        else question
    )
    answer = generate_text(
        prompt,
        system_instruction=CHAT_SYSTEM_INSTRUCTION,
    )

    return {
        "answer": answer or "I could not generate a response.",
        "sources": [],
        "retrievedDocuments": [],
        "mode": "chat",
        "searchMode": search_mode,
        "notice": None,
    }
