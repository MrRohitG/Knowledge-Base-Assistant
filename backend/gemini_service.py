from google import genai
from google.genai import types
import time

try:
    from .config import EMBEDDING_MODEL, GEMINI_API_KEY, LLM_MODEL
except ImportError:
    from config import EMBEDDING_MODEL, GEMINI_API_KEY, LLM_MODEL


def create_client() -> genai.Client:
    if not GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY is not configured")
    return genai.Client(api_key=GEMINI_API_KEY)


def _is_rate_limit_error(error: Exception) -> bool:
    return (
        getattr(error, "code", None) == 429
        or "429" in str(error)
        or "RESOURCE_EXHAUSTED" in str(error)
    )


def generate_text(
    prompt: str,
    system_instruction: str | None = None,
) -> str:
    client = create_client()
    config = (
        types.GenerateContentConfig(system_instruction=system_instruction)
        if system_instruction
        else None
    )

    for attempt in range(2):
        try:
            response = client.models.generate_content(
                model=LLM_MODEL,
                contents=prompt,
                config=config,
            )
            return response.text or ""
        except Exception as error:
            if attempt == 0 and _is_rate_limit_error(error):
                time.sleep(2)
                continue
            raise

    raise RuntimeError("Gemini text generation retry loop ended unexpectedly.")


def format_gemini_error(error: Exception) -> tuple[int, str]:
    message = str(error) or "Failed to communicate with Gemini API."
    code = getattr(error, "code", None)

    if "GEMINI_API_KEY is not configured" in message:
        return 500, message
    if code == 403 or any(
        marker in message
        for marker in ("API_KEY_INVALID", "PERMISSION_DENIED", "403")
    ):
        return (
            403,
            "Gemini API authentication failed. Please check your API key.",
        )
    if code == 429 or "RESOURCE_EXHAUSTED" in message or "429" in message:
        return 429, "Gemini API quota exceeded. Please try again shortly."
    if code == 404 or "NOT_FOUND" in message or "404" in message:
        return 404, f"Requested Gemini model was not found: {message}"
    return 500, message


def generate_embedding(text: str) -> list[float]:
    client = create_client()
    response = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=text,
    )
    return list(response.embeddings[0].values)
