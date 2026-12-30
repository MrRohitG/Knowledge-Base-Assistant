from collections import Counter
from dataclasses import dataclass
from math import log
import re

from .storage import StoredChunk


K1 = 1.5
B = 0.75

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from",
    "has", "have", "he", "in", "is", "it", "its", "of", "on", "or", "that",
    "the", "to", "was", "were", "will", "with", "this", "what", "when", "where",
    "which", "who", "how", "why", "can", "could", "should", "would", "do", "does",
    "did", "about", "into", "your", "my", "me", "i", "we", "you", "they", "them",
}


@dataclass(frozen=True)
class BM25Hit:
    chunk: StoredChunk
    score: float
    rank: int


def tokenize(text: str) -> list[str]:
    tokens = re.findall(r"[^\W_]+", text.lower(), flags=re.UNICODE)
    filtered_tokens = [token for token in tokens if token not in STOPWORDS]
    return filtered_tokens or tokens


def search_bm25(
    query: str,
    chunks: list[StoredChunk],
    limit: int = 4,
) -> list[BM25Hit]:
    query_tokens = tokenize(query)
    if not query_tokens or not chunks or limit <= 0:
        return []

    tokenized_chunks = [
        (chunk, tokenize(chunk.content))
        for chunk in chunks
    ]
    term_frequencies = [Counter(tokens) for _, tokens in tokenized_chunks]

    document_count = len(chunks)
    average_document_length = (
        sum(len(tokens) for _, tokens in tokenized_chunks) / document_count
    )
    unique_query_terms = set(query_tokens)

    document_frequencies = {
        term: sum(term in frequencies for frequencies in term_frequencies)
        for term in unique_query_terms
    }

    normalized_phrase = query.strip().lower()
    scored_chunks: list[tuple[StoredChunk, float]] = []

    for (chunk, tokens), frequencies in zip(tokenized_chunks, term_frequencies):
        score = 0.0
        document_length = len(tokens)

        for term in unique_query_terms:
            term_frequency = frequencies.get(term, 0)
            if term_frequency == 0:
                continue

            document_frequency = document_frequencies[term]
            inverse_document_frequency = log(
                1
                + (document_count - document_frequency + 0.5)
                / (document_frequency + 0.5)
            )
            denominator = term_frequency + K1 * (
                1 - B + B * document_length / max(average_document_length, 1)
            )
            score += inverse_document_frequency * (
                term_frequency * (K1 + 1) / denominator
            )

        if (
            len(normalized_phrase) > 3
            and normalized_phrase in chunk.content.lower()
        ):
            score += 1.0

        if score > 0:
            scored_chunks.append((chunk, score))

    scored_chunks.sort(key=lambda item: item[1], reverse=True)
    return [
        BM25Hit(chunk=chunk, score=score, rank=rank)
        for rank, (chunk, score) in enumerate(scored_chunks[:limit], start=1)
    ]
