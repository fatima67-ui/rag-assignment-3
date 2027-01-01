"""Small Retrieval-Augmented Generation pipeline written without any RAG framework."""

import math
from collections.abc import Callable
from dataclasses import dataclass

Embed = Callable[[str], list[float]]
LLM = Callable[[str], str]

NO_ANSWER = "I don't know"


@dataclass(frozen=True)
class Chunk:
    source: str
    text: str
    vector: list[float]


@dataclass(frozen=True)
class Hit:
    source: str
    text: str
    score: float


@dataclass(frozen=True)
class Answer:
    text: str
    sources: list[str]


def chunk_text(text: str, size: int, overlap: int) -> list[str]:
    """Split text into chunks of `size` characters that share `overlap` characters."""
    if size <= 0:
        raise ValueError("size must be positive")
    if overlap < 0:
        raise ValueError("overlap must not be negative")
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    chunks = []
    start = 0
    while start < len(text):
        chunks.append(text[start:start + size])
        if start + size >= len(text):
            break  # a further chunk would lie wholly inside this one
        start += size - overlap
    return chunks


def cosine(a: list[float], b: list[float]) -> float:
    """Cosine similarity of two vectors, 0.0 if either is all zeros."""
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def build_index(documents: dict[str, str], embed: Embed, size: int, overlap: int) -> list[Chunk]:
    """Chunk and embed every document, keeping document order."""
    return [
        Chunk(source, piece, embed(piece))
        for source, text in documents.items()
        for piece in chunk_text(text, size, overlap)
    ]


def retrieve(query: str, index: list[Chunk], embed: Embed, k: int = 3,
             min_score: float = 0.3) -> list[Hit]:
    """Return at most k chunks scoring at least min_score, best first."""
    if k <= 0:
        return []
    query_vector = embed(query)
    hits = [Hit(c.source, c.text, cosine(query_vector, c.vector)) for c in index]
    hits = [h for h in hits if h.score >= min_score]
    # sorted() is stable, so tied chunks stay in document order
    return sorted(hits, key=lambda h: h.score, reverse=True)[:k]


def build_prompt(question: str, hits: list[Hit]) -> str:
    """Build a grounded prompt containing the question and each chunk with its source."""
    context = "\n\n".join(f"[Source: {h.source}]\n{h.text}" for h in hits)
    return (
        "Answer the question using only the chunks below. "
        f"If they do not contain the answer, reply \"{NO_ANSWER}\".\n\n"
        f"{context}\n\nQuestion: {question}\nAnswer:"
    )


def answer(question: str, index: list[Chunk], embed: Embed, llm: LLM, k: int = 3,
           min_score: float = 0.3) -> Answer:
    """Answer from retrieved chunks; refuse without calling the model if none are found."""
    hits = retrieve(question, index, embed, k, min_score)
    if not hits:
        return Answer(NO_ANSWER, [])
    sources = list(dict.fromkeys(h.source for h in hits))
    return Answer(llm(build_prompt(question, hits)), sources)
