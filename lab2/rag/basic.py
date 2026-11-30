"""Базовый RAG: один векторный поиск и один вызов модели."""

import time

from rag.config import K
from rag.grounding import answer_from_chunks, pack_chunks
from rag.index import CorpusIndex, Encoder


def run_basic_question(question: str, index: CorpusIndex, encoder: Encoder, llm) -> dict:
    started = time.perf_counter()
    vector = encoder.encode_query(question)
    hits = index.vector_search(vector, K)
    selected = pack_chunks([hit.chunk for hit in hits], {hit.chunk.id: hit.score for hit in hits})
    grounded = answer_from_chunks(question, selected, llm)
    grounded.update(
        {
            "question": question,
            "retrieved_ids": [hit.chunk.id for hit in hits],
            "elapsed_seconds": round(time.perf_counter() - started, 3),
            "mode": "basic",
        }
    )
    return grounded
