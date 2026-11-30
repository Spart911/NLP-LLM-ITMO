"""Векторный и полнотекстовый индексы поверх выбранных фрагментов."""

import json
import re
from dataclasses import dataclass

import numpy as np
from rank_bm25 import BM25Okapi

from rag.chunks import Chunk, chunk_file
from rag.config import ENCODER_NAME, INDEX_ROOT, K
from rag.ingest import read_docs

_TOKEN = re.compile(r"[A-Za-zА-Яа-яЁё0-9_]+")
_SPLITS = ("fixed", "structure")


@dataclass
class Hit:
    chunk: Chunk
    score: float

    def as_dict(self) -> dict:
        payload = self.chunk.as_dict()
        payload["score"] = round(float(self.score), 4)
        return payload


class Encoder:
    def encode_passages(self, texts: list[str]) -> np.ndarray:
        raise NotImplementedError

    def encode_query(self, text: str) -> np.ndarray:
        raise NotImplementedError


class E5Encoder(Encoder):
    def __init__(self) -> None:
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(ENCODER_NAME)

    def encode_passages(self, texts: list[str]) -> np.ndarray:
        vectors = self.model.encode(
            [f"passage: {text}" for text in texts],
            normalize_embeddings=True,
            batch_size=16,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)

    def encode_query(self, text: str) -> np.ndarray:
        vector = self.model.encode(
            f"query: {text}",
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(vector, dtype=np.float32).reshape(-1)


class CorpusIndex:
    def __init__(self, split: str, chunks: list[Chunk], embeddings: np.ndarray) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("Число фрагментов и векторов не совпадает")
        self.split = split
        self.chunks = chunks
        self.by_id = {chunk.id: chunk for chunk in chunks}
        self.embeddings = embeddings
        self._bm25 = BM25Okapi([_document_tokens(chunk.text) for chunk in chunks])

    def vector_search(self, vector: np.ndarray, k: int = K) -> list[Hit]:
        scores = self.embeddings @ vector
        order = np.argsort(-scores)[:k]
        return [Hit(self.chunks[int(index)], float(scores[int(index)])) for index in order]

    def fulltext_search(self, query: str, limit: int = 5) -> list[Hit]:
        tokens = _tokenize(query)
        if not tokens:
            return []
        scores = self._bm25.get_scores(tokens)
        order = np.argsort(-scores)
        hits: list[Hit] = []
        for index in order:
            score = float(scores[int(index)])
            if score <= 0 or len(hits) >= limit:
                break
            hits.append(Hit(self.chunks[int(index)], score))
        return hits


def build_indexes(encoder: Encoder) -> dict[str, CorpusIndex]:
    documents = read_docs()
    built: dict[str, CorpusIndex] = {}
    for split in _SPLITS:
        chunks: list[Chunk] = []
        for path, text in documents:
            chunks.extend(chunk_file(path, text, split))
        embeddings = encoder.encode_passages([chunk.text for chunk in chunks])
        _write_split(split, chunks, embeddings)
        built[split] = CorpusIndex(split, chunks, embeddings)
    return built


def load_split(split: str) -> CorpusIndex:
    directory = INDEX_ROOT / split
    payload = json.loads((directory / "chunks.json").read_text(encoding="utf-8"))
    chunks = [Chunk(**item) for item in payload]
    embeddings = np.load(directory / "embeddings.npy")
    return CorpusIndex(split, chunks, embeddings)


def load_active() -> CorpusIndex:
    choice = load_choice()
    index = load_split(choice["chosen"])
    fulltext_path = INDEX_ROOT / "fulltext.json"
    if not fulltext_path.is_file():
        return index
    payload = json.loads(fulltext_path.read_text(encoding="utf-8"))
    if payload.get("ids") == [chunk.id for chunk in index.chunks]:
        index._bm25 = BM25Okapi(payload["tokens"])
    return index


def load_choice() -> dict:
    path = INDEX_ROOT / "choice.json"
    if not path.is_file():
        raise RuntimeError("Индексы еще не построены. Выполните python -m rag index")
    return json.loads(path.read_text(encoding="utf-8"))


def write_fulltext(index: CorpusIndex) -> None:
    payload = {
        "split": index.split,
        "ids": [chunk.id for chunk in index.chunks],
        "tokens": [_document_tokens(chunk.text) for chunk in index.chunks],
    }
    INDEX_ROOT.mkdir(parents=True, exist_ok=True)
    (INDEX_ROOT / "fulltext.json").write_text(
        json.dumps(payload, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _write_split(split: str, chunks: list[Chunk], embeddings: np.ndarray) -> None:
    directory = INDEX_ROOT / split
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "chunks.json").write_text(
        json.dumps([chunk.as_dict() for chunk in chunks], ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    np.save(directory / "embeddings.npy", embeddings)


def _tokenize(text: str) -> list[str]:
    return [token.lower() for token in _TOKEN.findall(text)]


def _document_tokens(text: str) -> list[str]:
    return _tokenize(text) or ["_"]
