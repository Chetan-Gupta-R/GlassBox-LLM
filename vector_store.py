"""Small persistent FAISS vector store."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


class VectorStore:
    def __init__(self, directory: Path):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.index_path = self.directory / "index.faiss"
        self.metadata_path = self.directory / "metadata.json"
        self.vectors_path = self.directory / "vectors.npy"
        self.index = None
        self.metadata: list[dict[str, Any]] = []
        self.vectors: np.ndarray | None = None
        self._load()

    def _load(self) -> None:
        if self.metadata_path.exists():
            self.metadata = json.loads(self.metadata_path.read_text(encoding="utf-8"))
        if self.vectors_path.exists():
            self.vectors = np.asarray(np.load(self.vectors_path), dtype="float32")
        if self.index_path.exists():
            try:
                import faiss
                self.index = faiss.read_index(str(self.index_path))
            except Exception:
                self.index = None

    def save(self) -> None:
        if self.index is not None:
            import faiss
            faiss.write_index(self.index, str(self.index_path))
        self.metadata_path.write_text(json.dumps(self.metadata, ensure_ascii=False), encoding="utf-8")
        if self.vectors is not None:
            np.save(self.vectors_path, self.vectors)

    def reset(self) -> None:
        self.index = None
        self.metadata = []
        if self.index_path.exists():
            self.index_path.unlink()
        if self.metadata_path.exists():
            self.metadata_path.unlink()
        if self.vectors_path.exists():
            self.vectors_path.unlink()

    def add(self, vectors: np.ndarray, metadata: list[dict[str, Any]]) -> None:
        import faiss
        vectors = np.asarray(vectors, dtype="float32")
        if vectors.ndim != 2 or not len(metadata):
            return
        if self.index is None:
            self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)
        if self.vectors is None:
            self.vectors = vectors.copy()
        else:
            self.vectors = np.vstack([self.vectors, vectors])
        self.metadata.extend(metadata)
        self.save()

    def remove_document(self, document_name: str) -> None:
        keep = [i for i, item in enumerate(self.metadata)
                if item.get("document") != document_name]
        if len(keep) == len(self.metadata):
            return
        if self.vectors is not None:
            self.vectors = self.vectors[keep]
        self.metadata = [self.metadata[i] for i in keep]
        self.index = None
        if len(self.metadata) and self.vectors is not None:
            import faiss
            self.index = faiss.IndexFlatIP(self.vectors.shape[1])
            self.index.add(self.vectors)
        self.save()

    def search(self, vector: np.ndarray, top_k: int = 5) -> list[dict[str, Any]]:
        if self.index is None or not self.metadata:
            return []
        import faiss
        vector = np.asarray(vector, dtype="float32").reshape(1, -1)
        scores, indices = self.index.search(vector, min(top_k, len(self.metadata)))
        results = []
        for score, index in zip(scores[0].tolist(), indices[0].tolist()):
            if 0 <= index < len(self.metadata):
                item = dict(self.metadata[index])
                item["score"] = float(score)
                results.append(item)
        return results
