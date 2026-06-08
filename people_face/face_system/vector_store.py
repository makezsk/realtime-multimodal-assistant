import pickle
from pathlib import Path

import faiss
import numpy as np

from face_system.models import EmbeddingRecord, VectorMatch
from face_system.utils import ensure_parent, normalize_embedding


class FaissVectorStore:
    def __init__(self, index_path: str | Path, metadata_path: str | Path, dimension: int = 512):
        self.index_path = Path(index_path)
        self.metadata_path = Path(metadata_path)
        self.dimension = dimension
        self.index = faiss.IndexFlatIP(self.dimension)
        self.metadata: list[EmbeddingRecord] = []

    def rebuild(self, records: list[EmbeddingRecord]) -> None:
        self.index = faiss.IndexFlatIP(self.dimension)
        self.metadata = []
        if records:
            vectors = np.vstack([normalize_embedding(record.embedding) for record in records]).astype(np.float32)
            self.index.add(vectors)
            self.metadata = [
                EmbeddingRecord(
                    id=record.id,
                    user_id=record.user_id,
                    user_name=record.user_name,
                    embedding=normalize_embedding(record.embedding),
                    image_path=record.image_path,
                )
                for record in records
            ]
        self.save()

    def save(self) -> None:
        ensure_parent(self.index_path)
        ensure_parent(self.metadata_path)
        faiss.write_index(self.index, str(self.index_path))
        with self.metadata_path.open("wb") as handle:
            pickle.dump(self.metadata, handle)

    def load(self) -> None:
        if self.index_path.exists():
            self.index = faiss.read_index(str(self.index_path))
        else:
            self.index = faiss.IndexFlatIP(self.dimension)
        if self.metadata_path.exists():
            with self.metadata_path.open("rb") as handle:
                self.metadata = pickle.load(handle)
        else:
            self.metadata = []

    def search(self, embedding: np.ndarray, threshold: float = 0.45) -> VectorMatch | None:
        if self.index.ntotal == 0 or not self.metadata:
            return None
        query = normalize_embedding(embedding).reshape(1, -1).astype(np.float32)
        scores, indices = self.index.search(query, 1)
        score = float(scores[0][0])
        index = int(indices[0][0])
        if index < 0 or score < threshold:
            return None
        record = self.metadata[index]
        return VectorMatch(
            embedding_id=record.id,
            user_id=record.user_id,
            user_name=record.user_name,
            score=score,
        )
