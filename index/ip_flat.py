import faiss
import numpy as np
from typing import List, Tuple


class FlatIPIndex:
    def __init__(self, dim: int):
        self.dim = dim
        self.index = faiss.IndexFlatIP(dim)
        self.vectors = None

    def add(self, vectors: np.ndarray):
        vectors = vectors.astype(np.float32)
        faiss.normalize_L2(vectors)
        self.vectors = vectors
        self.index.add(vectors)
        return self

    def search(self, query: np.ndarray, k: int = 10) -> List[Tuple[int, float]]:
        query = query.astype(np.float32).reshape(1, -1)
        faiss.normalize_L2(query)
        distances, indices = self.index.search(query, k)
        results = []
        for i, idx in enumerate(indices[0]):
            if idx >= 0:
                sim = float(query[0] @ self.vectors[idx])
                results.append((int(idx), sim))
        return results

    def serialize(self, path: str):
        faiss.write_index(self.index, path)

    @classmethod
    def load(cls, path: str):
        index = faiss.read_index(path)
        obj = cls(index.d)
        obj.index = index
        return obj


def build_flat_index(vectors: np.ndarray) -> FlatIPIndex:
    index = FlatIPIndex(vectors.shape[1])
    index.add(vectors)
    return index