import faiss
import numpy as np
from typing import List, Tuple


class HNSWIndex:
    def __init__(self, dim: int, M: int = 16, ef_construction: int = 200, ef_search: int = 50):
        self.dim = dim
        self.M = M
        self.ef_construction = ef_construction
        self.ef_search = ef_search
        self.index = faiss.IndexHNSWFlat(dim, M)
        self.index.hnsw.efConstruction = ef_construction
        self.index.hnsw.efSearch = ef_search
        self.vectors = None

    def add(self, vectors: np.ndarray):
        vectors = vectors.astype(np.float32)
        faiss.normalize_L2(vectors)
        self.vectors = vectors
        self.index.add(vectors)
        return self

    def search(self, query: np.ndarray, k: int = 10, ef_search: int = None) -> List[Tuple[int, float]]:
        if ef_search is not None:
            self.index.hnsw.efSearch = ef_search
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
    def load(cls, path: str, M: int = 16, ef_construction: int = 200, ef_search: int = 50):
        index = faiss.read_index(path)
        obj = cls(index.d, M, ef_construction, ef_search)
        obj.index = index
        return obj


def build_hnsw_index(vectors: np.ndarray, M: int = 16, ef_construction: int = 200, ef_search: int = 50) -> HNSWIndex:
    index = HNSWIndex(vectors.shape[1], M, ef_construction, ef_search)
    index.add(vectors)
    return index