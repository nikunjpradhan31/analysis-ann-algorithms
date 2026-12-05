import faiss
import numpy as np
from typing import List, Tuple


class IVFPQIndex:
    def __init__(self, dim: int, nlist: int = 100, m: int = 16, nbits: int = 8, nprobe: int = 10):
        self.dim = dim
        self.nlist = nlist
        self.m = m
        self.nbits = nbits
        self.nprobe = nprobe
        self.quantizer = faiss.IndexFlatIP(dim)
        self.index = faiss.IndexIVFPQ(self.quantizer, dim, nlist, m, nbits, faiss.METRIC_INNER_PRODUCT)
        self.index.nprobe = nprobe
        self.vectors = None
        self.is_trained = False

    def train(self, vectors: np.ndarray):
        vectors = vectors.astype(np.float32)
        faiss.normalize_L2(vectors)
        self.index.train(vectors)
        self.is_trained = True
        return self

    def add(self, vectors: np.ndarray):
        if not self.is_trained:
            self.train(vectors)
        vectors = vectors.astype(np.float32)
        faiss.normalize_L2(vectors)
        self.vectors = vectors
        self.index.add(vectors)
        return self

    def search(self, query: np.ndarray, k: int = 10, nprobe: int = None) -> List[Tuple[int, float]]:
        if nprobe is not None:
            self.index.nprobe = nprobe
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
    def load(cls, path: str, nprobe: int = 10):
        index = faiss.read_index(path)
        obj = cls(index.d, index.nlist, index.pq.M, index.pq.nbits, nprobe)
        obj.index = index
        obj.is_trained = True
        return obj


def build_ivf_pq_index(vectors: np.ndarray, nlist: int = 100, m: int = 16, nbits: int = 8, nprobe: int = 10, train_vectors: np.ndarray = None) -> IVFPQIndex:
    index = IVFPQIndex(vectors.shape[1], nlist, m, nbits, nprobe)
    if train_vectors is not None:
        index.train(train_vectors)
    index.add(vectors)
    return index