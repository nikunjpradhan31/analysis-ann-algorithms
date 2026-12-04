import faiss
import numpy as np
import pickle
from typing import List, Tuple


class FAISSLSHIndex:
    def __init__(self, dim: int, num_bits: int = 256):
        self.dim = dim
        self.num_bits = num_bits
        self.index = faiss.IndexLSH(dim, num_bits)
        self.vectors = None

    def add(self, vectors: np.ndarray):
        vectors = vectors.astype(np.float32)
        faiss.normalize_L2(vectors)
        self.vectors = vectors
        self.index.add(vectors)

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
    def load(cls, path: str, num_bits: int = 256):
        index = faiss.read_index(path)
        obj = cls(index.d, num_bits)
        obj.index = index
        return obj


def build_lsh_index(vectors: np.ndarray, num_bits: int = 256) -> FAISSLSHIndex:
    lsh = FAISSLSHIndex(vectors.shape[1], num_bits)
    lsh.add(vectors)
    return lsh

class RandomHyperplaneLSH:
    """
    Random-hyperplane LSH for cosine similarity on L2-normalized vectors.

    Each of `tables` hash tables uses `bits` random hyperplanes drawn from a
    single seeded generator. Vectors are normalized, hashed via the sign of
    projections, and bucketed per table. At query time, candidates are gathered
    from the matching buckets across all tables (deduplicated, capped at
    `candidate_budget`, nearest-bucket order), then re-ranked exactly.
    """

    def __init__(self, dim: int, bits: int = 12, tables: int = 8,
                 candidate_budget: int = 500, seed: int = 42):
        self.dim = dim
        self.bits = bits
        self.tables = tables
        self.candidate_budget = candidate_budget
        self.seed = seed
        rng = np.random.default_rng(seed)
        self.hyperplanes = rng.standard_normal((tables, bits, dim)).astype(np.float32)
        self.buckets = [dict() for _ in range(tables)]
        self.vectors = None
        self.ntotal = 0
        self.last_candidate_count = 0

    @staticmethod
    def _codes(x2d: np.ndarray, planes: np.ndarray) -> np.ndarray:
        proj = x2d @ planes.T  # (n, bits)
        bits = (proj > 0).astype(np.uint64)
        powers = (1 << np.arange(bits.shape[1], dtype=np.uint64))
        return (bits * powers).sum(axis=1)

    def add(self, vectors: np.ndarray):
        vectors = vectors.astype(np.float32).copy()
        faiss.normalize_L2(vectors)
        self.vectors = vectors
        n = vectors.shape[0]
        for t in range(self.tables):
            codes = self._codes(vectors, self.hyperplanes[t])
            buckets = self.buckets[t]
            for i, c in enumerate(codes):
                buckets.setdefault(int(c), []).append(i)
        self.ntotal = n
        return self

    def search(self, query: np.ndarray, k: int = 10) -> List[Tuple[int, float]]:
        q = query.astype(np.float32).reshape(1, -1).copy()
        faiss.normalize_L2(q)
        candidate_ids = []
        seen = set()
        for t in range(self.tables):
            code = int(self._codes(q, self.hyperplanes[t])[0])
            for i in self.buckets[t].get(code, ()):  # bucketmates
                if i not in seen:
                    seen.add(i)
                    candidate_ids.append(i)
                    if len(candidate_ids) >= self.candidate_budget:
                        break
            if len(candidate_ids) >= self.candidate_budget:
                break
        self.last_candidate_count = len(candidate_ids)
        if not candidate_ids:
            return []
        sims = self.vectors[candidate_ids] @ q[0]
        order = np.argsort(-sims)[:k]
        return [(int(candidate_ids[i]), float(sims[i])) for i in order]

    def serialize(self, path: str):
        with open(path, 'wb') as f:
            pickle.dump({
                'dim': self.dim, 'bits': self.bits, 'tables': self.tables,
                'candidate_budget': self.candidate_budget, 'seed': self.seed,
                'hyperplanes': self.hyperplanes, 'buckets': self.buckets,
            }, f, protocol=pickle.HIGHEST_PROTOCOL)


def build_random_hyperplane_lsh(vectors: np.ndarray, bits: int = 12, tables: int = 8,
                                candidate_budget: int = 500, seed: int = 42) -> RandomHyperplaneLSH:
    lsh = RandomHyperplaneLSH(vectors.shape[1], bits, tables, candidate_budget, seed)
    lsh.add(vectors)
    return lsh
