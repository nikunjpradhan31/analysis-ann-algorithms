"""F1 - Small smoke benchmark, all five algorithms.

N~=10K (11000-row file, 1000 held out as queries), D=768, Q=1000, k=10,
single search thread, 5 timing repeats.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from bench_lib import run_benchmark, data_file

if __name__ == "__main__":
    ds = data_file(11000, 1, 1, 768)
    dim = 768
    configs = [
        ("FlatIP", {"dim": dim}),
        ("HNSW", {"dim": dim, "M": 16, "ef_construction": 200, "ef_search": 64}),
        ("LSH", {"dim": dim, "bits": 12, "tables": 8, "candidate_budget": 500}),
        ("IVFFlat", {"dim": dim, "nlist": 100, "nprobe": 10}),
        ("IVFPQ", {"dim": dim, "nlist": 100, "m": 32, "nbits": 8, "nprobe": 10}),
    ]
    for algo, params in configs:
        run_benchmark("F1", ds, algo, params, num_runs=5, warmup=100)
