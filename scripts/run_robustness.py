"""Robustness across vector type (vt: 0=normal, 1=clustered, 2=mixed) and
duplicate type (dt: 0=none, 1=near-duplicate, 2=exact duplicate, 3=mixed).

N~=11000, D=768. Baseline parameters identical across datasets.
k=10, Q=1000 (9000-10000 DB after holdout; 11000-row files)."""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from bench_lib import run_benchmark, data_file

CONFIGS = [
    ("FlatIP", {"dim": 768}),
    ("HNSW", {"dim": 768, "M": 16, "ef_construction": 200, "ef_search": 64}),
    ("LSH", {"dim": 768, "bits": 12, "tables": 8, "candidate_budget": 500}),
    ("IVFFlat", {"dim": 768, "nlist": 100, "nprobe": 10}),
    ("IVFPQ", {"dim": 768, "nlist": 100, "m": 32, "nbits": 8, "nprobe": 10}),
]

if __name__ == "__main__":
    for vt in (0, 1, 2):
        for dt in (0, 1, 2, 3):
            ds = data_file(11000, vt, dt, 768)
            if not os.path.exists(ds):
                print("missing", ds)
                continue
            n_rows = sum(1 for _ in open(ds))
            Q = 100 if n_rows <= 2000 else 1000
            for algo, params in CONFIGS:
                run_benchmark("robustness", ds, algo, params, k=10, num_queries=Q,
                              num_runs=3, warmup=100,
                              notes=f"vt={vt} dt={dt} Q={Q}")
