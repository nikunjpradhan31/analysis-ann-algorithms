"""Dimensionality scaling. N~=110000 (110000-row files), d in
{64,128,256,384,768}, vt=1 dt=1. Fixed policy: IVFPQ m=32 (divides all dims),
nlist=256, nprobe=8. k=10, Q=1000."""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from bench_lib import run_benchmark, data_file

for d in (64, 128, 256, 384, 768):
    ds = data_file(110000, 1, 1, d)
    configs = [
        ("FlatIP", {"dim": d}),
        ("HNSW", {"dim": d, "M": 16, "ef_construction": 200, "ef_search": 64}),
        ("LSH", {"dim": d, "bits": 12, "tables": 8, "candidate_budget": 500}),
        ("IVFFlat", {"dim": d, "nlist": 256, "nprobe": 8}),
        ("IVFPQ", {"dim": d, "nlist": 256, "m": 32, "nbits": 8, "nprobe": 8}),
    ]
    for algo, params in configs:
        run_benchmark("dim_scaling", ds, algo, params, k=10, num_queries=1000,
                      num_runs=3, warmup=100)
