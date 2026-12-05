"""Dataset-size scaling. Fixed vt=1, dt=1, d=768; N in {1100, 11000,
110000, 510000}. Fixed algorithm configuration across N (IVF nlist is
nlist-scaled for small N and flagged in notes). k=10, Q=1000 (Q=100 for N=1100)."""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from bench_lib import run_benchmark, data_file

D = 768

def configs(n):
    if n <= 2000:
        nlist = 16
    elif n <= 20000:
        nlist = 64
    else:
        nlist = 256
    return [
        ("FlatIP", {"dim": D}),
        ("HNSW", {"dim": D, "M": 16, "ef_construction": 200, "ef_search": 64}),
        ("LSH", {"dim": D, "bits": 12, "tables": 8, "candidate_budget": 500}),
        ("IVFFlat", {"dim": D, "nlist": nlist, "nprobe": 8}),
        ("IVFPQ", {"dim": D, "nlist": nlist, "m": 32, "nbits": 8, "nprobe": 8}),
    ]

for n in (1100, 11000, 110000, 510000):
    ds = data_file(n, 1, 1, D)
    Q = 100 if n <= 1100 else 1000
    for algo, params in configs(n):
        notes = f"nlist={params.get('nlist')}" if "nlist" in params and n <= 20000 else ""
        run_benchmark("n_scaling", ds, algo, params, k=10, num_queries=Q,
                      num_runs=3, warmup=100, notes=notes)
