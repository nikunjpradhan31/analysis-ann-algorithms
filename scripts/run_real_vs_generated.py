"""Real (MS MARCO Qwen3 embeddings) vs generated vectors, matched N and D.

Generated reference: vt=0 (normal) and vt=1 (clustered), dt=0, same N and D.
Small files (1100 rows) use Q=100; others Q=1000.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from bench_lib import run_benchmark, data_file, msmarco_file

BASE = [
    ("FlatIP", {"dim": None}),
    ("HNSW", {"dim": None, "M": 16, "ef_construction": 200, "ef_search": 64}),
    ("LSH", {"dim": None, "bits": 12, "tables": 8, "candidate_budget": 500}),
    ("IVFFlat", {"dim": None, "nlist": 100, "nprobe": 10}),
    ("IVFPQ", {"dim": None, "nlist": 100, "m": 32, "nbits": 8, "nprobe": 10}),
]

# (label, path, D)
CASES = [
    # N ~= 1100
    ("real_1100_d64", msmarco_file("msmarco_sample_1100_dim_64_qwen3_embedding.txt"), 64),
    ("real_1100_d384", msmarco_file("msmarco_sample_1100_dim_384_qwen3_embedding.txt"), 384),
    ("real_1100_d768", msmarco_file("msmarco_sample_110_0_dim_768_qwen3_embedding.txt"), 768),
    ("gen_n1100_vt0_d64", data_file(1100, 0, 0, 64), 64),
    ("gen_n1100_vt0_d384", data_file(1100, 0, 0, 384), 384),
    ("gen_n1100_vt0_d768", data_file(1100, 0, 0, 768), 768),
    ("gen_n1100_vt1_d64", data_file(1100, 1, 0, 64), 64),
    ("gen_n1100_vt1_d384", data_file(1100, 1, 0, 384), 384),
    ("gen_n1100_vt1_d768", data_file(1100, 1, 0, 768), 768),
    # N ~= 11000
    ("real_11000_d384", msmarco_file("msmarco_sample_11_000_dim_384_qwen3_embedding.txt"), 384),
    ("real_11000_d768", msmarco_file("msmarco_sample_11000_dim_768_qwen3_embedding.txt"), 768),
    ("gen_n11000_vt0_d384", data_file(11000, 0, 0, 384), 384),
    ("gen_n11000_vt0_d768", data_file(11000, 0, 0, 768), 768),
    ("gen_n11000_vt1_d384", data_file(11000, 1, 0, 384), 384),
    ("gen_n11000_vt1_d768", data_file(11000, 1, 0, 768), 768),
    # N ~= 110000
    ("real_110000_d384", msmarco_file("msmarco_sample_110_000_dim_384_qwen3_embedding.txt"), 384),
    ("gen_n110000_vt0_d384", data_file(110000, 0, 0, 384), 384),
    ("gen_n110000_vt1_d384", data_file(110000, 1, 0, 384), 384),
]

for label, path, d in CASES:
    if not os.path.exists(path):
        print("MISSING", path)
        continue
    n_rows = sum(1 for _ in open(path))
    Q = 100 if n_rows <= 2000 else 1000
    for algo, params in BASE:
        p = {k: (d if v is None else v) for k, v in params.items()}
        run_benchmark("real_vs_generated", path, algo, p, k=10, num_queries=Q,
                      num_runs=3, warmup=100, notes=label)
