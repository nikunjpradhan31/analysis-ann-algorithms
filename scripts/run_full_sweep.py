"""Full available-data sweep.

For every dataset file in dataset_generation/data (generated + msmarco):
  FlatIP + one baseline ANN (random-hyperplane LSH, bits=12, tables=8,
  candidate_budget=500), k=10, Q=1000 (Q=100 for files with <=11000 rows).
Files with < 300 rows are skipped and reported (not enough rows for Q=100 + K=100).
"""
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from bench_lib import run_benchmark, DATA_DIR

FILES = sorted(glob.glob(os.path.join(DATA_DIR, "*.txt")))

# Measured once via wc -l (files follow n{N} naming for generated vectors)
MSMARCO_ROWS = {
    "msmarco_sample_11000_dim_384_qwen3_embedding.txt": 8192,
    "msmarco_sample_11000_dim_64_qwen3_embedding.txt": 0,
    "msmarco_sample_11000_dim_768_qwen3_embedding.txt": 11000,
    "msmarco_sample_1100_dim_128_qwen3_embedding.txt": 384,
    "msmarco_sample_1100_dim_384_qwen3_embedding.txt": 1100,
    "msmarco_sample_1100_dim_64_qwen3_embedding.txt": 1100,
    "msmarco_sample_1100_dim_768_qwen3_embedding.txt": 0,
    "msmarco_sample_110_000_dim_384_qwen3_embedding.txt": 110000,
    "msmarco_sample_110_0_dim_768_qwen3_embedding.txt": 1100,
    "msmarco_sample_11_000_dim_384_qwen3_embedding.txt": 11000,
    "msmarco_sample_51000_dim_384_qwen3_embedding.txt": 10240,
    "msmarco_sample_51000_dim_64_qwen3_embedding.txt": 14080,
    "msmarco_sample_51000_dim_768_qwen3_embedding.txt": 1024,
}

def n_rows(path):
    base = os.path.basename(path)
    if base.startswith("vectors_n"):
        return int(base[len("vectors_n"):].split("_")[0])
    return MSMARCO_ROWS.get(base, 0)

def main():
    only = sys.argv[1] if len(sys.argv) > 1 else None  # substring filter
    for path in FILES:
        if only and only not in os.path.basename(path):
            continue
        rows = n_rows(path)
        if rows < 300:
            print(f"SKIP {os.path.basename(path)} (rows={rows})", flush=True)
            continue
        Q = 100 if rows <= 2000 else 1000
        num_runs = 1 if rows >= 110000 else 2
        warmup = 20 if rows >= 110000 else 50
        for algo, params in (("FlatIP", {"dim": None}),
                             ("LSH", {"dim": None, "bits": 12, "tables": 8,
                                      "candidate_budget": 500})):
            if params["dim"] is None:
                with open(path) as f:
                    params = {**params, "dim": len(f.readline().split())}
            run_benchmark("full_sweep", path, algo, params, k=10, num_queries=Q,
                          num_runs=num_runs, warmup=warmup,
                          notes=f"rows={rows}")

if __name__ == "__main__":
    main()
