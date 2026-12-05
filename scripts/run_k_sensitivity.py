"""k-sensitivity on vectors_n110000_vt1_dt1_d768.
k in {1,5,10,25,50,100}; same build per algorithm; recall@k and latency vs k."""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
from bench_lib import (prepare, build_timed, set_search_param, evaluate,
                       data_file)
import gc

DS = data_file(110000, 1, 1, 768)
KS = (1, 5, 10, 25, 50, 100)
CONFIGS = [
    ("FlatIP", {"dim": 768}),
    ("HNSW", {"dim": 768, "M": 16, "ef_construction": 200, "ef_search": 128}),
    ("LSH", {"dim": 768, "bits": 12, "tables": 8, "candidate_budget": 2000,
             "seed": 42}),
    ("IVFFlat", {"dim": 768, "nlist": 256, "nprobe": 8}),
    ("IVFPQ", {"dim": 768, "nlist": 256, "m": 32, "nbits": 8, "nprobe": 8}),
]

db, q, gt_ids, name = prepare(DS, 1000, recall_ks=(100,), gt_K=100)
print("dataset", name, db.shape, flush=True)

for algo, params in CONFIGS:
    index, bi, size_mib, rss = build_timed(algo, params, db)
    set_search_param(index, algo, params)
    for k in KS:
        evaluate("k_sensitivity", DS, algo, params, bi, db, q, gt_ids, k=k,
                 num_runs=3, warmup=100, recall_ks=(k,),
                 notes=f"recall_at_{k}", index=index, size_mib=size_mib)
    del index
    gc.collect()
