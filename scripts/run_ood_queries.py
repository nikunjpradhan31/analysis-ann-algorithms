"""Out-of-distribution queries.

Pairs (all d=768):
  A. DB = vt1dt1 (clustered, near-dup) holdout; queries = first 1000 rows of
     vt0dt1 (uniform)   -> clustered DB / uniform queries
  B. DB = vt0dt1 holdout; queries = first 1000 rows of vt1dt1
     -> uniform DB / clustered queries
  C. DB = msmarco 11000 d768 (full 11000 rows); queries = first 1000 of
     generated vt0dt1_d768 -> real DB / synthetic queries
  D. DB = generated vt1dt1_d768 holdout; queries = first 1000 of msmarco d768
     -> synthetic DB / real queries

In-distribution controls are the matching same-file holdout rows (robustness / hyperparameter_sweep / real_vs_generated)
with recall reported there; here we only run the shifted-query rows.
"""
import os
import sys
import json
import time
from datetime import datetime

import numpy as np
import faiss

sys.path.insert(0, os.path.dirname(__file__))
import bench_lib
from bench_lib import (DATA_DIR, GT_DIR, build_timed, set_search_param,
                       append_row, load_vectors, load_split, dataset_basename,
                       search_all, recall_at_k)

CONFIGS = [
    ("FlatIP", {"dim": 768}),
    ("HNSW", {"dim": 768, "M": 16, "ef_construction": 200, "ef_search": 64}),
    ("LSH", {"dim": 768, "bits": 12, "tables": 8, "candidate_budget": 500}),
    ("IVFFlat", {"dim": 768, "nlist": 256, "nprobe": 8}),
    ("IVFPQ", {"dim": 768, "nlist": 256, "m": 32, "nbits": 8, "nprobe": 8}),
]

GEN_VT0 = os.path.join(DATA_DIR, "vectors_n110000_vt0_dt1_d768.txt")
GEN_VT1 = os.path.join(DATA_DIR, "vectors_n110000_vt1_dt1_d768.txt")
REAL = os.path.join(DATA_DIR, "msmarco_sample_11000_dim_768_qwen3_embedding.txt")

# (label, db_path, db_holdout, query_path)
PAIRS = [
    ("clusteredDB_uniformQ", GEN_VT1, 1000, GEN_VT0),
    ("uniformDB_clusteredQ", GEN_VT0, 1000, GEN_VT1),
    ("realDB_syntheticQ", REAL, 0, GEN_VT1),
    ("syntheticDB_realQ", GEN_VT1, 1000, REAL),
]


def pair_gt(db, queries, key, K=100):
    path = os.path.join(GT_DIR, f"pair_{key}_K{K}.txt")
    if os.path.exists(path):
        return bench_lib.load_ground_truth(path)
    dbn = db.copy()
    q = queries.copy()
    faiss.normalize_L2(dbn)
    faiss.normalize_L2(q)
    index = faiss.IndexFlatIP(dbn.shape[1])
    index.add(dbn)
    t = time.time()
    scores, ids = index.search(q, K)
    print(f"  pair GT {key}: {time.time()-t:.1f}s", flush=True)
    with open(path, "w") as f:
        for i in range(q.shape[0]):
            parts = " ".join(f"{int(ids[i,j])}:{float(scores[i,j]):.6f}" for j in range(K))
            f.write(f"{i} {parts}\n")
    return bench_lib.load_ground_truth(path)


def main():
    for label, db_path, holdout, q_path in PAIRS:
        db_full = load_vectors(db_path)
        db = np.ascontiguousarray(db_full[holdout:] if holdout else db_full)
        queries = np.ascontiguousarray(load_vectors(q_path)[:1000])
        gt_ids, _ = pair_gt(db, queries, label, K=100)
        name = os.path.splitext(os.path.basename(db_path))[0]
        print(f"[{label}] DB={db.shape} Q={queries.shape[0]}", flush=True)
        for algo, params in CONFIGS:
            index, bi, size_mib, rss = build_timed(algo, params, db)
            set_search_param(index, algo, params)
            preds = search_all(index, queries.astype(np.float32), 10)
            r10 = recall_at_k(preds, gt_ids, 10)
            # quick latency check (3 runs)
            import time as _t
            lat = []
            faiss.omp_set_num_threads(1)
            for _ in range(3):
                for i in range(queries.shape[0]):
                    t0 = _t.perf_counter_ns()
                    index.search(queries[i], 10)
                    lat.append((_t.perf_counter_ns() - t0) / 1000.0)
            lat = np.array(lat)
            append_row({
                "experiment": "ood_queries", "timestamp": datetime.now().isoformat(),
                "dataset": name, "dataset_path": os.path.relpath(db_path),
                "algorithm": algo, "algorithm_params": json.dumps(params),
                "N": db.shape[0], "D": db.shape[1], "k": 10, "Q": queries.shape[0],
                "seed": 42, "num_runs": 3, "warmup": 0, "threads": 1,
                "batch_size": 1,
                "build_time_train_s": round(bi[0], 4),
                "build_time_add_s": round(bi[1], 4),
                "build_time_total_s": round(bi[2], 4),
                "recall": round(r10, 6),
                "latency_mean_us": round(float(lat.mean()), 2),
                "latency_p50_us": round(float(np.percentile(lat, 50)), 2),
                "latency_p95_us": round(float(np.percentile(lat, 95)), 2),
                "latency_p99_us": round(float(np.percentile(lat, 99)), 2),
                "latency_median_us": round(float(np.percentile(lat, 50)), 2),
                "throughput_qps": round(1e6 / float(lat.mean()), 2),
                "serialized_size_mib": round(size_mib, 4) if size_mib == size_mib else "",
                "rss_delta_mib": round(rss, 2),
                "status": "success", "notes": f"pair={label} db_holdout={holdout} query_source={os.path.basename(q_path)}",
            })
            print(f"  [{label}] {algo} recall@10={r10:.4f} lat={lat.mean():.0f}us", flush=True)
            del index


if __name__ == "__main__":
    main()
