"""Throughput vs thread count and batch size.

Dataset: vectors_n110000_vt1_dt1_d768 (~109K DB after 1000-query holdout).
Same configurations for every algorithm. QPS measured as total queries / wall
time over all batches (3 reps). FAISS algorithms use batched index.search with
faiss.omp_set_num_threads(threads); the custom LSH is single-threaded and its
rows are tagged accordingly.
"""
import os
import sys
import time
import json
from datetime import datetime

import numpy as np
import faiss

sys.path.insert(0, os.path.dirname(__file__))
from bench_lib import (data_file, prepare, build_timed, append_row,
                       dataset_basename)

DS = data_file(110000, 1, 1, 768)
FAISS_CONFIGS = {
    "FlatIP": {"dim": 768},
    "HNSW": {"dim": 768, "M": 16, "ef_construction": 200, "ef_search": 64},
    "IVFFlat": {"dim": 768, "nlist": 256, "nprobe": 8},
    "IVFPQ": {"dim": 768, "nlist": 256, "m": 32, "nbits": 8, "nprobe": 8},
}
LSH_CONFIG = {"dim": 768, "bits": 12, "tables": 8, "candidate_budget": 500}
THREADS = [1, 2, 4, 8]
BATCHES = [1, 16, 64, 256]
NUM_RUNS = 3


def bench_faiss_batched(index, queries, k, threads, batch, num_runs=NUM_RUNS):
    faiss.omp_set_num_threads(threads)
    if isinstance(index.index, faiss.IndexFlatIP):
        pass
    # ensure probe params
    q = queries.astype(np.float32).copy()
    faiss.normalize_L2(q)
    n = q.shape[0]

    def run_once():
        t0 = time.perf_counter()
        for s in range(0, n, batch):
            index.index.search(q[s:s + batch], k)
        return time.perf_counter() - t0

    # warmup
    for _ in range(2):
        run_once()
    times = [run_once() for _ in range(num_runs)]
    return n / float(np.mean(times))


def bench_lsh_batched(index, queries, k, batch, num_runs=NUM_RUNS):
    q = queries.astype(np.float32)
    nq = q.shape[0]

    def run_once():
        t0 = time.perf_counter()
        for i in range(nq):
            index.search(q[i], k)
        return time.perf_counter() - t0

    for _ in range(2):
        run_once()
    times = [run_once() for _ in range(num_runs)]
    return nq / float(np.mean(times))


def main():
    db, q, gt_ids, name = prepare(DS, 1000, recall_ks=(10,))
    print("db", db.shape, flush=True)
    rows = []
    for algo, params in FAISS_CONFIGS.items():
        index, (tr, ad, tot), size_mib, rss = build_timed(algo, params, db)
        for threads in THREADS:
            for batch in BATCHES:
                qps = bench_faiss_batched(index, q, 10, threads, batch)
                rows.append((algo, params, threads, batch, qps,
                             f"faiss batched search; build={tot:.1f}s size_mib={size_mib:.1f}"))
                print(algo, "threads", threads, "batch", batch, f"qps={qps:.0f}", flush=True)
        del index

    index, (tr, ad, tot), size_mib, rss = build_timed("LSH", LSH_CONFIG, db)
    for batch in BATCHES:
        qps = bench_lsh_batched(index, q, 10, batch)
        rows.append(("LSH", LSH_CONFIG, 1, batch, qps,
                     f"custom LSH is single-threaded; build={tot:.1f}s size_mib={size_mib:.1f}"))
        print("LSH batch", batch, f"qps={qps:.0f}", flush=True)

    for algo, params, threads, batch, qps, notes in rows:
        append_row({
            "experiment": "threads_batch", "timestamp": datetime.now().isoformat(),
            "dataset": name, "dataset_path": DS,
            "algorithm": algo, "algorithm_params": json.dumps(params),
            "N": db.shape[0], "D": db.shape[1], "k": 10, "Q": q.shape[0],
            "seed": 42, "num_runs": NUM_RUNS, "warmup": 2,
            "threads": threads, "batch_size": batch,
            "throughput_qps": round(qps, 2), "status": "success", "notes": notes,
        })


if __name__ == "__main__":
    main()
