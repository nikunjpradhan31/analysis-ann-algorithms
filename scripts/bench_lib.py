"""Shared benchmarking utilities for the ANN experiments.

All experiment scripts import from here. Results are appended to
results/experiments.csv (one row per run). Ground truth (exact top-K by
normalized inner product, matching the FAISS IndexFlatIP setup used by the
index wrappers) is cached in ground_truth/.
"""
import csv
import gc
import json
import os
import re
import sys
import time
import pickle
from datetime import datetime

import numpy as np
import pandas as pd
import faiss

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.index.hnsw import HNSWIndex
from src.index.ip_flat import FlatIPIndex
from src.index.ivf_flat import IVFFlatIndex
from src.index.ivf_pq import IVFPQIndex
from src.index.lsh import RandomHyperplaneLSH

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "dataset_generation", "data")
GT_DIR = os.path.join(os.path.dirname(__file__), "..", "ground_truth")
RESULTS_CSV = os.path.join(os.path.dirname(__file__), "..", "results", "experiments.csv")

CSV_FIELDS = [
    "experiment", "timestamp", "dataset", "dataset_path", "algorithm",
    "algorithm_params", "N", "D", "k", "Q", "seed", "num_runs", "warmup",
    "threads", "batch_size",
    "build_time_train_s", "build_time_add_s", "build_time_total_s",
    "recall", "recall_at_1", "recall_at_100",
    "latency_mean_us", "latency_p50_us", "latency_p95_us", "latency_p99_us",
    "latency_median_us", "throughput_qps",
    "serialized_size_mib", "rss_delta_mib", "lsh_candidates_mean",
    "status", "notes",
]


def measure_index_serialized_size(index) -> int:
    """
    Measure serialized index size in bytes.
    
    Args:
        index: Index object with serialize method or FAISS index
    
    Returns:
        Size in bytes
    """
    with tempfile.NamedTemporaryFile(delete=False, suffix='.index') as f:
        path = f.name
    
    try:
        if hasattr(index, 'serialize'):
            index.serialize(path)
        elif hasattr(index, 'index') and hasattr(index.index, 'serialize'):
            import faiss
            faiss.write_index(index.index, path)
        else:
            import faiss
            faiss.write_index(index, path)
        
        size = os.path.getsize(path)
    finally:
        if os.path.exists(path):
            os.unlink(path)
    
    return size


def load_vectors(path):
    df = pd.read_csv(path, sep=r"\s+", header=None, dtype=np.float32, engine="c")
    return df.values


def dataset_basename(path):
    return os.path.splitext(os.path.basename(path))[0]


def load_split(path, num_queries=1000):
    X = load_vectors(path)
    if X.shape[0] <= num_queries:
        raise ValueError(f"{path}: only {X.shape[0]} rows, need > {num_queries}")
    return X[num_queries:].copy(), X[:num_queries].copy()


def gt_path(name, N, D, K, Q=None):
    if Q is None:
        return os.path.join(GT_DIR, f"{name}_N{N}_D{D}_K{K}.txt")
    return os.path.join(GT_DIR, f"{name}_N{N}_D{D}_Q{Q}_K{K}.txt")


def ensure_ground_truth(path, num_queries=1000, K=100):
    """Compute (or load cached) exact top-K ground truth. Returns gt file path."""
    name = dataset_basename(path)
    X = load_vectors(path)
    N_total, D = X.shape
    out = gt_path(name, N_total, D, K, num_queries)
    if os.path.exists(out):
        return out
    db = X[num_queries:].copy()
    q = X[:num_queries].copy()
    faiss.normalize_L2(db)
    faiss.normalize_L2(q)
    index = faiss.IndexFlatIP(D)
    index.add(db)
    t = time.time()
    scores, ids = index.search(q, K)
    print(f"  GT {name}: search took {time.time()-t:.1f}s", flush=True)
    os.makedirs(GT_DIR, exist_ok=True)
    with open(out, "w") as f:
        for i in range(q.shape[0]):
            parts = " ".join(f"{int(ids[i, j])}:{float(scores[i, j]):.6f}" for j in range(K))
            f.write(f"{i} {parts}\n")
    return out


def load_ground_truth(gt_file):
    ids, scores = [], []
    with open(gt_file) as f:
        for line in f:
            parts = line.split()
            pairs = [p.split(":") for p in parts[1:]]
            ids.append([int(p[0]) for p in pairs])
            scores.append([float(p[1]) for p in pairs])
    return ids, scores


def recall_at_k(pred_ids, gt_ids, k):
    recalls = []
    for pred, gt in zip(pred_ids, gt_ids):
        gt_set = set(gt[:k])
        pred_set = set(pred[:k])
        if not gt_set:
            recalls.append(1.0)
            continue
        recalls.append(len(pred_set & gt_set) / len(gt_set))
    return float(np.mean(recalls))


def append_row(row):
    os.makedirs(os.path.dirname(RESULTS_CSV), exist_ok=True)
    exists = os.path.exists(RESULTS_CSV)
    with open(RESULTS_CSV, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if not exists:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in CSV_FIELDS})


def rss_mib():
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024.0
    return 0.0


ALGORITHMS = {
    "FlatIP": lambda p: FlatIPIndex(p["dim"]),
    "HNSW": lambda p: HNSWIndex(p["dim"], p.get("M", 16), p.get("ef_construction", 200), p.get("ef_search", 64)),
    "LSH": lambda p: RandomHyperplaneLSH(p["dim"], p.get("bits", 12), p.get("tables", 8), p.get("candidate_budget", 500), p.get("seed", 42)),
    "IVFFlat": lambda p: IVFFlatIndex(p["dim"], p.get("nlist", 256), p.get("nprobe", 8)),
    "IVFPQ": lambda p: IVFPQIndex(p["dim"], p.get("nlist", 256), p.get("m", 32), p.get("nbits", 8), p.get("nprobe", 8)),
}

# Algorithms whose search parameter can be changed without rebuilding
def set_search_param(index, algo, params):
    if algo == "HNSW" and "ef_search" in params:
        index.index.hnsw.efSearch = params["ef_search"]
    elif algo == "IVFFlat" and "nprobe" in params:
        index.index.nprobe = params["nprobe"]
    elif algo == "IVFPQ" and "nprobe" in params:
        index.index.nprobe = params["nprobe"]


def build_index(algo, params, db):
    index = ALGORITHMS[algo](params)
    base_params = dict(params)
    for key in ("ef_search", "nprobe"):
        base_params.pop(key, None)
    t0 = time.perf_counter()
    train_s = 0.0
    if algo in ("IVFFlat", "IVFPQ"):
        t1 = time.perf_counter()
        index.train(db)
        train_s = time.perf_counter() - t1
    t1 = time.perf_counter()
    index.add(db)
    add_s = time.perf_counter() - t1
    return index, train_s, add_s, time.perf_counter() - t0


def search_all(index, queries, k):
    preds = []
    for i in range(queries.shape[0]):
        preds.append([idx for idx, _ in index.search(queries[i], k)])
    return preds


def time_search(index, queries, k, warmup, num_runs):
    nq = queries.shape[0]
    for i in range(min(warmup, nq)):
        index.search(queries[i], k)
    lat = []
    faiss.omp_set_num_threads(1)
    for _ in range(num_runs):
        for i in range(nq):
            t0 = time.perf_counter_ns()
            index.search(queries[i], k)
            lat.append((time.perf_counter_ns() - t0) / 1000.0)  # us
    lat = np.array(lat)
    return lat


_gt_cache = {}


def prepare(dataset_path, num_queries=1000, recall_ks=(1, 10), gt_K=None):
    """Load split, load/compute GT. Returns (db, q, gt_ids, name)."""
    name = dataset_basename(dataset_path)
    K = gt_K or max(recall_ks)
    key = (name, num_queries, K)
    if key not in _gt_cache:
        gt_file = ensure_ground_truth(dataset_path, num_queries, K)
        _gt_cache[key] = load_ground_truth(gt_file)
    gt_ids, _ = _gt_cache[key]
    db, q = load_split(dataset_path, num_queries)
    return db, q, gt_ids, name


def evaluate(experiment, dataset_path, algo, params, build_info, db, q, gt_ids,
             k=10, num_runs=3, warmup=100, seed=42, threads=1, batch_size=1,
             recall_ks=(1, 10), notes="", index=None, size_mib=None):
    """Time/evaluate an already-built index and append a CSV row."""
    name = dataset_basename(dataset_path)
    N, D = db.shape
    train_s, add_s, total_s = build_info
    row = {
        "experiment": experiment, "timestamp": datetime.now().isoformat(),
        "dataset": name, "dataset_path": os.path.relpath(dataset_path),
        "algorithm": algo, "algorithm_params": json.dumps(params),
        "N": N, "D": D, "k": k, "Q": q.shape[0], "seed": seed,
        "num_runs": num_runs, "warmup": warmup, "threads": threads,
        "batch_size": batch_size, "status": "success", "notes": notes,
        "build_time_train_s": round(train_s, 4),
        "build_time_add_s": round(add_s, 4),
        "build_time_total_s": round(total_s, 4),
    }
    try:
        try:
            if size_mib is None:
                size_mib = measure_index_serialized_size(index) / (1024 * 1024)
            row["serialized_size_mib"] = round(size_mib, 4)
        except Exception as e:
            row["serialized_size_mib"] = ""
            row["notes"] = (row["notes"] + f"; serialize failed: {e}").strip("; ")

        preds = search_all(index, q, max([k] + list(recall_ks)))
        row["recall"] = round(recall_at_k(preds, gt_ids, k), 6)
        pred_len = len(preds[0]) if preds else 0
        for rk in (1, 100):
            if rk <= len(gt_ids[0]) and rk <= pred_len:
                row[f"recall_at_{rk}"] = round(recall_at_k(preds, gt_ids, rk), 6)

        lat = time_search(index, q, k, warmup, num_runs)
        row["latency_mean_us"] = round(float(lat.mean()), 2)
        row["latency_p50_us"] = round(float(np.percentile(lat, 50)), 2)
        row["latency_median_us"] = row["latency_p50_us"]
        row["latency_p95_us"] = round(float(np.percentile(lat, 95)), 2)
        row["latency_p99_us"] = round(float(np.percentile(lat, 99)), 2)
        row["throughput_qps"] = round(1e6 / float(lat.mean()), 2)
        if algo == "LSH":
            row["lsh_candidates_mean"] = getattr(index, "last_candidate_count", "")
        print(f"  [{experiment}] {algo} {params} recall@{k}={row.get('recall')} "
              f"lat={row['latency_mean_us']}us", flush=True)
    except Exception as e:
        row["status"] = "error"
        row["notes"] = f"{type(e).__name__}: {e}"
        print(f"  [{experiment}] ERROR {algo} {params}: {e}", flush=True)
    append_row(row)
    return row


def run_benchmark(experiment, dataset_path, algo, params, k=10, num_queries=1000,
                  num_runs=3, warmup=100, seed=42, threads=1, batch_size=1,
                  recall_ks=(1, 10), notes="", gt_cache=None):
    db, q, gt_ids, name = prepare(dataset_path, num_queries, recall_ks)
    D = db.shape[1]
    p = dict(params)
    p.setdefault("dim", D)

    rss_before = rss_mib()
    try:
        index, train_s, add_s, total_s = build_index(algo, p, db)
    except Exception as e:
        row = {"experiment": experiment, "timestamp": datetime.now().isoformat(),
               "dataset": name, "dataset_path": os.path.relpath(dataset_path),
               "algorithm": algo, "algorithm_params": json.dumps(params),
               "N": db.shape[0], "D": D, "k": k, "Q": q.shape[0], "seed": seed,
               "num_runs": num_runs, "warmup": warmup, "threads": threads,
               "batch_size": batch_size, "status": "error",
               "notes": f"build {type(e).__name__}: {e}"}
        append_row(row)
        print(f"  [{experiment}] BUILD ERROR {algo} {params}: {e}", flush=True)
        return row
    set_search_param(index, algo, p)
    gc.collect()
    rss_delta = rss_mib() - rss_before
    return evaluate(experiment, dataset_path, algo, params,
                    (train_s, add_s, total_s), db, q, gt_ids, k=k,
                    num_runs=num_runs, warmup=warmup, seed=seed, threads=threads,
                    batch_size=batch_size, recall_ks=recall_ks,
                    notes=(notes + f" rss_delta_mib={rss_delta:.1f}").strip(),
                    index=index)


def data_file(n, vt, dt, d):
    return os.path.join(DATA_DIR, f"vectors_n{n}_vt{vt}_dt{dt}_d{d}.txt")


def msmarco_file(name):
    return os.path.join(DATA_DIR, name)


def build_timed(algo, params, db):
    """Build an index, returning (index, (train_s, add_s, total_s), size_mib, rss_delta_mib)."""
    p = dict(params)
    p.setdefault("dim", db.shape[1])
    rss_before = rss_mib()
    index, train_s, add_s, total_s = build_index(algo, p, db)
    gc.collect()
    rss_delta = rss_mib() - rss_before
    try:
        size_mib = measure_index_serialized_size(index) / (1024 * 1024)
    except Exception:
        size_mib = float("nan")
    return index, (train_s, add_s, total_s), size_mib, rss_delta
