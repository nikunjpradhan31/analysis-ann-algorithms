"""Hyperparameter sensitivity sweep on the N~=110K d=768 vt=1/dt=1 dataset.

Reuses built indexes across search-parameter values. One CSV row per
(build, search-param) combination, written to results/experiments.csv.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
from bench_lib import (prepare, build_timed, set_search_param, evaluate,
                       data_file, rss_mib)
import gc

DS = data_file(110000, 1, 1, 768)
EXP = "hyperparameter_sweep"
DIM = 768

def sweep():
    db, q, gt_ids, name = prepare(DS, 1000, recall_ks=(1, 10))
    print(f"dataset {name}: db={db.shape}", flush=True)

    def eval_search(index, algo, params, build_info, size_mib, rss_delta, k=10):
        set_search_param(index, algo, params)
        notes = f"rss_delta_mib={rss_delta:.1f}"
        return evaluate(EXP, DS, algo, params, build_info, db, q, gt_ids,
                        k=k, num_runs=3, warmup=100, notes=notes,
                        index=index, size_mib=size_mib)

    # ---- FlatIP reference row
    index, bi, size_mib, rss = build_timed("FlatIP", {"dim": DIM}, db)
    eval_search(index, "FlatIP", {"dim": DIM}, bi, size_mib, rss)
    del index; gc.collect()

    # ---- HNSW: build over (M, efConstruction), sweep efSearch
    for M in (8, 16, 32):
        for efC in (100, 200):
            bp = {"dim": DIM, "M": M, "ef_construction": efC, "ef_search": 64}
            index, bi, size_mib, rss = build_timed("HNSW", bp, db)
            for efS in (16, 32, 64, 128, 256):
                p = dict(bp, ef_search=efS)
                eval_search(index, "HNSW", p, bi, size_mib, rss)
            del index; gc.collect()

    # ---- LSH: build over (bits, tables), sweep candidate_budget
    for bits in (8, 12, 16):
        for tables in (4, 8, 16):
            bp = {"dim": DIM, "bits": bits, "tables": tables,
                  "candidate_budget": 500, "seed": 42}
            index, bi, size_mib, rss = build_timed("LSH", bp, db)
            for budget in (100, 500, 2000):
                p = dict(bp, candidate_budget=budget)
                # candidate_budget affects query path only; mutate in place
                index.candidate_budget = budget
                eval_search(index, "LSH", p, bi, size_mib, rss)
            del index; gc.collect()

    # ---- IVF-Flat: build over nlist, sweep nprobe
    for nlist in (64, 256, 1024):
        bp = {"dim": DIM, "nlist": nlist, "nprobe": 8}
        index, bi, size_mib, rss = build_timed("IVFFlat", bp, db)
        for nprobe in (1, 4, 8, 16, 32):
            p = dict(bp, nprobe=nprobe)
            eval_search(index, "IVFFlat", p, bi, size_mib, rss)
        del index; gc.collect()

    # ---- IVF-PQ: start with nbits=8, m in {16,32,48}; then expand to nbits=4 (m=32)
    for nlist in (64, 256, 1024):
        for m in (16, 32, 48):
            bp = {"dim": DIM, "nlist": nlist, "m": m, "nbits": 8, "nprobe": 8}
            index, bi, size_mib, rss = build_timed("IVFPQ", bp, db)
            for nprobe in (1, 4, 8, 16, 32):
                p = dict(bp, nprobe=nprobe)
                eval_search(index, "IVFPQ", p, bi, size_mib, rss)
            del index; gc.collect()
    for nlist in (64, 256, 1024):
        bp = {"dim": DIM, "nlist": nlist, "m": 32, "nbits": 4, "nprobe": 8}
        index, bi, size_mib, rss = build_timed("IVFPQ", bp, db)
        for nprobe in (1, 4, 8, 16, 32):
            p = dict(bp, nprobe=nprobe)
            eval_search(index, "IVFPQ", p, bi, size_mib, rss)
        del index; gc.collect()

if __name__ == "__main__":
    sweep()
