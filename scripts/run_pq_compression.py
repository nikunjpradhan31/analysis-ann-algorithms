"""IVF-PQ compression trade-offs on N~=110000, d=768.

The hyperparameter sweep already swept nlist x m at nbits=8 and nlist at nbits=4 (m=32). This script
adds the missing m=64 arm at nbits=8 and the Flat/PQ-matched comparison rows
are produced from the hyperparameter sweep (same nlist/nprobe). Also records bytes/vector."""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from bench_lib import run_benchmark, data_file

DS = data_file(110000, 1, 1, 768)
for m in (48, 64):
    for nbits in (4, 8):
        for nlist in (256,):
            params = {"dim": 768, "nlist": nlist, "m": m, "nbits": nbits, "nprobe": 8}
            run_benchmark("pq_compression", DS, "IVFPQ", params, k=10, num_queries=1000,
                          num_runs=3, warmup=100)
# matched IVF-Flat reference at the same nlist/nprobe (re-run for parity)
for nprobe in (8,):
    run_benchmark("pq_compression", DS, "IVFFlat", {"dim": 768, "nlist": 256, "nprobe": nprobe},
                  k=10, num_queries=1000, num_runs=3, warmup=100,
                  notes="reference for IVF-PQ comparison")
