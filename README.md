# analysis-ann-algorithms

Comparative benchmark of ANN algorithms (FlatIP, HNSW, random-hyperplane LSH, IVF-Flat,
IVF-PQ) for RAG-style cosine retrieval. See `report/report.md` for the full write-up,
`report/complexity_notes.md` for complexity derivations, and `results/experiments.csv`
for every measured data point.

## Environment

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt   # faiss-cpu, numpy, pandas, matplotlib
```

Datasets live in `dataset_generation/data/` (not committed; see `dataset_generation/`).
Ground truth is computed on demand into `ground_truth/` (see `scripts/bench_lib.py:ensure_ground_truth`).

## Reproduce the benchmark suite

```bash
python scripts/run_smoke.py              # smoke: all 5 algorithms, N=10K
python scripts/run_hyperparameter_sweep.py # hyperparameter sweep (~30 min)
python scripts/run_n_scaling.py          # N = 1K..510K
python scripts/run_dim_scaling.py        # d = 64..768
python scripts/run_pq_compression.py     # IVF-PQ compression trade-offs
python scripts/run_threads_batch.py      # threads x batch throughput
python scripts/run_robustness.py         # distribution robustness
python scripts/run_real_vs_generated.py  # MS MARCO vs synthetic
python scripts/run_full_sweep.py         # every dataset file (~2-4 h)
python scripts/run_k_sensitivity.py      # k in {1..100}
python scripts/run_ood_queries.py        # out-of-distribution queries

python scripts/analyze_equal_recall.py   # equal-recall table
python scripts/analyze_scaling_fits.py   # power-law fits
python scripts/analyze_tie_aware.py      # tie-aware recall on duplicates
python scripts/make_figures.py       # writes figures/*.png from results/experiments.csv
```