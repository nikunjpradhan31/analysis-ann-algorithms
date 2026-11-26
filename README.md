# Comparative Analysis of Approximate Nearest Neighbor Search Algorithms for RAG

**Course:** CS 5200 – Analysis of Algorithms  
**Team:** Nikunj Pradhan, Isaac Rosson, Lucius Garavaglia  
**Algorithms:** Exact kNN, HNSW, random-hyperplane LSH, IVF-Flat, IVF-PQ  
**Primary objective:** Compare exact and approximate cosine-neighbor retrieval using a reproducible, CPU-only benchmark. Quantify how recall, query latency, throughput, index build cost, memory, and scalability change with algorithm choice and hyperparameters.


## 0. Definition of success and important rules

The project is complete when it has:

- [ ] One reproducible real-document vector dataset and multiple controlled synthetic datasets.
- [ ] A common API for all five index configurations.
- [ ] Exact kNN ground truth and tests of retrieval correctness.
- [ ] Recall@10 versus latency and Recall@10 versus QPS Pareto plots from multiple parameter settings.
- [ ] Build-time and storage/RAM measurements.
- [ ] Controlled dataset-size, dimension, CPU-thread, and robustness experiments.
- [ ] Empirical scaling analysis compared with clearly qualified theoretical complexity.
- [ ] A final report and reproducible instructions for reproducing the main figures.

**Rules that apply to every experiment**

1. **Use cosine similarity consistently.** Store/query `float32` unit-normalized vectors. In FAISS, inner product (`METRIC_INNER_PRODUCT` / `IndexFlatIP`) then ranks by cosine similarity. For `IndexHNSWFlat`, specify inner-product metric explicitly; do not rely on its default metric.
2. **No query-data leakage.** Split documents into a database set and a distinct held-out query set before embedding, or otherwise guarantee query vectors are not contained verbatim in the database for the primary benchmark. Synthetic robustness experiments are an explicit exception.
3. **Freeze ground truth.** Use exact top-k IDs computed from the same vector database/query arrays, and reuse these across algorithms. Recompute ground truth when database size or dimension changes.
4. **CPU for ANN comparison.** Embedding generation may use a GPU, but record that separately; run the main ANN searches on CPU. Do not mix CPU and GPU numbers in a single Pareto frontier.
5. **Same hardware, threads, queries, and metric** for a given comparison. Record all settings with every result.
6. **Distinguish single-query latency from batch throughput.** Single-query latency times `search` with one query at a time. QPS measures completed queries per wall-clock second under a separately declared batch size and thread configuration.
7. **Never report invented numbers as measurements.** Tables in this plan are configuration choices and examples, not expected experimental results.
8. **Measure uncertainty.** Warm up, repeat timed experiments at least five times, report median across runs and variability; include p50/p95/p99 across individual queries where practical.
9. **Keep algorithm overhead visible.** For LSH include hashing, bucket lookup, candidate deduplication, reranking, and top-k selection in search latency. For all algorithms include the full user-facing `search` call.
10. **Avoid overselling complexity claims.** HNSW's near-logarithmic behavior is not an unconditional worst-case guarantee; IVF formulas assume reasonably balanced lists; LSH guarantees depend on its probability and probing assumptions.

---

## 1. Proposed repository and responsibilities

Create the following repository layout. Directories under `data/`, `results/`, and `figures/` hold generated artifacts and should not be committed if large.

```text
ann-rag-analysis/
├── READ.md                         # This plan
├── README.md                       # Brief project overview + quickstart (create later)
├── requirements.txt                # Pinned Python dependencies
├── .gitignore
├── configs/
│   ├── baseline.yaml               # Baseline workload and metric settings
│   ├── sweeps.yaml                 # Hyperparameter sweeps
│   └── scaling.yaml                # N, D, thread and batch experiments
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── prepare_documents.py    # Acquire, clean, split, sample text
│   │   ├── embed.py                # Encode + normalize + cache embeddings
│   │   └── synthetic.py            # Uniform, clustered, duplicates
│   ├── indexes/
│   │   ├── base.py                 # Shared build/search API
│   │   ├── flat.py                 # Exact FAISS IndexFlatIP
│   │   ├── hnsw.py                 # FAISS IndexHNSWFlat (IP metric)
│   │   ├── lsh.py                  # Custom random-hyperplane LSH
│   │   ├── ivf_flat.py             # FAISS IndexIVFFlat
│   │   ├── ivf_pq.py               # FAISS IndexIVFPQ
│   │   └── factory.py              # Instantiate by algorithm name
│   ├── bench/
│   │   ├── ground_truth.py         # Exact top-k IDs/scores
│   │   ├── metrics.py              # Recall, latency summary, QPS
│   │   ├── timing.py               # Warmup, repeated measurements
│   │   ├── memory.py               # Serialized bytes, isolated RSS
│   │   ├── hardware.py             # CPU, RAM, versions, threads
│   │   ├── runner.py               # End-to-end benchmark of a config
│   │   └── results.py              # Validated CSV/JSON row writing
│   └── analysis/
│       ├── pareto.py               # Nondominated frontier computation
│       ├── plots.py                # All main figures
│       └── scaling_fit.py          # Empirical log-log fit
├── scripts/
│   ├── 01_prepare_data.py
│   ├── 02_ground_truth.py
│   ├── 03_smoke_test.py
│   ├── 04_sweep.py
│   ├── 05_scale_n.py
│   ├── 06_scale_d.py
│   ├── 07_threads.py
│   ├── 08_robustness.py
│   └── 09_make_figures.py
├── tests/
│   ├── test_preprocessing.py
│   ├── test_indexes.py
│   ├── test_recall.py
│   ├── test_lsh.py
│   └── test_runner.py
├── data/                            # Cached source, embeddings and splits
├── results/
│   ├── raw/
│   ├── summary/
│   └── metadata/
├── figures/
└── report/
    ├── outline.md
    └── complexity_notes.md
```

**Suggested ownership (adjust to team availability):** Nikunj owns benchmark framework, exact kNN and IVF variants; Isaac owns HNSW, sweeps and Pareto analysis; Lucius owns custom LSH, synthetic distributions and robustness. **All three** review common API, test correctness, interpret results, and write the final report.

---

## 2. Phase A — Set up the project (Day 1)

### Step A1 — Create and initialize the repository

- [ ] Create a shared Git repository named `ann-rag-analysis`.
- [ ] Create the directory layout above; initialize Python packages with `__init__.py`.
- [ ] Add `.gitignore` entries for `.venv/`, `__pycache__/`, `data/`, `results/`, `figures/`, and temporary FAISS index files. Commit only small sample data if permitted.
- [ ] Agree on Python version (suggest Python 3.11) and branches/pull-request process.

**Done when:** All team members can clone the repo and run `python --version` in the same supported environment.

### Step A2 — Set up the Python environment

Install at least:

- `numpy`, `pandas`, `scipy`, `scikit-learn`, `matplotlib`
- `faiss-cpu`
- `sentence-transformers` (for real document embeddings)
- `datasets` (only if selected dataset requires it)
- `psutil`, `pyyaml`, `tqdm`, `pytest`

Suggested setup:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install numpy pandas scipy scikit-learn matplotlib faiss-cpu sentence-transformers datasets psutil pyyaml tqdm pytest
python -m pip freeze > requirements.txt
python -c "import faiss, numpy; print('FAISS import OK', faiss.__version__)"
```

- [ ] Confirm FAISS CPU imports on each machine.
- [ ] Record the exact package versions once the environment works.

**Done when:** The import command succeeds and `pytest` starts without import errors.

### Step A3 — Make run configuration explicit

Create `configs/baseline.yaml` containing:

```yaml
seed: 42
dataset: real_documents
n_database: 100000
n_queries: 1000
dim: 384
k: 10
metric: cosine
vectors_dtype: float32
cpu_threads: 1
warmup_queries: 100
repeats: 5
batch_size: 1
```

- [ ] Add a CLI option `--config` to every experiment script.
- [ ] Print the resolved config at the start of each run and save it with results.

**Done when:** One config file controls the common benchmark settings.

---

## 3. Phase B — Prepare and validate the data (Days 2–4)

### Step B1 — Choose the primary document dataset

- [ ] Choose one openly usable text corpus with at least **101,000 distinct documents** (100K database + 1K queries), or choose a smaller primary corpus and document the limitation.
- [ ] Record source URL, dataset version, license, download date, and text-field selection in `data/DATASET.md`.
- [ ] Remove empty texts and exact duplicates **before** splitting; select text of reasonable length to avoid excessive embedding truncation.
- [ ] Fix seed `42`, create a database split and a **non-overlapping** query split; save stable IDs and split files.

**Done when:** The database and query ID sets do not overlap, the counts are logged, and a rerun reproduces the split.

### Step B2 — Generate the real embeddings

- [ ] Use a single pretrained embedding model for both database and queries; suggested `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions).
- [ ] Cache model name, model revision if possible, tokenizer/truncation settings, batch size, and embedding device.
- [ ] Encode database/query texts once; convert to contiguous `np.float32` arrays and L2-normalize each nonzero vector.
- [ ] Save `database.npy`, `queries.npy`, and metadata beside them.

Suggested checks:

```python
assert database.dtype == np.float32
assert queries.dtype == np.float32
assert database.ndim == queries.ndim == 2
assert database.shape[1] == queries.shape[1] == 384
assert np.all(np.isfinite(database))
assert np.all(np.isfinite(queries))
assert np.allclose(np.linalg.norm(database, axis=1), 1.0, atol=1e-4)
```

- [ ] Decide how to handle zero vectors: reject, regenerate, or remove and log them; do not divide by zero during normalization.

**Done when:** The saved arrays load and pass shape, dtype, finiteness, and normalization checks.

### Step B3 — Create controlled synthetic datasets

Implement `src/data/synthetic.py`:

- [ ] **Uniform:** Random unit vectors (e.g., Gaussian coordinates normalized to length 1).
- [ ] **Clustered:** Choose unit centroids, add adjustable noise, renormalize, and record number of clusters/noise.
- [ ] **Near-duplicates:** Select source vectors, add small noise, and renormalize.
- [ ] **Exact duplicates:** Copy some database vectors; use separate tie-aware analysis for this case.
- [ ] For each synthetic dataset, generate queries with a documented process and fixed seed.

**Done when:** Each generator is deterministic under a fixed seed and tests verify its shape, norms, and expected distribution properties.

### Step B4 — Create dataset-size and dimension variants

- [ ] For **N-scaling**, use database prefixes/subsamples at `1K, 10K, 50K, 100K, 500K, 1M`, if available. Use the same held-out queries and regenerate exact ground truth for every N.
- [ ] For **D-scaling**, generate *synthetic* datasets at `d = 64, 128, 256, 384, 768` with `N=100K`. Avoid claiming slicing a pretrained embedding preserves its original semantic meaning.
- [ ] Cache each `(dataset, N, D, seed)` configuration with an explicit identifier or metadata hash.

**Done when:** Every planned experiment can load deterministic input arrays without recomputing embeddings.

---

## 4. Phase C — Define the common algorithm API (Day 4)

### Step C1 — Create `src/indexes/base.py`

All index wrappers must expose the same behavior, even though their underlying libraries differ:

```python
class SearchIndex:
    def train(self, database):
        """Optional training stage; no-op for algorithms not requiring training."""

    def add(self, database):
        """Insert database vectors with stable, zero-based IDs."""

    def search(self, queries, k):
        """Return (scores, ids), each with shape (Q, k)."""

    def set_search_params(self, params):
        """Change search-only parameters without rebuilding, where supported."""

    def serialize(self, path):
        """Save complete index and all metadata needed for reconstruction."""
```

- [ ] Make input contract explicit: `(N, D)` or `(Q, D)` `float32`, contiguous, finite, normalized arrays.
- [ ] Require returned IDs be unique valid database IDs, except padding such as `-1` when the index legitimately returns fewer than `k` neighbors.
- [ ] Keep a consistent ordering: highest cosine similarity first after any reranking.
- [ ] Wrap raw FAISS calls behind these classes. Custom LSH must obey the same contract.
- [ ] Implement `factory.py` to construct an algorithm from a name and parameter dictionary.

**Done when:** The benchmark runner can select an algorithm without algorithm-specific `if` statements inside metric code.

### Step C2 — Keep build and search settings separate

- [ ] **Build parameters** require rebuilding or retraining: HNSW `M` and `efConstruction`; IVF `nlist`; IVF-PQ subquantizers and bits; LSH hash functions/table count.
- [ ] **Search parameters** can usually be changed after building: HNSW `efSearch`; IVF `nprobe`; LSH candidate/probe limits if supported by the implementation.
- [ ] Persist build parameters and search parameters separately with every result.

**Done when:** Sweeps reuse one built index for multiple search-only settings.

---

## 5. Phase D — Implement all five search configurations (Days 5–9)

### Step D1 — Exact kNN (`src/indexes/flat.py`)

- [ ] Implement a FAISS `IndexFlatIP(d)` wrapper for normalized vectors.
- [ ] Add all database vectors; no training is required.
- [ ] Search `k=10`, returning exact neighbor IDs and scores.
- [ ] Compare a small sample to a NumPy matrix multiplication + sorted top-k reference implementation.
- [ ] Use it to generate baseline latency, memory, and ground truth.

**Done when:** A 1K-vector fixture yields the same top-k sets as the NumPy reference, allowing for similarity ties.

### Step D2 — HNSW (`src/indexes/hnsw.py`)

- [ ] Use `faiss.IndexHNSWFlat(d, M, faiss.METRIC_INNER_PRODUCT)` or an equivalent explicit inner-product constructor supported by your FAISS version.
- [ ] Set `efConstruction` before adding vectors.
- [ ] Set `efSearch` before each search sweep.
- [ ] Start with `M=16`, `efConstruction=200`, `efSearch=64`.
- [ ] Record HNSW vector and graph storage as part of total index size.

**Done when:** Queries return valid IDs and increasing `efSearch` generally increases or preserves measured recall (not necessarily monotonically for every individual query).

### Step D3 — Random-hyperplane LSH (`src/indexes/lsh.py`)

Implement a conventional **multi-table** LSH rather than a binary-code linear scan:

1. [ ] For each table, sample `b` random hyperplanes using a seeded RNG.
2. [ ] For each database vector, compute its sign-bit signature in every table.
3. [ ] Store `bucket_signature -> list of database IDs` for each table.
4. [ ] For each query, compute each table's signature and fetch matching buckets.
5. [ ] Optionally perform controlled multiprobe of nearby signatures; log exact probe policy.
6. [ ] Merge and deduplicate candidate IDs across tables.
7. [ ] If more than the candidate budget are found, use a **predeclared** deterministic selection strategy; do not rank all candidates and then pretend only the first `B` were evaluated.
8. [ ] Compute exact cosine similarities between the query and *all selected candidates*; return top-k.
9. [ ] Define how to handle fewer than `k` candidates: return padded IDs `-1`, or use a separately labeled fallback. **Do not silently switch to exact search**, which would invalidate the comparison.
10. [ ] Log number of buckets probed, unique candidates generated, and candidates actually scored.

Start with `b=12` bits/table, `L=8` tables, `candidate_budget=500`. Choose a consistent probe policy; zero additional probes is a valid first implementation.

**Done when:** Buckets are reproducible, candidate retrieval is correct on a toy fixture, and search returns valid neighbors or explicit padding without hidden full-database scanning.

### Step D4 — IVF-Flat (`src/indexes/ivf_flat.py`)

- [ ] Create an inner-product flat quantizer: `faiss.IndexFlatIP(d)`.
- [ ] Construct `faiss.IndexIVFFlat(quantizer, d, nlist, faiss.METRIC_INNER_PRODUCT)`.
- [ ] Train on a representative **database-only** subset, without using held-out query vectors.
- [ ] Add the database vectors after training.
- [ ] Sweep `nprobe` without rebuilding.
- [ ] Record cluster/list occupancy statistics; imbalanced lists alter scanned candidate counts.
- [ ] Start at `nlist=256`, `nprobe=8` for the 100K baseline. Reduce `nlist` for tiny datasets when training is insufficient.

**Done when:** The index is trained before insertion, answers queries correctly, and `nprobe=nlist` approaches exact ranking for IVF-Flat (subject to numerical ties).

### Step D5 — IVF-PQ (`src/indexes/ivf_pq.py`)

- [ ] Use an inner-product coarse quantizer and `faiss.IndexIVFPQ` with inner-product metric.
- [ ] Start with `nlist=256`, `nprobe=8`, `pq_m=32`, `nbits=8` for `d=384`.
- [ ] Confirm `d` is divisible by `pq_m` for all chosen dimension sweeps (or pick a compatible `pq_m`).
- [ ] Train on representative database-only samples; **ensure enough training vectors** for both coarse clustering and PQ codebooks. Skip invalid configurations with a logged reason rather than letting them silently fail.
- [ ] Add database vectors; run search; record recall and size.
- [ ] Compare storage against IVF-Flat: the raw `384 × 4 = 1,536` bytes/vector versus `32` PQ-code bytes plus approximately `8` bytes/vector for stored ID, before overhead and implementation-specific details.
- [ ] Keep PQ training and build time separate from search time.

**Done when:** IVF-PQ returns correctly shaped IDs, has finite similarities, and the measured serialized index size is reported alongside recall loss relative to IVF-Flat.

### Step D6 — Validate each algorithm before moving on

- [ ] Test all algorithms at N=1K and N=10K, k in `{1, 5, 10}`.
- [ ] Test one query and multiple queries (`Q=1`, `Q=20`).
- [ ] Test empty/invalid vectors as explicit errors; handle `k>N` consistently or reject it.
- [ ] Confirm every returned nonpadding ID belongs to the indexed set.
- [ ] Confirm result shapes and score ordering, where scores are comparable.
- [ ] Document all algorithm-specific assumptions and any libraries' unsupported parameter combinations.

**Done when:** `pytest -q` passes and all five algorithms complete an end-to-end smoke test.

---

## 6. Phase E — Implement correctness and benchmark utilities (Days 8–12)

### Step E1 — Ground truth (`src/bench/ground_truth.py`)

- [ ] Build exact kNN for the chosen database.
- [ ] Retrieve top-k ground-truth IDs/scores for all held-out queries.
- [ ] Save an artifact keyed by dataset, N, D, K, preprocessing version, and query split.
- [ ] Validate ground-truth IDs on a small brute-force NumPy test.
- [ ] For large exact searches, use blocks/batching to avoid storing an entire Q-by-N similarity matrix in RAM.

**Done when:** Any configuration with the same dataset specification loads the exact same ground-truth result.

### Step E2 — Recall (`src/bench/metrics.py`)

- [ ] Implement per-query `Recall@k = |predicted IDs ∩ exact IDs| / k`.
- [ ] Average across all queries; ignore padding IDs (`-1`) as incorrect neighbors.
- [ ] For duplicates/equal similarity at the k-th boundary, compute a tie-aware alternative or report tie-heavy sets separately.
- [ ] Add unit tests for perfect, partial, zero recall; wrong query count; invalid IDs; ties.

**Done when:** Synthetic unit tests return the expected fractions exactly (within floating-point tolerance).

### Step E3 — Single-query latency (`src/bench/timing.py`)

- [ ] Warm up with at least 100 untimed queries (or all queries if fewer than 100).
- [ ] Measure **one query per call** via `time.perf_counter_ns()`; time full `index.search(query[None, :], k)`.
- [ ] Repeat the timed pass at least five times; record every query latency, along with mean, p50, p95, p99 and median-of-run means.
- [ ] Use a single CPU search thread for the primary latency comparison.
- [ ] State whether any input conversion/normalization occurs inside the timed call; prefer pre-normalized contiguous input for all algorithms.

**Done when:** A baseline run produces a raw timing file and a summary file with repeat counts and percentile statistics.

### Step E4 — QPS / throughput (`src/bench/timing.py`)

- [ ] Implement a separate throughput test over many queries with declared batch size and thread count.
- [ ] Measure wall-clock time for all queries and compute `QPS = completed_queries / elapsed_seconds`.
- [ ] Repeat at least five times after warmup.
- [ ] Do not label average batch time/query as single-query latency.

**Done when:** Results contain QPS and its corresponding batch/thread settings, separately from latency measurements.

### Step E5 — Build timing (`src/bench/runner.py`)

- [ ] Time `train()`, `add()`, and overall build separately.
- [ ] For methods without training, write training time as zero or `not applicable` consistently.
- [ ] Include LSH random-hyperplane generation and hash-table population in index build time.
- [ ] Repeat builds when feasible; record index seed and any random training seed.

**Done when:** Every algorithm has a measured build cost with named subcomponents.

### Step E6 — Memory/storage (`src/bench/memory.py`)

- [ ] Measure serialized index bytes for all FAISS indexes and an equivalent *complete* serialized artifact for LSH (vectors + projection matrices + bucket structures + IDs/metadata).
- [ ] Measure process RSS **in isolated subprocesses** before and after constructing an index; record both baseline and post-build RSS, rather than treating noisy RSS differences as perfectly precise object size.
- [ ] Optionally record peak RSS during building; label it separately from resident index memory.
- [ ] Report bytes and MiB (`1 MiB = 1,048,576 bytes`); do not mix MB/MiB labels.

**Done when:** Each result contains serialized index size and an appropriately qualified RAM measurement.

### Step E7 — Hardware and results logging (`src/bench/hardware.py`, `results.py`)

- [ ] Log CPU model, physical/logical cores, RAM, operating system, Python/FAISS/NumPy versions.
- [ ] Log `OMP_NUM_THREADS`, `MKL_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, FAISS thread count, CPU affinity (if set).
- [ ] Log dataset/checksum, algorithm, build/search settings, seed, Q, N, D, k, run ID, elapsed/warmup settings.
- [ ] Save one JSON metadata file per run and append result summaries to CSV or Parquet with clear schema.
- [ ] Store failures/skipped configurations with a reason (e.g., insufficient IVF-PQ training examples).

**Done when:** Another teammate can tell exactly how a result was produced without reading console logs.

---

## 7. Phase F — Execute experiments in a controlled order (Weeks 3–5)

> **Do not execute the full Cartesian product of all parameters.** Start with a 10K smoke test; then tune at 100K; then carry only relevant Pareto-optimal or fixed-recall configurations into expensive scalability tests.

### Experiment F1 — Small smoke benchmark (all five algorithms)

**Configuration:** N=10K, d=384, Q=100, k=10, one search thread, five timing repeats.

- [ ] Build each index once.
- [ ] Run exact ground truth and validate ANN Recall@10 range `[0, 1]`.
- [ ] Record latency, build time, index bytes, and candidate count if available.
- [ ] Fix crashes, inconsistent metrics, or missing metadata before proceeding.

**Done when:** One CSV summary contains a valid row for every algorithm.

### Experiment F2 — Hyperparameter sensitivity (primary study)

**Configuration:** N=100K, d=384, Q=1K, k=10, one search thread.

| Algorithm | Build parameters to try | Search parameters to sweep |
|---|---|---|
| HNSW | `M ∈ {8,16,32}`, `efConstruction ∈ {100,200}` | `efSearch ∈ {16,32,64,128,256}` |
| LSH | `bits ∈ {8,12,16}`, `tables ∈ {4,8,16}` | `candidate_budget ∈ {100,500,2000}`; probe budget if implemented |
| IVF-Flat | `nlist ∈ {64,256,1024}` | `nprobe ∈ {1,4,8,16,32}` |
| IVF-PQ | `nlist ∈ {64,256,1024}`, `pq_m ∈ {16,32,48}`, `nbits ∈ {4,8}` | `nprobe ∈ {1,4,8,16,32}` |

- [ ] Validate that each chosen build configuration can train successfully at 100K.
- [ ] For IVF-PQ, begin with `nbits=8`, `pq_m=32` and only expand PQ compression settings once baseline curves work.
- [ ] Reuse built indexes for `efSearch`, `nprobe`, and other search-only sweeps.
- [ ] Save Recall@10, p50/p95, mean single-query latency, candidate counts (where available), build time, index bytes for each configuration.
- [ ] Compute the **Pareto frontier**: a point is dominated if another configuration has **at least as high recall and no higher latency**, with one strict improvement.
- [ ] Plot all points in light markers and highlight nondominated points for each algorithm. Also compute a **global** frontier across algorithms if useful.
- [ ] Repeat for Recall@10 vs QPS using a clearly stated batch/thread configuration.

**Done when:** Each ANN algorithm has a meaningful recall–latency sweep, not only one default point.

### Experiment F3 — Equal-recall comparison

- [ ] From F2, identify the lowest-latency measured configuration reaching Recall@10 thresholds `0.90` and `0.95` (if achieved).
- [ ] Compare latency, QPS, build time, and memory at those recall constraints.
- [ ] If an algorithm fails to achieve a threshold, mark it `not achieved`; do not extrapolate a result.

**Done when:** A comparison table answers “Which algorithm is most efficient at the same accuracy target?”

### Experiment F4 — Dataset-size scaling

**Sizes:** N=`1K, 10K, 50K, 100K, 500K, 1M`, fixed d=384, k=10, same query pool where feasible.

- [ ] Use a fixed algorithm configuration **or** a documented scaling policy, not silent per-N retuning.
- [ ] Use sensible/valid IVF cluster counts for small N; label deviations from fixed settings.
- [ ] Recompute exact ground truth for each database size.
- [ ] Measure build time, serialized size, recall, single-query latency, and throughput.
- [ ] Add a distinct “best configuration at fixed recall” analysis only if time permits.
- [ ] If 500K/1M exceeds RAM/time limits, stop at the largest reproducible N and explicitly record the limit.

**Done when:** Latency-vs-N, build-time-vs-N, and memory-vs-N plots exist with all successful algorithms.

### Experiment F5 — Dimensionality scaling

**Sizes:** N=100K, d=`64,128,256,384,768`, synthetic data only.

- [ ] Generate data independently for each d with fixed distribution parameters.
- [ ] Use dimension-compatible `pq_m` for IVF-PQ.
- [ ] Measure recall, latency, build time and storage for fixed documented parameter policies.
- [ ] Explain that changes reflect both arithmetic work and high-dimensional neighborhood geometry.

**Done when:** One plot and short analysis explain how D affects runtime and recall.

### Experiment F6 — IVF-PQ compression trade-offs

**Configuration:** N=100K, d=384, k=10.

- [ ] Compare IVF-Flat and IVF-PQ at the same `nlist` and `nprobe` first.
- [ ] Sweep `pq_m` and `nbits` where training data supports them.
- [ ] Report index bytes/vector, total serialized size, Recall@10, mean latency, and build time.
- [ ] Explain why theoretical code bytes do not equal whole-index memory.

**Done when:** At least one figure shows recall versus index size and discusses compression trade-offs.

### Experiment F7 — Threads and batch throughput

- [ ] Log actual CPU physical/logical core count, affinity, and thread environment.
- [ ] Measure single-query latency at **one** search thread.
- [ ] Measure QPS for threads `{1,2,4,8}` **up to the machine's available allocation** and batches `{1,16,64,256}`.
- [ ] Use exactly the same thread/batch settings for each algorithm; note custom LSH may need explicit parallel execution to use multiple cores.
- [ ] If algorithms differ in parallel support, document this as an implementation limitation rather than interpreting it as pure algorithm complexity.
- [ ] Plot QPS versus threads for chosen comparable-recall configurations.

**Done when:** The report clearly separates single-query latency from parallel/batched throughput.

### Experiment F8 — Robustness and ties

- [ ] Evaluate uniform, clustered, near-duplicate and duplicate datasets at N=10K or 100K.
- [ ] Use consistent parameters or predeclared tuning choices.
- [ ] Record recall, latency, and relevant work counters (LSH candidates, IVF scanned vectors, HNSW distance evaluations if instrumentable).
- [ ] In duplicate datasets, compare tie-aware neighbor quality and identify ambiguous exact top-k membership.

**Done when:** At least one table describes the impact of dataset distribution on each algorithm.

---

## 8. Phase G — Theoretical and empirical algorithm analysis (Weeks 4–6)

### Step G1 — Write careful complexity arguments

Create `report/complexity_notes.md` with derivations and clearly stated assumptions:

| Method | Simplified per-query work | Storage / build considerations |
|---|---|---|
| Exact kNN | `Θ(ND)` distance computation, plus top-k selection | `Θ(ND)` vector storage; inexpensive build |
| HNSW | Graph traversal is data/parameter-dependent; no unconditional `O(log N)` worst-case guarantee | Vector storage plus neighbor graph; construction requires many distance comparisons |
| LSH | Hashing `O(L b D)` plus bucket probes, deduplication and scoring `C` candidates (`O(CD)`) | Original vectors + hash projections + bucket assignments; depends on tables `L`, bits `b` |
| IVF-Flat | Approx. coarse scoring `O(nlist·D)` plus scoring `O(nprobe·N·D/nlist)` for balanced lists | Stores full vectors plus coarse centroids and IDs; requires clustering training |
| IVF-PQ | Approx. coarse scoring `O(nlist·D)` plus lookup-table construction and compressed-code scans | Compact PQ codes/IDs plus coarse centroids and codebooks; requires training |

- [ ] Distinguish distance-computation work from top-k selection, hashing, and bookkeeping.
- [ ] Specify all symbols and when formulas use expected balance/average behavior.
- [ ] Explain LSH random-hyperplane collision probability as a function of angle, if included in analysis.
- [ ] Explain IVF-PQ code size (e.g., `pq_m * nbits / 8` bytes per code, plus IDs and overhead).
- [ ] State that the project benchmarks a **retrieval stage** relevant to RAG, not end-to-end LLM answer quality or generation latency.

**Done when:** Complexity claims in the report can be traced to assumptions and implementation steps.

### Step G2 — Fit empirical scaling trends

- [ ] For a chosen fixed configuration, plot measured latency versus N on log-log axes.
- [ ] Optionally fit `T(N) ≈ aN^α` over the measured range using linear regression on `log N` and `log T`.
- [ ] Report `α`, the fit quality and its measurement range; **do not** treat the exponent as a formal Big-O proof.
- [ ] Explain disagreements with simple complexity models (memory hierarchy, implementation kernels, training, graph connectivity, cache effects, parallelism).

**Done when:** The analysis explicitly compares theoretical models with observed trends and limitations.

### Step G3 — Identify major practical trade-offs

Answer these questions with your measured evidence:

- [ ] At Recall@10 ≥ 0.90, which implementation has the lowest single-query latency?
- [ ] At Recall@10 ≥ 0.95, which implementation wins, if any reaches this level?
- [ ] Which index uses the least storage at comparable recall?
- [ ] Which implementation incurs the highest construction/training cost?
- [ ] How does N change latency and memory for each method?
- [ ] How do dataset clusters/duplicates affect performance?
- [ ] What can be attributed to algorithmic reduction in candidates versus compression or threading?

**Done when:** Each conclusion is linked to a figure/table rather than a general claim.

---

## 9. Phase H — Figures, report, and reproducibility (Week 6)

### Step H1 — Produce the core figures

Generate figures from **saved result files**, never by manually editing measurements:

- [ ] **Figure 1:** Recall@10 vs mean single-query latency; show per-algorithm Pareto frontiers.
- [ ] **Figure 2:** Recall@10 vs QPS at a declared batch/thread setting.
- [ ] **Figure 3:** N vs latency (log x-axis, and log y-axis where useful).
- [ ] **Figure 4:** N vs index build time.
- [ ] **Figure 5:** N vs serialized index storage.
- [ ] **Figure 6:** Recall@10 vs index size, emphasizing IVF-Flat/IVF-PQ.
- [ ] **Figure 7:** Throughput vs CPU thread count.
- [ ] **Optional:** D vs latency; robustness comparisons; LSH candidate counts.

Each chart must have units, dataset settings, CPU/threading details, and parameter policy in its caption or adjacent text.

**Done when:** `scripts/09_make_figures.py` regenerates all required figures from results alone.

### Step H2 — Write the final report

Suggested sections:

1. **Abstract:** Question, methods, datasets, main quantitative findings.
2. **Introduction:** Why ANN matters in RAG and what is being compared.
3. **Algorithms and complexity:** Exact kNN, HNSW, LSH, IVF-Flat, IVF-PQ; expected and worst-case qualifications.
4. **Experimental setup:** Dataset, embedding model, train/query split, hardware, CPU threads, exact ground truth, metrics.
5. **Results:** Parameter sensitivity, Pareto analysis, scaling, compression, threads, robustness.
6. **Discussion:** Why observed differences occur; effects of candidates, index structure, compression, cache/memory and parallelism.
7. **Limitations:** Dataset representativeness, vector dimensions, implementation differences, query metric, absence of RAG generation-quality measurements.
8. **Conclusion:** Conditions under which each algorithm is preferable.
9. **References:** Original algorithm papers and official library documentation.

- [ ] Include a concise table of final selected configurations and their parameters.
- [ ] Describe how many repetitions were run and how variability was reported.
- [ ] Acknowledge limits or missing large-N runs rather than extrapolating measurements.

**Done when:** The report's conclusions are supported by reproducible benchmark artifacts.

### Step H3 — Write public-facing quickstart (`README.md`)

Document commands implemented by the team, for example:

```bash
# After environment installation
python scripts/01_prepare_data.py --config configs/baseline.yaml
python scripts/02_ground_truth.py --config configs/baseline.yaml
pytest -q
python scripts/03_smoke_test.py --config configs/baseline.yaml
python scripts/04_sweep.py --config configs/sweeps.yaml
python scripts/05_scale_n.py --config configs/scaling.yaml
python scripts/06_scale_d.py --config configs/scaling.yaml
python scripts/07_threads.py --config configs/scaling.yaml
python scripts/08_robustness.py --config configs/scaling.yaml
python scripts/09_make_figures.py
```

- [ ] These commands are a **target interface**. Implement and verify each before advertising it as working.
- [ ] Explain data download/setup, storage needs, reproducibility seeds, and how to reproduce the smallest experiment quickly.
- [ ] Provide a results-schema description and information for regenerating figures.

**Done when:** A teammate can reproduce the 10K smoke test from a fresh clone with minimal guidance.

---

## 10. Suggested six-week schedule and milestones

| Week | Primary goal | Exit criterion |
|---|---|---|
| **1** | Repository, datasets, embeddings, ground truth, API | Saved clean arrays; exact search verified |
| **2** | Implement HNSW, LSH, IVF-Flat, IVF-PQ; tests | Five indexes pass smoke tests |
| **3** | 100K parameter sweeps and Pareto plots | Recall–latency frontier per algorithm |
| **4** | N/D scaling, IVF-PQ compression, complexity notes | Scaling and memory charts |
| **5** | Threading, batch QPS, robustness, repeated runs | Complete experimental results and metadata |
| **6** | Analyze, write, and reproduce final figures/report | Final report and runnable quickstart |

**Suggested checkpoints:** Short code review at the end of Weeks 1 and 2; frozen dataset and metric definitions before Week 3; frozen experimental schema before large runs; report outline drafted during Week 4.

---

## 11. If time or hardware is limited: minimum viable project

**Do these first, in this order:**

1. [ ] 10K-vector smoke run with all five methods and automated Recall@10.
2. [ ] 100K-vector real-embedding benchmark, with 1K held-out queries.
3. [ ] HNSW `efSearch`, IVF/IVF-PQ `nprobe`, and LSH candidate-budget sweeps (plus at least two build settings per approximate method).
4. [ ] Recall@10 versus single-query latency Pareto plot.
5. [ ] Recall@10 versus QPS plot for one documented batch/thread setting.
6. [ ] N-scaling through at least 100K.
7. [ ] IVF-Flat versus IVF-PQ storage/recall comparison.
8. [ ] Single-threaded latency, CPU/thread metadata and a limited `{1,2,4}`-thread QPS comparison.
9. [ ] Theoretical complexity explanations tied to measurements.

**Optional expansions:** N=500K/1M, D=768, more PQ settings, multiprobe LSH, p99 latency, extensive robustness, advanced instrumentation for HNSW distance evaluations.

---

## 12. Final acceptance checklist

### Code quality

- [ ] Common index API is documented and used by all five methods.
- [ ] All parameter configurations are externally defined, seeded and logged.
- [ ] `pytest` includes tests for exact correctness, score ordering, no leakage, recall formula, and LSH bucket/candidate logic.
- [ ] No experiment code contains unrecorded ad-hoc changes to dataset or threads.

### Experimental validity

- [ ] All vectors are normalized consistently; metric is declared.
- [ ] Exact ground truth matches the correct database/query configuration.
- [ ] Report distinguishes training, insertion, search and throughput costs.
- [ ] Latency and throughput tests use declared concurrency/thread settings.
- [ ] Memory numbers distinguish serialized storage from resident RAM.
- [ ] Hyperparameter sweeps cover different recall levels; Pareto curves are computed correctly.
- [ ] Duplicate-vector ties and skipped configurations are documented.

### Deliverables

- [ ] Reproducible code, dependency versions and configs.
- [ ] Raw measurements and summary outputs with hardware metadata.
- [ ] At least five core figures: recall–latency, recall–QPS, latency–N, memory–N, IVF-PQ memory–recall.
- [ ] A complexity table with explicit assumptions and comparison to empirical results.
- [ ] Final report and presentation with evidence-backed conclusions.

---

## 13. Start here: exact next ten actions

1. [ ] Create the shared Git repository and folder layout.
2. [ ] Install/pin dependencies and verify `faiss-cpu` imports.
3. [ ] Agree on one publicly accessible document dataset and record its version/license.
4. [ ] Build reproducible held-out database/query splits.
5. [ ] Generate and normalize 384-dimensional embeddings and cache them.
6. [ ] Implement the exact `IndexFlatIP` baseline and save top-10 ground truth.
7. [ ] Implement and test the common `SearchIndex` wrapper interface.
8. [ ] Add recall, timing, build-time, serialized-size and hardware logging utilities.
9. [ ] Implement HNSW, LSH, IVF-Flat and IVF-PQ with small fixtures and tests.
10. [ ] Run a 10K smoke benchmark and inspect results before launching sweeps.

**First milestone:** A fully reproducible 10K-vector benchmark that compares all five methods, uses the same query split and exact ground truth, and saves a complete CSV plus run metadata. Everything else builds on this milestone.
