# Comparative Analysis of Approximate Nearest Neighbor Search Algorithms for RAG

**Course:** CS 5200 – Analysis of Algorithms  
**Team:** Nikunj Pradhan, Isaac Rosson, Lucius Garavaglia  
**Algorithms:** Exact kNN, HNSW, random-hyperplane LSH, IVF-Flat, IVF-PQ  
**Primary objective:** Compare exact and approximate cosine-neighbor retrieval using a reproducible, CPU-only benchmark. Quantify how recall, query latency, throughput, index build cost, memory, and scalability change with algorithm choice and hyperparameters.



##  Execute experiments in a controlled order

### Experiment F1 — Small smoke benchmark (all five algorithms) — DONE

Ran on `vectors_n11000_vt1_dt1_d768` (N=10000 after 1000-query holdout, d=768, Q=1000, k=10, 1 thread, 5 timing runs). All five algorithms ran clean; recall in [0,1]; results in `results/experiments.csv` (experiment=F1).

- [x] Build each index once.
- [x] Run exact ground truth and validate ANN Recall@10 range `[0, 1]`.
- [x] Record latency, build time, index bytes, and candidate count if available.
- [x] Fix crashes, inconsistent metrics, or missing metadata before proceeding.

**Done when:** One CSV summary contains a valid row for every algorithm.

### Experiment F2 — Hyperparameter sensitivity (primary study) — DONE

**Configuration:** N=100K, d=768, Q=1K, k=25, one search thread.

| Algorithm | Build parameters to try | Search parameters to sweep |
|---|---|---|
| HNSW | `M ∈ {8,16,32}`, `efConstruction ∈ {100,200}` | `efSearch ∈ {16,32,64,128,256}` |
| LSH | `bits ∈ {8,12,16}`, `tables ∈ {4,8,16}` | `candidate_budget ∈ {100,500,2000}`; probe budget if implemented |
| IVF-Flat | `nlist ∈ {64,256,1024}` | `nprobe ∈ {1,4,8,16,32}` |
| IVF-PQ | `nlist ∈ {64,256,1024}`, `pq_m ∈ {16,32,48}`, `nbits ∈ {4,8}` | `nprobe ∈ {1,4,8,16,32}` |

- [x] Validate that each chosen build configuration can train successfully at 100K.
- [x] For IVF-PQ, begin with `nbits=8`, `pq_m=32` and only expand PQ compression settings once baseline curves work.
- [x] Reuse built indexes for `efSearch`, `nprobe`, and other search-only sweeps.
- [x] Save Recall@10, p50/p95, mean single-query latency, candidate counts (where available), build time, index bytes for each configuration (experiment=F2, 133 rows).
- [x] Compute the **Pareto frontier**: a point is dominated if another configuration has **at least as high recall and no higher latency**, with one strict improvement (see scripts/make_figures.py, fig1).
- [x] Plot all points in light markers and highlight nondominated points for each algorithm. Also compute a **global** frontier across algorithms if useful.
- [x] Repeat for Recall@10 vs QPS using a clearly stated batch/thread configuration.

**Done when:** Each ANN algorithm has a meaningful recall–latency sweep, not only one default point.

### Experiment F3 — Equal-recall comparison — DONE

- [x] From F2, identify the lowest-latency measured configuration reaching Recall@10 thresholds `0.90` and `0.95` (if achieved) — see `results/f3_equal_recall.csv`.
- [x] Compare latency, QPS, build time, and memory at those recall constraints.
- [x] If an algorithm fails to achieve a threshold, mark it `not achieved`; do not extrapolate a result.

**Done when:** A comparison table answers “Which algorithm is most efficient at the same accuracy target?”

### Experiment F4 — Dataset-size scaling — DONE (N=1.1K/11K/110K/510K, vt=1 dt=1 d=768)

**Sizes:** N=`1K, 10K, 50K, 100K, 500K`, fixed d=768, k=10, same query pool where feasible.

- [x] Use a fixed algorithm configuration **or** a documented scaling policy, not silent per-N retuning (fixed config; IVF nlist reduced to 16/64 for N<=20K, flagged per-row).
- [x] Use sensible/valid IVF cluster counts for small N; label deviations from fixed settings.
- [x] Recompute exact ground truth for each database size.
- [x] Measure build time, serialized size, recall, single-query latency, and throughput.
- [ ] Add a distinct “best configuration at fixed recall” analysis only if time permits.
- [x] If 500K/1M exceeds RAM/time limits, stop at the largest reproducible N and explicitly record the limit. (510K completed; ~1.5 GB peak vectors per file, no failures.)

**Done when:** Latency-vs-N, build-time-vs-N, and memory-vs-N plots exist with all successful algorithms.

### Experiment F5 — Dimensionality scaling — DONE (d=64..768, N=110K)

**Sizes:** N=100K, d=`64,128,256,384,768`, synthetic data only.

- [x] Generate data independently for each d with fixed distribution parameters (same vt=1/dt=1 generator, d in {64,128,256,384,768}).
- [x] Use dimension-compatible `pq_m` for IVF-PQ (m=32 for all d, divides all tested dims).
- [x] Measure recall, latency, build time and storage for fixed documented parameter policies.
- [x] Explain that changes reflect both arithmetic work and high-dimensional neighborhood geometry (see fig8 and analysis notes).

**Done when:** One plot and short analysis explain how D affects runtime and recall.

### Experiment F6 — IVF-PQ compression trade-offs — DONE

**Configuration:** N=100K, d=768, k=10.

- [x] Compare IVF-Flat and IVF-PQ at the same `nlist` and `nprobe` first.
- [x] Sweep `pq_m` and `nbits` where training data supports them.
- [x] Report index bytes/vector, total serialized size, Recall@10, mean latency, and build time.
- [x] Explain why theoretical code bytes do not equal whole-index memory (see report notes; serialized_size_mib recorded for every IVFPQ run).

**Done when:** At least one figure shows recall versus index size and discusses compression trade-offs.

### Experiment F7 — Threads and batch throughput — DONE

- [x] Log actual CPU physical/logical core count, affinity, and thread environment.
- [x] Measure single-query latency at **one** search thread.
- [x] Measure QPS for threads `{1,2,4,8}` **up to the machine's available allocation** and batches `{1,16,64,256}`.
- [x] Use exactly the same thread/batch settings for each algorithm; note custom LSH may need explicit parallel execution to use multiple cores (custom LSH is single-threaded; rows tagged in `notes`).
- [x] If algorithms differ in parallel support, document this as an implementation limitation rather than interpreting it as pure algorithm complexity.
- [x] Plot QPS versus threads for chosen comparable-recall configurations.

**Done when:** The report clearly separates single-query latency from parallel/batched throughput.

### Experiment F8 — Robustness and ties — DONE

- [x] Evaluate uniform, clustered, near-duplicate and duplicate datasets at N=10K or 100K (N≈11K, d=768, vt/dt grid; two dt=3 files contain only 1048 rows in the generator, Q reduced to 100 for them).
- [x] Use consistent parameters or predeclared tuning choices.
- [x] Record recall, latency, and relevant work counters (LSH candidate counts recorded; IVF/HNSW internals not instrumented).
- [x] In duplicate datasets, compare tie-aware neighbor quality and identify ambiguous exact top-k membership (`results/f8_tie_analysis.csv`; on this data boundary ties never changed measured recall).

**Done when:** At least one table describes the impact of dataset distribution on each algorithm.

### Experiment F9 — Real document embeddings vs generated vectors — DONE

**Goal:** Measure whether ANN behavior on real document embeddings (BEIR MS MARCO + Qwen3) matches behavior on synthetic generated vectors, controlling for N, D, and distribution where possible.

**Data:**
- Real: `dataset_generation/data/msmarco_sample_*_dim_*_qwen3_embedding.txt` (N ∈ {1.1K, 11K, 110K}, D ∈ {64, 384, 768})
- Generated: `dataset_generation/data/vectors_n*_vt*_dt*_d*.txt` (N ∈ {1.1K, 11K, 110K}, D ∈ {64,128,256,384,768}, VT ∈ {0,1,2}, DT ∈ {0,1,2,3})

- [x] Pick matching N and D pairs between real and generated sets where available (N=1100/11000/110000; d=64/384/768; plus generated vt0/vt1 matched sets).
- [x] For each matched pair, run FlatIP, HNSW, LSH, IVF-Flat, IVF-PQ at documented baseline parameters.
- [x] Use the same query pool (first Q vectors held out from each dataset) and recompute exact ground truth per dataset.
- [x] Compare Recall@10, latency, build time, index size, and memory between real and generated at identical N, D, k.
- [x] Also compare real embeddings across the available dimensions (64, 384, 768) to observe real-data dimensionality scaling.
- [x] Report whether synthetic vectors over- or under-estimate recall/latency relative to real embeddings for each algorithm.

**Done when:** A table and figure compare real vs generated embeddings across matched (N, D) pairs for all five algorithms.

### Experiment F10 — Full available data sweep — DONE

**Goal:** Run every algorithm on every available dataset file to exhaust the data on hand.

- [x] Enumerate all dataset files: `msmarco_sample_*` (real) and `vectors_*` (generated) in `dataset_generation/data/`.
- [x] For each file, run FlatIP and one representative ANN configuration (documented baseline) at N=full file size, D=file dimension, k=10. Baseline = random-hyperplane LSH (bits=12, tables=8, candidate_budget=500).
- [x] Recompute exact ground truth per dataset file where not already present in `ground_truth/`.
- [x] Record recall, latency, build time, index bytes, memory per file.
- [x] Skip files that exceed RAM/time limits and record the limit. (Only two zero-byte msmarco files were skipped: msmarco_sample_11000_dim_64_qwen3_embedding.txt, msmarco_sample_1100_dim_768_qwen3_embedding.txt; everything else completed.)

**Done when:** A summary CSV contains at least one valid result row per available dataset file.

### Experiment F11 — k-sensitivity — DONE

**Goal:** Measure how Recall@k and latency change as k varies, at fixed N and D. Most other sweeps fix k=10.

**Configuration:** N=100K, D=768, Q=1K, k ∈ {1, 5, 10, 25, 50, 100}, one search thread.

- [x] Run FlatIP, HNSW, LSH, IVF-Flat, IVF-PQ at documented baseline parameters for each k.
- [x] Use a single fixed query pool and recompute exact ground truth per k.
- [x] Record Recall@k, mean latency, build time, index size, memory per k.
- [x] Plot Recall@k vs k and latency vs k per algorithm; note whether recall plateaus and whether latency grows monotonically.

**Done when:** A figure and table show recall and latency as functions of k for all five algorithms.

### Experiment F12 — Out-of-distribution queries — DONE

**Goal:** Measure ANN robustness when the query distribution differs from the database distribution.

**Configuration:** N=100K, D=768, k=10, one search thread.

- [x] Build each index on one database distribution (e.g., clustered vectors, `vt=1`) and query with a different distribution (e.g., uniform vectors, `vt=0`) — both directions run (dt=1 variants).
- [x] Also test the reverse (uniform DB, clustered queries) and real-vs-synthetic cross pairs (real DB, generated queries; generated DB, real queries).
- [x] Use consistent baseline parameters per algorithm; recompute exact ground truth per DB/query pair.
- [x] Compare Recall@10 and latency against the in-distribution baseline (same distribution for DB and queries).
- [x] Report which algorithms degrade most under distribution shift.

**Done when:** A table compares in-distribution vs out-of-distribution recall/latency per algorithm per distribution pair.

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

### Step H1 — Produce the core figures — DONE (scripts/make_figures.py)

Generate figures from **saved result files**, never by manually editing measurements:

- [x] **Figure 1:** Recall@10 vs mean single-query latency; show per-algorithm Pareto frontiers.
- [x] **Figure 2:** Recall@10 vs QPS at a declared batch/thread setting.
- [x] **Figure 3:** N vs latency (log x-axis, and log y-axis where useful).
- [x] **Figure 4:** N vs index build time.
- [x] **Figure 5:** N vs serialized index storage.
- [x] **Figure 6:** Recall@10 vs index size, emphasizing IVF-Flat/IVF-PQ.
- [x] **Figure 7:** Throughput vs CPU thread count.
- [x] **Optional:** D vs latency; robustness comparisons; LSH candidate counts (fig8, fig9, LSH candidate counts in CSV).

Each chart must have units, dataset settings, CPU/threading details, and parameter policy in its caption or adjacent text.

**Done when:** `scripts/09_make_figures.py` regenerates all required figures from results alone.

### Step H2 — Write public-facing quickstart (`README.md`)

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