# Comparative Analysis of Approximate Nearest Neighbor Search Algorithms for RAG

**Course:** CS 5200 – Analysis of Algorithms  
**Team:** Nikunj Pradhan, Isaac Rosson, Lucius Garavaglia  
**Algorithms:** Exact kNN, HNSW, random-hyperplane LSH, IVF-Flat, IVF-PQ  
**Primary objective:** Compare exact and approximate cosine-neighbor retrieval using a reproducible, CPU-only benchmark. Quantify how recall, query latency, throughput, index build cost, memory, and scalability change with algorithm choice and hyperparameters.



##  Execute experiments in a controlled order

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