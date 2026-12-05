"""Equal-recall comparison table from hyperparameter sweep results.

For each algorithm, find the lowest-latency configuration reaching
Recall@10 >= 0.90 and >= 0.95. Writes results/equal_recall.csv."""
import os
import pandas as pd

CSV = os.path.join(os.path.dirname(__file__), "..", "results", "experiments.csv")
OUT = os.path.join(os.path.dirname(__file__), "..", "results", "equal_recall.csv")


def main():
    df = pd.read_csv(CSV)
    sweep = df[(df.experiment == "hyperparameter_sweep") & (df.status == "success")].copy()
    for c in ("recall", "latency_mean_us", "throughput_qps", "serialized_size_mib",
              "build_time_total_s"):
        sweep[c] = pd.to_numeric(sweep[c], errors="coerce")

    rows = []
    for algo, sub in sweep.groupby("algorithm"):
        for thr in (0.90, 0.95):
            ok = sub[sub.recall >= thr]
            if len(ok) == 0:
                rows.append({"algorithm": algo, "recall_target": thr,
                             "status": "not achieved"})
                continue
            best = ok.sort_values("latency_mean_us").iloc[0]
            rows.append({
                "algorithm": algo,
                "recall_target": thr,
                "status": "achieved",
                "recall": round(best.recall, 4),
                "latency_mean_us": best.latency_mean_us,
                "p95_us": best.latency_p95_us,
                "qps": best.throughput_qps,
                "build_time_total_s": best.build_time_total_s,
                "serialized_size_mib": best.serialized_size_mib,
                "params": best.algorithm_params,
            })
    out = pd.DataFrame(rows)
    out.to_csv(OUT, index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
