"""Fit power laws T(N) ~ a * N^alpha on n_scaling data (log-log regression).

Reports alpha, intercept (a), and R^2 for latency and build time per algorithm.
Caveat: 4 points, algorithmic/regime changes (cache effects, IVF list lengths,
HNSW ef fixed) make alpha descriptive, not a worst-case bound.
"""
import os
import numpy as np
import pandas as pd

CSV = os.path.join(os.path.dirname(__file__), "..", "results", "experiments.csv")
OUT = os.path.join(os.path.dirname(__file__), "..", "results", "scaling_fits.csv")

df = pd.read_csv(CSV)
f4 = df[df.experiment == "n_scaling"]

rows = []
for algo, sub in f4.groupby("algorithm"):
    sub = sub.sort_values("N")
    for metric in ("latency_mean_us", "build_time_total_s", "serialized_size_mib"):
        x = np.log10(sub.N.values.astype(float))
        y = np.log10(sub[metric].values.astype(float))
        alpha, log_a = np.polyfit(x, y, 1)
        yhat = alpha * x + log_a
        ss_res = ((y - yhat) ** 2).sum()
        ss_tot = ((y - y.mean()) ** 2).sum()
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")
        rows.append({
            "algorithm": algo,
            "metric": metric,
            "alpha": round(alpha, 3),
            "a": round(10 ** log_a, 6),
            "r2": round(r2, 4),
            "n_points": len(sub),
            "n_range": f"{sub.N.min()}..{sub.N.max()}",
        })

out = pd.DataFrame(rows)
out.to_csv(OUT, index=False)
print(out.to_string(index=False))
