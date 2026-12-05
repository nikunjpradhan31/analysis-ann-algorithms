"""Generate all figures from results/experiments.csv into figures/."""
import json
import os
import platform

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import numpy as np
import pandas as pd

HERE = os.path.dirname(__file__)
CSV = os.path.join(HERE, "..", "results", "experiments.csv")
FIGDIR = os.path.join(HERE, "..", "figures")
os.makedirs(FIGDIR, exist_ok=True)

ALGO_STYLE = {
    "FlatIP": ("#555555", "s"),
    "HNSW": ("#1f77b4", "o"),
    "LSH": ("#ff7f0e", "^"),
    "IVFFlat": ("#2ca02c", "D"),
    "IVFPQ": ("#d62728", "v"),
}

try:
    with open("/proc/cpuinfo") as f:
        cpu = next(l.split(":")[1].strip() for l in f if l.startswith("model name"))
except Exception:
    cpu = platform.processor() or "unknown CPU"

def load():
    df = pd.read_csv(CSV)
    for c in ["recall", "recall_at_1", "recall_at_100", "latency_mean_us",
              "latency_p95_us", "throughput_qps", "serialized_size_mib",
              "build_time_total_s", "N", "D", "k", "threads", "batch_size"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def savefig(fig, name):
    path = os.path.join(FIGDIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("wrote", path)


def frontier(points):
    """Pareto frontier: minimize x, maximize y. Returns sorted list of idx."""
    order = sorted(range(len(points)), key=lambda i: (points[i][0], -points[i][1]))
    best_y = -np.inf
    keep = []
    for i in order:
        if points[i][1] > best_y:
            keep.append(i)
            best_y = points[i][1]
    return keep


def fig_recall_latency(df):
    sw = df[(df.experiment == "hyperparameter_sweep") & (df.status == "success")]
    if sw.empty:
        return
    fig, ax = plt.subplots(figsize=(9, 6))
    allpts = []
    for algo, sub in sw.groupby("algorithm"):
        color, marker = ALGO_STYLE.get(algo, ("black", "o"))
        ax.scatter(sub.latency_mean_us, sub.recall, c=color, marker=marker,
                   s=22, alpha=0.35, label=f"{algo} (all configs)")
        pts = list(zip(sub.latency_mean_us, sub.recall))
        sc = sub.reset_index()
        keep = frontier(pts)
        fr = sc.iloc[sorted(keep, key=lambda i: pts[i][0])]
        ax.plot(fr.latency_mean_us, fr.recall, color=color, marker=marker,
                linewidth=1.8, label=f"{algo} Pareto")
        allpts += list(zip(fr.latency_mean_us, fr.recall))
    keep = frontier(allpts)
    fx = sorted([allpts[i] for i in keep])
    if fx:
        ax.plot([p[0] for p in fx], [p[1] for p in fx], "k--", lw=1.2, alpha=0.6,
                label="global frontier")
    ax.set_xscale("log")
    ax.set_xlabel("Mean single-query latency (µs, log scale)")
    ax.set_ylabel("Recall@10")
    ax.set_title("Recall@10 vs latency — hyperparameter sweep\n"
                 "N=109000 (vt1/dt1, d=768), k=10, Q=1000, 1 thread, CPU: " + cpu)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    savefig(fig, "fig1_recall_vs_latency.png")


def fig_recall_qps(df):
    sw = df[(df.experiment == "hyperparameter_sweep") & (df.status == "success")]
    if sw.empty:
        return
    fig, ax = plt.subplots(figsize=(9, 6))
    for algo, sub in sw.groupby("algorithm"):
        color, marker = ALGO_STYLE.get(algo, ("black", "o"))
        ax.scatter(sub.throughput_qps, sub.recall, c=color, marker=marker,
                   s=22, alpha=0.5, label=algo)
    ax.set_xscale("log")
    ax.set_xlabel("Throughput (queries/s, single-thread, log scale)")
    ax.set_ylabel("Recall@10")
    ax.set_title("Recall@10 vs QPS — hyperparameter sweep (k=10, Q=1000, 1 thread, N=109000)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    savefig(fig, "fig2_recall_vs_qps.png")


def _f4(df):
    return df[(df.experiment == "n_scaling") & (df.status == "success")]


def fig_scaling(df):
    f4 = _f4(df)
    if f4.empty:
        return
    for ycol, ylabel, fname, logy in [
        ("latency_mean_us", "Mean single-query latency (µs)", "fig3_n_vs_latency.png", True),
        ("build_time_total_s", "Index build time (s)", "fig4_n_vs_build.png", True),
        ("serialized_size_mib", "Serialized index size (MiB)", "fig5_n_vs_size.png", False),
    ]:
        fig, ax = plt.subplots(figsize=(8, 5))
        for algo, sub in f4.groupby("algorithm"):
            sub = sub.sort_values("N")
            color, marker = ALGO_STYLE.get(algo, ("black", "o"))
            ax.plot(sub.N, sub[ycol], marker=marker, color=color, label=algo)
        ax.set_xscale("log")
        if logy:
            ax.set_yscale("log")
        ax.set_xlabel("Dataset size N (vectors, log scale)")
        ax.set_ylabel(ylabel)
        ax.set_title("Scaling with N — vt=1, dt=1, d=768, k=10, Q=1000")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend()
        savefig(fig, fname)


def fig_recall_vs_size(df):
    ivf = df[(df.experiment.isin(["hyperparameter_sweep", "pq_compression"])) &
             (df.algorithm.isin(["IVFFlat", "IVFPQ", "FlatIP"])) &
             (df.status == "success")]
    if ivf.empty:
        return
    fig, ax = plt.subplots(figsize=(8, 5))
    for algo, sub in ivf.groupby("algorithm"):
        color, marker = ALGO_STYLE.get(algo, ("black", "o"))
        ax.scatter(sub.serialized_size_mib, sub.recall, c=color, marker=marker,
                   s=30, alpha=0.7, label=algo)
    ax.set_xscale("log")
    ax.set_xlabel("Serialized index size (MiB, log scale)")
    ax.set_ylabel("Recall@10")
    ax.set_title("Recall vs index size — IVF-Flat vs IVF-PQ (N=109000, d=768)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    savefig(fig, "fig6_recall_vs_size.png")


def fig_threads(df):
    f7 = df[df.experiment == "threads_batch"]
    if f7.empty:
        return
    batches = sorted(f7.batch_size.dropna().unique())
    fig, axes = plt.subplots(1, len(batches), figsize=(4 * len(batches), 4.5),
                             sharey=False)
    if len(batches) == 1:
        axes = [axes]
    for ax, b in zip(axes, batches):
        sub = f7[f7.batch_size == b]
        for algo, suba in sub.groupby("algorithm"):
            suba = suba.sort_values("threads")
            color, marker = ALGO_STYLE.get(algo, ("black", "o"))
            ax.plot(suba.threads, suba.throughput_qps, marker=marker,
                    color=color, label=algo)
        ax.set_xlabel("Search threads")
        if ax is axes[0]:
            ax.set_ylabel("Throughput (queries/s)")
        else:
            ax.set_ylabel("")
        ax.set_title(f"batch={int(b)}")
        ax.set_xticks([1, 2, 4, 8])
        ax.set_xscale("log", base=2)
        ax.grid(True, which="both", alpha=0.3)
    axes[-1].legend(fontsize=8)
    fig.suptitle("Throughput vs threads (N=109000, d=768, k=10, FAISS OMP threads)")
    savefig(fig, "fig7_qps_vs_threads.png")


def fig_dim(df):
    f5 = df[(df.experiment == "dim_scaling") & (df.status == "success")]
    if f5.empty:
        return
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    for algo, sub in f5.groupby("algorithm"):
        sub = sub.sort_values("D")
        color, marker = ALGO_STYLE.get(algo, ("black", "o"))
        ax1.plot(sub.D, sub.latency_mean_us, marker=marker, color=color, label=algo)
        ax2.plot(sub.D, sub.recall, marker=marker, color=color, label=algo)
    ax1.set_yscale("log")
    ax1.set_xlabel("Dimension d")
    ax1.set_ylabel("Mean latency (µs, log)")
    ax1.set_title("Latency vs d")
    ax1.grid(True, which="both", alpha=0.3)
    ax1.legend()
    ax2.set_xlabel("Dimension d")
    ax2.set_ylabel("Recall@10")
    ax2.set_title("Recall@10 vs d")
    ax2.grid(True, alpha=0.3)
    fig.suptitle("Dimensionality scaling (N≈110000, vt=1, dt=1, k=10)")
    savefig(fig, "fig8_dim_scaling.png")


def fig_robustness(df):
    f8 = df[(df.experiment == "robustness") & (df.status == "success")]
    if f8.empty:
        return
    f8 = f8.copy()
    f8["vt"] = f8.notes.str.extract(r"vt=(\d)").astype(int)
    f8["dt"] = f8.notes.str.extract(r"dt=(\d)").astype(int)
    algos = list(ALGO_STYLE)
    fig, axes = plt.subplots(1, len(algos), figsize=(4 * len(algos), 3.6),
                             sharex=True, sharey=True)
    vmin, vmax = 0.0, 1.0
    for ax, algo in zip(axes, algos):
        mat = np.full((3, 4), np.nan)
        for _, r in f8[f8.algorithm == algo].iterrows():
            mat[int(r.vt), int(r["dt"])] = r.recall
        im = ax.imshow(mat, aspect="auto", vmin=vmin, vmax=vmax, cmap="viridis")
        ax.set_title(algo, fontsize=10)
        ax.set_xticks(range(4)); ax.set_xticklabels([f"dt{i}" for i in range(4)])
        ax.set_yticks(range(3)); ax.set_yticklabels(["vt0(normal)", "vt1(cluster)", "vt2(mixed)"])
        for i in range(3):
            for j in range(4):
                if not np.isnan(mat[i, j]):
                    ax.text(j, i, f"{mat[i,j]:.2f}", ha="center", va="center",
                            color="w" if mat[i, j] < 0.7 else "k", fontsize=8)
                else:
                    ax.text(j, i, "n/a", ha="center", va="center", color="gray", fontsize=8)
    fig.suptitle("Recall@10 by data distribution (N≈10000, d=768, k=10)")
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.8, label="Recall@10")
    savefig(fig, "fig9_robustness.png")


def fig_k(df):
    f11 = df[(df.experiment == "k_sensitivity") & (df.status == "success")]
    if f11.empty:
        return
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    for algo, sub in f11.groupby("algorithm"):
        sub = sub.sort_values("k")
        color, marker = ALGO_STYLE.get(algo, ("black", "o"))
        ax1.plot(sub.k, sub.recall, marker=marker, color=color, label=algo)
        ax2.plot(sub.k, sub.latency_mean_us, marker=marker, color=color, label=algo)
    for ax in (ax1, ax2):
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 5, 10, 25, 50, 100])
        ax.set_xticklabels([1, 5, 10, 25, 50, 100])
        ax.grid(True, which="both", alpha=0.3)
        ax.legend()
    ax1.set_xlabel("k"); ax1.set_ylabel("Recall@k"); ax1.set_title("Recall@k vs k")
    ax2.set_xlabel("k"); ax2.set_ylabel("Mean latency (µs)"); ax2.set_title("Latency vs k")
    fig.suptitle("k-sensitivity (N=109000, d=768, vt1/dt1, single thread)")
    savefig(fig, "fig10_k_sensitivity.png")


def fig_real_vs_gen(df):
    f9 = df[(df.experiment == "real_vs_generated") & (df.status == "success")].copy()
    if f9.empty:
        return
    f9["family"] = np.where(f9.notes.str.startswith("real"), "real",
                            np.where(f9.notes.str.contains("vt0"), "gen_vt0", "gen_vt1"))
    # build matched-pair table keyed by (round(N,-2), D): real vs gen_vt0 / gen_vt1
    pairs = []
    for (N, D), sub in f9.groupby(["N", "D"]):
        real = sub[sub.family == "real"]
        for fam in ("gen_vt0", "gen_vt1"):
            gen = sub[sub.family == fam]
            if len(real) and len(gen):
                pairs.append((N, D, fam, real, gen))
    if not pairs:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), sharey=True)
    for ax, gen_fam in zip(axes, ("gen_vt0", "gen_vt1")):
        for algo, marker in (("FlatIP", "s"), ("HNSW", "o"), ("LSH", "^"),
                             ("IVFFlat", "D"), ("IVFPQ", "v")):
            for (N, D, fam, real, gen) in pairs:
                if fam != gen_fam:
                    continue
                r = real[real.algorithm == algo].recall
                g = gen[gen.algorithm == algo].recall
                if len(r) and len(g):
                    color = ALGO_STYLE[algo][0]
                    ax.scatter(g.iloc[0], r.iloc[0], marker=marker, c=color,
                               s=60, alpha=0.85)
    lims = [0, 1.05]
    for ax, title in zip(axes, ("generated: uniform normal (vt0)",
                                "generated: clustered (vt1)")):
        ax.plot(lims, lims, "k--", alpha=0.5, lw=1)
        ax.set_xlabel("Recall@10 on generated data")
        ax.set_ylabel("Recall@10 on real MS MARCO embeddings")
        ax.set_title(title, fontsize=10)
        ax.set_xlim(lims); ax.set_ylim(lims)
        ax.grid(True, alpha=0.3)
    handles = [mlines.Line2D([], [], marker=m, color="w", markerfacecolor=ALGO_STYLE[a][0],
                             markersize=9, label=a)
               for a, m in (("FlatIP", "s"), ("HNSW", "o"), ("LSH", "^"),
                            ("IVFFlat", "D"), ("IVFPQ", "v"))]
    axes[1].legend(handles=handles, loc="lower right")
    fig.suptitle("Real vs generated embeddings (matched N and D; one point per matched pair)")
    savefig(fig, "fig11_real_vs_generated.png")


def fig_ood(df):
    f12 = df[(df.experiment == "ood_queries") & (df.status == "success")]
    if f12.empty:
        return
    fig, ax = plt.subplots(figsize=(10, 5))
    pairs = list(f12.notes.str.extract(r"pair=(\w+)")[0].unique())
    algos = list(ALGO_STYLE)
    width = 0.8 / len(algos)
    for i, algo in enumerate(algos):
        vals = []
        for p in pairs:
            sub = f12[(f12.notes.str.contains(f"pair={p}")) & (f12.algorithm == algo)]
            vals.append(sub.recall.mean() if len(sub) else np.nan)
        color, _ = ALGO_STYLE.get(algo, ("black", "o"))
        ax.bar(np.arange(len(pairs)) + i * width, vals, width, label=algo, color=color)
    ax.set_xticks(np.arange(len(pairs)) + width * (len(algos) - 1) / 2)
    ax.set_xticklabels(pairs, rotation=15, ha="right")
    ax.set_ylabel("Recall@10")
    ax.set_ylim(0, 1.05)
    ax.set_title("Out-of-distribution queries vs in-distribution (d=768, k=10)")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend()
    savefig(fig, "fig12_ood.png")


def main():
    df = load()
    fig_recall_latency(df)
    fig_recall_qps(df)
    fig_scaling(df)
    fig_recall_vs_size(df)
    fig_threads(df)
    fig_dim(df)
    fig_robustness(df)
    fig_k(df)
    fig_real_vs_gen(df)
    fig_ood(df)


if __name__ == "__main__":
    main()
