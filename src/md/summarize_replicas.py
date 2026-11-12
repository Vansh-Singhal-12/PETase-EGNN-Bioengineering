#!/usr/bin/env python3
import argparse
import csv
import itertools
import os
import statistics

ap = argparse.ArgumentParser()
ap.add_argument("--runs", required=True)
ap.add_argument("--ts", required=True)
ap.add_argument("--out-dir", default=".")
ap.add_argument("--skip-ns", type=float, default=5.0)
ap.add_argument("--smooth-frames", type=int, default=10, help="running-mean window for the plots only (10 frames = 1 ns)")
args = ap.parse_args()

METRICS = [("ca_rmsd_A", "C-alpha RMSD to start (A)"), ("rg_A", "Rg (A)"), ("Q", "native contacts Q"),
           ("helix", "helix fraction"), ("strand", "strand fraction"), ("sasa_nm2", "SASA (nm2)")]
ORDER = ["WT", "FAST-PETase", "candidate_057"]
COLORS = {"WT": "#555555", "FAST-PETase": "#1f77b4", "candidate_057": "#d95f02"}
os.makedirs(args.out_dir, exist_ok=True)


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def mean(x):
    return sum(x) / len(x)


def sd(x):
    return statistics.stdev(x) if len(x) > 1 else 0.0


info = {}
with open(args.runs, newline="") as f:
    for r in csv.DictReader(f):
        info[r["run"]] = (r["protein"], int(r["seed"]))

series = {}
with open(args.ts, newline="") as f:
    for r in csv.DictReader(f):
        s = series.setdefault(r["run"], {"t": [], **{m: [] for m, _ in METRICS}})
        s["t"].append(float(r["time_ns"]))
        for m, _ in METRICS:
            s[m].append(num(r.get(m)))
print(f"{len(info)} runs in the runs file, {len(series)} runs with time series")
for run in info:
    if run not in series:
        print(f"WARNING: no time series for {run}")

per_run = {}
for run, s in series.items():
    if run not in info:
        continue
    mid = (args.skip_ns + max(s["t"])) / 2.0
    res = {}
    for m, _ in METRICS:
        pts = [(t, v) for t, v in zip(s["t"], s[m]) if v is not None and t >= args.skip_ns]
        if not pts:
            continue
        vals = [v for _, v in pts]
        first = [v for t, v in pts if t < mid]
        second = [v for t, v in pts if t >= mid]
        res[m] = (mean(vals), sd(vals), mean(first) if first else "", mean(second) if second else "")
    per_run[run] = res

runs_sorted = sorted(per_run, key=lambda r: (ORDER.index(info[r][0]) if info[r][0] in ORDER else 9, info[r][1]))

path = os.path.join(args.out_dir, "replica338_metric_summary_by_run.csv")
with open(path, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["run", "protein", "seed"] + [f"{m}_{k}" for m, _ in METRICS for k in ("mean", "sd_within_run", "first_half", "second_half")])
    for run in runs_sorted:
        row = [run, info[run][0], info[run][1]]
        for m, _ in METRICS:
            row += [round(x, 5) if x != "" else "" for x in per_run[run].get(m, ("", "", "", ""))]
        w.writerow(row)
print("wrote", path)

by_prot = {p: {m: [per_run[r][m][0] for r in runs_sorted if info[r][0] == p and m in per_run[r]] for m, _ in METRICS} for p in ORDER}
path = os.path.join(args.out_dir, "replica338_metric_summary_by_protein.csv")
with open(path, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["protein", "metric", "n_runs", "mean_of_run_means", "sd_across_runs", "min", "max", "run_means"])
    for p in ORDER:
        for m, _ in METRICS:
            v = by_prot[p][m]
            if v:
                w.writerow([p, m, len(v), round(mean(v), 5), round(sd(v), 5), round(min(v), 5), round(max(v), 5),
                            ";".join(f"{x:.4f}" for x in v)])
print("wrote", path)


def perm_p(a, b):
    obs = abs(mean(a) - mean(b))
    pool = a + b
    n = len(a)
    idx = range(len(pool))
    count = total = 0
    for comb in itertools.combinations(idx, n):
        chosen = set(comb)
        g1 = [pool[i] for i in comb]
        g2 = [pool[i] for i in idx if i not in chosen]
        total += 1
        if abs(mean(g1) - mean(g2)) >= obs - 1e-12:
            count += 1
    return count / total


print(f"\nMean over runs (SD across runs), window {args.skip_ns:g} ns to the end; EXPLORATORY exact permutation p-values")
for m, label in METRICS:
    groups = [by_prot[p][m] for p in ORDER]
    if any(len(g) < 2 for g in groups):
        print(f"{label}: not available for every protein")
        continue
    print(f"{label}: " + ", ".join(f"{p} {mean(g):.3f} ({sd(g):.3f})" for p, g in zip(ORDER, groups)))
    print("    p-values: FAST vs WT {:.3f}, 057 vs WT {:.3f}, 057 vs FAST {:.3f}".format(
        perm_p(groups[0], groups[1]), perm_p(groups[0], groups[2]), perm_p(groups[1], groups[2])))
print("\n18 comparisons here; several small p-values would be expected by chance. Treat anything as suggestive.")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
except ImportError:
    print("\nmatplotlib is not installed, so the figures were skipped (pip install matplotlib).")
    raise SystemExit(0)


def smooth(a, k):
    if k <= 1 or len(a) < k:
        return a
    return np.convolve(a, np.ones(k) / k, mode="valid")


k = args.smooth_frames
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
axes = axes.ravel()
for ax, (m, label) in zip(axes, [x for x in METRICS if x[0] != "sasa_nm2"]):
    for p in ORDER:
        runs_p = [r for r in runs_sorted if info[r][0] == p]
        if not runs_p:
            continue
        n = min(len(series[r]["t"]) for r in runs_p)
        arrs = [np.array(series[r][m][:n], dtype=float) for r in runs_p]
        t = np.array(series[runs_p[0]]["t"][:n])
        tt = t[k - 1:] if (k > 1 and n >= k) else t
        for a in arrs:
            ax.plot(tt, smooth(a, k), color=COLORS[p], alpha=0.25, lw=0.8)
        ax.plot(tt, smooth(np.mean(arrs, axis=0), k), color=COLORS[p], lw=2.2, label=p)
    ax.set_title(label)
    ax.set_xlabel("time (ns)")
axes[0].legend()
axes[-1].axis("off")
fig.suptitle(f"338 K explicit-solvent replicas ({k / 10:g} ns running mean; thin lines = single seeds, thick = mean of 5)")
fig.tight_layout()
p1 = os.path.join(args.out_dir, "replica338_timeseries_panels.png")
fig.savefig(p1, dpi=200)

fig2, axes2 = plt.subplots(2, 3, figsize=(15, 8))
axes2 = axes2.ravel()
for ax, (m, label) in zip(axes2, METRICS):
    for i, p in enumerate(ORDER):
        v = by_prot[p][m]
        if not v:
            continue
        xs = [i + (j - (len(v) - 1) / 2) * 0.07 for j in range(len(v))]
        ax.scatter(xs, v, color=COLORS[p], s=45, zorder=3)
        ax.hlines(mean(v), i - 0.28, i + 0.28, color="black", lw=2)
    ax.set_xticks(range(len(ORDER)))
    ax.set_xticklabels(ORDER, rotation=15)
    ax.set_title(label)
fig2.suptitle("One dot per seed (mean over 5 to 200 ns); black line = protein mean")
fig2.tight_layout()
p2 = os.path.join(args.out_dir, "replica338_seed_means.png")
fig2.savefig(p2, dpi=200)
print("wrote", p1)
print("wrote", p2)
