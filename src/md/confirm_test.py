#!/usr/bin/env python3
import argparse
import csv
import json
import os
import random

ap = argparse.ArgumentParser()
ap.add_argument("--dirs", nargs="+", default=["~/md/analysis_unfold"])
ap.add_argument("--seeds", type=int, nargs="+", default=list(range(501, 511)))
ap.add_argument("--temp", type=int, default=600)
ap.add_argument("--total-ns", type=float, default=30.0)
ap.add_argument("--window-start", type=float, default=10.0)
ap.add_argument("--n-perm", type=int, default=200000)
ap.add_argument("--n-boot", type=int, default=10000)
ap.add_argument("--min-complete-seeds", type=int, default=8)
args = ap.parse_args()

PROTEINS = [("WT", "WT"), ("FAST", "FAST-PETase"), ("cand057", "candidate_057")]
ALPHA = 0.025
rng = random.Random(20261108)


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def find(name, suffix):
    for d in args.dirs:
        p = os.path.join(os.path.expanduser(d), name + suffix)
        if os.path.exists(p):
            return p
    return None


def load(name):
    pj = find(name, "_unfold_summary.json")
    pc = find(name, "_unfold_timeseries.csv")
    if pj is None or pc is None:
        return None
    s = json.load(open(pj))
    if num(s.get("total_ns")) is not None and num(s["total_ns"]) < args.total_ns - 0.5:
        return None
    t05 = num(s.get("Q_below_0.5_from_ns"))
    t07 = num(s.get("Q_below_0.7_from_ns"))
    qs = []
    with open(pc) as f:
        for row in csv.DictReader(f):
            if args.window_start <= float(row["time_ns"]) <= args.total_ns:
                qs.append(float(row["Q"]))
    return {"t_Q05": args.total_ns if t05 is None else t05, "censored": t05 is None,
            "t_Q07": args.total_ns if t07 is None else t07, "meanQ": sum(qs) / len(qs)}


data = {tag: {} for tag, _ in PROTEINS}
for sd in args.seeds:
    for tag, _ in PROTEINS:
        r = load(f"{tag}_T{args.temp}_nvt_s{sd}")
        if r is not None:
            data[tag][sd] = r
complete = [sd for sd in args.seeds if all(sd in data[tag] for tag, _ in PROTEINS)]
print(f"Seeds with all three proteins finished ({len(complete)}): {complete}")
print(f"Seeds listed but incomplete: {[sd for sd in args.seeds if sd not in complete]}")
inferential = len(complete) >= args.min_complete_seeds
if not inferential:
    print(f"FEWER THAN {args.min_complete_seeds} complete seeds: results below are DESCRIPTIVE ONLY, no hypothesis tests.")


def group(tag, ep):
    return [data[tag][sd][ep] for sd in complete]


def mean(x):
    return sum(x) / len(x)


def median(x):
    s = sorted(x)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


def perm_p(a, b, alternative):
    """alternative 'greater': mean(a) - mean(b) large."""
    obs = mean(a) - mean(b)
    pool = a + b
    na = len(a)
    count = 0
    for _ in range(args.n_perm):
        rng.shuffle(pool)
        d = mean(pool[:na]) - mean(pool[na:])
        if (d >= obs - 1e-12) if alternative == "greater" else (d <= obs + 1e-12):
            count += 1
    return (count + 1) / (args.n_perm + 1), obs


def boot_ci(a, b):
    diffs = []
    for _ in range(args.n_boot):
        ra = [rng.choice(a) for _ in a]
        rb = [rng.choice(b) for _ in b]
        diffs.append(mean(ra) - mean(rb))
    diffs.sort()
    return diffs[int(0.025 * args.n_boot)], diffs[int(0.975 * args.n_boot) - 1]


print(f"\nPer-run primary endpoint at {args.temp} K (time Q stays below 0.5; * = no event, counted at {args.total_ns:g} ns)")
for tag, label in PROTEINS:
    vals = [f"s{sd}:{data[tag][sd]['t_Q05']:.1f}{'*' if data[tag][sd]['censored'] else ''}" for sd in complete]
    g = group(tag, "t_Q05")
    if g:
        print(f"  {label}: median {median(g):.1f} ns, mean {mean(g):.1f} ns | " + ", ".join(vals))

if complete:
    print("\nPrimary tests (one-sided, alternative: later than WT; alpha = %.3f each)" % ALPHA)
    wt = group("WT", "t_Q05")
    supported = {}
    for tag, label in PROTEINS[1:]:
        g = group(tag, "t_Q05")
        p, d = perm_p(g, wt, "greater")
        supported[tag] = p < ALPHA
        verdict = ("SUPPORTED" if supported[tag] else "not supported") if inferential else "descriptive only"
        print(f"  {label} minus WT: {d:+.2f} ns, p = {p:.4f} -> {verdict}")

    print("\nSecondary readouts (no gating, no correction)")
    for ep, label, alt in (("meanQ", "mean Q 10-30 ns (higher than WT)", "greater"), ("t_Q07", "time Q below 0.7 (later than WT)", "greater")):
        w = group("WT", ep)
        for tag, name in PROTEINS[1:]:
            g = group(tag, ep)
            p, d = perm_p(g, w, alt)
            print(f"  {label}: {name} minus WT {d:+.3f}, p = {p:.4f}")
    fast, c57 = group("FAST", "t_Q05"), group("cand057", "t_Q05")
    lo, hi = boot_ci(fast, c57)
    print(f"\nFAST-PETase minus candidate_057 (primary endpoint): {mean(fast) - mean(c57):+.2f} ns, 95% bootstrap interval [{lo:+.2f}, {hi:+.2f}]")
    print("  -> " + ("interval excludes 0" if lo > 0 or hi < 0 else "no distinguishable difference (interval includes 0)"))

    if inferential:
        print("\nDecision rule outcome")
        if not supported["FAST"]:
            print("  H1 not supported: assay sensitivity not shown; no claim about candidate_057 from this test.")
        elif supported["cand057"]:
            print("  H1 and H2 supported: candidate_057 resembled FAST-PETase and unfolded later than WT in simulation.")
        else:
            print("  H1 supported, H2 not: no evidence that candidate_057 improves on WT in this assay.")
