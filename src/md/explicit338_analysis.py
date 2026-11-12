#!/usr/bin/env python3
import argparse
import itertools
import json
import os

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default="~/md/analysis_338")
ap.add_argument("--unfold-dir", default="~/md/analysis_unfold_338")
ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
args = ap.parse_args()

PROTEINS = [("WT", "WT"), ("FAST", "FAST-PETase"), ("cand057", "candidate_057")]
METRICS = [("triad_intact_fraction", "triad-intact fraction"), ("rmsd_mean_A", "RMSD mean (A)"),
           ("rmsd_drift_A_per_ns", "RMSD drift (A/ns)"), ("rg_mean_A", "Rg mean (A)"),
           ("sasa_mean_nm2", "SASA mean (nm2)"), ("rmsf_mean_A", "RMSF mean (A)"),
           ("d_SerOG_HisNE2_mean_A", "Ser OG - His NE2 (A)"), ("d_HisND1_AspOD_mean_A", "His ND1 - Asp OD (A)"),
           ("Q_last20pct", "native contacts Q (last 20%)"), ("helix_last20pct", "helix fraction (last 20%)")]
folder = os.path.expanduser(args.dir)
ufolder = os.path.expanduser(args.unfold_dir)

runs = {tag: {} for tag, _ in PROTEINS}
for tag, _ in PROTEINS:
    for sd in args.seeds:
        name = f"{tag}_T338_npt_s{sd}"
        p = os.path.join(folder, name, f"{name}_summary.json")
        if not os.path.exists(p):
            continue
        d = json.load(open(p))
        pu = os.path.join(ufolder, f"{name}_unfold_summary.json")
        if os.path.exists(pu):
            d.update(json.load(open(pu)))
        runs[tag][sd] = d

print("Runs found:", {label: sorted(runs[tag]) for tag, label in PROTEINS})
print("\nPer-run values (triad as % of frames, window 5-200 ns)")
print(f"{'run':<22}{'triad%':>8}{'RMSD':>7}{'Rg':>7}{'SASA':>8}{'RMSF':>7}{'S-H':>7}{'H-D':>7}")
for tag, _ in PROTEINS:
    for sd in sorted(runs[tag]):
        r = runs[tag][sd]
        print(f"{tag + '_T338_npt_s' + str(sd):<22}{100 * r['triad_intact_fraction']:>8.1f}{r['rmsd_mean_A']:>7.2f}"
              f"{r['rg_mean_A']:>7.2f}{r['sasa_mean_nm2']:>8.1f}{r['rmsf_mean_A']:>7.2f}"
              f"{r['d_SerOG_HisNE2_mean_A']:>7.2f}{r['d_HisND1_AspOD_mean_A']:>7.2f}")

tri = {tag: [runs[tag][sd]["triad_intact_fraction"] for sd in sorted(runs[tag])] for tag, _ in PROTEINS}
complete = all(len(tri[tag]) == len(args.seeds) for tag, _ in PROTEINS)
print("\n=== PRE-DECLARED RULES ===")
if not complete:
    print("WARNING: not all seeds are present for every protein; the result below is DESCRIPTIVE ONLY.")
if not tri["WT"]:
    raise SystemExit("No WT runs found.")
bar = max(0.36, max(tri["WT"]))
print(f"Bar = larger of 36% and the highest WT seed ({100 * max(tri['WT']):.1f}%) = {100 * bar:.1f}%")
share = {}
for tag, label in PROTEINS:
    v = tri[tag]
    if not v:
        continue
    above = sum(1 for x in v if x > bar)
    share[tag] = above / len(v)
    print(f"  {label}: {above} of {len(v)} seeds above the bar ({100 * share[tag]:.0f}%); seed values "
          + ", ".join(f"{100 * x:.1f}%" for x in v) + f"; mean {100 * sum(v) / len(v):.1f}%")
if tri["cand057"]:
    holds = share["cand057"] >= 0.6
    print(f"Rule 2: candidate_057 {'HOLDS' if holds else 'does not hold'} (needs above the bar in at least 60% of seeds).")
if tri["cand057"] and tri["FAST"]:
    m57 = sum(tri["cand057"]) / len(tri["cand057"])
    comparable = min(tri["FAST"]) <= m57 <= max(tri["FAST"])
    better = min(tri["cand057"]) > max(tri["FAST"])
    print(f"Rule 3: candidate_057 mean {100 * m57:.1f}% vs FAST-PETase range {100 * min(tri['FAST']):.1f}-{100 * max(tri['FAST']):.1f}%: "
          f"{'comparable to FAST-PETase' if comparable else 'not within the FAST-PETase range'}; "
          f"{'BETTER than FAST-PETase (every 057 seed exceeds every FAST seed)' if better else 'not better than FAST-PETase'}.")


def overlap(a, b):
    return min(a) <= max(b) and min(b) <= max(a)


if all(tri[t] for t, _ in PROTEINS):
    allov = overlap(tri["WT"], tri["FAST"]) and overlap(tri["WT"], tri["cand057"]) and overlap(tri["FAST"], tri["cand057"])
    print("Rule 4: seed ranges of all three proteins overlap pairwise: " + ("yes -> no distinguishable difference" if allov else "no (at least one pair of ranges is separate)"))


def perm_p(a, b):
    obs = abs(sum(a) / len(a) - sum(b) / len(b))
    pool = a + b
    n = len(a)
    idx = range(len(pool))
    count = total = 0
    for comb in itertools.combinations(idx, n):
        chosen = set(comb)
        g1 = [pool[i] for i in comb]
        g2 = [pool[i] for i in idx if i not in chosen]
        total += 1
        if abs(sum(g1) / n - sum(g2) / len(g2)) >= obs - 1e-12:
            count += 1
    return count / total


print("\n=== EXPLORATORY (not pre-declared; no multiple-comparison correction) ===")
pairs = [(0, 1), (0, 2), (1, 2)]
n_tests = 0
for key, label in METRICS:
    groups = [[runs[tag][sd][key] for sd in sorted(runs[tag]) if key in runs[tag][sd]] for tag, _ in PROTEINS]
    if any(len(g) < 2 for g in groups):
        print(f"{label}: not available for every protein, skipped")
        continue
    print(f"{label}: " + ", ".join(f"{PROTEINS[i][1]} {sum(g) / len(g):.3f}" for i, g in enumerate(groups)))
    for i, j in pairs:
        diff = sum(groups[j]) / len(groups[j]) - sum(groups[i]) / len(groups[i])
        p = perm_p(groups[i], groups[j])
        n_tests += 1
        print(f"    {PROTEINS[j][1]} minus {PROTEINS[i][1]}: {diff:+.3f}, exact permutation p = {p:.3f}")
print(f"\n{n_tests} exploratory comparisons were run. Several small p-values are expected by chance; call anything here suggestive.")
