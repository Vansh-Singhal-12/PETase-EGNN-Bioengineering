import argparse, csv, glob, json, os, re
from statistics import mean

ap = argparse.ArgumentParser()
ap.add_argument("--root", default=os.path.join("results", "md_200ns"))
ap.add_argument("--out", default=os.path.join("results", "md200_evaluation.csv"))
ap.add_argument("--skip-ns", type=float, default=5.0)
ap.add_argument("--cutoff", type=float, default=3.5)
ap.add_argument("--min-ns", type=float, default=1.0)
ap.add_argument("--declared-first", default="candidate_058")
args = ap.parse_args()
FLOOR, DRIFT, RMSD, RG = 0.36, 0.05, 2.7, 17.4

def events(path):
    t, st = [], []
    for r in csv.DictReader(open(path, newline="")):
        time = float(r["time_ns"])
        if time <= args.skip_ns: continue
        t.append(time); st.append(float(r["d_SerOG_HisNE2_A"]) <= args.cutoff and float(r["d_HisND1_AspOD_A"]) <= args.cutoff)
    if len(t) < 8: return None
    dt = (t[-1] - t[0]) / (len(t) - 1); need = max(1, round(args.min_ns / dt))
    cur, sw = st[0], 0
    for i in range(1, len(st)):
        if st[i] != cur and len(st[i:i + need]) == need and all(s != cur for s in st[i:i + need]):
            cur = st[i]; sw += 1
    longest = run = 0
    for s in st:
        run = run + 1 if s else 0; longest = max(longest, run)
    q = len(st) // 4
    quarters = [100.0 * sum(st[k * q:(k + 1) * q if k < 3 else len(st)]) / len(st[k * q:(k + 1) * q if k < 3 else len(st)]) for k in range(4)]
    return sw, longest * dt, quarters

runs = {}
found = sorted(glob.glob(os.path.join(args.root, "**", "*_summary.json"), recursive=True))
for p in found:
    s = json.load(open(p)); name = s["name"]
    if name in runs and runs[name]["ns"] >= s["total_ns"]:
        print(f"NOTE: {name} appears more than once; keeping the longer run"); continue
    ts = os.path.join(os.path.dirname(p), f"{name}_timeseries.csv")
    ev = events(ts) if os.path.exists(ts) else None
    flags = [f for f, bad in (("drift", s["rmsd_drift_A_per_ns"] > DRIFT), ("RMSD", s["rmsd_mean_A"] > RMSD), ("Rg", s["rg_mean_A"] > RG)) if bad]
    runs[name] = {"name": name, "ns": s["total_ns"], "triad": s["triad_intact_fraction"], "rmsd": s["rmsd_mean_A"], "drift": s["rmsd_drift_A_per_ns"],
                  "rg": s["rg_mean_A"], "rmsf": s["rmsf_mean_A"], "flags": ",".join(flags),
                  "switches": ev[0] if ev else "", "longest_closed_ns": round(ev[1], 1) if ev else "",
                  "q1": round(ev[2][0]) if ev else "", "q2": round(ev[2][1]) if ev else "", "q3": round(ev[2][2]) if ev else "", "q4": round(ev[2][3]) if ev else ""}
if not runs: raise SystemExit(f"No *_summary.json files found anywhere under {os.path.abspath(args.root)}")
print(f"Found {len(runs)} runs under {args.root}")

long_runs = {n: r for n, r in runs.items() if r["ns"] >= 150}
short_runs = {n: r for n, r in runs.items() if r["ns"] < 150}
wt = [r for n, r in long_runs.items() if n.upper().startswith("WT_200")]
fast = [r for n, r in long_runs.items() if n.upper().startswith("FASTPETASE_200")]
cand = {}
for n, r in long_runs.items():
    m = re.match(r"(candidate_\d+)_s(\d+)$", n)
    if m: cand.setdefault(m.group(1), []).append((int(m.group(2)), r))

wt_max = max((r["triad"] for r in wt), default=0.0)
bar = max(FLOOR, wt_max)
print(f"Baselines at 200 ns (triad-intact): WT " + (", ".join(f"{r['triad']:.0%}" for r in wt) or "missing") +
      " | FAST-PETase " + (", ".join(f"{r['triad']:.0%}" for r in fast) or "missing"))
print(f"A candidate holds if BOTH seeds exceed {bar:.0%} and neither is flagged.\n")

hdr = f"{'run':<22}{'triad':>7}{'Q1':>5}{'Q2':>5}{'Q3':>5}{'Q4':>5}{'switch':>7}{'longest':>8}{'RMSD':>6}{'drift':>8}{'Rg':>7}  flags"
print(hdr)
def show(r):
    print(f"{r['name']:<22}{r['triad']:>7.0%}{r['q1']:>5}{r['q2']:>5}{r['q3']:>5}{r['q4']:>5}{r['switches']:>7}{str(r['longest_closed_ns']):>8}{r['rmsd']:>6.2f}{r['drift']:>+8.3f}{r['rg']:>7.2f}  {r['flags'] or '-'}")
for r in wt + fast: show(r)
ranked, rows_out = [], []
for c, v in sorted(cand.items()):
    v.sort(); rs = [r for _, r in v]
    for r in rs: show(r)
    ok = len(rs) >= 2 and all(r["triad"] > bar for r in rs) and not any(r["flags"] for r in rs)
    mt, mr = mean(r["triad"] for r in rs), mean(r["rmsd"] for r in rs)
    rows_out.append({"candidate": c, "seeds": len(rs), "triad_s1": rs[0]["triad"], "triad_s2": rs[1]["triad"] if len(rs) > 1 else "",
                     "mean_triad": round(mt, 3), "mean_rmsd": round(mr, 3), "holds_at_200ns": ok})
    if ok: ranked.append((-mt, mr, c))
ranked.sort()

print("\nPer candidate (mean of the seeds):")
print(f"{'candidate':<16}{'triad s1':>9}{'triad s2':>9}{'mean':>7}{'RMSD':>7}  holds at 200 ns")
for r in sorted(rows_out, key=lambda x: -x["mean_triad"]):
    t2 = f"{r['triad_s2']:.0%}" if r["triad_s2"] != "" else ""
    print(f"{r['candidate']:<16}{r['triad_s1']:>9.0%}{t2:>9}{r['mean_triad']:>7.0%}{r['mean_rmsd']:>7.2f}  {'YES' if r['holds_at_200ns'] else 'no'}")
print("\nRanked holders: " + (", ".join(f"{c} ({-t:.0%})" for t, _, c in ranked) if ranked else "none"))
holders = [c for _, _, c in ranked]
pick = args.declared_first if args.declared_first in holders else (holders[0] if holders else None)
print("Explicit-solvent candidate: " + (f"{pick}" + ("" if pick == args.declared_first else f"  ({args.declared_first} did not hold)") if pick else "none holds - report this"))
if short_runs:
    print("\n30 ns runs in this folder (extra negative controls, descriptive only):")
    for n, r in sorted(short_runs.items()): print(f"  {n:<20}triad {r['triad']:.0%}  RMSD {r['rmsd']:.2f}  flags {r['flags'] or '-'}")

os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
with open(args.out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(next(iter(runs.values())).keys())); w.writeheader(); w.writerows(runs.values())
print(f"\nWrote {args.out}")
