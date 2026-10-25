import argparse, csv, glob, os
from statistics import mean, median

ap = argparse.ArgumentParser()
ap.add_argument("--roots", nargs="+", default=[os.path.join("results", "md"), os.path.join("results", "md_200ns")])
ap.add_argument("--only", nargs="*", default=[])
ap.add_argument("--skip-ns", type=float, default=5.0)
ap.add_argument("--out", default=os.path.join("results", "ser_his_distances.csv"))
args = ap.parse_args()

def pct(vals, p):
    v = sorted(vals); k = (len(v) - 1) * p / 100.0; lo = int(k); hi = min(lo + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (k - lo)

rows = []
for root in args.roots:
    label = os.path.basename(os.path.normpath(root))
    for path in sorted(glob.glob(os.path.join(root, "**", "*_timeseries.csv"), recursive=True)):
        name = os.path.basename(path)[:-len("_timeseries.csv")]
        if args.only and not any(o in name for o in args.only): continue
        sh, hd, tmax = [], [], 0.0
        for r in csv.DictReader(open(path, newline="")):
            t = float(r["time_ns"]); tmax = max(tmax, t)
            if t <= args.skip_ns: continue
            sh.append(float(r["d_SerOG_HisNE2_A"])); hd.append(float(r["d_HisND1_AspOD_A"]))
        if len(sh) < 5: continue
        frac = lambda v, c: round(sum(x <= c for x in v) / len(v), 3)
        rows.append({"analysis": label, "run": name, "total_ns": round(tmax, 1), "frames": len(sh),
                     "SerHis_median_A": round(median(sh), 2), "SerHis_mean_A": round(mean(sh), 2),
                     "SerHis_p10_A": round(pct(sh, 10), 2), "SerHis_p90_A": round(pct(sh, 90), 2),
                     "SerHis_frac_le_3.0": frac(sh, 3.0), "SerHis_frac_le_3.5": frac(sh, 3.5), "SerHis_frac_le_4.0": frac(sh, 4.0),
                     "HisAsp_median_A": round(median(hd), 2), "HisAsp_frac_le_3.5": frac(hd, 3.5)})
if not rows: raise SystemExit("No *_timeseries.csv files found under the given roots.")

os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
with open(args.out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

print(f"{'analysis':<12}{'run':<22}{'ns':>6}{'median':>8}{'p10':>6}{'p90':>6}{'<=3.0':>7}{'<=3.5':>7}{'<=4.0':>7}  Ser OG - His NE2 (Angstrom, fraction of frames)")
for r in sorted(rows, key=lambda r: (r["analysis"], r["run"])):
    print(f"{r['analysis']:<12}{r['run']:<22}{r['total_ns']:>6}{r['SerHis_median_A']:>8}{r['SerHis_p10_A']:>6}{r['SerHis_p90_A']:>6}"
          f"{r['SerHis_frac_le_3.0']:>7.0%}{r['SerHis_frac_le_3.5']:>7.0%}{r['SerHis_frac_le_4.0']:>7.0%}")
print(f"\nWrote {args.out}")
