import argparse, csv, os

ap = argparse.ArgumentParser()
ap.add_argument("--merged", default=os.path.join("results", "merged_table.csv"))
ap.add_argument("--criteria", default=os.path.join("results", "md", "criteria_table.csv"))
ap.add_argument("--ids", nargs="+", default=["058", "057", "065", "064", "060", "066"],
                help="candidate numbers in the order you want the rows (default: declared ranking)")
ap.add_argument("--out", default=os.path.join("results", "finalists_md_table.csv"))
args = ap.parse_args()

def read(path):
    if not os.path.exists(path):
        raise SystemExit(f"File not found: {os.path.abspath(path)}  (run this from the repo folder, or pass the path)")
    with open(path, newline="", encoding="utf-8-sig") as f:
        r = csv.DictReader(f)
        return r.fieldnames, list(r)

merged_cols, merged_rows = read(args.merged)
crit_cols, crit_rows = read(args.criteria)
merged = {r["candidate_id"].strip(): r for r in merged_rows}

SKIP = ("run", "candidate", "seed", "arm", "mutations")
md_cols = [c for c in crit_cols if c not in SKIP]
by_cand = {}
for r in crit_rows:
    if r["seed"] in ("", "None"):
        continue                                   # control runs (WT, FAST-PETase) have no seed
    by_cand.setdefault(r["candidate"].strip(), {})[int(r["seed"])] = r
seeds = sorted({s for v in by_cand.values() for s in v})

out_rows = []
for num in args.ids:
    cid = num if num.startswith("candidate_") else f"candidate_{num}"
    if cid not in merged:
        print(f"WARNING: {cid} not found in {args.merged} - skipped"); continue
    row = dict(merged[cid])
    runs = by_cand.get(cid, {})
    if not runs:
        print(f"WARNING: no MD runs found for {cid} in {args.criteria}")
    row["arm"] = next(iter(runs.values()))["arm"] if runs else ""
    for c in md_cols:
        for s in seeds:
            row[f"{c}_s{s}"] = runs[s][c] if s in runs else ""
    out_rows.append(row)

if not out_rows:
    raise SystemExit("No rows written.")
cols = []
for r in out_rows:
    for k in r:
        if k not in cols: cols.append(k)
os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
with open(args.out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(out_rows)

print(f"{'candidate':<15}{'arm':<24}{'foldx':>7}{'esm':>7}{'triad s1':>10}{'triad s2':>10}{'rmsd s1':>9}{'rmsd s2':>9}")
for r in out_rows:
    tri = lambda s: f"{float(r[f'triad_intact_s{s}']):.0%}" if r.get(f"triad_intact_s{s}", "") != "" else ""
    print(f"{r['candidate_id']:<15}{r['arm']:<24}{r.get('foldx_score',''):>7.7}{r.get('esm_additive_score',''):>7.7}"
          f"{tri(1):>10}{tri(2):>10}{r.get('rmsd_mean_A_s1',''):>9}{r.get('rmsd_mean_A_s2',''):>9}")
print(f"\n{len(out_rows)} rows, {len(cols)} columns ({len(merged_cols)} from merged_table.csv, 1 arm, {len(cols) - len(merged_cols) - 1} MD columns) -> {args.out}")
