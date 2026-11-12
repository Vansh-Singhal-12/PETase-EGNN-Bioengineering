#!/usr/bin/env python3
import argparse
import csv
import json
import os
import re

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default="~/md/analysis_unfold")
ap.add_argument("--out-dir", default="~/md/csv_export")
ap.add_argument("--tag", default="")
ap.add_argument("--include-other", action="store_true")
args = ap.parse_args()

folder = os.path.expanduser(args.dir)
out_dir = os.path.expanduser(args.out_dir)
os.makedirs(out_dir, exist_ok=True)
suffix = f"_{args.tag}" if args.tag else ""

PAT = re.compile(r"^(WT|FAST|cand\d+)_T(\d+)_(nvt|npt)_s(\d+)$")
HOT = re.compile(r"^hot(\d+)_dt2_s(\d+)$")


def protein_name(tag):
    if tag == "WT":
        return "WT"
    if tag == "FAST":
        return "FAST-PETase"
    return "candidate_" + tag[4:]


def parse(name):
    m = PAT.match(name)
    if m:
        prot, temp, ens, seed = protein_name(m.group(1)), int(m.group(2)), m.group(3), int(m.group(4))
        if 1 <= seed <= 99:
            group, dt = "ladder", 2
        elif 101 <= seed <= 199:
            group, dt = "pilot", 4
        elif 401 <= seed <= 499:
            group, dt = "step0_calibration", 2
        else:
            return None
        return dict(protein=prot, temperature_K=temp, ensemble=ens, seed=seed, group=group, dt_fs=dt)
    m = HOT.match(name)
    if m:
        return dict(protein="WT", temperature_K=int(m.group(1)), ensemble="nvt", seed=int(m.group(2)),
                    group="hot_test", dt_fs=2)
    return None


names = sorted(f[: -len("_unfold_summary.json")] for f in os.listdir(folder) if f.endswith("_unfold_summary.json"))
rows = []
skipped = []
for name in names:
    info = parse(name)
    if info is None:
        if args.include_other:
            info = dict(protein="", temperature_K="", ensemble="", seed="", group="other", dt_fs="")
        else:
            skipped.append(name)
            continue
    summary = json.load(open(os.path.join(folder, f"{name}_unfold_summary.json")))
    rows.append((name, info, summary))

order = {"ladder": 0, "step0_calibration": 1, "pilot": 2, "hot_test": 3, "other": 4}
rows.sort(key=lambda r: (order[r[1]["group"]], str(r[1]["protein"]), r[1]["temperature_K"] if r[1]["temperature_K"] != "" else 0,
                         r[1]["seed"] if r[1]["seed"] != "" else 0))

info_cols = ["run", "protein", "temperature_K", "ensemble", "seed", "group", "dt_fs"]
summary_cols = []
for _, _, s in rows:
    for k in s:
        if k != "name" and k not in summary_cols:
            summary_cols.append(k)

runs_path = os.path.join(out_dir, f"unfolding_runs{suffix}.csv")
with open(runs_path, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(info_cols + summary_cols)
    for name, info, s in rows:
        w.writerow([name] + [info[c] for c in info_cols[1:]] + [s.get(c, "") for c in summary_cols])

ts_path = os.path.join(out_dir, f"unfolding_timeseries{suffix}.csv")
n_frames = 0
with open(ts_path, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["run", "time_ns", "ca_rmsd_A", "rg_A", "Q", "helix", "strand", "sasa_nm2"])
    for name, _, _ in rows:
        path = os.path.join(folder, f"{name}_unfold_timeseries.csv")
        if not os.path.exists(path):
            print(f"WARNING: no time series for {name}")
            continue
        with open(path) as g:
            for r in csv.DictReader(g):
                w.writerow([name, r["time_ns"], r["ca_rmsd_A"], r["rg_A"], r["Q"], r["helix"], r["strand"], r["sasa_nm2"]])
                n_frames += 1

counts = {}
for _, info, _ in rows:
    counts[info["group"]] = counts.get(info["group"], 0) + 1
print(f"{len(rows)} runs written to {runs_path}: " + ", ".join(f"{g} {n}" for g, n in counts.items()))
print(f"{n_frames} frames written to {ts_path}")
if skipped:
    print(f"Skipped {len(skipped)} runs that don't match the naming scheme: " + ", ".join(skipped))
for p in (runs_path, ts_path):
    print(f"  {os.path.basename(p)}: {os.path.getsize(p) / 1e6:.2f} MB")
