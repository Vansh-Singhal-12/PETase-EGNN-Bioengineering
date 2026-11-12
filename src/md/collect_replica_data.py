#!/usr/bin/env python3
import argparse
import csv
import json
import os
import re
import shutil
import statistics

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default="~/md/analysis_338")
ap.add_argument("--unfold-dir", default="~/md/analysis_unfold_338")
ap.add_argument("--out-dir", default="~/md/csv_export_338")
ap.add_argument("--copy", nargs="*", default=[])
ap.add_argument("--floor", type=float, default=0.36)
ap.add_argument("--cutoff", type=float, default=3.5)
ap.add_argument("--skip-ns", type=float, default=5.0)
args = ap.parse_args()

folder = os.path.expanduser(args.dir)
ufolder = os.path.expanduser(args.unfold_dir)
out_dir = os.path.expanduser(args.out_dir)
os.makedirs(out_dir, exist_ok=True)

PAT = re.compile(r"^(WT|FAST|cand\d+)_T338_npt_s(\d+)$")
ORDER = {"WT": 0, "FAST": 1}


def protein_name(tag):
    return {"WT": "WT", "FAST": "FAST-PETase"}.get(tag, "candidate_" + tag[4:])


def flatten(d, prefix=""):
    out = {}
    for k, v in d.items():
        key = prefix + k
        if isinstance(v, dict):
            out.update(flatten(v, key + "_"))
        elif isinstance(v, list):
            out[key] = ";".join(str(x) for x in v)
        else:
            out[key] = v
    return out


names = [n for n in os.listdir(folder) if PAT.match(n) and os.path.isdir(os.path.join(folder, n))]
names.sort(key=lambda n: (ORDER.get(PAT.match(n).group(1), 2), int(PAT.match(n).group(2))))
print(f"{len(names)} run folders found in {folder}")

rows = []
combined = {}
for name in names:
    m = PAT.match(name)
    info = {"run": name, "protein": protein_name(m.group(1)), "temperature_K": 338, "ensemble": "npt",
            "seed": int(m.group(2)), "group": "replica_338K_explicit", "dt_fs": 4}
    summ = {}
    p = os.path.join(folder, name, f"{name}_summary.json")
    if os.path.exists(p):
        summ = {k: v for k, v in flatten(json.load(open(p))).items() if k != "name"}
    else:
        print(f"WARNING: no summary json for {name}")
    pu = os.path.join(ufolder, f"{name}_unfold_summary.json")
    if os.path.exists(pu):
        for k, v in flatten(json.load(open(pu))).items():
            if k != "name":
                summ["unfold_" + k] = v
    else:
        print(f"note: no unfold summary for {name}")
    rows.append((info, summ))

    sources = [(os.path.join(folder, name, f), f) for f in sorted(os.listdir(os.path.join(folder, name))) if f.endswith(".csv")]
    pt = os.path.join(ufolder, f"{name}_unfold_timeseries.csv")
    if os.path.exists(pt):
        sources.append((pt, os.path.basename(pt)))
    for path, base in sources:
        suffix = base[len(name):] if base.startswith(name) else "_" + base
        with open(path, newline="") as f:
            reader = csv.DictReader(f)
            entry = combined.setdefault(suffix, {"cols": [], "rows": []})
            for c in reader.fieldnames or []:
                if c not in entry["cols"]:
                    entry["cols"].append(c)
            for r in reader:
                r["run"] = name
                entry["rows"].append(r)

# runs table
info_cols = ["run", "protein", "temperature_K", "ensemble", "seed", "group", "dt_fs"]
summary_cols = []
for _, s in rows:
    for k in s:
        if k not in summary_cols:
            summary_cols.append(k)
runs_path = os.path.join(out_dir, "replica338_runs.csv")
with open(runs_path, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(info_cols + summary_cols)
    for info, s in rows:
        w.writerow([info[c] for c in info_cols] + [s.get(c, "") for c in summary_cols])
print(f"wrote {runs_path} ({len(rows)} runs, {len(summary_cols)} summary fields)")

# stacked per-run csv files
summary_triad = {info["run"]: s.get("triad_intact_fraction") for info, s in rows}


def find_col(cols, *words):
    for c in cols:
        lc = c.lower()
        if all(w in lc for w in words):
            return c
    return None


for suffix, entry in combined.items():
    cols = list(entry["cols"])
    tcol, sh, hd = find_col(cols, "time"), find_col(cols, "ser", "ne2"), find_col(cols, "nd1", "asp")
    if tcol and sh and hd:
        per_run = {}
        for r in entry["rows"]:
            try:
                flag = 1 if float(r[sh]) <= args.cutoff and float(r[hd]) <= args.cutoff else 0
            except (TypeError, ValueError):
                flag = ""
            r["triad_intact"] = flag
            if flag != "":
                per_run.setdefault(r["run"], []).append((float(r[tcol]), flag))
        cols.append("triad_intact")
        print(f"\n{suffix}: per-frame triad flag added (columns used: {sh}, {hd}, time column {tcol})")
        for run, pts in per_run.items():
            unit_ps = max(t for t, _ in pts) > 1000
            keep = [fl for t, fl in pts if (t / 1000.0 if unit_ps else t) >= args.skip_ns]
            frac = sum(keep) / len(keep) if keep else float("nan")
            ref = summary_triad.get(run)
            note = ""
            if ref not in (None, "") and abs(frac - float(ref)) > 0.01:
                note = f"   <-- differs from summary {float(ref):.3f}"
            print(f"   {run}: triad {frac:.3f} from frames (summary {ref}){note}")
    path = os.path.join(out_dir, f"replica338{suffix}" if suffix.endswith(".csv") else f"replica338{suffix}.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["run"] + [c for c in cols if c != "run"], extrasaction="ignore", restval="")
        w.writeheader()
        w.writerows(entry["rows"])
    print(f"wrote {path} ({len(entry['rows'])} rows)")

# triad means by protein
tri = {}
for info, s in rows:
    v = s.get("triad_intact_fraction")
    if v not in (None, ""):
        tri.setdefault(info["protein"], []).append((info["seed"], float(v)))
wt_max = max((v for _, v in tri.get("WT", [])), default=0.0)
bar = max(args.floor, wt_max)
means_path = os.path.join(out_dir, "triad_means_by_protein.csv")
with open(means_path, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["protein", "n_seeds", "mean_triad_fraction", "sd", "min", "max", "bar", "seeds_above_bar", "seed_values"])
    print(f"\nTriad-intact fraction by protein (bar {bar:.3f}):")
    for protein in ("WT", "FAST-PETase", "candidate_057"):
        vals = tri.get(protein, [])
        if not vals:
            continue
        v = [x for _, x in vals]
        sd = statistics.stdev(v) if len(v) > 1 else ""
        above = sum(1 for x in v if x > bar)
        w.writerow([protein, len(v), round(statistics.mean(v), 4), round(sd, 4) if sd != "" else "", round(min(v), 4),
                    round(max(v), 4), round(bar, 4), above, ";".join(f"s{sd_}:{x:.3f}" for sd_, x in sorted(vals))])
        print(f"  {protein}: mean {statistics.mean(v):.3f}, sd {sd if sd == '' else round(sd, 3)}, range {min(v):.3f}-{max(v):.3f}, "
              f"{above} of {len(v)} above the bar")
print(f"wrote {means_path}")

for src in args.copy:
    src = os.path.expanduser(src)
    if os.path.exists(src):
        shutil.copy(src, out_dir)
        print(f"copied {src}")
    else:
        print(f"WARNING: {src} not found, not copied")

print("\nFiles in", out_dir)
for fn in sorted(os.listdir(out_dir)):
    print(f"  {fn}: {os.path.getsize(os.path.join(out_dir, fn)) / 1e6:.2f} MB")
