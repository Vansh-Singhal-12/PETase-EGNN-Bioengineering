import argparse, json, os

ap = argparse.ArgumentParser()
ap.add_argument("--inputs-dir", required=True)
ap.add_argument("--proteins", nargs="+", required=True)
ap.add_argument("--temps", type=float, nargs="+", required=True)
ap.add_argument("--seeds", type=int, nargs="+", default=[1])
ap.add_argument("--ns", type=float, required=True)
ap.add_argument("--ensemble", choices=["npt", "nvt"], default="npt")
ap.add_argument("--pressure-bar", type=float, default=None)
ap.add_argument("--dt-fs", type=float, default=None)
ap.add_argument("--out", default="queue_explicit.json")
args = ap.parse_args()

d = os.path.expanduser(args.inputs_dir)
def pdb_of(label):
    if label.upper() == "WT": return "control_WT_MDinput.pdb"
    if label.upper().startswith("FAST"): return "control_FASTPETase_MDinput.pdb"
    num = label.replace("candidate_", "")
    return f"candidate_{num}_MDinput.pdb"

jobs = []
for seed in args.seeds:
    for temp in sorted(args.temps, reverse=True):          # hottest first: they unfold (and finish) soonest, cool ones run longest
        for label in args.proteins:
            pdb = pdb_of(label)
            if not os.path.exists(os.path.join(d, pdb)):
                raise SystemExit(f"Input file missing: {os.path.join(d, pdb)}")
            tag = label.upper() if label.upper() in ("WT",) else ("FAST" if label.upper().startswith("FAST") else f"cand{label.replace('candidate_', '')}")
            extra = ["--temp", str(temp), "--ensemble", args.ensemble]
            if args.pressure_bar is not None: extra += ["--pressure-bar", str(args.pressure_bar)]
            if args.dt_fs is not None: extra += ["--dt-fs", str(args.dt_fs)]
            jobs.append({"name": f"{tag}_T{int(temp)}_{args.ensemble}_s{seed}", "pdb": pdb, "seed": seed, "ns": args.ns,
                         "role": f"{label} {args.ensemble.upper()} {temp:g} K", "script": "run_md_explicit.py", "extra": extra})
out = args.out if os.path.isabs(args.out) else os.path.join(d, args.out)
json.dump(jobs, open(out, "w"), indent=1)
print(f"{len(jobs)} jobs written to {out}:")
for j in jobs: print("  ", j["name"])
