#!/usr/bin/env python3
import argparse
import csv
import os
import re

import mdtraj as md
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--runs-dir", default="~/md/runs")
ap.add_argument("--out-dir", default="~/md/csv_export_338_ss")
ap.add_argument("--skip-ns", type=float, default=5.0)
ap.add_argument("--frame-ps", type=float, default=100.0)
ap.add_argument("--offset", type=int, default=28, help="real position = file residue + offset")
ap.add_argument("--top", type=int, default=8, help="how many most-different residues to print")
args = ap.parse_args()

runs_dir = os.path.expanduser(args.runs_dir)
out_dir = os.path.expanduser(args.out_dir)
os.makedirs(out_dir, exist_ok=True)

PAT = re.compile(r"^(WT|FAST|cand\d+)_T338_npt_s([1-5])$")
ORDER = {"WT": 0, "FAST": 1}


def protein_name(tag):
    return {"WT": "WT", "FAST": "FAST-PETase"}.get(tag, "candidate_" + tag[4:])


names = sorted((n for n in os.listdir(runs_dir) if PAT.match(n)),
               key=lambda n: (ORDER.get(PAT.match(n).group(1), 2), int(PAT.match(n).group(2))))
print(f"{len(names)} replica run folders found in {runs_dir}")

res_rows, run_rows = [], []
per_protein = {}
residues = None
for name in names:
    d = os.path.join(runs_dir, name)
    start, dcd, final = (os.path.join(d, f"{name}_{x}") for x in ("start.pdb", "traj.dcd", "final.pdb"))
    if not (os.path.exists(start) and os.path.exists(dcd) and os.path.exists(final)):
        print(f"skipping {name}: not finished or files missing")
        continue
    m = PAT.match(name)
    protein, seed = protein_name(m.group(1)), int(m.group(2))
    ref = md.load(start)
    traj = md.load(dcd, top=ref.topology)
    dssp = md.compute_dssp(traj, simplified=True)
    t_ns = (np.arange(traj.n_frames) + 1) * args.frame_ps / 1000.0
    keep = t_ns >= args.skip_ns
    H = (dssp[keep] == "H").mean(axis=0)
    E = (dssp[keep] == "E").mean(axis=0)
    if residues is None:
        residues = [(i, r.resSeq, r.resSeq + args.offset, r.name) for i, r in enumerate(ref.topology.residues)]
    for (i, resseq, real, resname), h, e in zip(residues, H, E):
        res_rows.append([name, protein, seed, i, resseq, real, resname, round(float(h), 4), round(float(e), 4), round(float(1 - h - e), 4)])
    run_rows.append([name, protein, seed, int(keep.sum()), round(float(H.sum()), 2), round(float(E.sum()), 2),
                     round(float(H.mean()), 4), round(float(E.mean()), 4)])
    per_protein.setdefault(protein, []).append((H, E))
    print(f"{name}: {int(keep.sum())} frames, helix {H.mean():.3f}, strand {E.mean():.3f}")

with open(os.path.join(out_dir, "ss_by_residue_run.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["run", "protein", "seed", "residue_index", "file_residue", "real_position", "resname", "helix_frac", "strand_frac", "coil_frac"])
    w.writerows(res_rows)
with open(os.path.join(out_dir, "ss_summary_by_run.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["run", "protein", "seed", "n_frames_window", "mean_helix_residues", "mean_strand_residues", "helix_fraction", "strand_fraction"])
    w.writerows(run_rows)

if residues is None or "WT" not in per_protein:
    raise SystemExit("No finished WT runs found, so the protein comparison was skipped.")

P = ["WT", "FAST-PETase", "candidate_057"]
mean_H = {p: np.mean([h for h, _ in per_protein[p]], axis=0) for p in P if p in per_protein}
mean_E = {p: np.mean([e for _, e in per_protein[p]], axis=0) for p in P if p in per_protein}
with open(os.path.join(out_dir, "ss_by_residue_protein.csv"), "w", newline="") as f:
    w = csv.writer(f)
    cols = ["residue_index", "file_residue", "real_position", "resname"]
    cols += [f"{p}_helix" for p in mean_H] + [f"{p}_strand" for p in mean_E]
    cols += [f"{p}_minus_WT_{k}" for p in P[1:] if p in mean_H for k in ("helix", "strand")]
    w.writerow(cols)
    for j, (i, resseq, real, resname) in enumerate(residues):
        row = [i, resseq, real, resname] + [round(float(mean_H[p][j]), 4) for p in mean_H] + [round(float(mean_E[p][j]), 4) for p in mean_E]
        for p in P[1:]:
            if p in mean_H:
                row += [round(float(mean_H[p][j] - mean_H["WT"][j]), 4), round(float(mean_E[p][j] - mean_E["WT"][j]), 4)]
        w.writerow(row)

print("\nResidues with the largest difference in protein-mean occupancy versus WT (descriptive only)")
for p in P[1:]:
    if p not in mean_H:
        continue
    for kind, M in (("helix", mean_H), ("strand", mean_E)):
        diff = M[p] - M["WT"]
        idx = np.argsort(-np.abs(diff))[: args.top]
        txt = "; ".join(f"{residues[j][3]}{residues[j][2]}: WT {M['WT'][j]:.2f} -> {M[p][j]:.2f}" for j in idx)
        print(f"  {p} {kind}: {txt}")
print(f"\nWrote ss_by_residue_run.csv, ss_by_residue_protein.csv and ss_summary_by_run.csv in {out_dir}")
