import argparse, csv, json, os
import numpy as np
import mdtraj as md

ap = argparse.ArgumentParser()
ap.add_argument("--start", required=True); ap.add_argument("--traj", required=True)
ap.add_argument("--name", required=True); ap.add_argument("--out-dir", required=True)
ap.add_argument("--frame-ps", type=float, default=100.0)
ap.add_argument("--sustain-ns", type=float, default=1.0)
ap.add_argument("--contact-nm", type=float, default=0.8)
ap.add_argument("--min-sep", type=int, default=4)
ap.add_argument("--sasa-stride", type=int, default=5)
args = ap.parse_args()
os.makedirs(args.out_dir, exist_ok=True)

ref = md.load(args.start)
traj = md.load(args.traj, top=ref.topology)
n = traj.n_frames
t_ns = (np.arange(n) + 1) * args.frame_ps / 1000.0
top = ref.topology
ca = top.select("name CA"); heavy = top.select("protein and not element H")

rmsd = md.rmsd(traj, ref, atom_indices=ca) * 10.0
rg = md.compute_rg(traj.atom_slice(heavy)) * 10.0
res_of = np.array([top.atom(i).residue.index for i in ca])
pairs = [(a, b) for a in range(len(ca)) for b in range(a + 1, len(ca))
         if abs(res_of[b] - res_of[a]) >= args.min_sep]
d0 = md.compute_distances(ref, [[ca[a], ca[b]] for a, b in pairs])[0]
sel = d0 < args.contact_nm
cpairs = [[ca[a], ca[b]] for (a, b), s in zip(pairs, sel) if s]
if len(cpairs):
    d = md.compute_distances(traj, cpairs)
    Q = (d <= 1.2 * d0[sel][None, :]).mean(axis=1)
else:
    Q = np.full(n, np.nan)
dssp = md.compute_dssp(traj, simplified=True)
helix = (dssp == "H").mean(axis=1); strand = (dssp == "E").mean(axis=1)
sasa = np.full(n, np.nan); idx = np.arange(0, n, args.sasa_stride)
sasa[idx] = md.shrake_rupley(traj[idx]).sum(axis=1)

need = max(1, round(args.sustain_ns / (args.frame_ps / 1000.0)))
def first_sustained(mask):
    run = 0
    for i, m in enumerate(mask):
        run = run + 1 if m else 0
        if run >= need: return round(float(t_ns[i - need + 1]), 2)
    return "none"
summary = {"name": args.name, "frames": int(n), "total_ns": round(float(t_ns[-1]), 2), "native_contacts": int(sel.sum()),
           "sustain_ns": args.sustain_ns}
for x in (3, 4, 5, 6, 8): summary[f"rmsd_above_{x}A_from_ns"] = first_sustained(rmsd > x)
for q in (0.7, 0.5, 0.3): summary[f"Q_below_{q}_from_ns"] = first_sustained(Q < q) if len(cpairs) else "n/a"
a, b = slice(0, max(1, n // 20)), slice(int(n * 0.8), n)
for key, arr in (("rmsd_A", rmsd), ("rg_A", rg), ("Q", Q), ("helix", helix), ("strand", strand)):
    summary[f"{key}_first5pct"] = round(float(np.nanmean(arr[a])), 3); summary[f"{key}_last20pct"] = round(float(np.nanmean(arr[b])), 3)
summary["sasa_nm2_first5pct"] = round(float(np.nanmean(sasa[a])), 2) if not np.all(np.isnan(sasa[a])) else ""
summary["sasa_nm2_last20pct"] = round(float(np.nanmean(sasa[b])), 2) if not np.all(np.isnan(sasa[b])) else ""

with open(os.path.join(args.out_dir, f"{args.name}_unfold_timeseries.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["time_ns", "ca_rmsd_A", "rg_A", "Q", "helix", "strand", "sasa_nm2"])
    for i in range(n):
        w.writerow([round(t_ns[i], 3), round(rmsd[i], 3), round(rg[i], 3), round(float(Q[i]), 4), round(helix[i], 4), round(strand[i], 4),
                    "" if np.isnan(sasa[i]) else round(sasa[i], 3)])
json.dump(summary, open(os.path.join(args.out_dir, f"{args.name}_unfold_summary.json"), "w"), indent=1)
print(f"{args.name}: {n} frames, {summary['total_ns']} ns, {summary['native_contacts']} native contacts")
print(f"  RMSD  first5% {summary['rmsd_A_first5pct']:.2f} -> last20% {summary['rmsd_A_last20pct']:.2f} A | Rg {summary['rg_A_first5pct']:.2f} -> {summary['rg_A_last20pct']:.2f} A | "
      f"Q {summary['Q_first5pct']:.2f} -> {summary['Q_last20pct']:.2f} | helix {summary['helix_first5pct']:.2f} -> {summary['helix_last20pct']:.2f}")
print("  RMSD stays above (from ns): " + ", ".join(f"{x} A: {summary[f'rmsd_above_{x}A_from_ns']}" for x in (3, 4, 5, 6, 8)))
print("  Q stays below (from ns):    " + ", ".join(f"{q}: {summary[f'Q_below_{q}_from_ns']}" for q in (0.7, 0.5, 0.3)))
