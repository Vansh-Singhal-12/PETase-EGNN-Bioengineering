import argparse, json, os, shutil

ap = argparse.ArgumentParser()
ap.add_argument("--inputs-dir", required=True)
ap.add_argument("--runs-dir", default="", help="used to copy control_WT_MDinput.pdb if it is missing")
ap.add_argument("--finalists", nargs="+", default=["058", "057", "065", "064", "060", "066"])
ap.add_argument("--vms", type=int, default=2)
ap.add_argument("--ns", type=float, default=200)
ap.add_argument("--done-ns", type=float, default=30, help="length the extension runs already have")
ap.add_argument("--baseline-seeds", type=int, nargs=2, default=[4, 5])
ap.add_argument("--speed", type=float, default=930, help="assumed total ns/day of one machine (only for the time estimate)")
args = ap.parse_args()

d = args.inputs_dir
load = lambda name: json.load(open(os.path.join(d, name)))
q1 = {j["name"]: j for j in load("queue.json")}
neg = load("queue_negatives.json")

wt_pdb = "control_WT_MDinput.pdb"
if not os.path.exists(os.path.join(d, wt_pdb)):
    src = os.path.join(args.runs_dir, "control_WT", "control_WT_H.pdb")
    if args.runs_dir and os.path.exists(src):
        shutil.copy(src, os.path.join(d, wt_pdb)); print(f"copied {src} -> {wt_pdb}")
    else:
        print(f"WARNING: {wt_pdb} is missing from {d} (pass --runs-dir so it can be copied)")
fast_pdb = q1["FASTPETase_rep2"]["pdb"] if "FASTPETase_rep2" in q1 else "control_FASTPETase_MDinput.pdb"

jobs = []
for c in args.finalists:
    for s in (1, 2):
        name = f"candidate_{c}_s{s}"
        if name not in q1 and f"candidate_{c}_s1" not in q1:
            print(f"WARNING: no input structure known for candidate_{c}"); continue
        pdb = (q1.get(name) or q1[f"candidate_{c}_s1"])["pdb"]
        jobs.append({"name": name, "pdb": pdb, "seed": s, "ns": args.ns, "role": "finalist extension", "cost": args.ns - args.done_ns})
for label, pdb in (("WT", wt_pdb), ("FASTPETase", fast_pdb)):
    for i, seed in enumerate(args.baseline_seeds, 1):
        jobs.append({"name": f"{label}_200_s{i}", "pdb": pdb, "seed": seed, "ns": args.ns, "role": f"{label} 200 ns baseline", "cost": args.ns})
for j in neg:
    jobs.append({**{k: j[k] for k in ("name", "pdb", "seed", "ns", "role")}, "cost": j["ns"]})

for j in jobs:
    if not os.path.exists(os.path.join(d, j["pdb"])):
        print(f"WARNING: input file {j['pdb']} (for {j['name']}) is not in {d}")

# greedy split: biggest job to the least-loaded machine
load_ns = [0.0] * args.vms
parts = [[] for _ in range(args.vms)]
for j in sorted(jobs, key=lambda j: -j["cost"]):
    k = load_ns.index(min(load_ns))
    parts[k].append(j); load_ns[k] += j["cost"]
for k, part in enumerate(parts, 1):
    part.sort(key=lambda j: -j["cost"])
    out = [{kk: vv for kk, vv in j.items() if kk != "cost"} for j in part]
    json.dump(out, open(os.path.join(d, f"queue_vm{k}.json"), "w"), indent=1)
    long_jobs = sum(1 for j in part if j["ns"] >= 100)
    print(f"queue_vm{k}.json: {len(part)} jobs ({long_jobs} long), {load_ns[k - 1]:.0f} ns of work, about {load_ns[k - 1] / args.speed:.1f} days at {args.speed:.0f} ns/day")
print(f"\n{len(jobs)} jobs in total, {sum(load_ns):.0f} ns of work; wall time is set by the busiest machine.")
