import argparse, csv, random

ap = argparse.ArgumentParser()
ap.add_argument("--merged", required=True)
ap.add_argument("--shortlist", required=True, help="the current MD shortlist (all candidates already used are excluded)")
ap.add_argument("--out", default="md_extra_negatives.csv")
ap.add_argument("--n", type=int, default=6)
ap.add_argument("--window", type=float, default=1.5)
ap.add_argument("--seed", type=int, default=43)
args = ap.parse_args()

def f(x):
    try: return float(x)
    except (TypeError, ValueError): return None

rows = list(csv.DictReader(open(args.merged, newline="", encoding="utf-8-sig")))
used = {r["candidate_id"].strip() for r in csv.DictReader(open(args.shortlist, newline="", encoding="utf-8-sig"))}
scores = sorted(f(r["foldx_score"]) for r in rows if f(r["foldx_score"]) is not None)
median = scores[len(scores) // 2]
pool = [r for r in rows if r["candidate_id"] not in used and f(r["foldx_score"]) is not None
        and abs(f(r["foldx_score"]) - median) <= args.window and 7 <= int(r["n_mut"]) <= 9]
print(f"Pool median FoldX {median:.1f}; {len(used)} candidates already in the MD set; {len(pool)} eligible for extra negatives")
pool.sort(key=lambda r: r["candidate_id"])
random.Random(args.seed).shuffle(pool)
pick = pool[:args.n]
if len(pick) < args.n:
    print(f"WARNING: only {len(pick)} eligible candidates; taking all of them")

with open(args.out, "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["candidate_id", "role", "reason", "n_mut", "foldx_score", "esm_additive_score", "drift_flag", "touches_90_or_168", "mutations"])
    for r in pick:
        w.writerow([r["candidate_id"], "negative_control", "median FoldX (extra negative control)", r["n_mut"], r["foldx_score"],
                    r["esm_additive_score"], r["drift_flag"], r["touches_90_or_168"], r["mutations"]])
print(f"\n{'id':<15}{'n':>3}{'foldx':>8}{'esm':>7} {'flags':<14}mutations")
for r in pick:
    fl = ",".join(x for x, c in (("drift", r["drift_flag"] == "True"), ("90/168", r["touches_90_or_168"] == "True")) if c) or "-"
    esm = "" if f(r["esm_additive_score"]) is None else f"{f(r['esm_additive_score']):.1f}"
    print(f"{r['candidate_id']:<15}{r['n_mut']:>3}{f(r['foldx_score']):>8.1f}{esm:>7} {fl:<14}{r['mutations']}")
print(f"\nWrote {args.out}")
