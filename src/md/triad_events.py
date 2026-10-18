import argparse, csv, glob, os

ap = argparse.ArgumentParser()
ap.add_argument("--results-root", default=os.path.join("results", "md"))
ap.add_argument("--only", nargs="*", default=[], help="keep runs whose name contains any of these texts")
ap.add_argument("--skip-ns", type=float, default=5.0)
ap.add_argument("--cutoff", type=float, default=3.5)
ap.add_argument("--min-ns", type=float, default=1.0, help="a state must last this long to count as a switch")
ap.add_argument("--chars", type=int, default=50)
args = ap.parse_args()

rows = []
for path in sorted(glob.glob(os.path.join(args.results_root, "*", "*_timeseries.csv"))):
    name = os.path.basename(path)[:-len("_timeseries.csv")]
    if args.only and not any(o in name for o in args.only):
        continue
    t, state = [], []
    for r in csv.DictReader(open(path, newline="")):
        time = float(r["time_ns"])
        if time <= args.skip_ns:
            continue
        t.append(time)
        state.append(float(r["d_SerOG_HisNE2_A"]) <= args.cutoff and float(r["d_HisND1_AspOD_A"]) <= args.cutoff)
    if len(t) < 4:
        continue
    dt = (t[-1] - t[0]) / (len(t) - 1)
    need = max(1, round(args.min_ns / dt))
    # debounced state sequence
    stable, cur, i, switches = state[0], state[0], 1, 0
    while i < len(state):
        if state[i] != cur and all(s != cur for s in state[i:i + need]) and len(state[i:i + need]) == need:
            cur = state[i]; switches += 1
        i += 1
    longest, run = 0, 0
    for s in state:
        run = run + 1 if s else 0
        longest = max(longest, run)
    half = len(state) // 2
    frac = lambda a: 100.0 * sum(a) / len(a)
    step = max(1, len(state) // args.chars)
    strip = "".join("#" if sum(state[k:k + step]) * 2 >= len(state[k:k + step]) else "." for k in range(0, len(state), step))
    rows.append((name, frac(state), frac(state[:half]), frac(state[half:]), switches, longest * dt, strip))

if not rows:
    raise SystemExit("No matching *_timeseries.csv files found.")
print(f"{'run':<20}{'intact':>7}{'1st half':>9}{'2nd half':>9}{'switches':>9}{'longest ns':>11}  strip chart")
for name, f, f1, f2, sw, lg, strip in rows:
    print(f"{name:<20}{f:>6.0f}%{f1:>8.0f}%{f2:>8.0f}%{sw:>9}{lg:>11.1f}  {strip}")
