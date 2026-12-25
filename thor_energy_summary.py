"""Total and net (above background) energy per frame on the Jetson Thor."""
import csv, glob, os, re, statistics as st, sys
out = sys.argv[1]
bg = {}
for f in glob.glob(os.path.join(out, "background", "bg_*.log")):
    v = [float(x) / 1000 for x in re.findall(r"(?:^|\s)VIN\s+([0-9]+)mW", open(f).read())]
    if not v:
        sys.exit("No VIN samples in " + f)
    bg[int(re.search(r"bg_(\d+)", f).group(1))] = st.mean(v)
for f in glob.glob(os.path.join(out, "benchmarks", "ablation_csvs", "*", "mot_evaluation_metrics.csv")):
    rail = [r.get("Power_Rail") for r in csv.DictReader(open(f)) if r[""] == "OVERALL"][0]
    if rail != "VIN":
        sys.exit("Wrong rail ({}) in {}: is the patch applied?".format(rail, f))
print("Background power (W): " + ", ".join("%.2f" % bg[k] for k in sorted(bg)))
print("Drift (max - min): %.2f W\n" % (max(bg.values()) - min(bg.values())))
rows = list(csv.DictReader(open(os.path.join(out, "benchmarks", "per_run_metrics.csv"))))
print("%-22s %3s %10s %18s %18s" % ("config", "n", "power (W)", "total (mJ/frame)", "net (mJ/frame)"))
for c in dict.fromkeys(r["config"] for r in rows):
    P, T, E = [], [], []
    for r in (r for r in rows if r["config"] == c):
        i, p, t = int(r["repeat"]), float(r["avg_power_w"]), float(r["e2e_mean_ms"])
        P.append(p); T.append(p * t); E.append((p - (bg[i - 1] + bg[i]) / 2) * t)
    sd = lambda x: st.stdev(x) if len(x) > 1 else 0.0
    print("%-22s %3d %10.2f %10.1f +- %4.1f %10.1f +- %4.1f" % (c, len(P), st.mean(P), st.mean(T), sd(T), st.mean(E), sd(E)))
