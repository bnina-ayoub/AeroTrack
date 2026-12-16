#!/usr/bin/env python3
"""Repeated N-run Hardware Latency, End-to-End Latency, Power, Energy & Throttling Benchmark.

Benchmarks on the current GPU platform (RTX 5050 Laptop, Jetson Nano, or Jetson Thor):
  1. Original Detector (Single FP16 TRT Engine, no exit head, 28.24 GFLOPs) x {IoU, NWD}
  2. Exit-Disabled Dual-Engine (36.04 GFLOPs) x {IoU, NWD}
  3. AeroTrack Early-Exit Enabled (29.09 GFLOPs) x {IoU, NWD}

Reports mean +/- std over N repeats for:
  - GPU-to-tracker pipeline latency (ms) & FPS (overall, r > 34.5% subset, r <= 34.5% subset)
  - True End-to-End latency (decode + preprocess + H2D + TRT + NMS + track) (ms) & FPS
  - Average power (W), Total energy (J), Active inference energy/frame (mJ)
  - GPU clock (MHz), peak GPU temperature (C), and throttling status.
"""

import argparse
import csv
import json
import os
import subprocess
import sys
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from aerotrack.utils.platform import get_engine_tag, get_platform_info


def read_per_frame_subset_stats(latency_csv, high_exit_seqs):
    all_gpu, all_e2e = [], []
    hi_gpu, hi_e2e = [], []
    lo_gpu, lo_e2e = [], []
    ee_gpu, full_gpu = [], []
    with open(latency_csv, "r") as f:
        for row in csv.DictReader(f):
            g = float(row["latency_ms"])
            e = float(row["e2e_latency_ms"])
            seq = row["sequence"]
            all_gpu.append(g)
            all_e2e.append(e)
            if seq in high_exit_seqs:
                hi_gpu.append(g)
                hi_e2e.append(e)
            else:
                lo_gpu.append(g)
                lo_e2e.append(e)
            if int(row["early_exit"]) == 1:
                ee_gpu.append(g)
            else:
                full_gpu.append(g)
    return {
        "gpu_mean": float(np.mean(all_gpu)),
        "gpu_min": float(np.min(all_gpu)),
        "gpu_p95": float(np.percentile(all_gpu, 95)),
        "gpu_p99": float(np.percentile(all_gpu, 99)),
        "gpu_max": float(np.max(all_gpu)),
        "e2e_mean": float(np.mean(all_e2e)),
        "e2e_p99": float(np.percentile(all_e2e, 99)),
        "hi_gpu_mean": float(np.mean(hi_gpu)) if hi_gpu else 0.0,
        "hi_e2e_mean": float(np.mean(hi_e2e)) if hi_e2e else 0.0,
        "lo_gpu_mean": float(np.mean(lo_gpu)) if lo_gpu else 0.0,
        "ee_frame_gpu_mean": float(np.mean(ee_gpu)) if ee_gpu else 0.0,
        "full_frame_gpu_mean": float(np.mean(full_gpu)) if full_gpu else 0.0,
    }


def read_overall_csv(metrics_csv):
    with open(metrics_csv, "r") as f:
        for row in csv.DictReader(f):
            if row.get("", "") == "OVERALL":
                return row
    return {}


def main():
    tag = get_engine_tag()
    parser = argparse.ArgumentParser("AeroTrack Repeated Hardware Benchmark")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--trt_dir", default=os.path.join("engines", tag))
    parser.add_argument("--out_dir", default=os.path.join("results", tag, "benchmarks"))
    parser.add_argument("--exp_file", default="exps/aerotrack_proposed.py")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    py = sys.executable

    high_exit_seqs = {
        "UAVSwarm-10", "UAVSwarm-22", "UAVSwarm-38", "UAVSwarm-40", "UAVSwarm-44",
        "UAVSwarm-48", "UAVSwarm-52", "UAVSwarm-54", "UAVSwarm-58", "UAVSwarm-60",
        "UAVSwarm-62", "UAVSwarm-64", "UAVSwarm-66",
    }

    configs = [
        ("original_single_iou", ["--trt_mode", "single_baseline", "--distance", "iou", "--match_thresh", "0.8"]),
        ("original_single_nwd", ["--trt_mode", "single_baseline", "--distance", "nwd", "--match_thresh", "0.97"]),
        ("exit_disabled_iou", ["--trt_mode", "dual", "--distance", "iou", "--match_thresh", "0.8"]),
        ("exit_disabled_nwd", ["--trt_mode", "dual", "--distance", "nwd", "--match_thresh", "0.97"]),
        ("aerotrack_ee_iou", ["--trt_mode", "dual", "--early_exit", "--distance", "iou", "--match_thresh", "0.8"]),
        ("aerotrack_ee_nwd", ["--trt_mode", "dual", "--early_exit", "--distance", "nwd", "--match_thresh", "0.97"]),
    ]

    summary = {"platform": get_platform_info(), "repeats": args.repeats, "configs": {}}

    for cfg_name, extra_flags in configs:
        run_metrics = []
        for rep in range(1, args.repeats + 1):
            exp_name = "bench_{}_r{}".format(cfg_name, rep)
            cmd = [
                py, "tools/track.py",
                "--fp16", "--fuse", "--trt", "-d", "1", "-b", "1",
                "-f", args.exp_file,
                "-expn", exp_name,
                "--trt_single", os.path.join(args.trt_dir, "baseline_single_fp16.trt"),
                "--trt_early", os.path.join(args.trt_dir, "early_stage_fp16.trt"),
                "--trt_deep", os.path.join(args.trt_dir, "deep_stage_fp16.trt"),
                "--monitor_energy",
                "--no_hota",
            ] + extra_flags + ["output_dir", args.out_dir, "data_num_workers", "0"]
            print("\n>>> [{}/{}] Running {}...".format(rep, args.repeats, cfg_name))
            subprocess.run(cmd, cwd=ROOT, check=True)

            # Locate output directory produced by track.py
            matching_dirs = [d for d in os.listdir(args.out_dir) if d.startswith(exp_name + "_")]
            run_dir = os.path.join(args.out_dir, sorted(matching_dirs)[-1])
            overall = read_overall_csv(os.path.join(run_dir, "mot_evaluation_metrics.csv"))
            pf = read_per_frame_subset_stats(os.path.join(run_dir, "per_frame_latency_log.csv"), high_exit_seqs)
            pf["energy_total_j"] = float(overall.get("Energy_Total_J", 0.0) or 0.0)
            pf["avg_power_w"] = float(overall.get("Avg_Power_W", 0.0) or 0.0)
            pf["avg_gpu_clock_mhz"] = float(overall.get("Avg_GPU_Clock_MHz", 0.0) or 0.0)
            pf["peak_gpu_temp_c"] = float(overall.get("Peak_GPU_Temp_C", 0.0) or 0.0)
            pf["throttling"] = str(overall.get("Throttling_Detected", ""))
            pf["active_energy_mj"] = pf["avg_power_w"] * pf["e2e_mean"]
            pf["idf1"] = float(overall.get("idf1", 0.0)) * 100.0
            pf["mota"] = float(overall.get("mota", 0.0)) * 100.0
            run_metrics.append(pf)

        def _ms(key):
            vals = [m[key] for m in run_metrics]
            return {"mean": round(float(np.mean(vals)), 3), "std": round(float(np.std(vals, ddof=1 if len(vals) > 1 else 0)), 3)}

        summary["configs"][cfg_name] = {
            "gpu_latency_ms": _ms("gpu_mean"),
            "gpu_fps": round(1000.0 / float(np.mean([m["gpu_mean"] for m in run_metrics])), 2),
            "gpu_min_ms": _ms("gpu_min"),
            "gpu_p95_ms": _ms("gpu_p95"),
            "gpu_p99_ms": _ms("gpu_p99"),
            "gpu_max_ms": _ms("gpu_max"),
            "e2e_latency_ms": _ms("e2e_mean"),
            "e2e_fps": round(1000.0 / float(np.mean([m["e2e_mean"] for m in run_metrics])), 2),
            "e2e_p99_ms": _ms("e2e_p99"),
            "high_exit_13seqs_gpu_ms": _ms("hi_gpu_mean"),
            "high_exit_13seqs_e2e_ms": _ms("hi_e2e_mean"),
            "low_exit_23seqs_gpu_ms": _ms("lo_gpu_mean"),
            "exited_frame_gpu_ms": _ms("ee_frame_gpu_mean"),
            "full_frame_gpu_ms": _ms("full_frame_gpu_mean"),
            "avg_power_w": _ms("avg_power_w"),
            "energy_total_j": _ms("energy_total_j"),
            "active_energy_per_frame_mj": _ms("active_energy_mj"),
            "avg_gpu_clock_mhz": _ms("avg_gpu_clock_mhz"),
            "peak_gpu_temp_c": round(float(max(m["peak_gpu_temp_c"] for m in run_metrics)), 1),
            "throttling_runs": [m["throttling"] for m in run_metrics],
            "idf1": round(float(np.mean([m["idf1"] for m in run_metrics])), 2),
            "mota": round(float(np.mean([m["mota"] for m in run_metrics])), 2),
        }

    out_path = os.path.join(args.out_dir, "repeated_benchmark_summary.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print("\n=== REPEATED BENCHMARK SUMMARY ===")
    print(json.dumps(summary["configs"], indent=2))
    print("Saved to:", out_path)


if __name__ == "__main__":
    main()
