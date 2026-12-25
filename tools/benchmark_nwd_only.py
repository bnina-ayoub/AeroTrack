#!/usr/bin/env python3
"""Repeated N-run Hardware Latency, End-to-End Latency, Power, Energy & Throttling Benchmark.

Benchmarks on any CUDA GPU platform (desktop/laptop GPU, Jetson Nano, Jetson Orin, Jetson Thor):
  1. Original Detector (Single FP16 TRT Engine, no exit head, 28.24 GFLOPs) x {IoU, NWD}
  2. Exit-Disabled Dual-Engine (36.04 GFLOPs) x {IoU, NWD}
  3. AeroTrack Early-Exit Enabled (29.09 GFLOPs) x {IoU, NWD}

By default runs N=20 repeats in interleaved round-robin order so all configurations share
identical thermal and background system conditions, exports compact jetson_ablation-style
CSV bundles for the median-latency repeat of each configuration, and writes per-run rows to
per_run_metrics.csv plus mean +/- std summaries to repeated_benchmark_summary.json.
"""

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from aerotrack.utils.platform import get_engine_tag, get_platform_info


PER_RUN_FIELDS = [
    "config",
    "repeat",
    "gpu_mean_ms",
    "gpu_min_ms",
    "gpu_p95_ms",
    "gpu_p99_ms",
    "gpu_max_ms",
    "e2e_mean_ms",
    "e2e_p99_ms",
    "hi_gpu_mean_ms",
    "hi_e2e_mean_ms",
    "lo_gpu_mean_ms",
    "ee_frame_gpu_mean_ms",
    "full_frame_gpu_mean_ms",
    "avg_power_w",
    "energy_total_j",
    "active_energy_mj",
    "avg_gpu_clock_mhz",
    "peak_gpu_temp_c",
    "throttling",
    "idf1",
    "mota",
]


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


def load_run_record(run_dir, high_exit_seqs, rep):
    overall = read_overall_csv(os.path.join(run_dir, "mot_evaluation_metrics.csv"))
    pf = read_per_frame_subset_stats(os.path.join(run_dir, "per_frame_latency_log.csv"), high_exit_seqs)
    pf["repeat"] = int(rep)
    pf["energy_total_j"] = float(overall.get("Energy_Total_J", 0.0) or 0.0)
    pf["avg_power_w"] = float(overall.get("Avg_Power_W", 0.0) or 0.0)
    pf["avg_gpu_clock_mhz"] = float(overall.get("Avg_GPU_Clock_MHz", 0.0) or 0.0)
    pf["peak_gpu_temp_c"] = float(overall.get("Peak_GPU_Temp_C", 0.0) or 0.0)
    pf["throttling"] = str(overall.get("Throttling_Detected", ""))
    pf["active_energy_mj"] = pf["avg_power_w"] * pf["e2e_mean"]
    pf["idf1"] = float(overall.get("idf1", 0.0)) * 100.0
    pf["mota"] = float(overall.get("mota", 0.0)) * 100.0
    return pf


def export_ablation_bundle(run_dir, dest_dir):
    """Copy the 4 compact jetson_ablation-format result files (excluding track_results/)."""
    os.makedirs(dest_dir, exist_ok=True)
    for fname in ("early_exit_stats.csv", "mot_evaluation_metrics.csv", "per_frame_latency_log.csv", "val_log.txt"):
        src = os.path.join(run_dir, fname)
        if os.path.isfile(src):
            shutil.copy2(src, os.path.join(dest_dir, fname))


def save_checkpoint(args, configs, run_metrics_by_cfg, run_dirs_by_cfg):
    summary = {
        "platform": get_platform_info(),
        "repeats": args.repeats,
        "order": args.order,
        "configs": {},
    }

    per_run_rows = []
    ablation_root = os.path.join(args.out_dir, "ablation_csvs")
    os.makedirs(ablation_root, exist_ok=True)

    for cfg_name, _ in configs:
        run_metrics = run_metrics_by_cfg.get(cfg_name, [])
        if not run_metrics:
            continue

        def _ms(key):
            vals = [m[key] for m in run_metrics]
            return {
                "mean": round(float(np.mean(vals)), 3),
                "std": round(float(np.std(vals, ddof=1 if len(vals) > 1 else 0)), 3),
            }

        summary["configs"][cfg_name] = {
            "n_completed": len(run_metrics),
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

        for m in run_metrics:
            per_run_rows.append({
                "config": cfg_name,
                "repeat": m["repeat"],
                "gpu_mean_ms": round(m["gpu_mean"], 4),
                "gpu_min_ms": round(m["gpu_min"], 4),
                "gpu_p95_ms": round(m["gpu_p95"], 4),
                "gpu_p99_ms": round(m["gpu_p99"], 4),
                "gpu_max_ms": round(m["gpu_max"], 4),
                "e2e_mean_ms": round(m["e2e_mean"], 4),
                "e2e_p99_ms": round(m["e2e_p99"], 4),
                "hi_gpu_mean_ms": round(m["hi_gpu_mean"], 4),
                "hi_e2e_mean_ms": round(m["hi_e2e_mean"], 4),
                "lo_gpu_mean_ms": round(m["lo_gpu_mean"], 4),
                "ee_frame_gpu_mean_ms": round(m["ee_frame_gpu_mean"], 4),
                "full_frame_gpu_mean_ms": round(m["full_frame_gpu_mean"], 4),
                "avg_power_w": round(m["avg_power_w"], 3),
                "energy_total_j": round(m["energy_total_j"], 3),
                "active_energy_mj": round(m["active_energy_mj"], 3),
                "avg_gpu_clock_mhz": round(m["avg_gpu_clock_mhz"], 1),
                "peak_gpu_temp_c": round(m["peak_gpu_temp_c"], 1),
                "throttling": m["throttling"],
                "idf1": round(m["idf1"], 3),
                "mota": round(m["mota"], 3),
            })

        # Export median-GPU-latency repeat in jetson_ablation format
        med_gpu = float(np.median([m["gpu_mean"] for m in run_metrics]))
        best_idx = min(range(len(run_metrics)), key=lambda idx: abs(run_metrics[idx]["gpu_mean"] - med_gpu))
        run_dirs = run_dirs_by_cfg.get(cfg_name, [])
        if best_idx < len(run_dirs) and os.path.isdir(run_dirs[best_idx]):
            export_ablation_bundle(run_dirs[best_idx], os.path.join(ablation_root, cfg_name))

    out_json = os.path.join(args.out_dir, "repeated_benchmark_summary.json")
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)

    out_csv = os.path.join(args.out_dir, "per_run_metrics.csv")
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=PER_RUN_FIELDS)
        writer.writeheader()
        writer.writerows(per_run_rows)

    return summary, out_json, out_csv


def find_completed_run_dir(out_dir, exp_name):
    if not os.path.isdir(out_dir):
        return None
    matching = sorted(d for d in os.listdir(out_dir) if d.startswith(exp_name + "_"))
    for d in reversed(matching):
        candidate = os.path.join(out_dir, d)
        if (
            os.path.isfile(os.path.join(candidate, "mot_evaluation_metrics.csv"))
            and os.path.isfile(os.path.join(candidate, "per_frame_latency_log.csv"))
        ):
            return candidate
    return None


def run_single(args, cfg_name, extra_flags, rep, high_exit_seqs):
    exp_name = "bench_{}_r{}".format(cfg_name, rep)
    if args.resume:
        existing = find_completed_run_dir(args.out_dir, exp_name)
        if existing is not None:
            print(">>> [{}/{}] Reusing completed {} from {}".format(rep, args.repeats, cfg_name, existing))
            return load_run_record(existing, high_exit_seqs, rep), existing

    py = sys.executable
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
    print("\n>>> [{}/{}] Running {}...".format(rep, args.repeats, cfg_name), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)

    run_dir = find_completed_run_dir(args.out_dir, exp_name)
    if run_dir is None:
        raise FileNotFoundError("Missing output metrics for {} in {}".format(exp_name, args.out_dir))
    return load_run_record(run_dir, high_exit_seqs, rep), run_dir


def main():
    tag = get_engine_tag()
    parser = argparse.ArgumentParser("AeroTrack Repeated Hardware Benchmark")
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--order", choices=("interleaved", "grouped"), default="interleaved")
    parser.add_argument("--resume", action="store_true", help="Reuse completed repeats found in --out_dir")
    parser.add_argument("--trt_dir", default=os.path.join("engines", tag))
    parser.add_argument("--out_dir", default=os.path.join("results", tag, "benchmarks"))
    parser.add_argument("--exp_file", default="exps/aerotrack_proposed.py")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    high_exit_seqs = {
        "UAVSwarm-10", "UAVSwarm-22", "UAVSwarm-38", "UAVSwarm-40", "UAVSwarm-44",
        "UAVSwarm-48", "UAVSwarm-52", "UAVSwarm-54", "UAVSwarm-58", "UAVSwarm-60",
        "UAVSwarm-62", "UAVSwarm-64", "UAVSwarm-66",
    }

    configs = [
#        ("original_single_iou", ["--trt_mode", "single_baseline", "--distance", "iou", "--match_thresh", "0.8"]),
        ("original_single_nwd", ["--trt_mode", "single_baseline", "--distance", "nwd", "--match_thresh", "0.97"]),
#        ("exit_disabled_iou", ["--trt_mode", "dual", "--distance", "iou", "--match_thresh", "0.8"]),
        ("exit_disabled_nwd", ["--trt_mode", "dual", "--distance", "nwd", "--match_thresh", "0.97"]),
#        ("aerotrack_ee_iou", ["--trt_mode", "dual", "--early_exit", "--distance", "iou", "--match_thresh", "0.8"]),
        ("aerotrack_ee_nwd", ["--trt_mode", "dual", "--early_exit", "--distance", "nwd", "--match_thresh", "0.97"]),
    ]

    run_metrics_by_cfg = {cfg_name: [] for cfg_name, _ in configs}
    run_dirs_by_cfg = {cfg_name: [] for cfg_name, _ in configs}

    if args.order == "interleaved":
        for rep in range(1, args.repeats + 1):
            for cfg_name, extra_flags in configs:
                pf, run_dir = run_single(args, cfg_name, extra_flags, rep, high_exit_seqs)
                run_metrics_by_cfg[cfg_name].append(pf)
                run_dirs_by_cfg[cfg_name].append(run_dir)
            save_checkpoint(args, configs, run_metrics_by_cfg, run_dirs_by_cfg)
    else:
        for cfg_name, extra_flags in configs:
            for rep in range(1, args.repeats + 1):
                pf, run_dir = run_single(args, cfg_name, extra_flags, rep, high_exit_seqs)
                run_metrics_by_cfg[cfg_name].append(pf)
                run_dirs_by_cfg[cfg_name].append(run_dir)
            save_checkpoint(args, configs, run_metrics_by_cfg, run_dirs_by_cfg)

    summary, out_json, out_csv = save_checkpoint(args, configs, run_metrics_by_cfg, run_dirs_by_cfg)
    print("\n=== REPEATED BENCHMARK SUMMARY ===")
    print(json.dumps(summary["configs"], indent=2))
    print("Saved summary JSON to:", out_json)
    print("Saved per-run CSV to:", out_csv)
    print("Saved jetson_ablation-style CSV bundles to:", os.path.join(args.out_dir, "ablation_csvs"))


if __name__ == "__main__":
    main()
