#!/usr/bin/env python3
"""Evaluate AeroTrack across ALL 20 sequences of the DUT Anti-UAV tracking benchmark (R2.M7)."""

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


def read_overall(csv_path):
    with open(csv_path, "r") as f:
        for row in csv.DictReader(f):
            if row.get("", "") == "OVERALL":
                return row
    return {}


def main():
    from aerotrack.utils.platform import get_engine_tag

    tag = get_engine_tag()
    parser = argparse.ArgumentParser("Full 20-sequence DUT Anti-UAV evaluation")
    parser.add_argument("--trt_dir", default=os.path.join("engines", tag))
    parser.add_argument("--out_dir", default=os.path.join("results", tag, "dut_full20"))
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    py = sys.executable

    # 1. Format all 20 DUT Anti-UAV sequences
    subprocess.run([py, "tools/format_dut_dataset.py", "--seed", "42", "--num-sequences", "20"], cwd=ROOT, check=True)

    # Compute exact DUT mean target area at 640x640 input scale
    with open(os.path.join(ROOT, "dataset/DUT Anti-UAV/annotations/test.json"), "r") as f:
        coco = json.load(f)
    im_map = {im["id"]: (im["height"], im["width"]) for im in coco["images"]}
    areas_640 = []
    for ann in coco["annotations"]:
        h, w = im_map[ann["image_id"]]
        sc = min(640.0 / h, 640.0 / w)
        bw, bh = ann["bbox"][2], ann["bbox"][3]
        if bw > 0 and bh > 0:
            areas_640.append(bw * bh * sc * sc)
    dut_mean_area_640 = float(np.mean(areas_640)) if areas_640 else 0.0
    dut_median_area_640 = float(np.median(areas_640)) if areas_640 else 0.0
    print("DUT Anti-UAV (all 20 seqs): images={}, anns={}, mean_area@640={:.1f} px2, median_area@640={:.1f} px2".format(
        len(coco["images"]), len(coco["annotations"]), dut_mean_area_640, dut_median_area_640
    ))

    # 2. Run 4 configurations on all 20 sequences:
    #    (a) Original Single-Engine Detector (28.24 GFLOPs)
    #    (b) Exit-Disabled Dual-Engine (36.04 GFLOPs)
    #    (c) AeroTrack zero-shot UAVSwarm threshold (tau_a = 1005 px2)
    #    (d) AeroTrack scale-calibrated threshold (tau_a = 524 px2)
    #    (e) AeroTrack DUT-mean-calibrated threshold (tau_a = round(dut_mean_area_640))
    runs = [
        ("dut20_original_single_nwd", ["--trt_mode", "single_baseline", "--distance", "nwd"], []),
        ("dut20_exit_disabled_nwd", ["--trt_mode", "dual", "--distance", "nwd"], []),
        ("dut20_ee_zeroshot_1005_nwd", ["--trt_mode", "dual", "--early_exit", "--distance", "nwd"], ["decision_gate_max_area", "1005.0"]),
        ("dut20_ee_calibrated_524_nwd", ["--trt_mode", "dual", "--early_exit", "--distance", "nwd"], ["decision_gate_max_area", "524.0"]),
    ]

    summary = {
        "num_sequences": 20,
        "num_frames": len(coco["images"]),
        "num_annotations": len(coco["annotations"]),
        "mean_box_area_640_px2": round(dut_mean_area_640, 1),
        "median_box_area_640_px2": round(dut_median_area_640, 1),
        "runs": {},
    }

    for name, flags, opts in runs:
        cmd = [
            py, "tools/track.py",
            "--fp16", "--fuse", "--trt", "-d", "1", "-b", "1",
            "-f", "exps/dut_anti_uav.py",
            "-expn", name,
            "--trt_single", os.path.join(args.trt_dir, "baseline_single_fp16.trt"),
            "--trt_early", os.path.join(args.trt_dir, "early_stage_fp16.trt"),
            "--trt_deep", os.path.join(args.trt_dir, "deep_stage_fp16.trt"),
            "--compute_hota",
        ] + flags + ["output_dir", args.out_dir, "data_num_workers", "0"] + opts
        print("\n>>> Running {}...".format(name))
        subprocess.run(cmd, cwd=ROOT, check=True)
        matched = sorted([d for d in os.listdir(args.out_dir) if d.startswith(name + "_")])
        run_dir = os.path.join(args.out_dir, matched[-1])
        row = read_overall(os.path.join(run_dir, "mot_evaluation_metrics.csv"))
        bundle_dir = os.path.join(args.out_dir, "ablation_csvs", name)
        os.makedirs(bundle_dir, exist_ok=True)
        for fname in ("early_exit_stats.csv", "mot_evaluation_metrics.csv", "val_log.txt"):
            src = os.path.join(run_dir, fname)
            if os.path.isfile(src):
                shutil.copy2(src, os.path.join(bundle_dir, fname))
        gflops = 28.24 if "original_single" in name else (
            36.04 if "exit_disabled" in name else float(row.get("Effective_GFLOPs", 0.0) or 0.0)
        )
        summary["runs"][name] = {
            "exit_rate_%": round(float(row.get("Early_Exit_Ratio", 0.0) or 0.0) * 100.0, 2),
            "GFLOPs": round(gflops, 2),
            "GPU_Latency_ms": float(row.get("HW_Latency_ms", 0.0) or 0.0),
            "E2E_Latency_ms": float(row.get("E2E_Latency_ms", 0.0) or 0.0),
            "MOTA": round(float(row.get("mota", 0.0)) * 100.0, 2),
            "IDF1": round(float(row.get("idf1", 0.0)) * 100.0, 2),
            "HOTA": float(row.get("HOTA", 0.0) or 0.0),
            "DetA": float(row.get("DetA", 0.0) or 0.0),
            "AssA": float(row.get("AssA", 0.0) or 0.0),
            "AP50": float(row.get("COCO_AP50", 0.0) or 0.0),
            "AP50_95": float(row.get("COCO_AP50_95", 0.0) or 0.0),
        }

    out_json = os.path.join(args.out_dir, "dut_full20_summary.json")
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print("\n=== DUT ANTI-UAV FULL 20-SEQUENCE SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
