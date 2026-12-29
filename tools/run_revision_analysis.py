#!/usr/bin/env python3
"""Comprehensive Revision Analysis Runner for AeroTrack (IEEE Sensors Journal).

Runs deterministic analyses directly from compiled TensorRT engines and datasets:
  - Analysis A (R1.4, R2.M3): Standalone exit-head COCO AP + direct inter-head consistency & jitter
  - Analysis B (R1.3, R2.M2): Threshold Pareto sweep, rule-clause ablation, scale/density breakdown
  - Analysis C (R1.5, R2.M4, R2.M5): IoU/GIoU/DIoU/C-BIoU/NWD comparison, C sweep (sparse vs dense),
                                     controlled-detection SORT / OC-SORT / ByteTrack Table III
  - Analysis D (R1.6): Localization-boundary vs. background-clutter False Positive breakdown
"""

import argparse
from collections import OrderedDict, defaultdict
import contextlib
import csv
import io
import json
import os
import sys
import tempfile
import time

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import motmetrics as mm
import numpy as np
import torch
from tqdm import tqdm

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from aerotrack.utils.platform import preload_torch_cpp_symbols
preload_torch_cpp_symbols()

from aerotrack.exp import get_exp
from aerotrack.models.network_blocks import EarlyExitDecisionModule
from aerotrack.tracker.byte_tracker import BYTETracker
from aerotrack.tracker.sort_tracker.sort import Sort
from aerotrack.tracker.ocsort_tracker.ocsort import OCSort
from aerotrack.utils import postprocess, xyxy2xywh
from aerotrack.utils.hota_eval import evaluate_hota_directory
from tools.dual_model_loader import DualTRTModel


def _box_iou_xyxy(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float64)
    ax1, ay1, ax2, ay2 = a[:, 0:1], a[:, 1:2], a[:, 2:3], a[:, 3:4]
    bx1, by1, bx2, by2 = b[:, 0:1].T, b[:, 1:2].T, b[:, 2:3].T, b[:, 3:4].T
    iw = np.maximum(0.0, np.minimum(ax2, bx2) - np.maximum(ax1, bx1))
    ih = np.maximum(0.0, np.minimum(ay2, by2) - np.maximum(ay1, by1))
    inter = iw * ih
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return np.where(union > 0, inter / union, 0.0)


def _eval_coco_ap(cocoGt, dets_by_img_id, image_ids_subset=None):
    from pycocotools.cocoeval import COCOeval

    coco_list = []
    for img_id, det_arr in dets_by_img_id.items():
        if image_ids_subset is not None and img_id not in image_ids_subset:
            continue
        if det_arr is None or len(det_arr) == 0:
            continue
        for row in det_arr:
            x1, y1, x2, y2, score = float(row[0]), float(row[1]), float(row[2]), float(row[3]), float(row[4])
            coco_list.append({
                "image_id": int(img_id),
                "category_id": 1,
                "bbox": [x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)],
                "score": score,
            })
    if not coco_list:
        return {"AP50_95": 0.0, "AP50": 0.0, "AP75": 0.0, "AR100": 0.0}
    _, tmp = tempfile.mkstemp(suffix=".json")
    with open(tmp, "w") as f:
        json.dump(coco_list, f)
    try:
        cocoDt = cocoGt.loadRes(tmp)
        ev = COCOeval(cocoGt, cocoDt, "bbox")
        if image_ids_subset is not None:
            ev.params.imgIds = sorted(list(image_ids_subset))
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            ev.evaluate()
            ev.accumulate()
            ev.summarize()
        return {
            "AP50_95": round(float(ev.stats[0]) * 100.0, 2),
            "AP50": round(float(ev.stats[1]) * 100.0, 2),
            "AP75": round(float(ev.stats[2]) * 100.0, 2),
            "AR100": round(float(ev.stats[8]) * 100.0, 2),
        }
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def collect_dual_predictions(exp_file, trt_early, trt_deep, val_ann="test.json", conf=0.01, nms=0.69):
    """Run early+deep TRT engines once over the dataset and collect compact per-frame records."""
    exp = get_exp(exp_file, None)
    exp.val_ann = val_ann
    loader = exp.get_eval_loader(batch_size=1, is_distributed=False)
    cocoGt = loader.dataset.coco

    model = DualTRTModel(trt_early, trt_deep, num_classes=exp.num_classes, img_hw=exp.test_size).cuda()
    records = []

    with torch.inference_mode():
        for imgs, _, info_imgs, ids in tqdm(loader, desc="Caching {}".format(val_ann)):
            file_path = info_imgs[4][0]
            seq = file_path.split("/")[0]
            frame_id = int(file_path.split("/")[-1].split(".")[0])
            img_h = int(info_imgs[0].item())
            img_w = int(info_imgs[1].item())
            img_id = int(ids.item())
            scale = min(exp.test_size[0] / float(img_h), exp.test_size[1] / float(img_w))

            imgs_gpu = imgs.cuda()
            early_raw, full_raw = model.forward_both(imgs_gpu)

            # Extract compact gate statistics from raw stride-8 output (6400 cells)
            obj = early_raw[0, :, 4].cpu().numpy()
            areas = (early_raw[0, :, 2] * early_raw[0, :, 3]).cpu().numpy()

            # Postprocess both heads (GPU NMS)
            early_nms = postprocess(early_raw.clone(), exp.num_classes, conf, nms)[0]
            full_nms = postprocess(full_raw.clone(), exp.num_classes, conf, nms)[0]

            def _to_orig_xyxy_score(det):
                if det is None or len(det) == 0:
                    return np.empty((0, 5), dtype=np.float32)
                arr = det.cpu().numpy()
                boxes = arr[:, :4] / scale
                scores = (arr[:, 4] * arr[:, 5])[:, None]
                return np.concatenate([boxes, scores], axis=1).astype(np.float32)

            def _to_scaled_7(det):
                if det is None or len(det) == 0:
                    return None
                return det.cpu().numpy().astype(np.float32)

            # Ground truth metadata for this image
            ann_ids = cocoGt.getAnnIds(imgIds=[img_id])
            anns = cocoGt.loadAnns(ann_ids)
            gt_areas = [float(a["bbox"][2] * a["bbox"][3]) * (scale ** 2) for a in anns if a["bbox"][2] > 0 and a["bbox"][3] > 0]
            gt_xyxy = np.array(
                [[a["bbox"][0], a["bbox"][1], a["bbox"][0] + a["bbox"][2], a["bbox"][1] + a["bbox"][3]] for a in anns],
                dtype=np.float64,
            ).reshape(-1, 4)

            records.append({
                "seq": seq,
                "frame_id": frame_id,
                "img_id": img_id,
                "img_h": img_h,
                "img_w": img_w,
                "scale": scale,
                "raw_obj": obj.astype(np.float32),
                "raw_areas": areas.astype(np.float32),
                "early_dets_scaled": _to_scaled_7(early_nms),
                "full_dets_scaled": _to_scaled_7(full_nms),
                "early_dets_orig": _to_orig_xyxy_score(early_nms),
                "full_dets_orig": _to_orig_xyxy_score(full_nms),
                "num_gt": len(anns),
                "mean_gt_area_640": float(np.mean(gt_areas)) if gt_areas else 0.0,
                "gt_xyxy": gt_xyxy,
            })
    return records, cocoGt, exp


def evaluate_gate_numpy(raw_obj, raw_areas, tau_e=0.20, tau_l=0.25, tau_h=0.30, tau_cn=0.75, tau_a=1005.0,
                        enable_empty=True, enable_area=True, enable_unc=True):
    if enable_empty and raw_obj.max() < tau_e:
        return True, "EE_empty"
    conf_mask = raw_obj > tau_cn
    if not conf_mask.any():
        return False, "Full_no_conf"
    if enable_area and (raw_areas[conf_mask] > tau_a).any():
        return False, "Full_large_area"
    if enable_unc and ((raw_obj > tau_l) & (raw_obj < tau_h)).any():
        return False, "Full_uncertain"
    return True, "EE_confident"


class _DummyArgs(object):
    def __init__(self, track_thresh=0.6, track_buffer=30, match_thresh=0.97, min_box_area=50,
                 mot20=False, nwd_c=12.8, cbiou_b=0.3, cbiou_b2=0.5):
        self.track_thresh = track_thresh
        self.track_buffer = track_buffer
        self.match_thresh = match_thresh
        self.min_box_area = min_box_area
        self.mot20 = mot20
        self.nwd_c = nwd_c
        self.cbiou_b = cbiou_b
        self.cbiou_b2 = cbiou_b2


def run_tracker_on_cached(
    records,
    gt_root,
    gt_filename="gt/gt.txt",
    tracker_name="bytetrack",
    distance="nwd",
    match_thresh=0.97,
    track_thresh=0.6,
    track_buffer=30,
    nwd_c=12.8,
    cbiou_b=0.3,
    cbiou_b2=0.5,
    exit_decisions=None,
    strict_empty_exit=True,
    compute_hota=True,
    save_dir=None,
    seq_filter=None,
):
    """Run any tracker deterministically on cached predictions and compute CLEAR MOT + IDF1 + TrackEval HOTA."""
    t_args = _DummyArgs(
        track_thresh=track_thresh,
        track_buffer=track_buffer,
        match_thresh=match_thresh,
        nwd_c=nwd_c,
        cbiou_b=cbiou_b,
        cbiou_b2=cbiou_b2,
    )

    def _new_tracker():
        if tracker_name == "bytetrack":
            return BYTETracker(t_args, distance_metric=distance)
        elif tracker_name == "sort":
            return Sort(det_thresh=track_thresh, max_age=track_buffer, iou_threshold=0.03)
        elif tracker_name == "ocsort":
            return OCSort(det_thresh=track_thresh, max_age=track_buffer, iou_threshold=0.03)
        raise ValueError(tracker_name)

    results_by_seq = defaultdict(list)
    prev_seq = None
    tracker = None
    n_early = 0
    n_total = 0

    for idx, rec in enumerate(records):
        seq = rec["seq"]
        if seq_filter is not None and seq not in seq_filter:
            continue
        if seq != prev_seq:
            tracker = _new_tracker()
            prev_seq = seq
            results_by_seq[seq] = []

        n_total += 1
        if exit_decisions is not None:
            exited, reason = exit_decisions[idx]
            if exited:
                n_early += 1
                det_in = None if (strict_empty_exit and reason == "EE_empty") else rec["early_dets_scaled"]
            else:
                det_in = rec["full_dets_scaled"]
        else:
            det_in = rec["full_dets_scaled"]

        img_info = [rec["img_h"], rec["img_w"]]
        img_size = (640, 640)

        if tracker_name == "bytetrack":
            targets = tracker.update(det_in, img_info, img_size)
            for t in targets:
                tlwh = t.tlwh
                if tlwh[2] * tlwh[3] > t_args.min_box_area:
                    results_by_seq[seq].append((rec["frame_id"], t.track_id, tlwh[0], tlwh[1], tlwh[2], tlwh[3], t.score))
        else:
            targets = tracker.update(det_in, img_info, img_size)
            for t in targets:
                w, h = t[2] - t[0], t[3] - t[1]
                if w * h > t_args.min_box_area:
                    results_by_seq[seq].append((rec["frame_id"], int(t[4]), t[0], t[1], w, h, 1.0))

    tmp_dir_obj = None
    if save_dir is None:
        tmp_dir_obj = tempfile.TemporaryDirectory()
        out_dir = tmp_dir_obj.name
    else:
        out_dir = save_dir
        os.makedirs(out_dir, exist_ok=True)

    try:
        for seq, rows in results_by_seq.items():
            with open(os.path.join(out_dir, "{}.txt".format(seq)), "w") as f:
                for fid, tid, x, y, w, h, sc in rows:
                    f.write("{},{},{:.1f},{:.1f},{:.1f},{:.1f},{:.2f},-1,-1,-1\n".format(fid, tid, x, y, w, h, sc))

        mm.lap.default_solver = "lap"
        seqs = sorted(results_by_seq.keys())
        gts, tss = OrderedDict(), OrderedDict()
        for seq in seqs:
            gt_path = os.path.join(gt_root, seq, gt_filename)
            if os.path.exists(gt_path):
                gts[seq] = mm.io.loadtxt(gt_path, fmt="mot15-2D", min_confidence=1)
                tss[seq] = mm.io.loadtxt(os.path.join(out_dir, "{}.txt".format(seq)), fmt="mot15-2D", min_confidence=-1)

        mh = mm.metrics.create()
        accs = [mm.utils.compare_to_groundtruth(gts[s], tss[s], "iou", distth=0.5) for s in gts]
        df = mh.compute_many(accs, names=list(gts.keys()), metrics=mm.metrics.motchallenge_metrics + ["num_objects"], generate_overall=True)
        row = df.loc["OVERALL"]

        exit_rate = (n_early / float(n_total)) if n_total > 0 else 0.0
        g_eff = exit_rate * 13.46 + (1.0 - exit_rate) * 36.04

        res = {
            "exit_rate_%": round(exit_rate * 100.0, 2),
            "GFLOPs": round(g_eff, 2),
            "IDF1": round(float(row["idf1"]) * 100.0, 2),
            "MOTA": round(float(row["mota"]) * 100.0, 2),
            "Recall": round(float(row["recall"]) * 100.0, 2),
            "IDS": int(row["num_switches"]),
            "FP": int(row["num_false_positives"]),
            "FN": int(row["num_misses"]),
            "MT": int(row["mostly_tracked"]),
            "ML": int(row["mostly_lost"]),
        }
        if compute_hota:
            hota = evaluate_hota_directory(gt_root, out_dir, gt_filename=gt_filename, seq_names=list(gts.keys()))
            res["HOTA"] = round(hota.get("HOTA", 0.0), 2)
            res["DetA"] = round(hota.get("DetA", 0.0), 2)
            res["AssA"] = round(hota.get("AssA", 0.0), 2)
            res["LocA"] = round(hota.get("LocA", 0.0), 2)
        return res
    finally:
        if tmp_dir_obj is not None:
            tmp_dir_obj.cleanup()


def analyze_inter_head_consistency(records, exit_decisions):
    """Direct measurement of box & confidence consistency between exit head and full detector (R1.4)."""
    all_ious, all_shifts, all_score_diffs, all_area_ratios = [], [], [], []
    ee_ious, ee_shifts, ee_score_diffs, ee_area_ratios = [], [], [], []
    # Also measure frame-to-frame center jitter (second difference of consecutive matched detections)
    early_jitter, full_jitter = [], []
    prev_centers_e, prev_centers_f = {}, {}

    for idx, rec in enumerate(records):
        e_dets = rec["early_dets_orig"]
        f_dets = rec["full_dets_orig"]
        e_hi = e_dets[e_dets[:, 4] >= 0.6]
        f_hi = f_dets[f_dets[:, 4] >= 0.6]
        if len(e_hi) == 0 or len(f_hi) == 0:
            continue
        iou_mat = _box_iou_xyxy(e_hi[:, :4], f_hi[:, :4])
        exited, reason = exit_decisions[idx]
        for i in range(len(e_hi)):
            j = int(np.argmax(iou_mat[i]))
            best_iou = float(iou_mat[i, j])
            if best_iou >= 0.30:
                eb, fb = e_hi[i], f_hi[j]
                ecx, ecy = 0.5 * (eb[0] + eb[2]), 0.5 * (eb[1] + eb[3])
                fcx, fcy = 0.5 * (fb[0] + fb[2]), 0.5 * (fb[1] + fb[3])
                shift = float(np.hypot(ecx - fcx, ecy - fcy))
                sdiff = float(abs(eb[4] - fb[4]))
                e_area = max((eb[2] - eb[0]) * (eb[3] - eb[1]), 1e-6)
                f_area = max((fb[2] - fb[0]) * (fb[3] - fb[1]), 1e-6)
                aratio = float(e_area / f_area)

                all_ious.append(best_iou)
                all_shifts.append(shift)
                all_score_diffs.append(sdiff)
                all_area_ratios.append(aratio)
                if exited and reason == "EE_confident":
                    ee_ious.append(best_iou)
                    ee_shifts.append(shift)
                    ee_score_diffs.append(sdiff)
                    ee_area_ratios.append(aratio)

    def _stats(ious, shifts, sdiffs, aratios):
        if not ious:
            return {}
        return {
            "matched_pairs": len(ious),
            "mean_iou": round(float(np.mean(ious)), 4),
            "median_iou": round(float(np.median(ious)), 4),
            "mean_center_offset_px": round(float(np.mean(shifts)), 2),
            "median_center_offset_px": round(float(np.median(shifts)), 2),
            "p90_center_offset_px": round(float(np.percentile(shifts, 90)), 2),
            "mean_score_diff": round(float(np.mean(sdiffs)), 4),
            "mean_area_ratio": round(float(np.mean(aratios)), 4),
        }

    return {
        "all_frames_conf>=0.6": _stats(all_ious, all_shifts, all_score_diffs, all_area_ratios),
        "exited_frames_conf>=0.6": _stats(ee_ious, ee_shifts, ee_score_diffs, ee_area_ratios),
    }


def analyze_fp_breakdown(records, track_results_dir):
    """Categorize tracking FPs into localization-boundary FPs vs. true background clutter FPs (R1.6)."""
    # Load tracks by (seq, frame_id)
    tracks = defaultdict(list)
    for seq in sorted(set(r["seq"] for r in records)):
        p = os.path.join(track_results_dir, "{}.txt".format(seq))
        if not os.path.exists(p):
            continue
        with open(p, "r") as f:
            for line in f:
                parts = line.strip().split(",")
                if len(parts) < 6:
                    continue
                fid = int(float(parts[0]))
                x, y, w, h = float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5])
                tracks[(seq, fid)].append([x, y, x + w, y + h])

    tp_50 = 0
    fp_total = 0
    fp_loc_iou = 0      # 0.10 <= IoU < 0.50 with an unmatched/matched GT box
    fp_loc_dist = 0     # IoU < 0.10 but center within 20 px of a GT box (duplicate or offset small box)
    fp_background = 0   # Far from any GT box (true background clutter)

    for rec in records:
        gt = rec["gt_xyxy"]
        pr = np.array(tracks.get((rec["seq"], rec["frame_id"]), []), dtype=np.float64).reshape(-1, 4)
        if len(pr) == 0:
            continue
        if len(gt) == 0:
            fp_total += len(pr)
            fp_background += len(pr)
            continue
        iou_mat = _box_iou_xyxy(pr, gt)
        # Hungarian matching at IoU >= 0.50
        import lap
        cost = 1.0 - iou_mat
        cost[iou_mat < 0.50] = 1e6
        _, x, _ = lap.lapjv(cost, extend_cost=True, cost_limit=0.500001)
        gt_centers = np.column_stack([(gt[:, 0] + gt[:, 2]) * 0.5, (gt[:, 1] + gt[:, 3]) * 0.5])
        pr_centers = np.column_stack([(pr[:, 0] + pr[:, 2]) * 0.5, (pr[:, 1] + pr[:, 3]) * 0.5])
        for i in range(len(pr)):
            if x[i] >= 0 and iou_mat[i, x[i]] >= 0.50:
                tp_50 += 1
            else:
                fp_total += 1
                max_iou = float(iou_mat[i].max())
                min_dist = float(np.min(np.hypot(gt_centers[:, 0] - pr_centers[i, 0], gt_centers[:, 1] - pr_centers[i, 1])))
                if max_iou >= 0.10:
                    fp_loc_iou += 1
                elif min_dist <= 20.0:
                    fp_loc_dist += 1
                else:
                    fp_background += 1

    return {
        "TP_at_0.50": tp_50,
        "FP_total": fp_total,
        "FP_localization_iou_0.1_to_0.5": fp_loc_iou,
        "FP_near_target_dist<=20px": fp_loc_dist,
        "FP_true_background": fp_background,
        "pct_localization_or_near": round(100.0 * (fp_loc_iou + fp_loc_dist) / max(fp_total, 1), 1),
        "pct_true_background": round(100.0 * fp_background / max(fp_total, 1), 1),
    }


def plot_pareto_curve(pareto_results, out_path):
    """Plot Early-Exit Accuracy vs. Compute Trade-Off with a non-overlapping outside legend."""
    fig, ax1 = plt.subplots(figsize=(6.6, 4.25), dpi=300)
    gflops_pts = [p["GFLOPs"] for p in pareto_results]
    idf1_pts = [p["IDF1"] for p in pareto_results]
    hota_pts = [p["HOTA"] for p in pareto_results]
    mota_pts = [p["MOTA"] for p in pareto_results]
    ax1.plot(gflops_pts, idf1_pts, "o-", label="IDF1 (%)", color="#1f77b4", linewidth=2, markersize=6)
    ax1.plot(gflops_pts, mota_pts, "s--", label="MOTA (%)", color="#ff7f0e", linewidth=2, markersize=6)
    ax1.plot(gflops_pts, hota_pts, "^-.", label="HOTA (%)", color="#2ca02c", linewidth=2, markersize=6)
    ax1.axvline(28.24, color="#d62728", linestyle=":", linewidth=1.6, label="Original detector (28.24 GFLOPs)")
    default_idx = next(
        (i for i, p in enumerate(pareto_results) if "Default" in p.get("config", "")),
        min(3, len(pareto_results) - 1),
    )
    ax1.scatter(
        [gflops_pts[default_idx]],
        [idf1_pts[default_idx]],
        s=115,
        facecolors="none",
        edgecolors="black",
        linewidths=1.8,
        zorder=5,
        label="Selected operating point",
    )
    ax1.set_xlabel("Average Compute (GFLOPs / frame)", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Tracking Accuracy (%)", fontsize=11, fontweight="bold")
    ax1.set_title("Early-Exit Accuracy vs. Compute Trade-Off (UAVSwarm, NWD)", fontsize=11.5, fontweight="bold")
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        ncol=3,
        frameon=False,
        fontsize=8.5,
        columnspacing=1.1,
        handletextpad=0.5,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _write_csv_rows(path, rows):
    if not rows:
        return
    fieldnames = []
    for row in rows:
        for k in row.keys():
            if k not in fieldnames:
                fieldnames.append(k)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def export_analysis_csvs(report, out_dir):
    """Export clean tabular CSV files mirroring jetson_ablation style from revision_analysis_summary."""
    os.makedirs(out_dir, exist_ok=True)
    if "pareto_sweep" in report:
        _write_csv_rows(os.path.join(out_dir, "pareto_sweep.csv"), report["pareto_sweep"])
    if "rule_clause_ablation" in report:
        _write_csv_rows(os.path.join(out_dir, "rule_ablation.csv"), report["rule_clause_ablation"])
    if "association_ablation" in report:
        rows = []
        for r in report["association_ablation"]:
            row = dict(r)
            row.setdefault("detection_source", r.get("detector_mode", ""))
            rows.append(row)
        _write_csv_rows(os.path.join(out_dir, "distance_comparison.csv"), rows)
    if "controlled_trackers_table3" in report:
        rows = []
        for r in report["controlled_trackers_table3"]:
            row = dict(r)
            row.setdefault("detection_source", r.get("detector_mode", ""))
            rows.append(row)
        _write_csv_rows(os.path.join(out_dir, "tracker_comparison_table3.csv"), rows)
    if "nwd_c_sensitivity" in report and "rows" in report["nwd_c_sensitivity"]:
        _write_csv_rows(os.path.join(out_dir, "nwd_c_sensitivity.csv"), report["nwd_c_sensitivity"]["rows"])
    if "fp_breakdown" in report:
        rows = []
        for tag, vals in report["fp_breakdown"].items():
            row = {"config": tag}
            row.update(vals)
            rows.append(row)
        _write_csv_rows(os.path.join(out_dir, "fp_breakdown.csv"), rows)
    if "standalone_coco_ap" in report:
        rows = []
        for setting, vals in report["standalone_coco_ap"].items():
            row = {"setting": setting}
            row.update(vals)
            rows.append(row)
        _write_csv_rows(os.path.join(out_dir, "standalone_coco_ap.csv"), rows)


def main():
    from aerotrack.utils.platform import get_engine_tag

    tag = get_engine_tag()
    default_trt_dir = os.path.join("engines", tag)
    parser = argparse.ArgumentParser("AeroTrack Revision Analysis Suite")
    parser.add_argument("--trt_dir", default=default_trt_dir, help="Directory containing early_stage_fp16.trt and deep_stage_fp16.trt")
    parser.add_argument("--trt_early", default=None)
    parser.add_argument("--trt_deep", default=None)
    parser.add_argument("--out_dir", default=os.path.join("results", tag))
    parser.add_argument("--replot_only", action="store_true", help="Regenerate Pareto plot and export CSVs from existing revision_analysis_summary.json")
    args = parser.parse_args()
    out_json = os.path.join(args.out_dir, "revision_analysis_summary.json")
    if args.replot_only:
        with open(out_json, "r") as f:
            report = json.load(f)
        plot_pareto_curve(report["pareto_sweep"], os.path.join(args.out_dir, "fig_pareto_accuracy_compute.png"))
        export_analysis_csvs(report, args.out_dir)
        print("Replotted Pareto curve and exported analysis CSVs in:", args.out_dir)
        return
    if args.trt_early is None:
        args.trt_early = os.path.join(args.trt_dir, "early_stage_fp16.trt")
    if args.trt_deep is None:
        args.trt_deep = os.path.join(args.trt_dir, "deep_stage_fp16.trt")

    os.makedirs(args.out_dir, exist_ok=True)
    report = {}

    print("\n=== STEP 1: Caching Test Set Predictions (UAVSwarm test.json, 5754 frames) ===")
    import pickle
    cache_pkl = os.path.join(args.out_dir, "cached_test_recs.pkl")
    if os.path.exists(cache_pkl):
        exp_test = get_exp("exps/aerotrack_proposed.py", None)
        exp_test.val_ann = "test.json"
        from pycocotools.coco import COCO
        coco_test = COCO(os.path.join(exp_test.data_dir, "annotations", "test.json"))
        with open(cache_pkl, "rb") as f:
            test_recs = pickle.load(f)
        print("Loaded cached predictions from", cache_pkl)
    else:
        test_recs, coco_test, exp_test = collect_dual_predictions(
            "exps/aerotrack_proposed.py", args.trt_early, args.trt_deep, val_ann="test.json"
        )
        with open(cache_pkl, "wb") as f:
            pickle.dump(test_recs, f, protocol=pickle.HIGHEST_PROTOCOL)
    gt_test_root = os.path.join(exp_test.data_dir, "test")

    # Default AeroTrack gate decisions on test set
    default_decisions = [evaluate_gate_numpy(r["raw_obj"], r["raw_areas"]) for r in test_recs]
    reason_counts = defaultdict(int)
    seq_reasons = defaultdict(lambda: defaultdict(int))
    for r, (ex, reason) in zip(test_recs, default_decisions):
        reason_counts[reason] += 1
        seq_reasons[r["seq"]][reason] += 1
    report["default_exit_reason_counts"] = dict(reason_counts)
    print("Exit reason counts (test):", dict(reason_counts))

    # ------------------------------------------------------------------
    # ANALYSIS A: Standalone Exit-Head COCO AP & Inter-Head Consistency
    # ------------------------------------------------------------------
    print("\n=== ANALYSIS A: Standalone COCO AP & Inter-Head Consistency (R1.4, R2.M3) ===")
    full_dets_map = {r["img_id"]: r["full_dets_orig"] for r in test_recs}
    early_dets_map = {r["img_id"]: r["early_dets_orig"] for r in test_recs}
    adaptive_dets_map = {
        r["img_id"]: (np.empty((0, 5)) if (ex and reason == "EE_empty") else (r["early_dets_orig"] if ex else r["full_dets_orig"]))
        for r, (ex, reason) in zip(test_recs, default_decisions)
    }
    exited_img_ids = {r["img_id"] for r, (ex, _) in zip(test_recs, default_decisions) if ex}

    report["standalone_coco_ap"] = {
        "full_detector_all_frames": _eval_coco_ap(coco_test, full_dets_map),
        "exit_head_only_all_frames": _eval_coco_ap(coco_test, early_dets_map),
        "adaptive_aerotrack_all_frames": _eval_coco_ap(coco_test, adaptive_dets_map),
        "full_detector_on_exited_subset": _eval_coco_ap(coco_test, full_dets_map, exited_img_ids),
        "exit_head_on_exited_subset": _eval_coco_ap(coco_test, early_dets_map, exited_img_ids),
    }
    report["inter_head_consistency"] = analyze_inter_head_consistency(test_recs, default_decisions)
    print("Standalone COCO AP:", json.dumps(report["standalone_coco_ap"], indent=2))
    print("Inter-head consistency:", json.dumps(report["inter_head_consistency"], indent=2))

    # ------------------------------------------------------------------
    # Check track_buffer=30 vs 50 & strict_empty_exit check
    # ------------------------------------------------------------------
    print("\n=== CHECK: track_buffer=30 vs 50 on AeroTrack ===")
    tb30 = run_tracker_on_cached(test_recs, gt_test_root, distance="nwd", match_thresh=0.97, track_buffer=30, exit_decisions=default_decisions)
    tb50 = run_tracker_on_cached(test_recs, gt_test_root, distance="nwd", match_thresh=0.97, track_buffer=50, exit_decisions=default_decisions)
    report["track_buffer_check"] = {"buffer_30": tb30, "buffer_50": tb50}
    print("track_buffer=30:", tb30)
    print("track_buffer=50:", tb50)

    # ------------------------------------------------------------------
    # ANALYSIS B: Threshold Sweep (Pareto), Rule-Clause Ablation, Scale & Density Sensitivity
    # ------------------------------------------------------------------
    print("\n=== ANALYSIS B: Threshold Pareto Sweep, Rule Ablation, Scale/Density Breakdown (R1.3, R2.M2) ===")
    clause_ablation = []
    for label, kw in [
        ("Exit disabled (Full path)", None),
        ("Eq. (1) Empty-sky only", dict(tau_e=0.20, tau_cn=1.01, enable_empty=True, enable_area=False, enable_unc=False)),
        ("Confident only (tau_cn=0.75)", dict(tau_e=0.20, tau_cn=0.75, enable_empty=True, enable_area=False, enable_unc=False)),
        ("+ Area guard (tau_a=1005)", dict(tau_e=0.20, tau_cn=0.75, tau_a=1005.0, enable_empty=True, enable_area=True, enable_unc=False)),
        ("+ Uncertainty band (AeroTrack full rule)", dict(tau_e=0.20, tau_cn=0.75, tau_a=1005.0, tau_l=0.25, tau_h=0.30, enable_empty=True, enable_area=True, enable_unc=True)),
        ("Always exit (stride-8 only)", dict(tau_e=1.01, tau_cn=0.0, enable_empty=False, enable_area=False, enable_unc=False)),
    ]:
        if kw is None:
            decs = None
        else:
            decs = [evaluate_gate_numpy(r["raw_obj"], r["raw_areas"], **kw) for r in test_recs]
        m = run_tracker_on_cached(test_recs, gt_test_root, distance="nwd", match_thresh=0.97, track_buffer=30, exit_decisions=decs)
        m["config"] = label
        clause_ablation.append(m)
        print(" ", label, "->", m)
    report["rule_clause_ablation"] = clause_ablation

    pareto_configs = [
        ("Strict (cn=0.85, a=800, u=[0.20,0.40])", dict(tau_e=0.20, tau_cn=0.85, tau_a=800.0, tau_l=0.20, tau_h=0.40)),
        ("Conservative (cn=0.80, a=1005, u=[0.25,0.35])", dict(tau_e=0.20, tau_cn=0.80, tau_a=1005.0, tau_l=0.25, tau_h=0.35)),
        ("Default AeroTrack (cn=0.75, a=1005, u=[0.25,0.30])", dict(tau_e=0.20, tau_cn=0.75, tau_a=1005.0, tau_l=0.25, tau_h=0.30)),
        ("Balanced (cn=0.70, a=1200, u=[0.25,0.30])", dict(tau_e=0.20, tau_cn=0.70, tau_a=1200.0, tau_l=0.25, tau_h=0.30)),
        ("Moderate-Fast (cn=0.65, a=1500, u=[0.25,0.30])", dict(tau_e=0.20, tau_cn=0.65, tau_a=1500.0, tau_l=0.25, tau_h=0.30)),
        ("Aggressive (cn=0.60, a=2025, no unc)", dict(tau_e=0.20, tau_cn=0.60, tau_a=2025.0, enable_unc=False)),
        ("Very Aggressive (cn=0.50, no area, no unc)", dict(tau_e=0.20, tau_cn=0.50, enable_area=False, enable_unc=False)),
        ("Always Early (100% exit)", dict(tau_e=1.01, tau_cn=0.0, enable_empty=False, enable_area=False, enable_unc=False)),
    ]
    pareto_results = []
    # Prepend exit-disabled point
    full_pt = run_tracker_on_cached(test_recs, gt_test_root, distance="nwd", match_thresh=0.97, track_buffer=30, exit_decisions=None)
    full_pt["config"] = "Exit disabled (0% exit)"
    pareto_results.append(full_pt)
    for label, kw in pareto_configs:
        decs = [evaluate_gate_numpy(r["raw_obj"], r["raw_areas"], **kw) for r in test_recs]
        m = run_tracker_on_cached(test_recs, gt_test_root, distance="nwd", match_thresh=0.97, track_buffer=30, exit_decisions=decs)
        m["config"] = label
        pareto_results.append(m)
        print("  Pareto:", label, "-> exit={}% GFLOPs={} IDF1={} MOTA={} HOTA={}".format(
            m["exit_rate_%"], m["GFLOPs"], m["IDF1"], m["MOTA"], m.get("HOTA")
        ))
    report["pareto_sweep"] = pareto_results

    # Scale & Swarm Density Sensitivity
    density_bins = {"1-3": [0, 0], "4-6": [0, 0], "7-10": [0, 0], ">10": [0, 0]}
    scale_bins = {"<400 px2": [0, 0], "400-1000 px2": [0, 0], "1000-2000 px2": [0, 0], ">2000 px2": [0, 0]}
    for r, (ex, _) in zip(test_recs, default_decisions):
        n = r["num_gt"]
        db = "1-3" if n <= 3 else ("4-6" if n <= 6 else ("7-10" if n <= 10 else ">10"))
        density_bins[db][1] += 1
        if ex:
            density_bins[db][0] += 1
        a = r["mean_gt_area_640"]
        sb = "<400 px2" if a < 400 else ("400-1000 px2" if a < 1000 else ("1000-2000 px2" if a < 2000 else ">2000 px2"))
        scale_bins[sb][1] += 1
        if ex:
            scale_bins[sb][0] += 1

    report["sensitivity_by_density"] = {
        k: {"early": v[0], "total": v[1], "exit_rate_%": round(100.0 * v[0] / max(v[1], 1), 1)} for k, v in density_bins.items()
    }
    report["sensitivity_by_scale"] = {
        k: {"early": v[0], "total": v[1], "exit_rate_%": round(100.0 * v[0] / max(v[1], 1), 1)} for k, v in scale_bins.items()
    }
    print("By density:", report["sensitivity_by_density"])
    print("By scale:", report["sensitivity_by_scale"])

    # ------------------------------------------------------------------
    # ANALYSIS C: Association Metrics (IoU, GIoU, DIoU, C-BIoU, NWD), C-Sweep, Controlled Table III
    # ------------------------------------------------------------------
    print("\n=== ANALYSIS C: Association Metrics (incl. C-BIoU) & Controlled Table III (R1.5, R2.M4, R2.M5) ===")
    assoc_table = []
    # Sweep C-BIoU buffer b briefly to pick its best fair setting
    best_cbiou = None
    cbiou_sweep = []
    for b1, b2, mth in [
        (0.2, 0.4, 0.90), (0.3, 0.5, 0.90), (0.4, 0.6, 0.90), (0.5, 0.7, 0.90),
        (0.2, 0.4, 0.97), (0.3, 0.5, 0.97), (0.4, 0.6, 0.97), (0.5, 0.7, 0.97),
    ]:
        res_cb = run_tracker_on_cached(test_recs, gt_test_root, distance="cbiou", match_thresh=mth, cbiou_b=b1, cbiou_b2=b2, exit_decisions=default_decisions)
        res_cb.update({"b1": b1, "b2": b2, "match_thresh": mth})
        cbiou_sweep.append(res_cb)
        if best_cbiou is None or res_cb["IDF1"] > best_cbiou["IDF1"]:
            best_cbiou = res_cb
    report["cbiou_tuning_check"] = cbiou_sweep
    print("Best C-BIoU params:", best_cbiou)

    for mode_label, decs in [("Full-path detections (Exit disabled)", None), ("Early-exit detections (AeroTrack)", default_decisions)]:
        for dist_label, dist, mth, extra in [
            ("IoU (thresh=0.80)", "iou", 0.80, {}),
            ("IoU (thresh=0.97)", "iou", 0.97, {}),
            ("GIoU (thresh=0.97)", "giou", 0.97, {}),
            ("DIoU (thresh=0.97)", "diou", 0.97, {}),
            ("C-BIoU (b={:.1f}/{:.1f}, thresh={:.2f})".format(best_cbiou["b1"], best_cbiou["b2"], best_cbiou["match_thresh"]), "cbiou", best_cbiou["match_thresh"], {"cbiou_b": best_cbiou["b1"], "cbiou_b2": best_cbiou["b2"]}),
            ("NWD (C=12.8, thresh=0.97)", "nwd", 0.97, {"nwd_c": 12.8}),
        ]:
            save_sub = None
            if dist_label in ("IoU (thresh=0.97)", "NWD (C=12.8, thresh=0.97)"):
                tag = "{}_{}".format("ee" if decs is not None else "full", dist)
                save_sub = os.path.join(args.out_dir, "tracks_" + tag)
            m = run_tracker_on_cached(test_recs, gt_test_root, distance=dist, match_thresh=mth, exit_decisions=decs, save_dir=save_sub, **extra)
            m["detector_mode"] = mode_label
            m["association"] = dist_label
            assoc_table.append(m)
            print(" ", mode_label, "|", dist_label, "-> IDF1={} MOTA={} HOTA={} DetA={} AssA={} IDS={} FP={} FN={}".format(
                m["IDF1"], m["MOTA"], m["HOTA"], m["DetA"], m["AssA"], m["IDS"], m["FP"], m["FN"]
            ))
    report["association_ablation"] = assoc_table

    # Controlled Table III: SORT & OC-SORT on SAME full-path detections AND early-exit detections
    controlled_trackers = []
    for mode_label, decs in [("Full-path detections", None), ("Early-exit detections", default_decisions)]:
        for trk in ("sort", "ocsort"):
            m = run_tracker_on_cached(test_recs, gt_test_root, tracker_name=trk, track_thresh=0.6, track_buffer=30, exit_decisions=decs)
            m["detector_mode"] = mode_label
            m["tracker"] = trk.upper()
            controlled_trackers.append(m)
            print("  Table III:", mode_label, "|", trk.upper(), "-> IDF1={} MOTA={} HOTA={} DetA={} AssA={} IDS={} FP={} FN={}".format(
                m["IDF1"], m["MOTA"], m["HOTA"], m["DetA"], m["AssA"], m["IDS"], m["FP"], m["FN"]
            ))
    report["controlled_trackers_table3"] = controlled_trackers

    # C sensitivity sweep (overall, sparse <=5 UAVs, dense >=10 UAVs)
    seq_max_uavs = defaultdict(int)
    for r in test_recs:
        seq_max_uavs[r["seq"]] = max(seq_max_uavs[r["seq"]], r["num_gt"])
    sparse_seqs = {s for s, m in seq_max_uavs.items() if m <= 5}
    dense_seqs = {s for s, m in seq_max_uavs.items() if m >= 10}
    c_sweep = []
    for c_val in [6.4, 9.6, 12.8, 19.2, 31.5, 45.0]:
        overall = run_tracker_on_cached(test_recs, gt_test_root, distance="nwd", match_thresh=0.97, nwd_c=c_val, exit_decisions=default_decisions)
        sparse = run_tracker_on_cached(test_recs, gt_test_root, distance="nwd", match_thresh=0.97, nwd_c=c_val, exit_decisions=default_decisions, seq_filter=sparse_seqs)
        dense = run_tracker_on_cached(test_recs, gt_test_root, distance="nwd", match_thresh=0.97, nwd_c=c_val, exit_decisions=default_decisions, seq_filter=dense_seqs)
        entry = {
            "C_px": c_val,
            "overall_IDF1": overall["IDF1"], "overall_HOTA": overall["HOTA"], "overall_AssA": overall["AssA"], "overall_IDS": overall["IDS"],
            "sparse_IDF1": sparse["IDF1"], "sparse_IDS": sparse["IDS"],
            "dense_IDF1": dense["IDF1"], "dense_IDS": dense["IDS"],
        }
        c_sweep.append(entry)
        print("  C={:4.1f} -> overall IDF1={} HOTA={} IDS={} | sparse IDF1={} IDS={} | dense IDF1={} IDS={}".format(
            c_val, entry["overall_IDF1"], entry["overall_HOTA"], entry["overall_IDS"],
            entry["sparse_IDF1"], entry["sparse_IDS"], entry["dense_IDF1"], entry["dense_IDS"]
        ))
    report["nwd_c_sensitivity"] = {
        "num_sparse_seqs": len(sparse_seqs),
        "num_dense_seqs": len(dense_seqs),
        "rows": c_sweep,
    }

    # ------------------------------------------------------------------
    # ANALYSIS D: False Positive Breakdown (R1.6)
    # ------------------------------------------------------------------
    print("\n=== ANALYSIS D: False Positive Breakdown (R1.6) ===")
    fp_breakdown = {}
    for tag in ("full_iou", "full_nwd", "ee_iou", "ee_nwd"):
        fp_breakdown[tag] = analyze_fp_breakdown(test_recs, os.path.join(args.out_dir, "tracks_" + tag))
        print(" ", tag, "->", fp_breakdown[tag])
    report["fp_breakdown"] = fp_breakdown

    # ------------------------------------------------------------------
    # GENERATE PLOTS (Pareto curve & Updated Fig. 2 Stacked Exit Reasons)
    # ------------------------------------------------------------------
    # 1. Pareto Curve
    plot_pareto_curve(pareto_results, os.path.join(args.out_dir, "fig_pareto_accuracy_compute.png"))

    # 2. Stacked Per-Sequence Exit Reasons (Updated Fig. 2)
    seqs_sorted = sorted(seq_reasons.keys())
    seq_labels = [s.replace("UAVSwarm-", "") for s in seqs_sorted]
    ee_empty = np.array([seq_reasons[s].get("EE_empty", 0) for s in seqs_sorted])
    ee_conf = np.array([seq_reasons[s].get("EE_confident", 0) for s in seqs_sorted])
    full_cnt = np.array([
        seq_reasons[s].get("Full_no_conf", 0) + seq_reasons[s].get("Full_large_area", 0) + seq_reasons[s].get("Full_uncertain", 0)
        for s in seqs_sorted
    ])
    totals = ee_empty + ee_conf + full_cnt
    x = np.arange(len(seqs_sorted))
    fig, ax = plt.subplots(figsize=(7.2, 3.6), dpi=300)
    ax.bar(x, ee_conf, color="#f28e2b", label="Early exit (confident small)")
    ax.bar(x, ee_empty, bottom=ee_conf, color="#edc948", label="Early exit (empty sky)")
    ax.bar(x, full_cnt, bottom=ee_conf + ee_empty, color="#4e79a7", label="Full path")
    above = (ee_conf + ee_empty) / np.maximum(totals, 1) > 0.345
    ax.scatter(x[above], totals[above] + 18, marker="v", color="#222222", s=22, label=r"Exit rate $> r_{\min}$ (34.5%)")
    ax.set_xticks(x)
    ax.set_xticklabels(seq_labels, rotation=90, fontsize=8)
    ax.set_xlabel("UAVSwarm Test Sequence", fontsize=10, fontweight="bold")
    ax.set_ylabel("Frames", fontsize=10, fontweight="bold")
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    ax.legend(loc="upper left", fontsize=8.5, framealpha=0.92)
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "fig2_exit_breakdown.png"), dpi=300)
    plt.close()

    out_json = os.path.join(args.out_dir, "revision_analysis_summary.json")
    with open(out_json, "w") as f:
        json.dump(report, f, indent=2)
    export_analysis_csvs(report, args.out_dir)
    print("\nSaved complete analysis report and CSVs to:", args.out_dir)


if __name__ == "__main__":
    main()
