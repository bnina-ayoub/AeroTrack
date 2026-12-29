"""Official TrackEval HOTA / DetA / AssA / LocA wrapper for MOT-format results.

Computes exact HOTA metrics directly from per-sequence MOT ground-truth (`gt/gt.txt`)
and tracker prediction (`<seq>.txt`) files using `trackeval.metrics.HOTA`, without
requiring rigid MOTChallenge directory trees.
"""

import glob
import os
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np


def _load_mot_txt(path: str, is_gt: bool = False) -> Dict[int, Tuple[np.ndarray, np.ndarray]]:
    """Load MOT15/17 2D text file into frame_id -> (ids[N], boxes_xywh[N, 4])."""
    by_frame = defaultdict(list)
    if not os.path.exists(path):
        return {}
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(",")
            if len(parts) < 6:
                continue
            frame_id = int(float(parts[0]))
            obj_id = int(float(parts[1]))
            x, y, w, h = float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5])
            if is_gt and len(parts) >= 7:
                conf = float(parts[6])
                if conf == 0:
                    continue
            if w <= 0 or h <= 0:
                continue
            by_frame[frame_id].append((obj_id, [x, y, w, h]))

    out = {}
    for fid, items in by_frame.items():
        ids = np.array([it[0] for it in items], dtype=np.int64)
        boxes = np.array([it[1] for it in items], dtype=np.float64).reshape(-1, 4)
        out[fid] = (ids, boxes)
    return out


def _box_iou_xywh(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU matrix between two [N, 4] and [M, 4] xywh arrays."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float64)
    ax1 = boxes_a[:, 0:1]
    ay1 = boxes_a[:, 1:2]
    ax2 = ax1 + boxes_a[:, 2:3]
    ay2 = ay1 + boxes_a[:, 3:4]

    bx1 = boxes_b[:, 0:1].T
    by1 = boxes_b[:, 1:2].T
    bx2 = bx1 + boxes_b[:, 2:3].T
    by2 = by1 + boxes_b[:, 3:4].T

    ix1 = np.maximum(ax1, bx1)
    iy1 = np.maximum(ay1, by1)
    ix2 = np.minimum(ax2, bx2)
    iy2 = np.minimum(ay2, by2)
    iw = np.maximum(0.0, ix2 - ix1)
    ih = np.maximum(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = boxes_a[:, 2:3] * boxes_a[:, 3:4]
    area_b = (boxes_b[:, 2:3] * boxes_b[:, 3:4]).T
    union = area_a + area_b - inter
    return np.where(union > 0, inter / union, 0.0)


def _prepare_seq_data(gt_path: str, ts_path: str) -> Dict:
    gt_frames = _load_mot_txt(gt_path, is_gt=True)
    ts_frames = _load_mot_txt(ts_path, is_gt=False)

    all_frames = sorted(set(gt_frames.keys()) | set(ts_frames.keys()))
    gt_id_map = {}
    ts_id_map = {}

    gt_ids_list = []
    tracker_ids_list = []
    sim_scores_list = []
    num_gt_dets = 0
    num_tracker_dets = 0

    for fid in all_frames:
        g_ids, g_boxes = gt_frames.get(fid, (np.empty((0,), dtype=np.int64), np.empty((0, 4), dtype=np.float64)))
        t_ids, t_boxes = ts_frames.get(fid, (np.empty((0,), dtype=np.int64), np.empty((0, 4), dtype=np.float64)))

        mapped_g = []
        for gid in g_ids:
            if gid not in gt_id_map:
                gt_id_map[gid] = len(gt_id_map)
            mapped_g.append(gt_id_map[gid])

        mapped_t = []
        for tid in t_ids:
            if tid not in ts_id_map:
                ts_id_map[tid] = len(ts_id_map)
            mapped_t.append(ts_id_map[tid])

        g_arr = np.array(mapped_g, dtype=np.int64)
        t_arr = np.array(mapped_t, dtype=np.int64)
        sim = _box_iou_xywh(g_boxes, t_boxes)

        gt_ids_list.append(g_arr)
        tracker_ids_list.append(t_arr)
        sim_scores_list.append(sim)
        num_gt_dets += len(g_arr)
        num_tracker_dets += len(t_arr)

    return {
        "num_timesteps": len(all_frames),
        "num_gt_ids": len(gt_id_map),
        "num_tracker_ids": len(ts_id_map),
        "num_gt_dets": num_gt_dets,
        "num_tracker_dets": num_tracker_dets,
        "gt_ids": gt_ids_list,
        "tracker_ids": tracker_ids_list,
        "similarity_scores": sim_scores_list,
    }


def evaluate_hota_directory(
    gt_root: str,
    ts_dir: str,
    gt_filename: str = "gt/gt.txt",
    seq_names: Optional[List[str]] = None,
) -> Dict[str, float]:
    """Evaluate official TrackEval HOTA, DetA, AssA, LocA over all matching sequences.

    Args:
        gt_root: Directory containing per-sequence folders (e.g. `dataset/UAVSwarm/test`).
        ts_dir: Directory containing `<seq_name>.txt` tracking output files.
        gt_filename: Relative path inside each sequence folder to ground truth.
        seq_names: Optional explicit list of sequence names.

    Returns:
        Dictionary of summary percentages (`HOTA`, `DetA`, `AssA`, `LocA`, `DetRe`, `DetPr`, `AssRe`, `AssPr`).
    """
    # Compatibility shim for upstream TrackEval on NumPy >= 1.24 / 2.x (RTX 5050, Jetson Thor)
    if not hasattr(np, "float"):
        np.float = float
    if not hasattr(np, "int"):
        np.int = int
    from trackeval.metrics.hota import HOTA

    metric = HOTA()
    gt_files = {}
    for gt_path in sorted(glob.glob(os.path.join(gt_root, "*", gt_filename))):
        seq = os.path.basename(os.path.dirname(os.path.dirname(gt_path)))
        gt_files[seq] = gt_path

    if seq_names is None:
        seq_names = sorted(gt_files.keys())

    seq_results = {}
    for seq in seq_names:
        if seq not in gt_files:
            continue
        ts_path = os.path.join(ts_dir, "{}.txt".format(seq))
        seq_data = _prepare_seq_data(gt_files[seq], ts_path)
        seq_results[seq] = metric.eval_sequence(seq_data)

    if not seq_results:
        return {}

    combined = metric.combine_sequences(seq_results)
    # TrackEval HOTA arrays span alpha = 0.05..0.95 in 0.05 steps (19 thresholds).
    # Standard TrackEval summary takes the mean over all 19 alpha thresholds (index 9 is alpha=0.50).
    return {
        "HOTA": float(np.mean(combined["HOTA"]) * 100.0),
        "DetA": float(np.mean(combined["DetA"]) * 100.0),
        "AssA": float(np.mean(combined["AssA"]) * 100.0),
        "LocA": float(np.mean(combined["LocA"]) * 100.0),
        "DetRe": float(np.mean(combined["DetRe"]) * 100.0),
        "DetPr": float(np.mean(combined["DetPr"]) * 100.0),
        "AssRe": float(np.mean(combined["AssRe"]) * 100.0),
        "AssPr": float(np.mean(combined["AssPr"]) * 100.0),
        "HOTA_50": float(combined["HOTA"][9] * 100.0),
        "DetA_50": float(combined["DetA"][9] * 100.0),
        "AssA_50": float(combined["AssA"][9] * 100.0),
    }
