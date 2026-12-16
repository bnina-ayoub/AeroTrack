import argparse
from collections import OrderedDict, defaultdict
import glob
import json
import math
import os
from pathlib import Path
import random
import re
import sys
from time import time

import cv2
import motmetrics as mm
import numpy as np
import torch
import torch.backends.cudnn as cudnn
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from loguru import logger

# -----------------------------------------------------------------------------
# 1. Environment & Path Configuration
# -----------------------------------------------------------------------------
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

BYTETRACK_SUBMODULE = os.path.join(ROOT, "third_party", "ByteTrack")
if os.path.exists(BYTETRACK_SUBMODULE) and BYTETRACK_SUBMODULE not in sys.path:
    sys.path.append(BYTETRACK_SUBMODULE)

# -----------------------------------------------------------------------------
# 2. AeroTrack Imports
# -----------------------------------------------------------------------------
from aerotrack.utils.platform import default_dist_backend, get_platform_info, preload_torch_cpp_symbols

preload_torch_cpp_symbols()

from aerotrack.core import launch
from aerotrack.exp import get_exp
from aerotrack.utils import fuse_model, get_model_info, setup_logger
from aerotrack.utils.energy import EnergyMonitor
from aerotrack.utils.hota_eval import evaluate_hota_directory
from aerotrack.evaluators import MOTEvaluator
from aerotrack.evaluators.mot_evaluator import summarize_frame_latency_records
from aerotrack.utils.visualize import plot_tracking


def make_parser():
    parser = argparse.ArgumentParser("AeroTrack Evaluation & Tracking")
    parser.add_argument("-expn", "--experiment-name", type=str, default=None)
    parser.add_argument("-n", "--name", type=str, default=None, help="model name")
    parser.add_argument("--dist-backend", default=default_dist_backend(), type=str, help="distributed backend")
    parser.add_argument("--dist-url", default=None, type=str, help="url used to set up distributed training")
    parser.add_argument("-b", "--batch-size", type=int, default=1, help="batch size")
    parser.add_argument("-d", "--devices", default=1, type=int, help="device count")
    parser.add_argument("--local_rank", default=0, type=int, help="local rank")
    parser.add_argument("--num_machines", default=1, type=int, help="num nodes")
    parser.add_argument("--machine_rank", default=0, type=int, help="node rank")
    parser.add_argument("-f", "--exp_file", default=None, type=str, help="experiment description file")
    parser.add_argument("--fp16", dest="fp16", default=False, action="store_true", help="FP16 evaluation")
    parser.add_argument("--fuse", dest="fuse", default=False, action="store_true", help="Fuse conv and bn")
    parser.add_argument("--trt", dest="trt", default=False, action="store_true", help="Use TensorRT engines")
    parser.add_argument(
        "--trt_mode",
        type=str,
        default="dual",
        choices=["dual", "single_baseline"],
        help="TensorRT engine mode: dual (early+deep) or single_baseline (exit-free 28.24 GFLOPs)",
    )
    parser.add_argument("--trt_early", type=str, default="early_stage_fp16.trt", help="Early-stage TRT engine path")
    parser.add_argument("--trt_deep", type=str, default="deep_stage_fp16.trt", help="Deep-stage TRT engine path")
    parser.add_argument("--trt_single", type=str, default="baseline_single_fp16.trt", help="Single-engine baseline TRT path")
    parser.add_argument(
        "--exit_mode",
        type=str,
        default=None,
        choices=["adaptive", "always_early", "always_full"],
        help="Override exit routing mode (adaptive, always_early for standalone exit-head AP, or always_full)",
    )
    parser.add_argument(
        "--no_strict_empty_exit",
        dest="strict_empty_exit",
        default=True,
        action="store_false",
        help="Disable strict zeroing of early-head predictions on EE_empty frames",
    )
    parser.add_argument("--torchscript", dest="torchscript", default=False, action="store_true")
    parser.add_argument("--test", dest="test", default=False, action="store_true")
    parser.add_argument("--speed", dest="speed", default=False, action="store_true")
    parser.add_argument("opts", help="Modify config options using the command-line", default=None, nargs=argparse.REMAINDER)
    parser.add_argument("-c", "--ckpt", default=None, type=str, help="checkpoint for PyTorch eval")
    parser.add_argument("--conf", default=0.01, type=float, help="pre-NMS confidence threshold")
    parser.add_argument("--nms", default=0.69, type=float, help="NMS IoU threshold")
    parser.add_argument("--tsize", default=640, type=int, help="test image size")
    parser.add_argument("--seed", default=None, type=int, help="eval seed")
    parser.add_argument("--warmup_frames", type=int, default=20, help="per-sequence warmup frames excluded from latency")
    parser.add_argument("--track_thresh", type=float, default=0.6, help="tracking high-confidence threshold")
    parser.add_argument("--track_buffer", type=int, default=30, help="frames to retain lost tracks")
    parser.add_argument("--match_thresh", type=float, default=0.97, help="primary association cost threshold")
    parser.add_argument("--min-box-area", type=float, default=50, help="filter out tiny output boxes")
    parser.add_argument("--mot20", dest="mot20", default=False, action="store_true")
    parser.add_argument(
        "--distance",
        type=str,
        default="nwd",
        choices=["nwd", "iou", "cbiou", "giou", "diou"],
        help="association distance metric",
    )
    parser.add_argument("--nwd_c", type=float, default=12.8, help="NWD scale constant C in pixels")
    parser.add_argument("--cbiou_b", type=float, default=0.3, help="C-BIoU stage-1 buffer ratio")
    parser.add_argument("--cbiou_b2", type=float, default=0.5, help="C-BIoU stage-2 buffer ratio")
    parser.add_argument(
        "--tracker",
        type=str,
        default="bytetrack",
        choices=["bytetrack", "sort", "deepsort", "ocsort", "motdt"],
        help="tracking algorithm",
    )
    parser.add_argument("--reid-weights", type=str, default="weights/pretrained/ckpt.t7")
    parser.add_argument("--save_vis", dest="save_vis", default=False, action="store_true")
    parser.add_argument("--vis_output", type=str, default=None)
    parser.add_argument("--vis_video", dest="vis_video", default=False, action="store_true")
    parser.add_argument("--vis_fps", type=int, default=30)
    parser.add_argument("--early_exit", dest="early_exit", default=False, action="store_true", help="Enable early exit")
    parser.add_argument("--monitor_energy", dest="monitor_energy", default=False, action="store_true")
    parser.add_argument("--compute_hota", dest="compute_hota", default=True, action="store_true")
    parser.add_argument("--no_hota", dest="compute_hota", action="store_false")
    return parser


def compare_dataframes(gts, ts):
    accs, names = [], []
    logger.info("Comparing groundtruth and test dataframes.")
    for k, tsacc in ts.items():
        if k in gts:
            accs.append(mm.utils.compare_to_groundtruth(gts[k], tsacc, "iou", distth=0.5))
            names.append(k)
        else:
            logger.warning("No ground truth for {}, skipping.".format(k))
    return accs, names


def parse_gflops_from_model_info(model_info):
    match = re.search(r"Gflops:\s*([0-9]+(?:\.[0-9]+)?)", model_info)
    return float(match.group(1)) if match else None


def compute_effective_gflops(early_count, total_count, full_network_gflops, p3_only_gflops):
    if total_count <= 0:
        raise ValueError("total_count must be > 0.")
    exit_rate = early_count / float(total_count)
    effective_gflops = (exit_rate * p3_only_gflops) + ((1.0 - exit_rate) * full_network_gflops)
    gflops_reduction = (1.0 - (effective_gflops / full_network_gflops)) * 100.0
    return effective_gflops, gflops_reduction, exit_rate


def ensure_coco_json_exists(data_dir, json_filename, is_mot20=False):
    annotations_dir = os.path.join(data_dir, "annotations")
    json_path = os.path.join(annotations_dir, json_filename)
    if os.path.exists(json_path):
        try:
            with open(json_path, "r") as f:
                data = json.load(f)
                if "annotations" in data and len(data["annotations"]) > 0:
                    return
        except Exception:
            pass
    os.makedirs(annotations_dir, exist_ok=True)
    source_dir = os.path.join(data_dir, "test")
    if not os.path.exists(source_dir):
        logger.error("Source folder not found: {}".format(source_dir))
        return
    out = {"images": [], "annotations": [], "videos": [], "categories": [{"id": 1, "name": "UAV"}]}
    image_cnt, ann_cnt, video_cnt, tid_curr, tid_last = 0, 0, 0, 0, -1
    for seq in sorted(os.listdir(source_dir)):
        if ".DS_Store" in seq:
            continue
        video_cnt += 1
        out["videos"].append({"id": video_cnt, "file_name": seq})
        seq_path = os.path.join(source_dir, seq)
        img_path = os.path.join(seq_path, "img1")
        ann_path = os.path.join(seq_path, "gt/gt.txt")
        num_images = len([img for img in os.listdir(img_path) if "jpg" in img])
        for i in range(num_images):
            img_file = os.path.join(img_path, "{:06d}.jpg".format(i + 1))
            img = cv2.imread(img_file)
            if img is None:
                continue
            height, width = img.shape[:2]
            out["images"].append({
                "file_name": "{}/img1/{:06d}.jpg".format(seq, i + 1),
                "id": image_cnt + i + 1,
                "frame_id": i + 1,
                "prev_image_id": image_cnt + i if i > 0 else -1,
                "next_image_id": image_cnt + i + 2 if i < num_images - 1 else -1,
                "video_id": video_cnt,
                "height": height,
                "width": width,
            })
        if os.path.exists(ann_path):
            anns = np.loadtxt(ann_path, dtype=np.float32, delimiter=",")
            if anns.ndim == 1:
                anns = np.expand_dims(anns, axis=0)
            for i in range(anns.shape[0]):
                frame_id = int(anns[i][0])
                track_id = int(anns[i][1])
                ann_cnt += 1
                if track_id != tid_last:
                    tid_curr += 1
                    tid_last = track_id
                out["annotations"].append({
                    "id": ann_cnt,
                    "category_id": 1,
                    "image_id": image_cnt + frame_id,
                    "track_id": tid_curr,
                    "bbox": anns[i][2:6].tolist(),
                    "conf": float(anns[i][6]) if anns.shape[1] > 6 else 1.0,
                    "iscrowd": 0,
                    "area": float(anns[i][4] * anns[i][5]),
                })
        image_cnt += num_images
    with open(json_path, "w") as f:
        json.dump(out, f)


def _load_tracking_results(result_txt_path):
    tracks_by_frame = defaultdict(lambda: {"tlwhs": [], "track_ids": [], "scores": []})
    with open(result_txt_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            fields = line.split(",")
            if len(fields) < 7:
                continue
            frame_id = int(float(fields[0]))
            track_id = int(float(fields[1]))
            tracks_by_frame[frame_id]["tlwhs"].append([float(fields[2]), float(fields[3]), float(fields[4]), float(fields[5])])
            tracks_by_frame[frame_id]["track_ids"].append(track_id)
            tracks_by_frame[frame_id]["scores"].append(float(fields[6]))
    return tracks_by_frame


def _load_branch_results(branch_csv_path):
    branch_by_frame = {}
    if not os.path.exists(branch_csv_path):
        return branch_by_frame
    with open(branch_csv_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("frame,"):
                continue
            parts = line.split(",")
            branch_by_frame[int(float(parts[0]))] = parts[1].strip()
    return branch_by_frame


def _build_sequence_frames_from_annotations(data_dir, split_name, ann_file):
    ann_path = os.path.join(data_dir, "annotations", ann_file)
    with open(ann_path, "r") as f:
        ann = json.load(f)
    seq_frames = defaultdict(list)
    for image_info in ann.get("images", []):
        file_name = image_info.get("file_name", "")
        if not file_name:
            continue
        seq_frames[file_name.split("/")[0]].append(
            (int(image_info.get("frame_id", 0)), os.path.join(data_dir, split_name, file_name))
        )
    for seq_name in seq_frames:
        seq_frames[seq_name].sort(key=lambda x: x[0])
    return seq_frames


def append_branch_telemetry(vis_frame, frame_id, pipeline_fps, target_count, branch_label):
    base_string = "frame: {} fps: {:.2f} num: {}".format(frame_id, pipeline_fps, target_count)
    offset_x = cv2.getTextSize(base_string, cv2.FONT_HERSHEY_PLAIN, 2, 2)[0][0] + 6
    cv2.putText(vis_frame, ", {}".format(branch_label), (offset_x, 30), cv2.FONT_HERSHEY_PLAIN, 2, (0, 0, 255), 2)


def render_tracking_visualizations(exp, results_folder, vis_output_dir, pipeline_fps, make_video=False, video_fps=30):
    split_name = "test" if exp.val_ann == "test.json" else "train"
    seq_frames = _build_sequence_frames_from_annotations(exp.data_dir, split_name, exp.val_ann)
    os.makedirs(vis_output_dir, exist_ok=True)
    for result_txt in sorted(glob.glob(os.path.join(results_folder, "*.txt"))):
        seq_name = os.path.splitext(os.path.basename(result_txt))[0]
        if seq_name not in seq_frames:
            continue
        tracks_by_frame = _load_tracking_results(result_txt)
        branch_by_frame = _load_branch_results(os.path.join(results_folder, "{}_branch.csv".format(seq_name)))
        seq_out_dir = os.path.join(vis_output_dir, seq_name)
        os.makedirs(seq_out_dir, exist_ok=True)
        video_writer = None
        video_path = os.path.join(vis_output_dir, "{}.mp4".format(seq_name))
        for frame_id, image_path in seq_frames[seq_name]:
            frame = cv2.imread(image_path)
            if frame is None:
                continue
            ft = tracks_by_frame.get(frame_id)
            branch_label = branch_by_frame.get(frame_id, "Full")
            vis_frame = plot_tracking(
                frame,
                [] if ft is None else ft["tlwhs"],
                [] if ft is None else ft["track_ids"],
                scores=None if ft is None else ft["scores"],
                frame_id=frame_id,
                fps=pipeline_fps,
            )
            append_branch_telemetry(vis_frame, frame_id, pipeline_fps, 0 if ft is None else len(ft["tlwhs"]), branch_label)
            cv2.imwrite(os.path.join(seq_out_dir, os.path.basename(image_path)), vis_frame)
            if make_video:
                if video_writer is None:
                    video_writer = cv2.VideoWriter(
                        video_path, cv2.VideoWriter_fourcc(*"mp4v"), float(video_fps), (vis_frame.shape[1], vis_frame.shape[0])
                    )
                video_writer.write(vis_frame)
        if video_writer is not None:
            video_writer.release()


@logger.catch
def main(exp, args, num_gpu):
    if args.seed is not None:
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        cudnn.deterministic = True

    if args.trt and args.trt_mode == "single_baseline":
        mode_name = "original_single"
    elif args.exit_mode == "always_early":
        mode_name = "exit_only"
    elif args.early_exit or args.exit_mode == "adaptive":
        mode_name = "early_exit"
    else:
        mode_name = "exit_disabled"

    args.experiment_name = "{}_{}_{}_{}".format(args.experiment_name, args.tracker, mode_name, args.distance)
    is_distributed = num_gpu > 1
    cudnn.benchmark = True
    rank = args.local_rank

    file_name = os.path.join(exp.output_dir, args.experiment_name)
    if rank == 0:
        os.makedirs(file_name, exist_ok=True)
    results_folder = os.path.join(file_name, "track_results")
    os.makedirs(results_folder, exist_ok=True)

    setup_logger(file_name, distributed_rank=rank, filename="val_log.txt", mode="a")
    logger.info("Platform Info: {}".format(get_platform_info()))
    logger.info("Args: {}".format(args))

    if args.conf is not None:
        exp.test_conf = args.conf
    if args.nms is not None:
        exp.nmsthre = args.nms
    if args.tsize is not None:
        exp.test_size = (args.tsize, args.tsize)
    exp.early_exit_enabled = args.early_exit or (args.exit_mode in ("adaptive", "always_early"))

    model = exp.get_model()
    model_info = get_model_info(model, exp.test_size)
    logger.info("Model Summary: {}".format(model_info))
    full_network_gflops = getattr(exp, "full_network_gflops", parse_gflops_from_model_info(model_info))
    original_detector_gflops = getattr(exp, "original_detector_gflops", 28.24)
    p3_only_gflops = getattr(exp, "p3_only_gflops", None)

    ensure_coco_json_exists(exp.data_dir, exp.val_ann, args.mot20)
    val_loader = exp.get_eval_loader(args.batch_size, is_distributed, args.test)

    evaluator = MOTEvaluator(
        args=args,
        dataloader=val_loader,
        img_size=exp.test_size,
        confthre=exp.test_conf,
        nmsthre=exp.nmsthre,
        num_classes=exp.num_classes,
    )

    torch.cuda.set_device(rank)
    model.cuda(rank)
    model.eval()
    trt_file = None
    decoder = None

    if args.trt:
        from tools.dual_model_loader import DualTRTModel, SingleTRTModel

        if args.trt_mode == "single_baseline":
            logger.info("Loading Original Single-Engine TensorRT Baseline ({})...".format(args.trt_single))
            model = SingleTRTModel(args.trt_single, num_classes=exp.num_classes, img_hw=exp.test_size)
        else:
            logger.info("Loading Dual-Engine TensorRT Pipeline ({}, {})...".format(args.trt_early, args.trt_deep))
            original_model = exp.get_model()
            model = DualTRTModel(
                args.trt_early,
                args.trt_deep,
                num_classes=exp.num_classes,
                img_hw=exp.test_size,
                gate=original_model.decision_gate,
                early_exit_enabled=exp.early_exit_enabled,
                exit_mode=args.exit_mode,
                strict_empty_exit=args.strict_empty_exit,
            )
            model.head = original_model.head
            model.head.decode_in_inference = False
        decoder = None
        model.cuda(rank)
    else:
        if not args.speed:
            ckpt_file = os.path.join(file_name, "best_ckpt.pth.tar") if args.ckpt is None else args.ckpt
            logger.info("Loading PyTorch checkpoint: {}".format(ckpt_file))
            try:
                ckpt = torch.load(ckpt_file, map_location="cuda:{}".format(rank), weights_only=False)
            except TypeError:
                ckpt = torch.load(ckpt_file, map_location="cuda:{}".format(rank))
            state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
            model_state = model.state_dict()
            for k in list(state_dict.keys()):
                if "relative_position_bias_table" in k and k in model_state:
                    if state_dict[k].shape != model_state[k].shape:
                        num_heads = state_dict[k].shape[1]
                        s_ckpt = int(math.sqrt(state_dict[k].shape[0]))
                        s_model = int(math.sqrt(model_state[k].shape[0]))
                        table = state_dict[k].view(s_ckpt, s_ckpt, num_heads).permute(2, 0, 1).unsqueeze(0)
                        table = F.interpolate(table, size=(s_model, s_model), mode="bicubic", align_corners=False)
                        state_dict[k] = table.squeeze(0).permute(1, 2, 0).view(-1, num_heads)
            model.load_state_dict(state_dict, strict=False)
            model.strict_empty_exit = args.strict_empty_exit

    if is_distributed:
        model = DDP(model, device_ids=[rank])
    if args.fuse and not args.trt:
        model = fuse_model(model)
    if args.fp16 and not args.trt:
        model = model.half()
    if args.torchscript:
        if args.trt:
            raise ValueError("--torchscript cannot be used together with --trt.")
        model = torch.jit.script(model)

    torch.cuda.synchronize()
    energy_monitor = EnergyMonitor(sample_interval_s=0.5) if (args.monitor_energy and rank == 0) else None
    if energy_monitor is not None:
        energy_monitor.start()

    t0 = time()
    evaluation_method = {
        "bytetrack": evaluator.evaluate,
        "sort": evaluator.evaluate_sort,
        "ocsort": evaluator.evaluate_ocsort,
        "deepsort": evaluator.evaluate_deepsort,
        "motdt": evaluator.evaluate_motdt,
    }[args.tracker]
    evaluation_kwargs = {
        "model": model,
        "distributed": is_distributed,
        "half": args.fp16,
        "trt_file": trt_file,
        "decoder": decoder,
        "test_size": exp.test_size,
        "result_folder": results_folder,
    }
    if args.tracker in ("deepsort", "motdt"):
        evaluation_kwargs["model_folder"] = args.reid_weights

    inference_ctx = getattr(torch, "inference_mode", torch.no_grad)
    try:
        with inference_ctx():
            ap50_95, ap50, summary_coco = evaluation_method(**evaluation_kwargs)
    finally:
        energy_summary = energy_monitor.stop() if energy_monitor is not None else None
    t1 = time()

    total_time = t1 - t0
    records = getattr(evaluator, "last_frame_latency_records", [])
    valid_frames = len(records)
    if valid_frames > 0:
        hw_latency = sum(r["latency_ms"] for r in records) / valid_frames
        hw_fps = 1000.0 / hw_latency
        e2e_latency = getattr(evaluator, "last_e2e_latency_ms", (total_time / valid_frames) * 1000.0)
        e2e_fps = 1000.0 / max(e2e_latency, 1e-9)
        pipeline_latency = (total_time / valid_frames) * 1000.0
        pipeline_fps = valid_frames / max(total_time, 1e-9)
    else:
        num_frames = max(len(val_loader.dataset), 1)
        hw_latency = (total_time / num_frames) * 1000.0
        hw_fps = 1000.0 / hw_latency
        e2e_latency = hw_latency
        e2e_fps = hw_fps
        pipeline_latency = hw_latency
        pipeline_fps = hw_fps

    logger.info("\n" + str(summary_coco))

    # Save per-frame latency CSV
    if records:
        latency_csv = os.path.join(file_name, "per_frame_latency_log.csv")
        with open(latency_csv, "w") as f:
            f.write("sequence,frame_id,latency_ms,infer_nms_ms,track_ms,h2d_ms,data_load_ms,e2e_latency_ms,early_exit,exit_reason\n")
            for r in records:
                f.write(
                    "{},{},{:.4f},{:.4f},{:.4f},{:.4f},{:.4f},{:.4f},{},{}\n".format(
                        r["sequence"], r["frame_id"], r["latency_ms"], r["infer_nms_ms"], r["track_ms"],
                        r["h2d_ms"], r["data_load_ms"], r["e2e_latency_ms"], int(r["early_exit"]), r["exit_reason"]
                    )
                )

    # Early exit stats & reason breakdown
    total_early, total_total = 0, 0
    effective_gflops, gflops_reduction, exit_rate = None, None, 0.0
    if hasattr(evaluator, "last_early_stats"):
        stats = evaluator.last_early_stats
        reason_stats = getattr(evaluator, "last_reason_stats", {})
        early_stats_csv = os.path.join(file_name, "early_exit_stats.csv")
        csv_lines = ["sequence,early_exits,total_frames,early_exit_ratio,EE_empty,EE_confident,Full_no_conf,Full_large_area,Full_uncertain\n"]
        for vname in sorted(stats.keys()):
            s = stats[vname]
            if s["total"] > 0:
                ratio = s["early"] / float(s["total"])
                total_early += s["early"]
                total_total += s["total"]
                rs = reason_stats.get(vname, {})
                csv_lines.append(
                    "{},{},{},{:.6f},{},{},{},{},{}\n".format(
                        vname, s["early"], s["total"], ratio,
                        rs.get("EE_empty", 0), rs.get("EE_confident", 0),
                        rs.get("Full_no_conf", 0), rs.get("Full_large_area", 0), rs.get("Full_uncertain", 0),
                    )
                )
        with open(early_stats_csv, "w") as f:
            f.writelines(csv_lines)
        if args.trt and args.trt_mode == "single_baseline":
            effective_gflops = float(original_detector_gflops)
            gflops_reduction = 0.0
            exit_rate = 0.0
            logger.info(
                "Original Single-Engine Baseline | Effective GFLOPs: {:.2f} (0% overhead vs itself)".format(
                    effective_gflops
                )
            )
        elif total_total > 0 and full_network_gflops is not None and p3_only_gflops is not None:
            effective_gflops, gflops_reduction, exit_rate = compute_effective_gflops(
                total_early, total_total, full_network_gflops, p3_only_gflops
            )
            logger.info(
                "Early exits {}/{} ({:.2%}) | Effective GFLOPs: {:.2f} | Reduction vs Full: {:.2f}%".format(
                    total_early, total_total, exit_rate, effective_gflops, gflops_reduction
                )
            )

    # CLEAR MOT + IDF1 evaluation
    mm.lap.default_solver = "lap"
    gt_type = "_val_half" if exp.val_ann == "val_half.json" else ""
    split_folder = "test" if exp.val_ann == "test.json" else "train"
    gt_pattern = os.path.join(exp.data_dir, split_folder, "*/gt/gt{}.txt".format(gt_type))
    gtfiles = sorted(glob.glob(gt_pattern))
    tsfiles = sorted([f for f in glob.glob(os.path.join(results_folder, "*.txt")) if not os.path.basename(f).startswith("eval")])

    gt = OrderedDict([(Path(f).parent.parent.name, mm.io.loadtxt(f, fmt="mot15-2D", min_confidence=1)) for f in gtfiles])
    ts = OrderedDict([(os.path.splitext(Path(f).name)[0], mm.io.loadtxt(f, fmt="mot15-2D", min_confidence=-1)) for f in tsfiles])

    mh = mm.metrics.create()
    accs, names = compare_dataframes(gt, ts)
    metrics = mm.metrics.motchallenge_metrics + ["num_objects"]
    summary_df = mh.compute_many(accs, names=names, metrics=metrics, generate_overall=True)

    div_dict = {
        "num_objects": ["num_false_positives", "num_misses", "num_switches", "num_fragmentations"],
        "num_unique_objects": ["mostly_tracked", "partially_tracked", "mostly_lost"],
    }
    for divisor, cols in div_dict.items():
        for col in cols:
            summary_df[col] = summary_df[col] / summary_df[divisor]

    # Official TrackEval HOTA / DetA / AssA / LocA
    hota_res = {}
    if args.compute_hota:
        try:
            hota_res = evaluate_hota_directory(
                gt_root=os.path.join(exp.data_dir, split_folder),
                ts_dir=results_folder,
                gt_filename="gt/gt{}.txt".format(gt_type),
                seq_names=names,
            )
            for k, v in hota_res.items():
                summary_df.loc["OVERALL", k] = round(v, 3)
            logger.info(
                "TrackEval | HOTA: {:.2f}% | DetA: {:.2f}% | AssA: {:.2f}% | LocA: {:.2f}%".format(
                    hota_res.get("HOTA", 0.0), hota_res.get("DetA", 0.0), hota_res.get("AssA", 0.0), hota_res.get("LocA", 0.0)
                )
            )
        except Exception as exc:
            logger.warning("TrackEval HOTA computation skipped: {}".format(exc))

    summary_df.loc["OVERALL", "COCO_AP50_95"] = round(float(ap50_95) * 100.0, 2)
    summary_df.loc["OVERALL", "COCO_AP50"] = round(float(ap50) * 100.0, 2)
    summary_df.loc["OVERALL", "HW_Latency_ms"] = round(hw_latency, 3)
    summary_df.loc["OVERALL", "HW_FPS"] = round(hw_fps, 2)
    summary_df.loc["OVERALL", "E2E_Latency_ms"] = round(e2e_latency, 3)
    summary_df.loc["OVERALL", "E2E_FPS"] = round(e2e_fps, 2)
    summary_df.loc["OVERALL", "Pipeline_Latency_ms"] = round(pipeline_latency, 3)
    summary_df.loc["OVERALL", "Pipeline_FPS"] = round(pipeline_fps, 2)

    frame_latency_summary = summarize_frame_latency_records(records)
    if frame_latency_summary is not None:
        bf, wf = frame_latency_summary["best"], frame_latency_summary["worst"]
        summary_df.loc["OVERALL", "Best_Frame_Latency_ms"] = round(bf["latency_ms"], 3)
        summary_df.loc["OVERALL", "Worst_Frame_Latency_ms"] = round(wf["latency_ms"], 3)

    if energy_summary is not None:
        summary_df.loc["OVERALL", "Energy_Total_J"] = round(energy_summary.energy_j, 2)
        summary_df.loc["OVERALL", "Energy_Per_Frame_mJ"] = round((energy_summary.energy_j / max(valid_frames, 1)) * 1000.0, 2)
        summary_df.loc["OVERALL", "Avg_Power_W"] = round(energy_summary.average_power_w, 2)
        summary_df.loc["OVERALL", "Peak_Power_W"] = round(energy_summary.peak_power_w, 2)
        summary_df.loc["OVERALL", "Power_Rail"] = energy_summary.power_rail
        summary_df.loc["OVERALL", "Energy_Backend"] = energy_summary.backend
        summary_df.loc["OVERALL", "Energy_Samples"] = int(energy_summary.sample_count)
        if energy_summary.avg_gpu_clock_mhz is not None:
            summary_df.loc["OVERALL", "Avg_GPU_Clock_MHz"] = round(energy_summary.avg_gpu_clock_mhz, 1)
            summary_df.loc["OVERALL", "Min_GPU_Clock_MHz"] = round(energy_summary.min_gpu_clock_mhz, 1)
            summary_df.loc["OVERALL", "Max_GPU_Clock_MHz"] = round(energy_summary.max_gpu_clock_mhz, 1)
        if energy_summary.peak_gpu_temp_c is not None:
            summary_df.loc["OVERALL", "Peak_GPU_Temp_C"] = round(energy_summary.peak_gpu_temp_c, 1)
        if energy_summary.throttling_detected is not None:
            summary_df.loc["OVERALL", "Throttling_Detected"] = bool(energy_summary.throttling_detected)
            summary_df.loc["OVERALL", "Throttle_Reasons"] = energy_summary.throttle_reasons

    if total_total > 0:
        summary_df.loc["OVERALL", "Early_Exits"] = int(total_early)
        summary_df.loc["OVERALL", "Total_Frames"] = int(total_total)
        summary_df.loc["OVERALL", "Early_Exit_Ratio"] = round(exit_rate, 4)
        if effective_gflops is not None:
            summary_df.loc["OVERALL", "Effective_GFLOPs"] = round(effective_gflops, 2)
            summary_df.loc["OVERALL", "GFLOPs_Reduction_%"] = round(gflops_reduction, 2)

    fmt = mh.formatters
    for k in ["num_false_positives", "num_misses", "num_switches", "num_fragmentations", "mostly_tracked", "partially_tracked", "mostly_lost"]:
        fmt[k] = fmt["mota"]

    print(mm.io.render_summary(summary_df, formatters=fmt, namemap=mm.io.motchallenge_metric_names))
    summary_df.to_csv(os.path.join(file_name, "mot_evaluation_metrics.csv"))

    if rank == 0 and args.save_vis:
        render_tracking_visualizations(
            exp,
            results_folder,
            args.vis_output if args.vis_output else os.path.join(file_name, "track_vis"),
            pipeline_fps=hw_fps,
            make_video=args.vis_video,
            video_fps=args.vis_fps,
        )

    logger.info(
        "Done | GPU Latency: {:.2f} ms ({:.1f} FPS) | E2E Latency: {:.2f} ms ({:.1f} FPS) | AP50: {:.2f}% | AP50:95: {:.2f}%".format(
            hw_latency, hw_fps, e2e_latency, e2e_fps, ap50 * 100.0, ap50_95 * 100.0
        )
    )


if __name__ == "__main__":
    args = make_parser().parse_args()
    exp = get_exp(args.exp_file, args.name)
    exp.merge(args.opts)
    if not args.experiment_name:
        args.experiment_name = exp.exp_name
    num_gpu = torch.cuda.device_count() if args.devices is None else args.devices
    launch(main, num_gpu, args.num_machines, args.machine_rank, backend=args.dist_backend, dist_url=args.dist_url, args=(exp, args, num_gpu))
