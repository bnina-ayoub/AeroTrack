from collections import defaultdict
import contextlib
import io
import itertools
import json
import os
import tempfile
import time

from loguru import logger
from tqdm import tqdm
import torch

from aerotrack.utils import (
    gather,
    is_main_process,
    postprocess,
    synchronize,
    time_synchronized,
    xyxy2xywh,
)
from aerotrack.tracker.byte_tracker import BYTETracker
from aerotrack.tracker.sort_tracker.sort import Sort
from aerotrack.tracker.deepsort_tracker.deepsort import DeepSort
from aerotrack.tracker.ocsort_tracker.ocsort import OCSort
from aerotrack.tracker.motdt_tracker.motdt_tracker import OnlineTracker


def _sync_perf():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter()


def write_results(filename, results):
    save_format = "{frame},{id},{x1},{y1},{w},{h},{s},-1,-1,-1\n"
    logger.info("saving results to {}".format(os.path.abspath(filename)))
    with open(filename, "w") as f:
        for frame_id, tlwhs, track_ids, scores in results:
            for tlwh, track_id, score in zip(tlwhs, track_ids, scores):
                if track_id < 0:
                    continue
                x1, y1, w, h = tlwh
                line = save_format.format(
                    frame=frame_id,
                    id=track_id,
                    x1=round(float(x1), 1),
                    y1=round(float(y1), 1),
                    w=round(float(w), 1),
                    h=round(float(h), 1),
                    s=round(float(score), 2),
                )
                f.write(line)


def write_results_no_score(filename, results):
    save_format = "{frame},{id},{x1},{y1},{w},{h},-1,-1,-1,-1\n"
    logger.info("saving results to {}".format(os.path.abspath(filename)))
    with open(filename, "w") as f:
        for frame_id, tlwhs, track_ids in results:
            for tlwh, track_id in zip(tlwhs, track_ids):
                if track_id < 0:
                    continue
                x1, y1, w, h = tlwh
                line = save_format.format(
                    frame=frame_id,
                    id=track_id,
                    x1=round(float(x1), 1),
                    y1=round(float(y1), 1),
                    w=round(float(w), 1),
                    h=round(float(h), 1),
                )
                f.write(line)


def summarize_frame_latency_records(frame_latency_records):
    if not frame_latency_records:
        return None
    best_record = min(frame_latency_records, key=lambda record: record["latency_ms"])
    worst_record = max(frame_latency_records, key=lambda record: record["latency_ms"])
    return {
        "count": len(frame_latency_records),
        "best": best_record,
        "worst": worst_record,
    }


def _import_coco_eval():
    try:
        from aerotrack.layers import COCOeval_opt as COCOeval
        return COCOeval
    except Exception:
        from pycocotools.cocoeval import COCOeval
        return COCOeval


class MOTEvaluator(object):
    """Unified MOT & COCO AP Evaluator supporting ByteTrack, SORT, DeepSORT, OC-SORT, and MOTDT."""

    def __init__(self, args, dataloader, img_size, confthre, nmsthre, num_classes):
        self.dataloader = dataloader
        self.img_size = img_size
        self.confthre = confthre
        self.nmsthre = nmsthre
        self.num_classes = num_classes
        self.args = args

    def estimate_flops_reduction(self, early_count, total_count):
        if total_count == 0:
            return 0.0
        early_ratio = early_count / float(total_count)
        return early_ratio * 60.0

    def _run_common_eval(
        self,
        model,
        tracker_type,
        distributed=False,
        half=False,
        trt_file=None,
        decoder=None,
        test_size=None,
        result_folder=None,
        model_folder=None,
    ):
        tensor_type = torch.cuda.HalfTensor if half else torch.cuda.FloatTensor
        model = model.eval()
        if half and not hasattr(model, "is_trt_v3"):
            model = model.half()

        if trt_file is not None:
            from torch2trt import TRTModule

            model_trt = TRTModule()
            model_trt.load_state_dict(torch.load(trt_file))
            x = torch.ones(1, 3, test_size[0], test_size[1]).cuda()
            if half:
                x = x.half()
            model(x)
            model = model_trt

        data_list = []
        results_by_video = defaultdict(list)
        branch_by_video = defaultdict(list)
        early_stats = defaultdict(lambda: {"early": 0, "total": 0})
        reason_stats = defaultdict(lambda: defaultdict(int))
        progress_bar = tqdm if is_main_process() else iter

        inference_time = 0.0
        track_time = 0.0
        frame_latency_records = []
        e2e_latency_records = []
        warmup_frames = int(getattr(self.args, "warmup_frames", 20))
        n_samples = max(len(self.dataloader) - 1, 1)

        def _make_tracker():
            if tracker_type == "bytetrack":
                distance_metric = getattr(self.args, "distance", "nwd")
                return BYTETracker(self.args, distance_metric=distance_metric)
            elif tracker_type == "sort":
                return Sort(
                    det_thresh=self.args.track_thresh,
                    max_age=int(getattr(self.args, "track_buffer", 30)),
                )
            elif tracker_type == "ocsort":
                return OCSort(
                    det_thresh=self.args.track_thresh,
                    max_age=int(getattr(self.args, "track_buffer", 30)),
                )
            elif tracker_type == "deepsort":
                return DeepSort(model_folder, min_confidence=self.args.track_thresh)
            elif tracker_type == "motdt":
                return OnlineTracker(model_folder, min_cls_score=self.args.track_thresh)
            raise ValueError("Unsupported tracker type: {}".format(tracker_type))

        tracker = _make_tracker()
        prev_video_name = None
        iter_prev_end = time.perf_counter()

        for cur_iter, (imgs, _, info_imgs, ids) in enumerate(progress_bar(self.dataloader)):
            data_loaded_t = time.perf_counter()
            data_load_ms = (data_loaded_t - iter_prev_end) * 1000.0

            with torch.no_grad():
                file_path = info_imgs[4][0]
                video_name = file_path.split("/")[0]
                frame_str = file_path.split("/")[-1].split(".")[0]
                frame_id = int(frame_str)

                if video_name not in results_by_video:
                    results_by_video[video_name] = []

                if video_name != prev_video_name:
                    tracker = _make_tracker()
                    prev_video_name = video_name

                h2d_start = time.perf_counter()
                imgs = imgs.type(tensor_type)
                h2d_end = _sync_perf()
                h2d_ms = (h2d_end - h2d_start) * 1000.0

                is_time_record = cur_iter < len(self.dataloader) - 1
                start = _sync_perf()

                # Detector forward pass
                outputs = model(imgs)
                early_exit = getattr(model, "last_early_exit", None)
                exit_reason = getattr(model, "last_exit_reason", "Full")
                if early_exit is not None:
                    branch_by_video[video_name].append((frame_id, "EE" if early_exit else "Full", exit_reason))
                    early_stats[video_name]["total"] += 1
                    if early_exit:
                        early_stats[video_name]["early"] += 1
                    reason_stats[video_name][exit_reason] += 1

                if decoder is not None:
                    outputs = decoder(outputs, dtype=outputs.type())

                outputs = postprocess(outputs, self.num_classes, self.confthre, self.nmsthre)
                infer_end = _sync_perf()
                if is_time_record:
                    inference_time += infer_end - start

            output_results = self.convert_to_coco_format(outputs, info_imgs, ids)
            data_list.extend(output_results)

            # Always step the tracker (even on empty detections) so Kalman predictions and lost-track aging work
            track_start = _sync_perf()
            det_in = outputs[0]
            online_tlwhs = []
            online_ids = []
            online_scores = []

            if tracker_type == "bytetrack":
                online_targets = tracker.update(det_in, info_imgs, self.img_size)
                for t in online_targets:
                    tlwh = t.tlwh
                    if tlwh[2] * tlwh[3] > self.args.min_box_area:
                        online_tlwhs.append(tlwh)
                        online_ids.append(t.track_id)
                        online_scores.append(t.score)
            elif tracker_type in ("sort", "ocsort"):
                online_targets = tracker.update(det_in, info_imgs, self.img_size)
                for t in online_targets:
                    tlwh = [t[0], t[1], t[2] - t[0], t[3] - t[1]]
                    if tlwh[2] * tlwh[3] > self.args.min_box_area:
                        online_tlwhs.append(tlwh)
                        online_ids.append(int(t[4]))
                        online_scores.append(1.0)
            elif tracker_type == "deepsort":
                ds = getattr(self.dataloader, "dataset", None)
                img_path = (
                    os.path.join(ds.data_dir, getattr(ds, "name", "test"), file_path)
                    if ds is not None and hasattr(ds, "data_dir")
                    else file_path
                )
                if det_in is not None:
                    online_targets = tracker.update(det_in, info_imgs, self.img_size, img_path)
                else:
                    tracker.increment_ages()
                    online_targets = []
                for t in online_targets:
                    tlwh = [t[0], t[1], t[2] - t[0], t[3] - t[1]]
                    if tlwh[2] * tlwh[3] > self.args.min_box_area:
                        online_tlwhs.append(tlwh)
                        online_ids.append(int(t[4]))
                        online_scores.append(1.0)
            elif tracker_type == "motdt":
                if det_in is not None:
                    online_targets = tracker.update(det_in, info_imgs, self.img_size, file_path)
                else:
                    online_targets = []
                for t in online_targets:
                    tlwh = t.tlwh
                    if tlwh[2] * tlwh[3] > self.args.min_box_area:
                        online_tlwhs.append(tlwh)
                        online_ids.append(t.track_id)
                        online_scores.append(t.score)

            track_end = _sync_perf()
            if is_time_record:
                track_time += track_end - track_start

            if is_time_record and frame_id > warmup_frames:
                infer_nms_ms = (infer_end - start) * 1000.0
                track_ms = (track_end - track_start) * 1000.0
                gpu_pipeline_ms = infer_nms_ms + track_ms
                e2e_ms = data_load_ms + h2d_ms + gpu_pipeline_ms
                rec = {
                    "sequence": video_name,
                    "frame_id": frame_id,
                    "latency_ms": gpu_pipeline_ms,
                    "infer_nms_ms": infer_nms_ms,
                    "track_ms": track_ms,
                    "h2d_ms": h2d_ms,
                    "data_load_ms": data_load_ms,
                    "e2e_latency_ms": e2e_ms,
                    "early_exit": bool(early_exit) if early_exit is not None else False,
                    "exit_reason": exit_reason,
                    "fps": 1000.0 / max(gpu_pipeline_ms, 1e-9),
                }
                frame_latency_records.append(rec)
                e2e_latency_records.append(e2e_ms)

            if online_tlwhs:
                results_by_video[video_name].append((frame_id, online_tlwhs, online_ids, online_scores))

            iter_prev_end = time.perf_counter()

        # Write tracking outputs and branch logs
        if result_folder is not None:
            for v_name in results_by_video.keys():
                res_file = os.path.join(result_folder, "{}.txt".format(v_name))
                write_results(res_file, results_by_video[v_name])

            for v_name in branch_by_video.keys():
                branch_file = os.path.join(result_folder, "{}_branch.csv".format(v_name))
                with open(branch_file, "w") as f:
                    f.write("frame,branch,reason\n")
                    for fid, branch_label, reason in branch_by_video[v_name]:
                        f.write("{},{},{}\n".format(fid, branch_label, reason))

        statistics = torch.cuda.FloatTensor([inference_time, track_time, n_samples])
        if distributed:
            data_list = gather(data_list, dst=0)
            data_list = list(itertools.chain(*data_list))
            frame_latency_records = gather(frame_latency_records, dst=0)
            frame_latency_records = list(itertools.chain(*frame_latency_records))
            torch.distributed.reduce(statistics, dst=0)

        eval_results = self.evaluate_prediction(data_list, statistics)
        self.last_frame_latency_records = frame_latency_records
        self.last_e2e_latency_ms = sum(e2e_latency_records) / len(e2e_latency_records) if e2e_latency_records else 0.0
        self.last_frame_latency_summary = summarize_frame_latency_records(frame_latency_records)
        self.last_early_stats = early_stats
        self.last_reason_stats = reason_stats
        total_early = sum(s["early"] for s in early_stats.values())
        total_total = sum(s["total"] for s in early_stats.values())
        self.last_flops_reduction = self.estimate_flops_reduction(total_early, total_total) if total_total > 0 else 0.0
        synchronize()
        return eval_results

    def evaluate(self, model, distributed=False, half=False, trt_file=None, decoder=None, test_size=None, result_folder=None):
        return self._run_common_eval(
            model=model,
            tracker_type="bytetrack",
            distributed=distributed,
            half=half,
            trt_file=trt_file,
            decoder=decoder,
            test_size=test_size,
            result_folder=result_folder,
        )

    def evaluate_sort(self, model, distributed=False, half=False, trt_file=None, decoder=None, test_size=None, result_folder=None):
        return self._run_common_eval(
            model=model,
            tracker_type="sort",
            distributed=distributed,
            half=half,
            trt_file=trt_file,
            decoder=decoder,
            test_size=test_size,
            result_folder=result_folder,
        )

    def evaluate_ocsort(self, model, distributed=False, half=False, trt_file=None, decoder=None, test_size=None, result_folder=None):
        return self._run_common_eval(
            model=model,
            tracker_type="ocsort",
            distributed=distributed,
            half=half,
            trt_file=trt_file,
            decoder=decoder,
            test_size=test_size,
            result_folder=result_folder,
        )

    def evaluate_deepsort(self, model, distributed=False, half=False, trt_file=None, decoder=None, test_size=None, result_folder=None, model_folder=None):
        return self._run_common_eval(
            model=model,
            tracker_type="deepsort",
            distributed=distributed,
            half=half,
            trt_file=trt_file,
            decoder=decoder,
            test_size=test_size,
            result_folder=result_folder,
            model_folder=model_folder,
        )

    def evaluate_motdt(self, model, distributed=False, half=False, trt_file=None, decoder=None, test_size=None, result_folder=None, model_folder=None):
        return self._run_common_eval(
            model=model,
            tracker_type="motdt",
            distributed=distributed,
            half=half,
            trt_file=trt_file,
            decoder=decoder,
            test_size=test_size,
            result_folder=result_folder,
            model_folder=model_folder,
        )

    def convert_to_coco_format(self, outputs, info_imgs, ids):
        data_list = []
        for (output, img_h, img_w, img_id) in zip(outputs, info_imgs[0], info_imgs[1], ids):
            if output is None:
                continue
            output = output.cpu()
            bboxes = output[:, 0:4]
            scale = min(self.img_size[0] / float(img_h), self.img_size[1] / float(img_w))
            bboxes /= scale
            bboxes = xyxy2xywh(bboxes)

            cls = output[:, 6]
            scores = output[:, 4] * output[:, 5]
            for ind in range(bboxes.shape[0]):
                label = self.dataloader.dataset.class_ids[int(cls[ind])]
                pred_data = {
                    "image_id": int(img_id),
                    "category_id": label,
                    "bbox": bboxes[ind].numpy().tolist(),
                    "score": scores[ind].numpy().item(),
                    "segmentation": [],
                }
                data_list.append(pred_data)
        return data_list

    def evaluate_prediction(self, data_dict, statistics):
        if not is_main_process():
            return 0, 0, None

        cocoGt = self.dataloader.dataset.coco
        ann_ids = cocoGt.getAnnIds()
        if len(ann_ids) == 0:
            logger.warning("No ground-truth annotations found in COCO JSON.")

        inference_time = statistics[0].item()
        track_time = statistics[1].item()
        n_samples = max(statistics[2].item(), 1.0)

        a_infer_time = 1000.0 * inference_time / (n_samples * self.dataloader.batch_size)
        a_track_time = 1000.0 * track_time / (n_samples * self.dataloader.batch_size)

        time_info = ", ".join(
            [
                "Average {} time: {:.2f} ms".format(k, v)
                for k, v in zip(
                    ["forward", "track", "inference"],
                    [a_infer_time, a_track_time, (a_infer_time + a_track_time)],
                )
            ]
        )
        info = time_info + "\n"

        if len(data_dict) > 0:
            _, tmp = tempfile.mkstemp(suffix=".json")
            with open(tmp, "w") as f:
                json.dump(data_dict, f)
            try:
                cocoDt = cocoGt.loadRes(tmp)
                COCOeval = _import_coco_eval()
                cocoEval = COCOeval(cocoGt, cocoDt, "bbox")
                cocoEval.evaluate()
                cocoEval.accumulate()
                redirect_string = io.StringIO()
                with contextlib.redirect_stdout(redirect_string):
                    cocoEval.summarize()
                info += redirect_string.getvalue()
                return float(cocoEval.stats[0]), float(cocoEval.stats[1]), info
            finally:
                if os.path.exists(tmp):
                    os.remove(tmp)
        return 0.0, 0.0, info
