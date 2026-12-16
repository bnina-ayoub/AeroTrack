"""Standard OC-SORT implementation (Cao et al., CVPR 2023).

Portable pure-NumPy + filterpy + lap implementation compatible with Python 3.6-3.12+
on x86_64 and ARM64 (Jetson Nano / Orin / Thor).
"""

import numpy as np
from filterpy.kalman import KalmanFilter
import lap


def _iou_batch(bb_test: np.ndarray, bb_gt: np.ndarray) -> np.ndarray:
    if len(bb_test) == 0 or len(bb_gt) == 0:
        return np.zeros((len(bb_test), len(bb_gt)), dtype=np.float64)
    bb_gt = np.expand_dims(bb_gt, 0)
    bb_test = np.expand_dims(bb_test, 1)

    xx1 = np.maximum(bb_test[..., 0], bb_gt[..., 0])
    yy1 = np.maximum(bb_test[..., 1], bb_gt[..., 1])
    xx2 = np.minimum(bb_test[..., 2], bb_gt[..., 2])
    yy2 = np.minimum(bb_test[..., 3], bb_gt[..., 3])
    w = np.maximum(0.0, xx2 - xx1)
    h = np.maximum(0.0, yy2 - yy1)
    wh = w * h
    area_test = (bb_test[..., 2] - bb_test[..., 0]) * (bb_test[..., 3] - bb_test[..., 1])
    area_gt = (bb_gt[..., 2] - bb_gt[..., 0]) * (bb_gt[..., 3] - bb_gt[..., 1])
    denom = area_test + area_gt - wh
    return np.where(denom > 0, wh / denom, 0.0)


def _linear_assignment(cost_matrix: np.ndarray) -> np.ndarray:
    if cost_matrix.size == 0:
        return np.empty((0, 2), dtype=int)
    _, x, _ = lap.lapjv(cost_matrix, extend_cost=True)
    matches = [[ix, mx] for ix, mx in enumerate(x) if mx >= 0]
    return np.asarray(matches, dtype=int) if matches else np.empty((0, 2), dtype=int)


def _speed_direction(bbox1: np.ndarray, bbox2: np.ndarray) -> np.ndarray:
    cx1, cy1 = (bbox1[0] + bbox1[2]) / 2.0, (bbox1[1] + bbox1[3]) / 2.0
    cx2, cy2 = (bbox2[0] + bbox2[2]) / 2.0, (bbox2[1] + bbox2[3]) / 2.0
    speed = np.array([cy2 - cy1, cx2 - cx1], dtype=np.float64)
    norm = np.sqrt(speed[0] ** 2 + speed[1] ** 2) + 1e-6
    return speed / norm


def _speed_direction_batch(dets: np.ndarray, tracks: np.ndarray):
    tracks = tracks[..., np.newaxis]
    cx1 = (dets[:, 0] + dets[:, 2]) / 2.0
    cy1 = (dets[:, 1] + dets[:, 3]) / 2.0
    cx2 = (tracks[:, 0] + tracks[:, 2]) / 2.0
    cy2 = (tracks[:, 1] + tracks[:, 3]) / 2.0
    dx = cx1 - cx2
    dy = cy1 - cy2
    norm = np.sqrt(dx ** 2 + dy ** 2) + 1e-6
    return dy / norm, dx / norm


def _k_previous_obs(observations: dict, cur_age: int, k: int) -> np.ndarray:
    if len(observations) == 0:
        return np.array([-1.0, -1.0, -1.0, -1.0, -1.0])
    for i in range(k):
        dt = k - i
        if cur_age - dt in observations:
            return observations[cur_age - dt]
    max_age = max(observations.keys())
    return observations[max_age]


def _convert_bbox_to_z(bbox: np.ndarray) -> np.ndarray:
    w = max(float(bbox[2] - bbox[0]), 1e-6)
    h = max(float(bbox[3] - bbox[1]), 1e-6)
    x = float(bbox[0]) + w / 2.0
    y = float(bbox[1]) + h / 2.0
    s = w * h
    r = w / h
    return np.array([x, y, s, r], dtype=np.float64).reshape((4, 1))


def _convert_x_to_bbox(x: np.ndarray) -> np.ndarray:
    x_flat = np.asarray(x, dtype=np.float64).reshape(-1)
    w = np.sqrt(max(float(x_flat[2] * x_flat[3]), 1e-6))
    h = max(float(x_flat[2]) / max(w, 1e-6), 1e-6)
    return np.array(
        [float(x_flat[0]) - w / 2.0, float(x_flat[1]) - h / 2.0, float(x_flat[0]) + w / 2.0, float(x_flat[1]) + h / 2.0],
        dtype=np.float64,
    ).reshape((1, 4))


class KalmanBoxTracker(object):
    count = 0

    def __init__(self, bbox: np.ndarray, delta_t: int = 3):
        self.kf = KalmanFilter(dim_x=7, dim_z=4)
        self.kf.F = np.array([
            [1, 0, 0, 0, 1, 0, 0],
            [0, 1, 0, 0, 0, 1, 0],
            [0, 0, 1, 0, 0, 0, 1],
            [0, 0, 0, 1, 0, 0, 0],
            [0, 0, 0, 0, 1, 0, 0],
            [0, 0, 0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0, 0, 1],
        ], dtype=np.float64)
        self.kf.H = np.array([
            [1, 0, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0, 0],
            [0, 0, 0, 1, 0, 0, 0],
        ], dtype=np.float64)
        self.kf.R[2:, 2:] *= 10.0
        self.kf.P[4:, 4:] *= 1000.0
        self.kf.P *= 10.0
        self.kf.Q[-1, -1] *= 0.01
        self.kf.Q[4:, 4:] *= 0.01
        self.kf.x[:4] = _convert_bbox_to_z(bbox)

        self.time_since_update = 0
        self.id = KalmanBoxTracker.count
        KalmanBoxTracker.count += 1
        self.history = []
        self.hits = 0
        self.hit_streak = 0
        self.age = 0
        self.last_observation = np.array([-1.0, -1.0, -1.0, -1.0, -1.0])
        self.observations = {}
        self.velocity = None
        self.delta_t = delta_t
        self._saved_kf_state = None

    def update(self, bbox):
        if bbox is not None:
            if self.last_observation.sum() >= 0:
                previous_box = None
                for i in range(self.delta_t):
                    dt = self.delta_t - i
                    if self.age - dt in self.observations:
                        previous_box = self.observations[self.age - dt]
                        break
                if previous_box is None:
                    previous_box = self.last_observation
                self.velocity = _speed_direction(previous_box, bbox)
            self.last_observation = bbox
            self.observations[self.age] = bbox
            self.time_since_update = 0
            self.history = []
            self.hits += 1
            self.hit_streak += 1
            if self._saved_kf_state is not None:
                # Observation-centric re-update (ORU)
                x_prev, P_prev, prev_age = self._saved_kf_state
                gap = max(self.age - prev_age, 1)
                self.kf.x = x_prev.copy()
                self.kf.P = P_prev.copy()
                prev_obs = self.observations.get(prev_age, bbox)
                for step in range(1, gap):
                    alpha = float(step) / float(gap)
                    interp_box = (1.0 - alpha) * prev_obs[:4] + alpha * bbox[:4]
                    self.kf.predict()
                    self.kf.update(_convert_bbox_to_z(interp_box))
                self.kf.predict()
                self._saved_kf_state = None
            self.kf.update(_convert_bbox_to_z(bbox))
        else:
            if self._saved_kf_state is None and self.last_observation.sum() >= 0:
                self._saved_kf_state = (self.kf.x.copy(), self.kf.P.copy(), self.age)
            self.kf.update(None)

    def predict(self) -> np.ndarray:
        if (self.kf.x[6] + self.kf.x[2]) <= 0:
            self.kf.x[6] *= 0.0
        self.kf.predict()
        self.age += 1
        if self.time_since_update > 0:
            self.hit_streak = 0
        self.time_since_update += 1
        self.history.append(_convert_x_to_bbox(self.kf.x))
        return self.history[-1]

    def get_state(self) -> np.ndarray:
        return _convert_x_to_bbox(self.kf.x)


def _associate_ocm(
    detections: np.ndarray,
    trackers: np.ndarray,
    iou_threshold: float,
    velocities: np.ndarray,
    previous_obs: np.ndarray,
    vdc_weight: float,
):
    if len(trackers) == 0 or len(detections) == 0:
        return (
            np.empty((0, 2), dtype=int),
            np.arange(len(detections)),
            np.arange(len(trackers)),
        )

    Y, X = _speed_direction_batch(detections, previous_obs)
    inertia_Y, inertia_X = velocities[:, 0], velocities[:, 1]
    inertia_Y = np.repeat(inertia_Y[:, np.newaxis], Y.shape[1], axis=1)
    inertia_X = np.repeat(inertia_X[:, np.newaxis], X.shape[1], axis=1)
    diff_angle_cos = np.clip(inertia_X * X + inertia_Y * Y, -1.0, 1.0)
    diff_angle = np.arccos(diff_angle_cos)
    diff_angle = (np.pi / 2.0 - np.abs(diff_angle)) / np.pi

    valid_mask = np.ones(previous_obs.shape[0], dtype=np.float64)
    valid_mask[np.where(previous_obs[:, 4] < 0)] = 0.0
    iou_matrix = _iou_batch(detections, trackers)
    scores = np.repeat(detections[:, -1][:, np.newaxis], trackers.shape[0], axis=1)
    valid_mask = np.repeat(valid_mask[:, np.newaxis], X.shape[1], axis=1)

    angle_diff_cost = (valid_mask * diff_angle) * vdc_weight
    angle_diff_cost = angle_diff_cost.T * scores

    cost_matrix = -(iou_matrix + angle_diff_cost)
    matched_indices = _linear_assignment(cost_matrix)

    unmatched_detections = [d for d in range(len(detections)) if d not in matched_indices[:, 0]]
    unmatched_trackers = [t for t in range(len(trackers)) if t not in matched_indices[:, 1]]

    matches = []
    for m in matched_indices:
        if iou_matrix[m[0], m[1]] < iou_threshold:
            unmatched_detections.append(m[0])
            unmatched_trackers.append(m[1])
        else:
            matches.append(m.reshape(1, 2))
    matches_arr = np.concatenate(matches, axis=0) if matches else np.empty((0, 2), dtype=int)
    return matches_arr, np.array(unmatched_detections, dtype=int), np.array(unmatched_trackers, dtype=int)


class OCSort(object):
    def __init__(
        self,
        det_thresh: float = 0.6,
        max_age: int = 30,
        min_hits: int = 3,
        iou_threshold: float = 0.3,
        delta_t: int = 3,
        inertia: float = 0.2,
        use_byte: bool = False,
    ):
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.trackers = []
        self.frame_count = 0
        self.det_thresh = det_thresh
        self.delta_t = delta_t
        self.inertia = inertia
        self.use_byte = use_byte
        KalmanBoxTracker.count = 0

    def update(self, output_results, img_info, img_size):
        self.frame_count += 1
        if output_results is None or len(output_results) == 0:
            dets = np.empty((0, 5), dtype=np.float64)
            dets_second = np.empty((0, 5), dtype=np.float64)
        else:
            if hasattr(output_results, "cpu"):
                output_results = output_results.cpu().numpy()
            if output_results.shape[1] == 5:
                scores = output_results[:, 4]
                bboxes = output_results[:, :4].copy()
            else:
                scores = output_results[:, 4] * output_results[:, 5]
                bboxes = output_results[:, :4].copy()
            img_h, img_w = float(img_info[0]), float(img_info[1])
            scale = min(img_size[0] / img_h, img_size[1] / img_w)
            bboxes /= scale
            all_dets = np.concatenate((bboxes, np.expand_dims(scores, axis=-1)), axis=1)
            remain_inds = scores > self.det_thresh
            inds_low = scores > 0.1
            inds_second = np.logical_and(inds_low, ~remain_inds)
            dets = all_dets[remain_inds]
            dets_second = all_dets[inds_second]

        trks = np.zeros((len(self.trackers), 5), dtype=np.float64)
        to_del = []
        for t in range(len(trks)):
            pos = self.trackers[t].predict()[0]
            trks[t, :] = [pos[0], pos[1], pos[2], pos[3], 0.0]
            if np.any(np.isnan(pos)):
                to_del.append(t)
        trks = np.ma.compress_rows(np.ma.masked_invalid(trks))
        for t in reversed(to_del):
            self.trackers.pop(t)

        velocities = np.array(
            [trk.velocity if trk.velocity is not None else np.array((0.0, 0.0)) for trk in self.trackers],
            dtype=np.float64,
        ).reshape(-1, 2)
        last_boxes = np.array([trk.last_observation for trk in self.trackers], dtype=np.float64).reshape(-1, 5)
        k_observations = np.array(
            [_k_previous_obs(trk.observations, trk.age, self.delta_t) for trk in self.trackers],
            dtype=np.float64,
        ).reshape(-1, 5)

        matched, unmatched_dets, unmatched_trks = _associate_ocm(
            dets, trks, self.iou_threshold, velocities, k_observations, self.inertia
        )
        for m in matched:
            self.trackers[m[1]].update(dets[m[0], :])

        # Optional BYTE second-stage association on low-score detections
        if self.use_byte and len(dets_second) > 0 and len(unmatched_trks) > 0:
            u_trks = trks[unmatched_trks]
            iou_left = _iou_batch(dets_second, u_trks)
            if iou_left.max() > self.iou_threshold:
                matched_idx = _linear_assignment(-iou_left)
                to_remove_trk = []
                for m in matched_idx:
                    if iou_left[m[0], m[1]] < self.iou_threshold:
                        continue
                    self.trackers[unmatched_trks[m[1]]].update(dets_second[m[0], :])
                    to_remove_trk.append(unmatched_trks[m[1]])
                unmatched_trks = np.setdiff1d(unmatched_trks, np.array(to_remove_trk, dtype=int))

        # Observation-Centric Recovery (OCR) on last known observations
        if len(unmatched_dets) > 0 and len(unmatched_trks) > 0:
            left_dets = dets[unmatched_dets]
            left_trks = last_boxes[unmatched_trks]
            iou_left = _iou_batch(left_dets, left_trks)
            if iou_left.max() > self.iou_threshold:
                rematched = _linear_assignment(-iou_left)
                to_remove_det, to_remove_trk = [], []
                for m in rematched:
                    if iou_left[m[0], m[1]] < self.iou_threshold:
                        continue
                    det_ind, trk_ind = unmatched_dets[m[0]], unmatched_trks[m[1]]
                    self.trackers[trk_ind].update(dets[det_ind, :])
                    to_remove_det.append(det_ind)
                    to_remove_trk.append(trk_ind)
                unmatched_dets = np.setdiff1d(unmatched_dets, np.array(to_remove_det, dtype=int))
                unmatched_trks = np.setdiff1d(unmatched_trks, np.array(to_remove_trk, dtype=int))

        for m in unmatched_trks:
            self.trackers[m].update(None)

        for i in unmatched_dets:
            self.trackers.append(KalmanBoxTracker(dets[i, :], delta_t=self.delta_t))

        ret = []
        i = len(self.trackers)
        for trk in reversed(self.trackers):
            d = trk.get_state()[0] if trk.last_observation.sum() < 0 else trk.last_observation[:4]
            if (trk.time_since_update < 1) and (trk.hit_streak >= self.min_hits or self.frame_count <= self.min_hits):
                ret.append(np.concatenate((d, [trk.id + 1])).reshape(1, -1))
            i -= 1
            if trk.time_since_update > self.max_age:
                self.trackers.pop(i)
        if len(ret) > 0:
            return np.concatenate(ret)
        return np.empty((0, 5), dtype=np.float64)
