import cv2
import numpy as np
import scipy
import lap
from scipy.spatial.distance import cdist

from cython_bbox import bbox_overlaps as bbox_ious
from aerotrack.tracker import kalman_filter
import time
from loguru import logger

try:
    from aerotrack.tracker.cython_nwd import nwd_distance_c
except ImportError as e:
    logger.warning(f"Cython NWD non trouvé ({e}). Utilisation de NumPy (plus lent).")
    nwd_distance_c = None

def merge_matches(m1, m2, shape):
    O,P,Q = shape
    m1 = np.asarray(m1)
    m2 = np.asarray(m2)

    M1 = scipy.sparse.coo_matrix((np.ones(len(m1)), (m1[:, 0], m1[:, 1])), shape=(O, P))
    M2 = scipy.sparse.coo_matrix((np.ones(len(m2)), (m2[:, 0], m2[:, 1])), shape=(P, Q))

    mask = M1*M2
    match = mask.nonzero()
    match = list(zip(match[0], match[1]))
    unmatched_O = tuple(set(range(O)) - set([i for i, j in match]))
    unmatched_Q = tuple(set(range(Q)) - set([j for i, j in match]))

    return match, unmatched_O, unmatched_Q


def _indices_to_matches(cost_matrix, indices, thresh):
    matched_cost = cost_matrix[tuple(zip(*indices))]
    matched_mask = (matched_cost <= thresh)

    matches = indices[matched_mask]
    unmatched_a = tuple(set(range(cost_matrix.shape[0])) - set(matches[:, 0]))
    unmatched_b = tuple(set(range(cost_matrix.shape[1])) - set(matches[:, 1]))

    return matches, unmatched_a, unmatched_b


def linear_assignment(cost_matrix, thresh):
    if cost_matrix.size == 0:
        return np.empty((0, 2), dtype=int), tuple(range(cost_matrix.shape[0])), tuple(range(cost_matrix.shape[1]))
    matches, unmatched_a, unmatched_b = [], [], []
    cost, x, y = lap.lapjv(cost_matrix, extend_cost=True, cost_limit=thresh)
    for ix, mx in enumerate(x):
        if mx >= 0:
            matches.append([ix, mx])
    unmatched_a = np.where(x < 0)[0]
    unmatched_b = np.where(y < 0)[0]
    matches = np.asarray(matches)
    return matches, unmatched_a, unmatched_b


def ious(atlbrs, btlbrs):
    """
    Compute cost based on IoU
    :type atlbrs: list[tlbr] | np.ndarray
    :type atlbrs: list[tlbr] | np.ndarray

    :rtype ious np.ndarray
    """
    ious = np.zeros((len(atlbrs), len(btlbrs)), dtype=np.float64)
    if ious.size == 0:
        return ious

    ious = bbox_ious(
        np.ascontiguousarray(atlbrs, dtype=np.float64),
        np.ascontiguousarray(btlbrs, dtype=np.float64)
    )

    return ious


def iou_distance(atracks, btracks):
    """
    Compute cost based on IoU
    :type atracks: list[STrack]
    :type btracks: list[STrack]

    :rtype cost_matrix np.ndarray
    """

    if (len(atracks)>0 and isinstance(atracks[0], np.ndarray)) or (len(btracks) > 0 and isinstance(btracks[0], np.ndarray)):
        atlbrs = atracks
        btlbrs = btracks
    else:
        atlbrs = [track.tlbr for track in atracks]
        btlbrs = [track.tlbr for track in btracks]
    _ious = ious(atlbrs, btlbrs)
    cost_matrix = 1 - _ious

    return cost_matrix

def v_iou_distance(atracks, btracks):
    """
    Compute cost based on IoU
    :type atracks: list[STrack]
    :type btracks: list[STrack]

    :rtype cost_matrix np.ndarray
    """

    if (len(atracks)>0 and isinstance(atracks[0], np.ndarray)) or (len(btracks) > 0 and isinstance(btracks[0], np.ndarray)):
        atlbrs = atracks
        btlbrs = btracks
    else:
        atlbrs = [track.tlwh_to_tlbr(track.pred_bbox) for track in atracks]
        btlbrs = [track.tlwh_to_tlbr(track.pred_bbox) for track in btracks]
    _ious = ious(atlbrs, btlbrs)
    cost_matrix = 1 - _ious

    return cost_matrix

def embedding_distance(tracks, detections, metric='cosine'):
    """
    :param tracks: list[STrack]
    :param detections: list[BaseTrack]
    :param metric:
    :return: cost_matrix np.ndarray
    """

    cost_matrix = np.zeros((len(tracks), len(detections)), dtype=np.float64)
    if cost_matrix.size == 0:
        return cost_matrix
    det_features = np.asarray([track.curr_feat for track in detections], dtype=np.float64)
    #for i, track in enumerate(tracks):
        #cost_matrix[i, :] = np.maximum(0.0, cdist(track.smooth_feat.reshape(1,-1), det_features, metric))
    track_features = np.asarray([track.smooth_feat for track in tracks], dtype=np.float64)
    cost_matrix = np.maximum(0.0, cdist(track_features, det_features, metric))  # Nomalized features
    return cost_matrix


def gate_cost_matrix(kf, cost_matrix, tracks, detections, only_position=False):
    if cost_matrix.size == 0:
        return cost_matrix
    gating_dim = 2 if only_position else 4
    gating_threshold = kalman_filter.chi2inv95[gating_dim]
    measurements = np.asarray([det.to_xyah() for det in detections])
    for row, track in enumerate(tracks):
        gating_distance = kf.gating_distance(
            track.mean, track.covariance, measurements, only_position)
        cost_matrix[row, gating_distance > gating_threshold] = np.inf
    return cost_matrix


def fuse_motion(kf, cost_matrix, tracks, detections, only_position=False, lambda_=0.98):
    if cost_matrix.size == 0:
        return cost_matrix
    gating_dim = 2 if only_position else 4
    gating_threshold = kalman_filter.chi2inv95[gating_dim]
    measurements = np.asarray([det.to_xyah() for det in detections])
    for row, track in enumerate(tracks):
        gating_distance = kf.gating_distance(
            track.mean, track.covariance, measurements, only_position, metric='maha')
        cost_matrix[row, gating_distance > gating_threshold] = np.inf
        cost_matrix[row] = lambda_ * cost_matrix[row] + (1 - lambda_) * gating_distance
    return cost_matrix


def fuse_iou(cost_matrix, tracks, detections):
    if cost_matrix.size == 0:
        return cost_matrix
    reid_sim = 1 - cost_matrix
    iou_dist = iou_distance(tracks, detections)
    iou_sim = 1 - iou_dist
    fuse_sim = reid_sim * (1 + iou_sim) / 2
    det_scores = np.array([det.score for det in detections])
    det_scores = np.expand_dims(det_scores, axis=0).repeat(cost_matrix.shape[0], axis=0)
    #fuse_sim = fuse_sim * (1 + det_scores) / 2
    fuse_cost = 1 - fuse_sim
    return fuse_cost


def fuse_score(cost_matrix, detections):
    """
    Fuses the tracking cost matrix with detection scores.
    """
    # 1. Safely bypass completely empty frames
    if cost_matrix.shape[0] == 0 or cost_matrix.shape[1] == 0:
        return cost_matrix
        
    # 2. Convert Cost to Similarity (1.0 is a perfect match)
    sim_matrix = 1.0 - cost_matrix
        
    # 3. Extract detection confidence scores
    det_scores = np.array([det.score for det in detections])
    
    # 4. Apply Fusion (Confident detections keep similarity high)
    # If this crashes, it means byte_tracker.py passed the wrong 'detections' list!
    sim_matrix *= det_scores
    
    # 5. Convert back to Tracking Cost (0.0 is a perfect match)
    fuse_cost = 1.0 - sim_matrix
    
    return fuse_cost

def nwd_distance(atracks, btracks, C=12.8):
    if (len(atracks) == 0 or len(btracks) == 0):
        return np.zeros((len(atracks), len(btracks)))

    tlwhs_a = np.array([track.tlwh for track in atracks], dtype=np.float64)
    tlwhs_b = np.array([track.tlwh for track in btracks], dtype=np.float64)

    # Exécution ultra-rapide si compilé
    if nwd_distance_c is not None:
        return nwd_distance_c(tlwhs_a, tlwhs_b, float(C))

    # Repli NumPy classique si échec (Plan B)
    cx_a = tlwhs_a[:, 0] + tlwhs_a[:, 2] / 2.0
    cy_a = tlwhs_a[:, 1] + tlwhs_a[:, 3] / 2.0
    w_half_a = tlwhs_a[:, 2] / 2.0
    h_half_a = tlwhs_a[:, 3] / 2.0

    cx_b = tlwhs_b[:, 0] + tlwhs_b[:, 2] / 2.0
    cy_b = tlwhs_b[:, 1] + tlwhs_b[:, 3] / 2.0
    w_half_b = tlwhs_b[:, 2] / 2.0
    h_half_b = tlwhs_b[:, 3] / 2.0

    cx_a, cy_a = cx_a[:, np.newaxis], cy_a[:, np.newaxis]
    w_half_a, h_half_a = w_half_a[:, np.newaxis], h_half_a[:, np.newaxis]

    cx_b, cy_b = cx_b[np.newaxis, :], cy_b[np.newaxis, :]
    w_half_b, h_half_b = w_half_b[np.newaxis, :], h_half_b[np.newaxis, :]

    W2_sq = (cx_a - cx_b)**2 + (cy_a - cy_b)**2 + (w_half_a - w_half_b)**2 + (h_half_a - h_half_b)**2
    nwd = np.exp(-np.sqrt(W2_sq) / float(C))

    return 1.0 - nwd


def _extract_tlbrs(tracks):
    if len(tracks) == 0:
        return np.zeros((0, 4), dtype=np.float64)
    if isinstance(tracks[0], np.ndarray):
        return np.asarray(tracks, dtype=np.float64).reshape(-1, 4)
    return np.asarray([track.tlbr for track in tracks], dtype=np.float64).reshape(-1, 4)


def cbiou_distance(atracks, btracks, buffer_ratio=0.3):
    """Buffered IoU (C-BIoU, Yang et al., WACV 2023): expand each box by buffer_ratio on all sides."""
    if len(atracks) == 0 or len(btracks) == 0:
        return np.zeros((len(atracks), len(btracks)), dtype=np.float64)
    a = _extract_tlbrs(atracks).copy()
    b = _extract_tlbrs(btracks).copy()
    aw, ah = a[:, 2] - a[:, 0], a[:, 3] - a[:, 1]
    bw, bh = b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]
    a[:, 0] -= buffer_ratio * aw
    a[:, 1] -= buffer_ratio * ah
    a[:, 2] += buffer_ratio * aw
    a[:, 3] += buffer_ratio * ah
    b[:, 0] -= buffer_ratio * bw
    b[:, 1] -= buffer_ratio * bh
    b[:, 2] += buffer_ratio * bw
    b[:, 3] += buffer_ratio * bh
    _ious = ious(a, b)
    return 1.0 - _ious


def giou_distance(atracks, btracks):
    """Generalized IoU cost mapped to [0, 1] as (1 - GIoU) / 2."""
    if len(atracks) == 0 or len(btracks) == 0:
        return np.zeros((len(atracks), len(btracks)), dtype=np.float64)
    a = _extract_tlbrs(atracks)[:, np.newaxis, :]
    b = _extract_tlbrs(btracks)[np.newaxis, :, :]

    ix1 = np.maximum(a[..., 0], b[..., 0])
    iy1 = np.maximum(a[..., 1], b[..., 1])
    ix2 = np.minimum(a[..., 2], b[..., 2])
    iy2 = np.minimum(a[..., 3], b[..., 3])
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)

    area_a = np.maximum(0.0, a[..., 2] - a[..., 0]) * np.maximum(0.0, a[..., 3] - a[..., 1])
    area_b = np.maximum(0.0, b[..., 2] - b[..., 0]) * np.maximum(0.0, b[..., 3] - b[..., 1])
    union = area_a + area_b - inter + 1e-12
    iou_val = inter / union

    cx1 = np.minimum(a[..., 0], b[..., 0])
    cy1 = np.minimum(a[..., 1], b[..., 1])
    cx2 = np.maximum(a[..., 2], b[..., 2])
    cy2 = np.maximum(a[..., 3], b[..., 3])
    c_area = np.maximum(0.0, cx2 - cx1) * np.maximum(0.0, cy2 - cy1) + 1e-12

    giou = iou_val - (c_area - union) / c_area
    return np.clip((1.0 - giou) / 2.0, 0.0, 1.0)


def diou_distance(atracks, btracks):
    """Distance-IoU cost mapped to [0, 1] as (1 - DIoU) / 2."""
    if len(atracks) == 0 or len(btracks) == 0:
        return np.zeros((len(atracks), len(btracks)), dtype=np.float64)
    a = _extract_tlbrs(atracks)[:, np.newaxis, :]
    b = _extract_tlbrs(btracks)[np.newaxis, :, :]

    ix1 = np.maximum(a[..., 0], b[..., 0])
    iy1 = np.maximum(a[..., 1], b[..., 1])
    ix2 = np.minimum(a[..., 2], b[..., 2])
    iy2 = np.minimum(a[..., 3], b[..., 3])
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)

    area_a = np.maximum(0.0, a[..., 2] - a[..., 0]) * np.maximum(0.0, a[..., 3] - a[..., 1])
    area_b = np.maximum(0.0, b[..., 2] - b[..., 0]) * np.maximum(0.0, b[..., 3] - b[..., 1])
    union = area_a + area_b - inter + 1e-12
    iou_val = inter / union

    acx = (a[..., 0] + a[..., 2]) * 0.5
    acy = (a[..., 1] + a[..., 3]) * 0.5
    bcx = (b[..., 0] + b[..., 2]) * 0.5
    bcy = (b[..., 1] + b[..., 3]) * 0.5
    rho2 = (acx - bcx) ** 2 + (acy - bcy) ** 2

    cx1 = np.minimum(a[..., 0], b[..., 0])
    cy1 = np.minimum(a[..., 1], b[..., 1])
    cx2 = np.maximum(a[..., 2], b[..., 2])
    cy2 = np.maximum(a[..., 3], b[..., 3])
    c2 = (cx2 - cx1) ** 2 + (cy2 - cy1) ** 2 + 1e-12

    diou = iou_val - rho2 / c2
    return np.clip((1.0 - diou) / 2.0, 0.0, 1.0)

