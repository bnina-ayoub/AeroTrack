#!/usr/bin/env python3
"""Generate zoomed-in Fig. 3 qualitative comparison on UAVSwarm-44 frames 282 (Full) & 283 (EE)."""

import os
import sys
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def load_frame_boxes(txt_path, target_frame):
    boxes = []
    with open(txt_path, "r") as f:
        for line in f:
            parts = line.strip().split(",")
            if len(parts) >= 6 and int(float(parts[0])) == target_frame:
                tid = int(float(parts[1]))
                x, y, w, h = float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5])
                boxes.append((tid, x, y, w, h))
    return boxes


def draw_zoomed(img_bgr, boxes, crop_box, header_text, highlight_ids=None):
    x0, y0, x1, y1 = crop_box
    crop = img_bgr[y0:y1, x0:x1].copy()
    scale = 2.0
    crop = cv2.resize(crop, (int(crop.shape[1] * scale), int(crop.shape[0] * scale)), interpolation=cv2.INTER_CUBIC)
    palette = [
        (36, 179, 55),
        (0, 140, 255),
        (235, 80, 50),
        (210, 40, 210),
        (40, 200, 220),
    ]
    for idx_b, (tid, x, y, w, h) in enumerate(boxes):
        bx1 = int((x - x0) * scale)
        by1 = int((y - y0) * scale)
        bx2 = int((x + w - x0) * scale)
        by2 = int((y + h - y0) * scale)
        if bx2 < 0 or by2 < 0 or bx1 > crop.shape[1] or by1 > crop.shape[0]:
            continue
        color = palette[tid % len(palette)]
        thickness = 3 if (highlight_ids and tid in highlight_ids) else 2
        cv2.rectangle(crop, (bx1, by1), (bx2, by2), color, thickness)
        label = "ID {}".format(tid)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.68, 2)
        # Put duplicate/secondary overlapping box labels below the box so two IDs never collide
        place_below = (tid in (364, 13441)) or (idx_b > 0 and abs(bx1 - int((boxes[idx_b - 1][1] - x0) * scale)) < 60 and abs(by1 - int((boxes[idx_b - 1][2] - y0) * scale)) < 30)
        if place_below:
            ty = min(by2 + th + 6, crop.shape[0] - 4)
            cv2.rectangle(crop, (bx1, ty - th - 4), (bx1 + tw + 6, ty + 2), color, -1)
            cv2.putText(crop, label, (bx1 + 3, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (255, 255, 255), 2, cv2.LINE_AA)
        else:
            ty = max(by1 - 6, th + 38)
            cv2.rectangle(crop, (bx1, ty - th - 4), (bx1 + tw + 6, ty + 2), color, -1)
            cv2.putText(crop, label, (bx1 + 3, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (255, 255, 255), 2, cv2.LINE_AA)

    cv2.rectangle(crop, (0, 0), (crop.shape[1], 34), (20, 20, 20), -1)
    cv2.putText(crop, header_text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)
    return cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)


def main():
    import argparse
    from aerotrack.utils.platform import get_engine_tag

    tag = get_engine_tag()
    default_results = os.path.join(ROOT, "results", tag)
    if not os.path.exists(os.path.join(default_results, "tracks_ee_iou", "UAVSwarm-44.txt")):
        default_results = os.path.join(ROOT, "results", "revision_rtx5050")

    parser = argparse.ArgumentParser("Generate zoomed Fig. 3 (UAVSwarm-44 frames 282-283)")
    parser.add_argument("--results_dir", default=default_results)
    parser.add_argument("--out_path", default=None)
    args = parser.parse_args()

    img282 = cv2.imread(os.path.join(ROOT, "dataset/UAVSwarm/test/UAVSwarm-44/img1/000282.jpg"))
    img283 = cv2.imread(os.path.join(ROOT, "dataset/UAVSwarm/test/UAVSwarm-44/img1/000283.jpg"))
    iou_txt = os.path.join(args.results_dir, "tracks_ee_iou/UAVSwarm-44.txt")
    nwd_txt = os.path.join(args.results_dir, "tracks_ee_nwd/UAVSwarm-44.txt")
    if not os.path.exists(iou_txt):
        iou_txt = os.path.join(ROOT, "YOLOX_outputs/aerotrack_bytetrack_early_exit_iou/track_results/UAVSwarm-44.txt")
        nwd_txt = os.path.join(ROOT, "YOLOX_outputs/aerotrack_bytetrack_early_exit_nwd/track_results/UAVSwarm-44.txt")

    b_iou_282 = load_frame_boxes(iou_txt, 282)
    b_iou_283 = load_frame_boxes(iou_txt, 283)
    b_nwd_282 = load_frame_boxes(nwd_txt, 282)
    b_nwd_283 = load_frame_boxes(nwd_txt, 283)

    # Crop tightly around the left-border accelerating UAVs (x < 300) so the split box is large and unmistakable
    all_b = [b for b in (b_iou_282 + b_iou_283 + b_nwd_282 + b_nwd_283) if b[1] < 300]
    H, W = img282.shape[:2]
    xs = [b[1] for b in all_b] + [b[1] + b[3] for b in all_b]
    ys = [b[2] for b in all_b] + [b[2] + b[4] for b in all_b]
    pad_x, pad_y = 70, 55
    crop_box = (
        max(0, int(min(xs)) - pad_x),
        max(0, int(min(ys)) - pad_y),
        min(W, int(max(xs)) + pad_x),
        min(H, int(max(ys)) + pad_y),
    )

    p1 = draw_zoomed(img282, b_iou_282, crop_box, "IoU | Fr. 282 (Full)")
    p2 = draw_zoomed(img283, b_iou_283, crop_box, "IoU | Fr. 283 (EE: ID split)")
    p3 = draw_zoomed(img282, b_nwd_282, crop_box, "NWD | Fr. 282 (Full)")
    p4 = draw_zoomed(img283, b_nwd_283, crop_box, "NWD | Fr. 283 (EE: ID kept)")

    fig, axes = plt.subplots(2, 2, figsize=(8.2, 6.4), dpi=300)
    for ax, im, sub in zip(
        axes.flat,
        [p1, p2, p3, p4],
        [
            "(a) IoU, frame 282 (Full)",
            "(b) IoU, frame 283 (EE)",
            "(c) NWD, frame 282 (Full)",
            "(d) NWD, frame 283 (EE)",
        ],
    ):
        ax.imshow(im)
        ax.axis("off")
        ax.set_title(sub, fontsize=10.5, fontweight="bold", y=-0.12)

    plt.tight_layout(h_pad=1.6)
    out_path = args.out_path or os.path.join(args.results_dir, "fig3_zoomed_uavswarm44.png")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print("Saved zoomed Fig. 3 to:", out_path)
    print("Boxes IoU 282:", b_iou_282)
    print("Boxes IoU 283:", b_iou_283)
    print("Boxes NWD 282:", b_nwd_282)
    print("Boxes NWD 283:", b_nwd_283)


if __name__ == "__main__":
    main()
