"""Export AeroTrack PyTorch checkpoints to ONNX (dual-stage and single-stage exit-free baseline).

Usage:
    python aerotrack/models/export_dual.py \
        --exp_file exps/aerotrack_proposed.py \
        --ckpt weights/early_exit_head_dark3.pth \
        --out_dir engines/onnx \
        --also_single_baseline
"""

import argparse
import math
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from aerotrack.exp import get_exp


class SingleBaselineDetector(nn.Module):
    """Original Wang et al. detector WITHOUT the early-exit head (28.24 GFLOPs)."""

    def __init__(self, model):
        super().__init__()
        self.backbone = model.backbone
        self.head = model.head

    def forward(self, x):
        fpn_outs = self.backbone(x)
        return self.head(fpn_outs)


class EarlyStage(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.stem = model.backbone.backbone.stem
        self.dark2 = model.backbone.backbone.dark2
        self.dark3 = model.backbone.backbone.dark3
        self.early_head = model.early_head

    def forward(self, x):
        stem_feat = self.stem(x)
        dark2_feat = self.dark2(stem_feat)
        dark3_feat = self.dark3(dark2_feat)
        early_preds = self.early_head([dark3_feat])
        return early_preds, dark3_feat


class DeepStage(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.dark4 = model.backbone.backbone.dark4
        self.dark5 = model.backbone.backbone.dark5
        self.pafpn = model.backbone
        self.head = model.head

    def forward(self, dark3_feat):
        dark4_feat = self.dark4(dark3_feat)
        dark5_feat = self.dark5(dark4_feat)
        pyramid = {"dark3": dark3_feat, "dark4": dark4_feat, "dark5": dark5_feat}
        fused = self.pafpn.forward_pafpn_only(pyramid)
        return self.head(fused)


def load_model_weights(model, ckpt_path):
    try:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    except TypeError:
        ckpt = torch.load(ckpt_path, map_location="cpu")

    state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    model_state = model.state_dict()

    for k in list(state_dict.keys()):
        if "relative_position_bias_table" in k and k in model_state:
            ckpt_shape = state_dict[k].shape
            model_shape = model_state[k].shape
            if ckpt_shape != model_shape:
                num_heads = ckpt_shape[1]
                s_ckpt = int(math.sqrt(ckpt_shape[0]))
                s_model = int(math.sqrt(model_shape[0]))
                table = state_dict[k].view(s_ckpt, s_ckpt, num_heads).permute(2, 0, 1).unsqueeze(0)
                table = F.interpolate(table, size=(s_model, s_model), mode="bicubic", align_corners=False)
                state_dict[k] = table.squeeze(0).permute(1, 2, 0).view(-1, num_heads)

    model.load_state_dict(state_dict, strict=False)
    model.eval()
    return model


def _export_onnx(module, dummy_input, out_path, input_names, output_names, opset):
    export_kwargs = dict(
        input_names=input_names,
        output_names=output_names,
        opset_version=opset,
        do_constant_folding=True,
    )
    # PyTorch 2.6+ defaults to dynamo=True which can break legacy ONNX opsets or TRT 8/10 parsers;
    # use the standard TorchScript exporter when available for maximum cross-platform TRT stability.
    try:
        torch.onnx.export(module, dummy_input, out_path, dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(module, dummy_input, out_path, **export_kwargs)


def main():
    parser = argparse.ArgumentParser("Export AeroTrack ONNX models")
    parser.add_argument("-f", "--exp_file", default="exps/aerotrack_proposed.py", type=str)
    parser.add_argument("-c", "--ckpt", default="weights/early_exit_head_dark3.pth", type=str)
    parser.add_argument("--out_dir", default=".", type=str)
    parser.add_argument("--img_size", default=640, type=int)
    parser.add_argument("--opset", default=11, type=int)
    parser.add_argument("--also_single_baseline", action="store_true", default=True)
    parser.add_argument("--skip_dual", action="store_true", default=False)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    exp = get_exp(args.exp_file, None)
    model = load_model_weights(exp.get_model(), args.ckpt)
    model.head.decode_in_inference = True
    model.early_head.decode_in_inference = True

    dummy_img = torch.randn(1, 3, args.img_size, args.img_size)

    if not args.skip_dual:
        early_mod = EarlyStage(model).eval()
        deep_mod = DeepStage(model).eval()
        with torch.no_grad():
            _, dummy_dark3 = early_mod(dummy_img)

        early_onnx = os.path.join(args.out_dir, "early_stage.onnx")
        deep_onnx = os.path.join(args.out_dir, "deep_stage.onnx")
        print("Exporting Early Stage to {} (dark3 shape: {})...".format(early_onnx, tuple(dummy_dark3.shape)))
        _export_onnx(early_mod, dummy_img, early_onnx, ["image"], ["early_preds", "dark3_feat"], args.opset)

        print("Exporting Deep Stage to {}...".format(deep_onnx))
        _export_onnx(deep_mod, dummy_dark3, deep_onnx, ["dark3_feat"], ["final_preds"], args.opset)

    if args.also_single_baseline:
        single_mod = SingleBaselineDetector(model).eval()
        single_onnx = os.path.join(args.out_dir, "baseline_single.onnx")
        print("Exporting Original Single-Stage Baseline (no exit head) to {}...".format(single_onnx))
        _export_onnx(single_mod, dummy_img, single_onnx, ["image"], ["final_preds"], args.opset)

    print("ONNX export complete!")


if __name__ == "__main__":
    main()
