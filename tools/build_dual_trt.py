"""Cross-platform TensorRT engine builder (TRT 8 / 10 / 11+).

Compatible with x86_64 GPUs (RTX 5050), Jetson Nano (TRT 8), and Jetson Orin/Thor (TRT 10/11+).

Usage:
    python tools/build_dual_trt.py --onnx_dir . --out_dir . --fp16
"""

import argparse
import os
import sys

import tensorrt as trt

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def build_engine(onnx_path, trt_path, fp16=True, workspace_gb=4):
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)

    # 1. Cross-compatible network creation (TRT 8 requires EXPLICIT_BATCH flag; TRT 10+ defaults to it)
    if hasattr(trt.NetworkDefinitionCreationFlag, "EXPLICIT_BATCH"):
        explicit_batch = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
        network = builder.create_network(explicit_batch)
    else:
        network = builder.create_network()

    parser = trt.OnnxParser(network, logger)
    config = builder.create_builder_config()

    # 2. Cross-compatible workspace memory allocation
    workspace_bytes = int(workspace_gb) << 30
    if hasattr(config, "set_memory_pool_limit"):
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_bytes)
    else:
        config.max_workspace_size = workspace_bytes

    # 3. Cross-compatible FP16 flag
    if fp16 and getattr(builder, "platform_has_fast_fp16", True):
        if hasattr(trt.BuilderFlag, "FP16"):
            config.set_flag(trt.BuilderFlag.FP16)
        elif hasattr(trt.BuilderFlag, "kFP16"):
            config.set_flag(trt.BuilderFlag.kFP16)

    print("Parsing {}...".format(onnx_path))
    with open(onnx_path, "rb") as model_file:
        if not parser.parse(model_file.read()):
            for err_idx in range(parser.num_errors):
                print(parser.get_error(err_idx))
            raise RuntimeError("Failed to parse {}".format(onnx_path))

    print("Building TensorRT engine {} (TRT {})...".format(trt_path, trt.__version__))
    if hasattr(builder, "build_serialized_network"):
        engine_bytes = builder.build_serialized_network(network, config)
        if engine_bytes is None:
            raise RuntimeError("TensorRT failed to build serialized network for {}".format(onnx_path))
        with open(trt_path, "wb") as f:
            f.write(engine_bytes)
    else:
        engine = builder.build_engine(network, config)
        if engine is None:
            raise RuntimeError("TensorRT failed to build engine for {}".format(onnx_path))
        with open(trt_path, "wb") as f:
            f.write(engine.serialize())

    print("Successfully built {}!\n".format(trt_path))


def main():
    from aerotrack.utils.platform import get_engine_tag

    default_out_dir = os.path.join("engines", get_engine_tag())
    default_onnx_dir = "onnx" if os.path.exists(os.path.join("onnx", "early_stage.onnx")) else "."

    parser = argparse.ArgumentParser("Build AeroTrack TensorRT Engines")
    parser.add_argument("--onnx_dir", default=default_onnx_dir, type=str)
    parser.add_argument("--out_dir", default=default_out_dir, type=str)
    parser.add_argument("--fp16", action="store_true", default=True)
    parser.add_argument("--fp32", action="store_true", default=False, help="Force FP32 instead of FP16")
    parser.add_argument("--workspace_gb", default=2, type=int)
    parser.add_argument("--only_single", action="store_true", default=False)
    parser.add_argument("--skip_single", action="store_true", default=False)
    args = parser.parse_args()

    use_fp16 = args.fp16 and not args.fp32
    suffix = "fp16" if use_fp16 else "fp32"
    os.makedirs(args.out_dir, exist_ok=True)

    if not args.only_single:
        early_onnx = os.path.join(args.onnx_dir, "early_stage.onnx")
        deep_onnx = os.path.join(args.onnx_dir, "deep_stage.onnx")
        if os.path.exists(early_onnx):
            build_engine(early_onnx, os.path.join(args.out_dir, "early_stage_{}.trt".format(suffix)), fp16=use_fp16, workspace_gb=args.workspace_gb)
        if os.path.exists(deep_onnx):
            build_engine(deep_onnx, os.path.join(args.out_dir, "deep_stage_{}.trt".format(suffix)), fp16=use_fp16, workspace_gb=args.workspace_gb)

    if not args.skip_single:
        single_onnx = os.path.join(args.onnx_dir, "baseline_single.onnx")
        if os.path.exists(single_onnx):
            build_engine(single_onnx, os.path.join(args.out_dir, "baseline_single_{}.trt".format(suffix)), fp16=use_fp16, workspace_gb=args.workspace_gb)


if __name__ == "__main__":
    main()
