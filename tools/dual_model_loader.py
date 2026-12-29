"""Cross-platform TensorRT inference wrappers for AeroTrack (TRT 8 / 10 / 11+).

Supports:
- `DualTRTModel`: Two-engine early-exit architecture (adaptive, always_early, or always_full).
- `SingleTRTModel`: Original single-engine detector without an exit head (28.24 GFLOPs).

Works across x86_64 discrete GPUs (RTX 5050), Jetson Nano (TRT 8, execute_async_v2),
and Jetson Orin / Jetson Thor (TRT 10/11+, execute_async_v3).
"""

import tensorrt as trt
import torch
import torch.nn as nn

from aerotrack.models.network_blocks import EarlyExitDecisionModule


def _get_engine_tensor_shape(engine, name):
    if hasattr(engine, "get_tensor_shape"):
        return tuple(int(d) for d in engine.get_tensor_shape(name))
    idx = engine.get_binding_index(name)
    return tuple(int(d) for d in engine.get_binding_shape(idx))


class SingleTRTModel(nn.Module):
    """Single monolithic TensorRT engine for the exit-free baseline detector (28.24 GFLOPs)."""

    def __init__(self, trt_path, num_classes=1, img_hw=(640, 640)):
        super().__init__()
        self.logger = trt.Logger(trt.Logger.ERROR)
        trt.init_libnvinfer_plugins(self.logger, namespace="")
        self.rt = trt.Runtime(self.logger)

        with open(trt_path, "rb") as f:
            self.engine = self.rt.deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise RuntimeError("Failed to deserialize TensorRT engine: {}".format(trt_path))

        self.ctx = self.engine.create_execution_context()
        self.img_hw = img_hw
        self.n_ch = 5 + num_classes
        self.is_trt_v3 = not hasattr(self.engine, "num_bindings")
        self.last_early_exit = False
        self.last_exit_reason = "Single_baseline"

        self._out_shape = _get_engine_tensor_shape(self.engine, "final_preds")
        self._final_preds = None

    def _ensure_buffers(self, device):
        if self._final_preds is None or self._final_preds.device != device:
            self._final_preds = torch.empty(self._out_shape, dtype=torch.float32, device=device)

    def forward(self, x):
        x = x.float().contiguous()
        self._ensure_buffers(x.device)
        stream = torch.cuda.current_stream().cuda_stream

        if self.is_trt_v3:
            self.ctx.set_tensor_address("image", x.data_ptr())
            self.ctx.set_tensor_address("final_preds", self._final_preds.data_ptr())
            self.ctx.execute_async_v3(stream_handle=stream)
        else:
            bindings = [int(0)] * self.engine.num_bindings
            for i in range(self.engine.num_bindings):
                name = self.engine.get_binding_name(i)
                if name == "image":
                    bindings[i] = x.data_ptr()
                elif name == "final_preds":
                    bindings[i] = self._final_preds.data_ptr()
            self.ctx.execute_async_v2(bindings=bindings, stream_handle=stream)

        torch.cuda.current_stream().synchronize()
        self.last_early_exit = False
        self.last_exit_reason = "Single_baseline"
        return self._final_preds.clone()


class DualTRTModel(nn.Module):
    """Two-engine dynamic early-exit TensorRT model with shared GPU feature buffer."""

    def __init__(
        self,
        early_trt,
        deep_trt,
        num_classes=1,
        img_hw=(640, 640),
        gate=None,
        early_exit_enabled=False,
        exit_mode=None,
        strict_empty_exit=True,
    ):
        super().__init__()
        self.logger = trt.Logger(trt.Logger.ERROR)
        trt.init_libnvinfer_plugins(self.logger, namespace="")
        self.rt = trt.Runtime(self.logger)

        with open(early_trt, "rb") as f:
            self.early_eng = self.rt.deserialize_cuda_engine(f.read())
        with open(deep_trt, "rb") as f:
            self.deep_eng = self.rt.deserialize_cuda_engine(f.read())
        if self.early_eng is None or self.deep_eng is None:
            raise RuntimeError("Failed to deserialize dual TensorRT engines.")

        self.early_ctx = self.early_eng.create_execution_context()
        self.deep_ctx = self.deep_eng.create_execution_context()

        self.gate = gate if gate is not None else EarlyExitDecisionModule()
        self.img_hw = img_hw
        self.n_ch = 5 + num_classes
        self.early_exit_enabled = early_exit_enabled
        # exit_mode: "adaptive" | "always_early" | "always_full"
        if exit_mode is None:
            self.exit_mode = "adaptive" if early_exit_enabled else "always_full"
        else:
            self.exit_mode = exit_mode
            self.early_exit_enabled = exit_mode in ("adaptive", "always_early")
        self.strict_empty_exit = strict_empty_exit

        self.last_early_exit = False
        self.last_exit_reason = "Full_disabled"
        self.is_trt_v3 = not hasattr(self.early_eng, "num_bindings")

        # Dynamically query exact tensor shapes from compiled engines (portable across widths/resolutions)
        self._early_preds_shape = _get_engine_tensor_shape(self.early_eng, "early_preds")
        self._dark3_shape = _get_engine_tensor_shape(self.early_eng, "dark3_feat")
        self._final_preds_shape = _get_engine_tensor_shape(self.deep_eng, "final_preds")

        self._early_preds = None
        self._dark3_feat = None
        self._final_preds = None

    def _ensure_buffers(self, device):
        if self._early_preds is None or self._early_preds.device != device:
            self._early_preds = torch.empty(self._early_preds_shape, dtype=torch.float32, device=device)
            self._dark3_feat = torch.empty(self._dark3_shape, dtype=torch.float32, device=device)
            self._final_preds = torch.empty(self._final_preds_shape, dtype=torch.float32, device=device)

    def _run_early(self, x, stream):
        if self.is_trt_v3:
            self.early_ctx.set_tensor_address("image", x.data_ptr())
            self.early_ctx.set_tensor_address("early_preds", self._early_preds.data_ptr())
            self.early_ctx.set_tensor_address("dark3_feat", self._dark3_feat.data_ptr())
            self.early_ctx.execute_async_v3(stream_handle=stream)
        else:
            early_bindings = [int(0)] * self.early_eng.num_bindings
            for i in range(self.early_eng.num_bindings):
                name = self.early_eng.get_binding_name(i)
                if name == "image":
                    early_bindings[i] = x.data_ptr()
                elif name == "early_preds":
                    early_bindings[i] = self._early_preds.data_ptr()
                elif name == "dark3_feat":
                    early_bindings[i] = self._dark3_feat.data_ptr()
            self.early_ctx.execute_async_v2(bindings=early_bindings, stream_handle=stream)
        torch.cuda.current_stream().synchronize()

    def _run_deep(self, stream):
        if self.is_trt_v3:
            self.deep_ctx.set_tensor_address("dark3_feat", self._dark3_feat.data_ptr())
            self.deep_ctx.set_tensor_address("final_preds", self._final_preds.data_ptr())
            self.deep_ctx.execute_async_v3(stream_handle=stream)
        else:
            deep_bindings = [int(0)] * self.deep_eng.num_bindings
            for i in range(self.deep_eng.num_bindings):
                name = self.deep_eng.get_binding_name(i)
                if name == "dark3_feat":
                    deep_bindings[i] = self._dark3_feat.data_ptr()
                elif name == "final_preds":
                    deep_bindings[i] = self._final_preds.data_ptr()
            self.deep_ctx.execute_async_v2(bindings=deep_bindings, stream_handle=stream)
        torch.cuda.current_stream().synchronize()

    def forward_both(self, x):
        """Run both early and deep engines on the same input (for consistency & offline sweep analysis)."""
        x = x.float().contiguous()
        self._ensure_buffers(x.device)
        stream = torch.cuda.current_stream().cuda_stream
        self._run_early(x, stream)
        early_copy = self._early_preds.clone()
        self._run_deep(stream)
        final_copy = self._final_preds.clone()
        return early_copy, final_copy

    def forward(self, x):
        x = x.float().contiguous()
        self._ensure_buffers(x.device)
        stream = torch.cuda.current_stream().cuda_stream

        self._run_early(x, stream)

        if self.exit_mode == "always_early":
            self.last_early_exit = True
            self.last_exit_reason = "EE_forced"
            return self._early_preds.clone()

        if self.exit_mode == "adaptive" and self.early_exit_enabled:
            should_exit = self.gate(self._early_preds, self.img_hw)
            self.last_exit_reason = getattr(self.gate, "last_reason", "EE_confident" if should_exit else "Full")
            if should_exit:
                self.last_early_exit = True
                out = self._early_preds.clone()
                if self.strict_empty_exit and self.last_exit_reason == "EE_empty":
                    out[..., 4] = 0.0
                return out
        else:
            self.last_exit_reason = "Full_disabled"

        self.last_early_exit = False
        self._run_deep(stream)
        return self._final_preds.clone()
