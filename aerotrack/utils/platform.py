"""Cross-platform hardware, TensorRT, and runtime detection utilities.

Designed for seamless portability across:
- x86_64 workstations/laptops (e.g., NVIDIA RTX 5050, CUDA 12/13, TRT 10/11+)
- NVIDIA Jetson Nano (aarch64, Maxwell sm_53, JetPack 4, Python 3.6, TRT 8)
- NVIDIA Jetson Orin / Jetson Thor (aarch64, Ampere/Blackwell, JetPack 6/7, TRT 10/11+)
- Any Linux GPU or CPU fallback host.
"""

import ctypes
import os
import platform
import re
from typing import Dict, Optional


def is_arm_platform() -> bool:
    machine = platform.machine().lower()
    return any(tok in machine for tok in ("aarch64", "arm64", "armv8"))


def get_jetson_model() -> Optional[str]:
    """Return the Jetson board model string if running on NVIDIA Tegra/Jetson."""
    model_paths = (
        "/proc/device-tree/model",
        "/sys/firmware/devicetree/base/model",
    )
    for path in model_paths:
        if os.path.exists(path):
            try:
                with open(path, "rb") as f:
                    raw = f.read().replace(b"\x00", b"").decode("utf-8", errors="ignore").strip()
                if "jetson" in raw.lower() or "nvidia" in raw.lower() or "thor" in raw.lower() or "orin" in raw.lower():
                    return raw
            except Exception:
                pass
    if os.path.exists("/etc/nv_tegra_release"):
        return "NVIDIA Jetson (Tegra)"
    return None


def is_jetson_platform() -> bool:
    if get_jetson_model() is not None:
        return True
    compat_path = "/proc/device-tree/compatible"
    if os.path.exists(compat_path):
        try:
            with open(compat_path, "rb") as f:
                raw = f.read().decode("utf-8", errors="ignore").lower()
            if "nvidia,tegra" in raw or "nvidia,jetson" in raw:
                return True
        except Exception:
            pass
    return False


def default_dist_backend() -> str:
    if is_arm_platform() or platform.system().lower() != "linux":
        return "gloo"
    return "nccl"


def preload_torch_cpp_symbols() -> None:
    """Safely preload torch._C with RTLD_GLOBAL on Linux to resolve torchvision C++ symbols."""
    if platform.system().lower() != "linux":
        return
    try:
        import torch

        lib_path = getattr(torch._C, "__file__", None)
        if lib_path and os.path.exists(lib_path):
            ctypes.CDLL(lib_path, mode=ctypes.RTLD_GLOBAL)
    except Exception:
        pass


def get_platform_info() -> Dict[str, str]:
    info: Dict[str, str] = {
        "os": platform.system(),
        "arch": platform.machine(),
        "python": platform.python_version(),
        "jetson_model": get_jetson_model() or "none",
        "gpu_name": "none",
        "cuda_cc": "none",
        "torch": "unavailable",
        "tensorrt": "unavailable",
    }
    try:
        import torch

        info["torch"] = torch.__version__
        if torch.cuda.is_available():
            info["gpu_name"] = torch.cuda.get_device_name(0)
            major, minor = torch.cuda.get_device_capability(0)
            info["cuda_cc"] = "sm_{}{}".format(major, minor)
    except Exception:
        pass

    try:
        import tensorrt as trt

        info["tensorrt"] = trt.__version__
    except Exception:
        pass
    return info


def get_engine_tag() -> str:
    """Build a short filesystem-safe tag unique to GPU architecture + TensorRT major version."""
    info = get_platform_info()
    gpu_slug = re.sub(r"[^a-z0-9]+", "", info["gpu_name"].lower())[:20] or info["arch"].lower()
    cc = info["cuda_cc"]
    trt_major = info["tensorrt"].split(".")[0] if info["tensorrt"] != "unavailable" else "notrt"
    return "{}_{}_trt{}".format(gpu_slug, cc, trt_major)
