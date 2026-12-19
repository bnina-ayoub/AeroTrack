# AeroTrack

AeroTrack is a UAV multi-object tracking framework built on top of YOLOX + ByteTrack, with dynamic early-exit routing for compute-efficient inference in easy frames while keeping full-capacity processing for ambiguous scenes.

> **Paper status:** pre-publication.
> **Paper link (to be updated):** `TBD`

## Highlights

- Dynamic routing with an early-exit branch and decision gate.
- UAV-focused tracking pipeline with IoU and NWD association options.
- Built-in evaluation outputs for MOT metrics, latency, FPS, energy, and routing statistics.
- TensorRT dual-engine path for edge deployment.

## Architecture

![AeroTrack Architecture](docs/assets/aerotrack_main_arch.png)


## Paper results (v1.0)

These are the values reported in Table V of the paper. The workstation and
Jetson measurements are kept separate because they are not directly
comparable.

### UAVSwarm workstation

| Architecture | Distance | Min latency (ms) | Mean latency (ms) | Max latency (ms) | FPS | Mean power (W) | Total energy (J) |
|:---|:---|---:|---:|---:|---:|---:|---:|
| Baseline | IoU | 6.7 | 8.5 | 215.0 | 117.2 | 33.1 | 1983.9 |
| Baseline | NWD | 6.4 | 8.5 | 208.0 | 117.9 | 33.2 | 1983.9 |
| Early Exit | IoU | 2.9 | 7.7 | 199.2 | 130.7 | 33.0 | 1807.1 |
| **AeroTrack** | **NWD** | **2.9** | **7.7** | **213.0** | **130.7** | **32.8** | **1821.6** |

### Jetson

| Architecture | Distance | Min latency (ms) | Mean latency (ms) | Max latency (ms) | FPS | Mean power (W) | Total energy (J) |
|:---|:---|---:|---:|---:|---:|---:|---:|
| Baseline | IoU | 178.1 | 187.9 | 226.4 | 5.3 | 6.4 | 8924.9 |
| Baseline | NWD | 188.5 | 199.1 | 243.0 | 5.0 | 6.6 | 9641.3 |
| Early Exit | IoU | 68.6 | 157.1 | 230.1 | 6.4 | 6.3 | 7754.4 |
| **AeroTrack** | **NWD** | **65.8** | **152.6** | **240.6** | **6.6** | **6.2** | **7389.6** |

## Later run (2026-09-02)

This later workstation run reported 9.0/8.2 ms mean latency rather than the
Table V values above. The relative AeroTrack gain remained about 9%; the
difference is run-to-run variation, not a change to the method.

| Architecture | Distance | BCET (ms) | Avg (ms) | WCET (ms) | FPS | Peak (W) | Avg (W) | Total (J) | Frame (J) |
|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Baseline | IoU | 6.8 | 9.0 | 190.8 | 111.2 | -- | 32.9 | 2013.1 | 0.40 |
| Baseline | NWD | 6.6 | 8.9 | 201.7 | 111.9 | -- | 33.3 | 1997.4 | 0.40 |
| Early Exit | IoU | 3.1 | 8.2 | 220.8 | 122.8 | -- | 32.9 | 1830.6 | 0.36 |
| **AeroTrack** | **NWD** | **3.0** | **8.2** | **195.0** | **121.6** | **--** | **33.1** | **1842.2** | **0.37** |

> **Note:** Profiling executed natively on the high-performance workstation utilizing dual FP16 TensorRT engines[cite: 3, 4, 5, 6]. Algorithmic footprint: 28.24 GFLOPs (full path) vs. 13.46 GFLOPs (P3 early exit)

## Revision Results (N = 20 Interleaved Benchmark, RTX 5050 Laptop)

Measured over `N = 20` interleaved round-robin repeats across all 5,754 UAVSwarm test frames (TensorRT 11.2 FP16, `64.0–68.0 °C` peak GPU temp, `1,943–1,970 MHz` config-mean GPU clock):

| Architecture | Distance | GFLOPs | GPU Lat (ms) | GPU FPS | E2E Lat (ms) | E2E FPS | Power (W) | Energy/Frame (mJ) | 13 High-Exit Seqs GPU (ms) | IDF1 (%) | MOTA (%) |
|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Original Single-Engine | IoU | 28.24 | 5.864 ± 0.188 | 170.53 | 13.137 ± 0.965 | 76.12 | 25.60 ± 1.13 | 335.33 ± 10.88 | 5.685 ± 0.146 | 80.62 | 75.33 |
| Original Single-Engine | NWD | 28.24 | 5.899 ± 0.326 | 169.52 | 13.716 ± 2.694 | 72.91 | 25.17 ± 2.12 | 339.96 ± 22.70 | 5.763 ± 0.508 | 84.88 | 76.08 |
| Exit-Disabled Dual-Path | IoU | 36.04 | 6.762 ± 0.195 | 147.88 | 14.138 ± 1.043 | 70.73 | 26.56 ± 1.13 | 374.36 ± 12.68 | 6.583 ± 0.170 | 80.62 | 75.33 |
| Exit-Disabled Dual-Path | NWD | 36.04 | 6.737 ± 0.195 | 148.44 | 14.159 ± 1.060 | 70.63 | 26.54 ± 1.16 | 374.60 ± 12.60 | 6.543 ± 0.184 | 84.88 | 76.08 |
| AeroTrack (Early-Exit) | IoU | 29.09 | 5.870 ± 0.245 | 170.36 | 13.160 ± 1.102 | 75.99 | 24.93 ± 1.21 | 326.80 ± 12.72 | 4.859 ± 0.245 | 80.84 | 75.80 |
| **AeroTrack (Early-Exit)** | **NWD** | **29.09** | **5.842 ± 0.250** | **171.19** | **13.121 ± 1.092** | **76.21** | **24.97 ± 1.19** | **326.36 ± 13.08** | **4.827 ± 0.243** | **85.05** | **76.51** |

### Association Metric & TrackEval Comparison (UAVSwarm, `TrackEval`)

| Detection Source | Association | IDF1 (%) | MOTA (%) | HOTA (%) | DetA (%) | AssA (%) | IDS | FP | FN |
|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| Full-path (Exit disabled) | IoU (`thresh=0.80`) | 80.62 | 75.33 | 61.86 | 56.91 | 68.72 | 74 | 939 | 8,348 |
| Full-path (Exit disabled) | IoU (`thresh=0.97`) | 84.36 | 75.96 | 63.80 | 57.23 | 72.57 | 27 | 972 | 8,125 |
| Full-path (Exit disabled) | GIoU (`thresh=0.97`) | 83.40 | 74.73 | 63.12 | 56.71 | 71.79 | 40 | 1,256 | 8,294 |
| Full-path (Exit disabled) | DIoU (`thresh=0.97`) | 80.03 | 71.50 | 61.40 | 55.12 | 70.06 | 72 | 1,682 | 9,062 |
| Full-path (Exit disabled) | C-BIoU (`b=0.5/0.7, thresh=0.97`) | 85.47 | 76.19 | 64.37 | 57.44 | 73.58 | 18 | 1,037 | 7,980 |
| Full-path (Exit disabled) | NWD (`C=12.8, thresh=0.97`) | 84.88 | 76.08 | 64.09 | 57.38 | 73.05 | 21 | 1,030 | 8,027 |
| Early-exit (AeroTrack) | IoU (`thresh=0.80`) | 80.84 | 75.80 | 61.68 | 57.58 | 67.28 | 96 | 1,223 | 7,864 |
| Early-exit (AeroTrack) | IoU (`thresh=0.97`) | 83.76 | 76.27 | 63.18 | 57.84 | 70.17 | 48 | 1,292 | 7,663 |
| Early-exit (AeroTrack) | GIoU (`thresh=0.97`) | 83.13 | 74.98 | 62.60 | 57.31 | 69.63 | 55 | 1,615 | 7,826 |
| Early-exit (AeroTrack) | DIoU (`thresh=0.97`) | 79.45 | 70.97 | 60.62 | 55.32 | 67.80 | 86 | 2,150 | 8,781 |
| Early-exit (AeroTrack) | C-BIoU (`b=0.5/0.7, thresh=0.97`) | 85.46 | 76.60 | 64.08 | 58.10 | 71.84 | 40 | 1,375 | 7,464 |
| **Early-exit (AeroTrack)** | **NWD (`C=12.8, thresh=0.97`)** | **85.05** | **76.51** | **63.94** | **58.07** | **71.58** | **35** | **1,386** | **7,493** |

---

## Repository Layout

```text
/home/runner/work/AeroTrack/AeroTrack
├── aerotrack/              # Core library (models, tracker, evaluators, utils)
├── exps/                   # Experiment definitions
├── tools/                  # Train/eval/demo/data conversion scripts
├── third_party/ByteTrack/  # Upstream submodule
├── docs/
│   ├── assets/             # Figures
│   └── *.mp4               # Demo videos
├── run_evaluation.sh       # 4-config evaluation runner
├── requirements.txt
└── setup.py
```

---

## Setup

### 1) Environment

```bash
cd /home/runner/work/AeroTrack/AeroTrack
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
pip install -v -e . --no-build-isolation
```

### 2) Submodules

```bash
git submodule update --init --recursive
```

---

## Dataset Format

The default experiment expects:

```text
/home/runner/work/AeroTrack/AeroTrack/dataset/UAVSwarm/
├── train/
│   └── <sequence>/img1/*.jpg
├── test/
│   └── <sequence>/img1/*.jpg
└── annotations/
    ├── train.json
    └── test.json
```

To convert MOT-style folders to COCO-like JSON used by this repo:

```bash
python tools/convert_mot_to_coco.py
```

---

## Training

```bash
python tools/train.py \
  -f exps/aerotrack_proposed.py \
  -d 1 \
  -b 8 \
  --epochs 65
```

The notebook-aligned default is 65 total epochs: 50 epochs with augmentation
followed by a 15-epoch no-augmentation tail. The experiment config supplies
these defaults automatically; `--epochs` can be used to override the total.

To resume from checkpoint:

```bash
python tools/train.py -f exps/aerotrack_proposed.py -d 1 -b 16 --resume -c /absolute/path/to/checkpoint.pth.tar
```

---

## Evaluation (PyTorch checkpoint)

```bash
python tools/track.py \
  -f exps/aerotrack_proposed.py \
  -c /absolute/path/to/early_exit_weights.pth \
  -d 1 -b 1 \
  --fp16 --fuse \
  --tracker bytetrack \
  --distance nwd \
  --early_exit \
  --save_vis
```

`--tracker` selects the tracking implementation. Available values are:

- `bytetrack` (default): ByteTrack with the selected `--distance` metric (`nwd`, `iou`, `cbiou`, `giou`, `diou`).
- `sort`: SORT.
- `ocsort`: OC-SORT.
- `deepsort`: DeepSORT; provide ReID weights with `--reid-weights`.
- `motdt`: MOTDT; provide ReID weights with `--reid-weights`.

Examples:

```bash
# SORT with IoU matching
python tools/track.py -f exps/aerotrack_proposed.py -c /absolute/path/to/weights.pth \
  -d 1 -b 1 --tracker sort --distance iou

# DeepSORT with ReID weights
python tools/track.py -f exps/aerotrack_proposed.py -c /absolute/path/to/weights.pth \
  -d 1 -b 1 --tracker deepsort --reid-weights weights/pretrained/ckpt.t7
```

The selected tracker is included in the output directory name:
`YOLOX_outputs/<experiment>_<tracker>_<mode>_<distance>/`.

### Baseline vs AeroTrack comparisons

Run all 4 combinations (IoU/NWD × baseline/early-exit):

```bash
chmod +x run_evaluation.sh
./run_evaluation.sh
```

### DUT Anti-UAV evaluation

The evaluation script can regenerate a deterministic five-sequence subset of the DUT
Anti-UAV dataset and then run all four IoU/NWD and baseline/Early Exit combinations:

```bash
./run_evaluation.sh
```

The default seed is `42`. The selected sequences are written to
`dataset/DUT Anti-UAV/annotations/selected_sequences.json`, so the exact subset can
be reused. To generate another reproducible subset:

```bash
python tools/format_dut_dataset.py --seed 42 --num-sequences 5
python tools/track.py \
  -f exps/dut_anti_uav.py \
  -c /absolute/path/to/early_exit_weights.pth \
  -d 1 -b 1 --tracker bytetrack --distance nwd --early_exit
```

The converted DUT data follows the same MOT-style layout as UAVSwarm:
`test/<sequence>/img1/*.jpg`, `test/<sequence>/gt/gt.txt`, and
`annotations/test.json`.

---

## Reproducing the Experiments on Any Hardware (x86_64 & Embedded ARM64/Jetson)

The same scripts run on any CUDA-capable platform (`x86_64` desktop/server GPUs or `ARM64`/Jetson edge boards). Because TensorRT engines are **never portable** across GPU architectures or TensorRT versions, engines are built locally on the target device under `engines/<tag>/`, where `<tag>` is auto-detected from the device's GPU name, CUDA compute capability, and TensorRT major version.

| Platform Class | Typical Environment | Notes |
|:---|:---|:---|
| x86_64 GPU | Linux, Python 3.8+, TensorRT 8–11+ | Standard `pip install -r requirements.txt` |
| Legacy ARM64 / Jetson | JetPack 4.x, Python 3.6, TensorRT 8 (`execute_async_v2`) | `setup.py` automatically skips incompatible C++ extensions; keep the system JetPack `torch`/TensorRT packages |
| Modern ARM64 / Jetson | JetPack 6+/7+, Python 3.8+, TensorRT 10/11+ (`execute_async_v3`) | `setup.py` builds `cython_nwd`; install NVIDIA's Jetson `torch` wheel rather than PyPI CPU wheels |

### Step 0 - Environment and power mode (Jetson)

```bash
git clone --recursive https://github.com/bnina-ayoub/AeroTrack.git && cd AeroTrack
pip install -r requirements.txt          # on Jetson, keep the JetPack torch/torchvision/tensorrt
pip install -v -e . --no-build-isolation

# Jetson only: fix clocks so repeated runs are comparable, and log the power mode used
sudo nvpmodel -q            # note the mode (e.g. MAXN)
sudo jetson_clocks
```

The dataset is not included in git. The TensorRT conversion checkpoints
`weights/baseline_model.pth` and `weights/early_exit_head_dark3.pth` are included
with Git LFS; install Git LFS and run `git lfs pull` after cloning to download
them. Other training checkpoints are not included. Place the dataset as in
"Dataset Format".

### Step 1 - Export ONNX (once, any machine; or on the target)

```bash
python aerotrack/models/export_dual.py -f exps/aerotrack_proposed.py \
  -c weights/early_exit_head_dark3.pth --out_dir onnx/
```

This writes the early-stage, deep-stage and exit-free single-detector ONNX graphs. The ONNX files can be copied between machines.

### Step 2 - Build engines ON the target device

```bash
python tools/build_dual_trt.py --onnx_dir onnx/ --workspace_gb 2
```

By default, engines are written to `engines/<tag>/` (auto-detected via `get_engine_tag()`). Use `--workspace_gb 1` on memory-constrained edge devices (e.g., 4 GB RAM) if the build runs out of memory, or `--fp32` to disable FP16.

### Step 3 - Run the experiments

All benchmark and analysis scripts auto-detect `engines/<tag>/` and write outputs to `results/<tag>/`, so no platform-specific paths need to be edited:

```bash
# 20-repeat interleaved latency / E2E / power / energy / throttling table (Table V: Original 28.24G vs Exit-Disabled 36.04G vs AeroTrack)
# Add --resume to continue an interrupted edge-board run from completed repeats in results/<tag>/benchmarks/
python tools/benchmark_repeated.py --repeats 20 --order interleaved

# Threshold sweep, rule ablation, C-BIoU/GIoU/DIoU, SORT/OC-SORT, exit-head AP & FP breakdown
python tools/run_revision_analysis.py

# Cross-dataset benchmark (all 20 DUT Anti-UAV sequences)
python tools/eval_dut_full20.py
```

To run a single evaluation directly with `tools/track.py` (including controlled DeepSORT):

```bash
TAG=$(python -c "from aerotrack.utils.platform import get_engine_tag as t; print(t())")

# Original single-engine detector (28.24 GFLOPs)
python tools/track.py -f exps/aerotrack_proposed.py -d 1 -b 1 --fp16 --fuse --trt \
  --trt_mode single_baseline --trt_single engines/$TAG/baseline_single_fp16.trt \
  --distance nwd --compute_hota --monitor_energy -expn single_nwd

# AeroTrack adaptive early-exit dual-engine
python tools/track.py -f exps/aerotrack_proposed.py -d 1 -b 1 --fp16 --fuse --trt \
  --trt_mode dual --trt_early engines/$TAG/early_stage_fp16.trt --trt_deep engines/$TAG/deep_stage_fp16.trt \
  --early_exit --distance nwd --compute_hota --monitor_energy -expn aerotrack_nwd
```

Results are written to `YOLOX_outputs/<experiment>_<tracker>_<mode>_<distance>/` (`mot_evaluation_metrics.csv`, `per_frame_latency_log.csv`, `early_exit_stats.csv`) and compact reproducible summaries/CSVs to `results/<tag>/`:

- `results/<tag>/benchmarks/repeated_benchmark_summary.json` (`mean ± std` over `N=20` interleaved runs)
- `results/<tag>/benchmarks/per_run_metrics.csv` (all `N × 6` individual run rows)
- `results/<tag>/benchmarks/ablation_csvs/<config>/` (`early_exit_stats.csv`, `mot_evaluation_metrics.csv`, `per_frame_latency_log.csv`, `val_log.txt` for the median-latency repeat of each configuration, mirroring `results/jetson_nano_v1/`)
- `results/<tag>/dut_full20/ablation_csvs/<config>/` (`early_exit_stats.csv`, `mot_evaluation_metrics.csv`, `val_log.txt` plus `dut_full20_summary.json`)
- `results/<tag>/*.csv` (`pareto_sweep.csv`, `rule_ablation.csv`, `distance_comparison.csv`, `tracker_comparison_table3.csv`, `nwd_c_sensitivity.csv`, `fp_breakdown.csv`, `standalone_coco_ap.csv`, and `revision_analysis_summary.json`).

### What is measured differently per platform

- **Power/energy** (`aerotrack/utils/energy.py`): Embedded ARM64 boards use `tegrastats` (`POM_5V_IN` on legacy JetPack 4, `VDD_IN` / `VIN_SYS_5V0` / `VDD_TOTAL` / `VDD_GPU_SOC` on modern JetPack 6+/7+ SoCs such as Orin/Thor); discrete GPUs use `nvidia-smi power.draw`. Numbers from different rails are not directly comparable, so report them separately.
- **Throttling**: clocks, temperature and throttle flags are logged into `mot_evaluation_metrics.csv` (`Throttling_Detected`, `Throttle_Reasons`). Verify the edge board's power supply (e.g., barrel jack vs. USB) before trusting results.
- **Early-exit count** can differ by a few frames between platforms because FP16 kernels differ; report it per platform.
- The Isaac Sim closed loop (`ros2_ws/isaac_track.py`) needs a live Isaac Sim + ROS 2 session and is not part of the scripted benchmarks above.

---

## Outputs

Each run writes outputs under:

```text
YOLOX_outputs/<experiment_name>_<mode>_<distance>/
```

Key files:

- `mot_evaluation_metrics.csv` (MOTA/IDF1 + latency/FPS + optional energy stats)
- `early_exit_stats.csv` (early-exit usage and routing ratios)
- `track_results/*.txt` (per-sequence tracking results)
- `track_vis/` (optional visualizations)

---

## Citation

```bibtex
@misc{aerotrack2026,
  title={AeroTrack: Adaptive-Compute Visual Tracking
for Counter-UAV Swarm Sensing},
  author={Ayoub Bnina, Chadlia Jerad},
  year={2026},
  note={Preprint forthcoming. Link will be added upon publication.}
}
```

---

## Acknowledgements

- [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX)
- [ByteTrack](https://github.com/ifzhang/ByteTrack)
