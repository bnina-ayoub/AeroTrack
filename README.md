# AeroTrack

AeroTrack is a UAV multi-object tracking framework built on top of YOLOX + ByteTrack, with dynamic early-exit routing for compute-efficient inference in easy frames while keeping full-capacity processing for ambiguous scenes.

> **Paper status:** under review.

## Highlights

- Dynamic routing with an early-exit branch and decision gate.
- UAV-focused tracking pipeline with IoU, GIoU, DIoU, C-BIoU, and NWD association.
- Built-in evaluation outputs for MOT metrics, latency, FPS, energy, and routing statistics.
- TensorRT dual-engine path for edge deployment.

## Architecture

![AeroTrack Architecture](docs/assets/aerotrack_main_arch.png)


## Paper results

Results of the revised paper. [`results/README.md`](results/README.md) lists the file behind each table.
The results of the first version are in the tags `v1.0-paper` and `v1.0-later-run`.

### Tracking on UAVSwarm (36 test sequences, 5,754 frames)

ByteTrack association, same matching threshold (0.97) in all rows, workstation.

| Early exit | Association | GFLOPs/frame | MOTA (%) | IDF1 (%) | HOTA (%) | IDS | FP | FN |
|:---|:---|---:|---:|---:|---:|---:|---:|---:|
| Disabled | IoU | 36.04 | 76.0 | 84.4 | 63.8 | 27 | 972 | 8,125 |
| Disabled | NWD | 36.04 | 76.1 | 84.9 | 64.1 | 21 | 1,030 | 8,027 |
| Enabled | IoU | 29.09 | 76.3 | 83.8 | 63.2 | 48 | 1,292 | 7,663 |
| **Enabled** | **NWD (AeroTrack)** | **29.09** | **76.5** | **85.1** | **63.9** | **35** | **1,386** | **7,493** |

The original detector, without an exit head, needs 28.24 GFLOPs per frame.

### Latency and energy (NWD, mean of 20 runs, ± standard deviation between runs)

| Platform | Detector | Pipeline latency (ms) | High-exit sequences (ms) | End-to-end (ms) | Energy (mJ/frame) |
|:---|:---|---:|---:|---:|---:|
| RTX 5050 Laptop | Original | 5.90 ± 0.33 | 5.76 | 13.7 | 340.0 |
| | Exit disabled | 6.74 ± 0.20 | 6.54 | 14.2 | 374.6 |
| | AeroTrack | 5.84 ± 0.25 | 4.83 | 13.1 | 326.4 |
| Jetson Nano | Original | 154.8 ± 3.8 | 154.0 | 203.1 | 1038.2 |
| | Exit disabled | 175.2 ± 3.6 | 174.3 | 223.8 | 1172.2 |
| | AeroTrack | 144.5 ± 3.2 | 117.1 | 192.6 | 968.0 |
| Jetson AGX Thor | Original | 4.58 ± 0.05 | 4.60 | 13.0 | 546.6 |
| | Exit disabled | 4.92 ± 0.05 | 4.95 | 13.4 | 579.8 |
| | AeroTrack | 4.71 ± 0.05 | 4.24 | 13.2 | 558.8 |

High-exit: the 13 sequences where more than 34.5% of the frames exit early.
The energy on the Nano comes from 20 further runs. Power is the total board
input on the Jetson boards and the GPU board on the workstation, so energy
values are not comparable between these two groups.

> The IoU rows of `benchmarks*/per_run_metrics.csv` use a matching threshold of
> 0.80 (80.6% IDF1), not 0.97 as in the table above (84.4%).

### Early-Exit Layer Comparison (Table II, UAVSwarm, NWD `thresh=0.97`)

Logs archived under `results/revision_rtx5050/table2_strides/` (`table2_summary.csv`, `table2_summary.json`, `ablation_csvs/`).

| Exit Layer | Exit Rate (%) | Exited / Total | MOTA (%) | IDF1 (%) | HOTA (%) | DetA (%) | AssA (%) | IDS | FP | FN | AP50 (%) |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`dark3` (stride 8, TRT ref.)** | **30.76** | **1,770 / 5,754** | **76.51** | **85.05** | **63.94** | **58.07** | **71.58** | **35** | **1,386** | **7,493** | **87.77** |
| `dark4` (stride 16) | 83.79 | 4,821 / 5,754 | 16.91 | 28.65 | 21.97 | 13.20 | 36.97 | 35 | 214 | 31,283 | 22.99 |
| `dark5` (stride 32) | 97.97 | 5,637 / 5,754 | 3.93 | 7.72 | 11.20 | 3.10 | 40.47 | 1 | 47 | 36,408 | 5.84 |

---

## Repository Layout

```text
AeroTrack/
├── aerotrack/              # Core library (models, tracker, evaluators, utils)
├── exps/                   # Experiment definitions
├── tools/                  # Train/eval/demo/data conversion scripts
├── notebooks/              # Training notebooks used for the paper
├── results/                # Results of the paper (see results/README.md)
├── weights/                # Checkpoints (Git LFS)
├── licenses/               # Third-party license texts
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
cd AeroTrack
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
dataset/UAVSwarm/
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

The weights of the paper were trained with the two notebooks:

1. `notebooks/detector_training.ipynb`: detector without the exit head, from
   scratch, 50 epochs with Mosaic and MixUp, then 18 epochs without them.
2. `notebooks/exit_head_training.ipynb`: exit head only, 30 epochs, with the
   weights of the rest of the network frozen.

`tools/train.py` trains the detector with a similar schedule (50 + 15 epochs by
default). It was not used for the paper:

```bash
python tools/train.py -f exps/aerotrack_proposed.py -d 1 -b 8 --epochs 65
```

To resume, add `--resume -c /path/to/checkpoint.pth.tar`.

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

### All configurations at once

`run_evaluation.sh` needs TensorRT engines (see Steps 1 and 2 below) and the dataset name:

```bash
TAG=$(python -c "from aerotrack.utils.platform import get_engine_tag as t; print(t())")
ENGINES="--trt_early engines/$TAG/early_stage_fp16.trt --trt_deep engines/$TAG/deep_stage_fp16.trt"
./run_evaluation.sh uavswarm $ENGINES
./run_evaluation.sh dut $ENGINES       # all 20 DUT Anti-UAV sequences
```

The DUT Anti-UAV data is converted to the MOT layout of UAVSwarm by
`tools/format_dut_dataset.py`. The paper uses all 20 sequences
(`--num-sequences 20`). To reproduce Table IV, use `tools/eval_dut_full20.py` (Step 3).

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
sudo jetson_clocks          # run again after every reboot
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
- `results/<tag>/benchmarks/ablation_csvs/<config>/` (`early_exit_stats.csv`, `mot_evaluation_metrics.csv`, `per_frame_latency_log.csv`, `val_log.txt` for the median-latency repeat of each configuration)
- `results/<tag>/dut_full20/ablation_csvs/<config>/` (`early_exit_stats.csv`, `mot_evaluation_metrics.csv`, `val_log.txt` plus `dut_full20_summary.json`)
- `results/<tag>/*.csv` (`pareto_sweep.csv`, `rule_ablation.csv`, `distance_comparison.csv`, `tracker_comparison_table3.csv`, `nwd_c_sensitivity.csv`, `fp_breakdown.csv`, `standalone_coco_ap.csv`, and `revision_analysis_summary.json`).

### What is measured differently per platform

- **Power/energy** (`aerotrack/utils/energy.py`): Embedded ARM64 boards use `tegrastats` (`POM_5V_IN` on legacy JetPack 4, `VIN` on Thor, and `VDD_IN` or similar on other JetPack 6+/7+ boards); discrete GPUs use `nvidia-smi power.draw`. Numbers from different rails are not directly comparable, so report them separately.
- **Throttling**: clocks, temperature and throttle flags are logged into `mot_evaluation_metrics.csv` (`Throttling_Detected`, `Throttle_Reasons`). Verify the edge board's power supply (e.g., barrel jack vs. USB) before trusting results.
- **Early-exit count** can differ by a few frames between platforms because FP16 kernels differ; report it per platform.
- **Closed loop:** the Isaac Sim and ROS 2 code is not in this repository. Only its metrics and plots are (`results/revision_rtx5050/`).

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

See [`CITATION.cff`](CITATION.cff).

```bibtex
@misc{aerotrack2026,
  title  = {AeroTrack: Adaptive-Compute Visual Tracking for Counter-UAV Swarm Sensing},
  author = {Bnina, Ayoub and Jerad, Chadlia},
  year   = {2026},
  note   = {Under review}
}
```

---

## License

The AeroTrack code and results are under the [MIT License](LICENSE).
Third-party components keep their own licenses, including GPL-3.0 for the SORT
and DeepSORT baselines: see [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md).

The datasets are not included:

- [UAVSwarm](https://github.com/UAVSwarm/UAVSwarm-dataset): the repository states no license.
- [DUT Anti-UAV](https://github.com/wangdongdut/DUT-Anti-UAV): the repository uses the Apache License 2.0.

## Acknowledgements

This code builds on [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) and
[ByteTrack](https://github.com/ifzhang/ByteTrack).
