# Third-party components

The MIT License of AeroTrack does not cover the files below. They keep the license of their source.

| Files | Source | License |
|:---|:---|:---|
| `aerotrack/core`, `data`, `evaluators`, `exp`, `layers`, `models`, `utils` (files with a Megvii header) | [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) | [Apache-2.0](licenses/YOLOX-Apache-2.0.txt) |
| Files with a Facebook header (`core/launch.py`, `utils/dist.py`, `layers/`) | [detectron2](https://github.com/facebookresearch/detectron2), through YOLOX | [Apache-2.0](licenses/detectron2-Apache-2.0.txt) |
| `aerotrack/tracker` (ByteTrack files), `aerotrack/tracking_utils`, `third_party/ByteTrack` | [ByteTrack](https://github.com/ifzhang/ByteTrack) | [MIT](licenses/ByteTrack-MIT.txt) |
| `aerotrack/tracker/sort_tracker/sort.py` | [SORT](https://github.com/abewley/sort) | [GPL-3.0-or-later](licenses/GPL-3.0.txt) |
| `aerotrack/tracker/deepsort_tracker/` | [DeepSORT](https://github.com/nwojke/deep_sort), through ByteTrack | [GPL-3.0](licenses/GPL-3.0.txt) |
| `aerotrack/tracker/motdt_tracker/` | [MOTDT](https://github.com/longcw/MOTDT), through ByteTrack | [MIT](licenses/MOTDT-MIT.txt) |

Some of these files were modified for AeroTrack. SORT and DeepSORT are used only as baselines.
