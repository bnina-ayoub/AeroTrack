# Results of the revised paper

| Paper | File |
|:---|:---|
| Table I | `revision_rtx5050/distance_comparison.csv` (rows with `thresh=0.97`) |
| Table III, SORT and OC-SORT | `revision_rtx5050/tracker_comparison_table3.csv` |
| Table III, DeepSORT | `revision_rtx5050/deepsort_table3_summary.json` |
| Table III, ByteTrack | `revision_rtx5050/distance_comparison.csv` |
| Table IV | `revision_rtx5050/dut_full20/dut_full20_summary.json` |
| Table V, workstation | `revision_rtx5050/benchmarks/` |
| Table V, Nano latency | `revision_nano_20rep_no_pow/benchmarks/` |
| Table V, Nano energy | `revision_nano_20rep_pow/benchmarks_v2/` |
| Table V, Thor | `revision_thor_energy/benchmarks/` |
| Figs. 2 to 4 | `revision_rtx5050/fig*.png` |
| Closed-loop metrics | `revision_rtx5050/isaac_step_response_metrics.json` |
| Table S1 | `revision_*/revision_analysis_summary.json` (`sensitivity_by_density`, `sensitivity_by_scale`) |
| Table S2 | `revision_rtx5050/rule_ablation.csv` |
| Table S3 | `revision_rtx5050/pareto_sweep.csv` |
| Table S4 | `revision_rtx5050/standalone_coco_ap.csv`, `revision_analysis_summary.json` (`inter_head_consistency`) |
| Table S5 | `revision_rtx5050/nwd_c_sensitivity.csv` |
| Table S6 | `revision_rtx5050/distance_comparison.csv` (rows with `thresh=0.97`) |

## Folders

- `revision_rtx5050/`: workstation, all experiments.
- `revision_nano_20rep_no_pow/`: Jetson Nano, 20 runs without power logging, and all accuracy experiments. The clock state was not logged.
- `revision_nano_20rep_pow/`: Jetson Nano, 20 further runs with power, temperature, and clocks. Runs 11 to 20 used `jetson_clocks`; runs 1 to 10 did not. `*_10rep.*` files cover runs 1 to 10 only. `bench_*/` keeps the metrics of each run, including the peak power.
- `revision_thor/`: Jetson AGX Thor, accuracy experiments. Its `benchmarks/` folder is an earlier run that the paper does not use.
- `revision_thor_energy/`: Jetson AGX Thor, 20 runs of Table V with the total board power (`VIN`). `background/` holds the power at rest between runs, and `summary.txt` the energy.
- `jetson_nano_v1/`: Jetson Nano results of the first version of the paper.

In `benchmarks*/`, the IoU rows use a matching threshold of 0.80; Tables I, III, and S6 use 0.97.
The timed frames exclude the first 20 frames of each sequence and the last frame of each run (5,033 frames).
