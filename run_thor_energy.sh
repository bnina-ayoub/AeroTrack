#!/usr/bin/env bash
set -euo pipefail
N="${1:-20}"
OUT="results/revision_thor_energy"
HERE="$(cd "$(dirname "$0")" && pwd)"
if [ -z "${PY:-}" ]; then
  for p in .venv/bin/python venv/bin/python "$(command -v python3)"; do [ -x "$p" ] && PY="$p" && break; done
fi
"$PY" -c "import torch, tensorrt; assert torch.cuda.is_available()" || { echo "Wrong Python: $PY. Set PY=/path/to/python"; exit 1; }
grep -q '"VIN",' aerotrack/utils/energy.py || { echo "thor_energy.patch is not applied."; exit 1; }
if ! { timeout 4 tegrastats --interval 500 || true; } | grep -qE '(^| )VIN [0-9]+mW'; then
  echo "tegrastats does not show the VIN rail. Send one full line of its output."; exit 1
fi
echo "Python: $PY - $N repetitions - output: $OUT"
mkdir -p "$OUT/background"
sed '/_iou", \[/s/^/#/' tools/benchmark_repeated.py > tools/benchmark_nwd_only.py
nvpmodel -q > "$OUT/power_mode.txt" 2>&1 || true
background() {
  [ -s "$OUT/background/bg_$1.log" ] && return 0
  sleep "${SETTLE:-30}"
  { date; who; ps -eo user,pid,pcpu,comm --sort=-pcpu | head -8; nvidia-smi || true; } > "$OUT/background/procs_$1.txt" 2>&1
  timeout "${IDLE:-60}" tegrastats --interval 500 > "$OUT/background/bg_$1.tmp" || true
  mv "$OUT/background/bg_$1.tmp" "$OUT/background/bg_$1.log"
}
background 0
for i in $(seq 1 "$N"); do
  "$PY" tools/benchmark_nwd_only.py --repeats "$i" --resume --out_dir "$OUT/benchmarks"
  background "$i"
done
"$PY" "$HERE/thor_energy_summary.py" "$OUT" | tee "$OUT/summary.txt"
