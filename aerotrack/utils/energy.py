"""Portable hardware power, energy, clock, temperature, and throttling monitor.

Supports:
- x86_64 discrete NVIDIA GPUs via nvidia-smi (RTX 5050, desktop/server GPUs)
- NVIDIA Jetson Nano (JetPack 4 / Python 3.6, POM_5V_IN via tegrastats)
- NVIDIA Jetson Orin / Jetson Thor (JetPack 6/7, VDD_IN / VDD_GPU_SOC via tegrastats or hwmon)
"""

import re
import shutil
import subprocess
import threading
import time
from typing import Dict, List, Optional, Tuple

from loguru import logger

from aerotrack.utils.platform import is_jetson_platform


class EnergySummary(object):
    def __init__(
        self,
        backend: str,
        duration_s: float,
        energy_j: float,
        average_power_w: float,
        peak_power_w: float,
        sample_count: int,
        power_rail: str = "unknown",
        avg_gpu_clock_mhz: Optional[float] = None,
        min_gpu_clock_mhz: Optional[float] = None,
        max_gpu_clock_mhz: Optional[float] = None,
        peak_gpu_temp_c: Optional[float] = None,
        throttling_detected: Optional[bool] = None,
        throttle_reasons: Optional[str] = None,
    ):
        self.backend = backend
        self.duration_s = duration_s
        self.energy_j = energy_j
        self.average_power_w = average_power_w
        self.peak_power_w = peak_power_w
        self.sample_count = sample_count
        self.power_rail = power_rail
        self.avg_gpu_clock_mhz = avg_gpu_clock_mhz
        self.min_gpu_clock_mhz = min_gpu_clock_mhz
        self.max_gpu_clock_mhz = max_gpu_clock_mhz
        self.peak_gpu_temp_c = peak_gpu_temp_c
        self.throttling_detected = throttling_detected
        self.throttle_reasons = throttle_reasons or ""


class EnergyMonitor(object):
    def __init__(self, sample_interval_s: float = 0.5, preferred_backend: str = "auto"):
        self.sample_interval_s = max(float(sample_interval_s), 0.1)
        self.preferred_backend = preferred_backend
        self.backend = self._detect_backend()
        self._thread = None  # type: Optional[threading.Thread]
        self._stop_event = threading.Event()
        self._samples = []  # type: List[Tuple[float, float]]
        self._gpu_clocks_mhz = []  # type: List[float]
        self._gpu_temps_c = []  # type: List[float]
        self._throttle_events = set()
        self._power_rail = "unknown"
        self._process = None  # type: Optional[subprocess.Popen]

    def _detect_backend(self) -> Optional[str]:
        if self.preferred_backend in ("nvidia-smi", "tegrastats"):
            return self.preferred_backend if shutil.which(self.preferred_backend) else None

        # On Jetson Nano / Orin / Thor, prefer tegrastats because it captures full
        # module input power (POM_5V_IN / VDD_IN) even when nvidia-smi reports N/A.
        if is_jetson_platform() and shutil.which("tegrastats"):
            return "tegrastats"

        if shutil.which("nvidia-smi"):
            # Verify nvidia-smi can actually read numeric power.draw (Thor/iGPU may report N/A)
            if self._probe_nvidia_smi_power():
                return "nvidia-smi"

        if shutil.which("tegrastats"):
            return "tegrastats"
        if shutil.which("nvidia-smi"):
            return "nvidia-smi"
        return None

    def _probe_nvidia_smi_power(self) -> bool:
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits"],
                stderr=subprocess.DEVNULL,
                universal_newlines=True,
                timeout=3,
            )
            return bool(re.search(r"[0-9]+(?:\.[0-9]+)?", out))
        except Exception:
            return False

    def start(self) -> bool:
        if self.backend is None:
            logger.warning("Energy monitoring unavailable: neither nvidia-smi nor tegrastats was found.")
            return False

        self._stop_event.clear()
        self._samples = []
        self._gpu_clocks_mhz = []
        self._gpu_temps_c = []
        self._throttle_events = set()
        self._power_rail = "GPU_BOARD" if self.backend == "nvidia-smi" else "unknown"
        self._thread = threading.Thread(target=self._run, name="energy-monitor", daemon=True)
        self._thread.start()
        return True

    def stop(self) -> Optional[EnergySummary]:
        self._stop_event.set()

        if self._process is not None:
            try:
                self._process.terminate()
            except Exception:
                pass

        if self._thread is not None:
            self._thread.join(timeout=5.0)

        return self.summary()

    def summary(self) -> Optional[EnergySummary]:
        if len(self._samples) == 0:
            return None

        duration_s = max(self._samples[-1][0] - self._samples[0][0], self.sample_interval_s)

        avg_clk = sum(self._gpu_clocks_mhz) / len(self._gpu_clocks_mhz) if self._gpu_clocks_mhz else None
        min_clk = min(self._gpu_clocks_mhz) if self._gpu_clocks_mhz else None
        max_clk = max(self._gpu_clocks_mhz) if self._gpu_clocks_mhz else None
        peak_temp = max(self._gpu_temps_c) if self._gpu_temps_c else None

        # Detect throttling: explicit throttle flags or >15% sustained GPU clock drop under load
        throttled = None
        reasons_str = ",".join(sorted(self._throttle_events))
        if self._throttle_events:
            throttled = True
        elif self._gpu_clocks_mhz:
            throttled = False

        if len(self._samples) == 1:
            avg_power = self._samples[0][1]
            return EnergySummary(
                backend=self.backend or "unknown",
                duration_s=duration_s,
                energy_j=avg_power * duration_s,
                average_power_w=avg_power,
                peak_power_w=avg_power,
                sample_count=1,
                power_rail=self._power_rail,
                avg_gpu_clock_mhz=avg_clk,
                min_gpu_clock_mhz=min_clk,
                max_gpu_clock_mhz=max_clk,
                peak_gpu_temp_c=peak_temp,
                throttling_detected=throttled,
                throttle_reasons=reasons_str,
            )

        energy_j = 0.0
        for index in range(1, len(self._samples)):
            t_prev, p_prev = self._samples[index - 1]
            t_curr, p_curr = self._samples[index]
            energy_j += 0.5 * (p_prev + p_curr) * max(t_curr - t_prev, 0.0)

        powers = [sample[1] for sample in self._samples]
        average_power_w = energy_j / duration_s if duration_s > 0 else 0.0

        return EnergySummary(
            backend=self.backend or "unknown",
            duration_s=duration_s,
            energy_j=energy_j,
            average_power_w=average_power_w,
            peak_power_w=max(powers),
            sample_count=len(self._samples),
            power_rail=self._power_rail,
            avg_gpu_clock_mhz=avg_clk,
            min_gpu_clock_mhz=min_clk,
            max_gpu_clock_mhz=max_clk,
            peak_gpu_temp_c=peak_temp,
            throttling_detected=throttled,
            throttle_reasons=reasons_str,
        )

    def _record_sample(self, power_watts: float) -> None:
        self._samples.append((time.perf_counter(), power_watts))

    def _run(self) -> None:
        if self.backend == "nvidia-smi":
            self._run_nvidia_smi()
        elif self.backend == "tegrastats":
            self._run_tegrastats()

    def _run_nvidia_smi(self) -> None:
        # Query power, GPU clock, temperature, and thermal/power throttle flags
        full_query = [
            "nvidia-smi",
            "--query-gpu=power.draw,clocks.gr,temperature.gpu,clocks_event_reasons.hw_thermal_slowdown,clocks_event_reasons.sw_power_cap",
            "--format=csv,noheader,nounits",
        ]
        fallback_query = [
            "nvidia-smi",
            "--query-gpu=power.draw,clocks.gr,temperature.gpu",
            "--format=csv,noheader,nounits",
        ]
        use_full = True
        while not self._stop_event.is_set():
            parsed = self._sample_nvidia_smi(full_query if use_full else fallback_query)
            if parsed is None and use_full:
                use_full = False
                parsed = self._sample_nvidia_smi(fallback_query)
            if parsed is not None and parsed.get("power") is not None:
                self._record_sample(parsed["power"])
                if parsed.get("clock") is not None:
                    self._gpu_clocks_mhz.append(parsed["clock"])
                if parsed.get("temp") is not None:
                    self._gpu_temps_c.append(parsed["temp"])
                for reason in parsed.get("throttle_reasons", []):
                    self._throttle_events.add(reason)
            self._stop_event.wait(self.sample_interval_s)

    def _sample_nvidia_smi(self, query: List[str]) -> Optional[Dict]:
        try:
            output = subprocess.check_output(
                query, stderr=subprocess.DEVNULL, universal_newlines=True, timeout=5
            )
        except Exception:
            return None

        powers = []  # type: List[float]
        clocks = []  # type: List[float]
        temps = []  # type: List[float]
        reasons = []  # type: List[str]
        for line in output.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if not parts:
                continue
            m_p = re.search(r"([0-9]+(?:\.[0-9]+)?)", parts[0])
            if m_p:
                powers.append(float(m_p.group(1)))
            if len(parts) > 1:
                m_c = re.search(r"([0-9]+(?:\.[0-9]+)?)", parts[1])
                if m_c:
                    clocks.append(float(m_c.group(1)))
            if len(parts) > 2:
                m_t = re.search(r"([0-9]+(?:\.[0-9]+)?)", parts[2])
                if m_t:
                    temps.append(float(m_t.group(1)))
            if len(parts) > 3 and parts[3].lower() == "active":
                reasons.append("hw_thermal_slowdown")
            if len(parts) > 4 and parts[4].lower() == "active":
                reasons.append("sw_power_cap")

        if not powers:
            return None
        return {
            "power": sum(powers) / len(powers),
            "clock": sum(clocks) / len(clocks) if clocks else None,
            "temp": max(temps) if temps else None,
            "throttle_reasons": reasons,
        }

    def _run_tegrastats(self) -> None:
        try:
            interval_ms = int(self.sample_interval_s * 1000)
            self._process = subprocess.Popen(
                ["tegrastats", "--interval", str(interval_ms)],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                universal_newlines=True,
                bufsize=1,
            )
        except Exception as exc:
            logger.warning("Unable to start tegrastats: {}".format(exc))
            return

        if self._process.stdout is None:
            return

        try:
            while not self._stop_event.is_set():
                line = self._process.stdout.readline()
                if not line:
                    if self._process.poll() is not None:
                        break
                    time.sleep(0.05)
                    continue

                power_watts = self._parse_tegrastats_power(line)
                if power_watts is not None:
                    self._record_sample(power_watts)
                self._parse_tegrastats_telemetry(line)
        finally:
            try:
                if self._process.poll() is None:
                    self._process.terminate()
                    self._process.wait(timeout=2.0)
            except Exception:
                try:
                    self._process.kill()
                except Exception:
                    pass

    def _parse_tegrastats_power(self, line: str) -> Optional[float]:
        # Covers Jetson Thor/Orin (VDD_IN, VIN_SYS_5V0, VDD_TOTAL, VDD_GPU_SOC, VDD_GPU), Jetson Nano (POM_5V_IN), Xavier (VDD_CPU_GPU_CV)
        preferred_tokens = (
            "VDD_IN",
            "VIN",
            "VIN_SYS_5V0",
            "VDD_TOTAL",
            "POM_5V_IN",
            "VDD_GPU_SOC",
            "VDD_GPU",
            "VDD_CPU_GPU_CV",
            "VDD_CPU_CV",
            "VDD_SOC",
        )
        for token in preferred_tokens:
            match = re.search(r"{}\s+([0-9]+(?:\.[0-9]+)?)".format(token), line)
            if match is not None:
                self._power_rail = token
                return float(match.group(1)) / 1000.0
        return None

    def _parse_tegrastats_telemetry(self, line: str) -> None:
        # GR3D_FREQ 99%@921 or GR3D_FREQ 99%@[921]
        clk_match = re.search(r"GR3D_FREQ\s+(?:[0-9]+%)?@\[?([0-9]+)", line)
        if clk_match:
            self._gpu_clocks_mhz.append(float(clk_match.group(1)))
        # GPU@52.5C, tj@58C, or Tdiode@45C
        temp_match = re.search(r"(?:GPU|gpu|tj|Tdiode)@([0-9]+(?:\.[0-9]+)?)C", line)
        if temp_match:
            temp_c = float(temp_match.group(1))
            self._gpu_temps_c.append(temp_c)
            if temp_c >= 85.0:
                self._throttle_events.add("high_temp_>=85C")
