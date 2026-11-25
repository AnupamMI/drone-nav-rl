"""Board power from ``tegrastats`` (Jetson Orin power rails).

``TegraStats`` runs ``tegrastats --interval <ms>`` in the background and parses
every line; ``mark(label)`` / ``window(label)`` give the mean rail power between two
marks. Rails on the AGX Orin: VDD_GPU_SOC (GPU + SoC), VDD_CPU_CV (CPU + CV
accelerators), VIN_SYS_5V0 (5 V system input). Each line reports
``<rail> <instant>mW/<average>mW``; the instantaneous value is used.
"""
from __future__ import annotations

import re
import subprocess
import threading
import time
from dataclasses import dataclass, field

RAIL_RE = re.compile(r"\b([A-Z][A-Z0-9_]+) (\d+)mW/(\d+)mW")
GR3D_RE = re.compile(r"GR3D_FREQ (\d+)%")
TEMP_RE = re.compile(r"\b(\w+)@(-?[\d.]+)C\b")


def parse_line(line: str) -> dict:
    """``{'rails_mw': {...}, 'gpu_util': int|None, 'temps_c': {...}}`` from one tegrastats line."""
    rails = {m.group(1): int(m.group(2)) for m in RAIL_RE.finditer(line)}
    g = GR3D_RE.search(line)
    temps = {m.group(1): float(m.group(2)) for m in TEMP_RE.finditer(line)}
    return {"rails_mw": rails, "gpu_util": int(g.group(1)) if g else None, "temps_c": temps}


def summarize(samples: list[dict]) -> dict:
    """Mean per rail (mW), their total, mean GPU utilisation and max temperature."""
    if not samples:
        return {"n": 0}
    rails = sorted({r for s in samples for r in s["rails_mw"]})
    mean = {r: sum(s["rails_mw"].get(r, 0) for s in samples) / len(samples) for r in rails}
    gpu = [s["gpu_util"] for s in samples if s["gpu_util"] is not None]
    temps = [max(s["temps_c"].values()) for s in samples if s["temps_c"]]
    return {"n": len(samples), "rails_mw": mean, "total_mw": sum(mean.values()),
            "gpu_util_mean": sum(gpu) / len(gpu) if gpu else None, "temp_max_c": max(temps) if temps else None}


@dataclass
class TegraStats:
    interval_ms: int = 100
    samples: list = field(default_factory=list)   # (t, parsed)
    marks: dict = field(default_factory=dict)      # label -> (t_start, t_end)

    def __enter__(self):
        self.proc = subprocess.Popen(["tegrastats", "--interval", str(self.interval_ms)],
                                     stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1)
        self._t = threading.Thread(target=self._read, daemon=True)
        self._t.start()
        time.sleep(2 * self.interval_ms / 1000)
        return self

    def _read(self):
        for line in self.proc.stdout:
            self.samples.append((time.perf_counter(), parse_line(line)))

    def __exit__(self, *exc):
        self.proc.terminate()
        try:
            self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.proc.kill()

    def measure(self, label: str, fn, seconds: float) -> int:
        """Call ``fn()`` repeatedly for ``seconds`` while sampling; returns the call count."""
        t0, n = time.perf_counter(), 0
        while time.perf_counter() - t0 < seconds:
            fn()
            n += 1
        self.marks[label] = (t0, time.perf_counter())
        return n

    def idle(self, label: str, seconds: float) -> None:
        t0 = time.perf_counter()
        time.sleep(seconds)
        self.marks[label] = (t0, time.perf_counter())

    def window(self, label: str, settle_s: float = 1.0) -> dict:
        """Summary of samples inside a mark, skipping the first ``settle_s`` (ramp-up)."""
        a, b = self.marks[label]
        return summarize([s for t, s in self.samples if a + settle_s <= t <= b])
