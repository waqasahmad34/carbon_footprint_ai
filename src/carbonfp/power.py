"""Power measurement on Apple Silicon using the built in `powermetrics` tool.

powermetrics reports average CPU, GPU and Neural Engine power for each sampling
interval. Energy of a phase is the sum of (power x time) over all samples that
overlap the phase. The values are Apple's on chip power estimates for the
processor package only: display, memory, storage and charger losses are excluded.
"""
import re
import subprocess
import threading
import time
from dataclasses import dataclass

ELAPSED = re.compile(r"\(([\d.]+)ms elapsed\)")
POWER = re.compile(r"^(CPU|GPU|ANE) Power:\s*(\d+)\s*mW")
COMBINED = re.compile(r"^Combined Power \(CPU \+ GPU \+ ANE\):\s*(\d+)\s*mW")


@dataclass
class Sample:
    end: float          # time.monotonic() when the sample was received
    seconds: float      # length of the sampling interval
    cpu_w: float
    gpu_w: float
    ane_w: float
    total_w: float


def parse_lines(lines, clock=time.monotonic):
    """Turn powermetrics text output into Sample objects (one per interval)."""
    seconds, parts = None, {}
    for line in lines:
        if m := ELAPSED.search(line):
            seconds, parts = float(m.group(1)) / 1000.0, {}
        elif m := POWER.match(line):
            parts[m.group(1)] = int(m.group(2)) / 1000.0
        elif (m := COMBINED.match(line)) and seconds:
            yield Sample(clock(), seconds, parts.get("CPU", 0.0), parts.get("GPU", 0.0),
                         parts.get("ANE", 0.0), int(m.group(1)) / 1000.0)


def energy_joules(samples, start, end):
    """Integrate total power over the window [start, end], weighting partial overlaps."""
    joules = covered = 0.0
    for s in samples:
        overlap = min(end, s.end) - max(start, s.end - s.seconds)
        if overlap > 0:
            joules += s.total_w * overlap
            covered += overlap
    if covered == 0:
        raise RuntimeError("No power samples cover this phase")
    # Scale up for any tiny gaps between consecutive samples.
    return joules * (end - start) / covered


class PowerMeter:
    """Runs powermetrics in the background and collects every sample."""

    def __init__(self, interval_ms=200):
        self.samples = []
        # Run `sudo -v` in the terminal first: -n means "never prompt for a password".
        # A separate process group lets sudo forward our stop signal to powermetrics.
        self._proc = subprocess.Popen(
            ["sudo", "-n", "powermetrics", "--samplers", "cpu_power,gpu_power",
             "-i", str(interval_ms), "-b", "1"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, process_group=0)
        self._log = []
        threading.Thread(target=self._read, daemon=True).start()
        deadline = time.time() + 15
        while not self.samples:
            if self._proc.poll() is not None or time.time() > deadline:
                raise SystemExit("powermetrics produced no data. Run `sudo -v` first.\n"
                                 + "".join(self._log[-10:]))
            time.sleep(0.2)

    def _read(self):
        def lines():
            for line in self._proc.stdout:
                self._log = self._log[-20:] + [line]
                yield line
        for sample in parse_lines(lines()):
            self.samples.append(sample)

    def joules(self, start, end):
        # Wait until a sample that ends after the phase has arrived.
        deadline = time.time() + 5
        while self.samples[-1].end < end and time.time() < deadline:
            time.sleep(0.05)
        return energy_joules(self.samples, start, end)

    def close(self):
        self._proc.terminate()
        self._proc.wait(timeout=10)
