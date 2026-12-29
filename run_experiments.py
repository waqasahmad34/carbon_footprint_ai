"""Run the measured experiments.

    sudo -v && uv run run_experiments.py            full study
    sudo -v && uv run run_experiments.py --quick    short check that metering works
    uv run run_experiments.py --dry-run --quick     no power meter (code test only)
"""
import argparse
import csv
import json
import os
import platform
import random
import subprocess
import sys
import time
import tomllib
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))

from sklearn.metrics import accuracy_score, f1_score  # noqa: E402

from carbonfp import data, models  # noqa: E402
from carbonfp.power import PowerMeter  # noqa: E402

FIELDS = ["repetition", "seed", "model", "phase", "batch_size", "work_units", "seconds",
          "energy_j", "idle_w", "val_accuracy", "test_accuracy", "test_macro_f1", "started_at"]


def shell(*cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True).stdout.strip()
    except FileNotFoundError:
        return ""


def environment():
    """Record the hardware and software used, for the Methods section."""
    return {
        "started": datetime.now().astimezone().isoformat(timespec="seconds"),
        "chip": shell("sysctl", "-n", "machdep.cpu.brand_string") or platform.processor(),
        "cores": os.cpu_count(),
        "memory_bytes": shell("sysctl", "-n", "hw.memsize"),
        "os": platform.platform(),
        "power_source": shell("pmset", "-g", "batt"),
        "python": platform.python_version(),
        "packages": {p: version(p) for p in ["numpy", "scikit-learn", "torch"]},
    }


def measure(meter, work, min_seconds):
    """Repeat `work` until min_seconds pass. Returns (calls, seconds, joules)."""
    calls, start = 0, time.monotonic()
    while True:
        work()
        calls += 1
        end = time.monotonic()
        if end - start >= min_seconds:
            break
    return calls, end - start, meter.joules(start, end) if meter else ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="1 short repetition")
    ap.add_argument("--dry-run", action="store_true", help="skip power measurement")
    args = ap.parse_args()

    cfg = tomllib.loads((ROOT / "config.toml").read_text(encoding="utf-8"))
    exp = cfg["experiment"]
    if args.quick:
        exp.update(repetitions=1, min_phase_seconds=3, idle_seconds=5, cooldown_seconds=1)
        cfg["models"].update(cnn_epochs=1, logreg_max_iter=10, forest_trees=10)

    if not args.dry_run and platform.system() != "Darwin":
        raise SystemExit("Power measurement needs macOS. Use --dry-run elsewhere.")

    # Quick and dry runs go to their own folders so they never mix with real results.
    name = "results" + ("_dryrun" if args.dry_run else "_quick" if args.quick else "")
    out = ROOT / name
    out.mkdir(exist_ok=True)

    splits, report = data.load(ROOT / "data", exp["base_seed"])
    (out / "data_report.json").write_text(json.dumps(report, indent=2))
    (out / "environment.json").write_text(json.dumps(environment(), indent=2))
    (x_tr, y_tr), (x_val, y_val), (x_te, y_te) = (splits[k] for k in ("train", "val", "test"))

    if platform.system() == "Darwin":  # keep the Mac awake while this process runs
        subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])
    meter = None if args.dry_run else PowerMeter(exp["sample_interval_ms"])

    try:
        with open(out / "measurements.csv", "w", newline="") as fh:
            writer = csv.DictWriter(fh, FIELDS)
            writer.writeheader()
            for rep in range(1, exp["repetitions"] + 1):
                seed = exp["base_seed"] + rep - 1
                time.sleep(exp["cooldown_seconds"])
                _, secs, joules = measure(
                    meter, lambda: time.sleep(exp["idle_seconds"]), 0)
                idle_w = joules / secs if meter else ""

                order = models.available_models()
                random.Random(seed).shuffle(order)  # avoid a fixed thermal order
                for model_name in order:
                    model = models.build(model_name, cfg["models"], seed)
                    base = {"repetition": rep, "seed": seed, "model": model_name,
                            "idle_w": idle_w}

                    def record(**row):
                        row["started_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
                        writer.writerow(base | row)
                        fh.flush()
                        print(f"rep {rep}  {model_name:8s} {row['phase']:9s} "
                              f"{row['seconds']:.1f}s  {row['energy_j'] or 'no meter'}")

                    time.sleep(exp["cooldown_seconds"])
                    calls, secs, joules = measure(
                        meter, lambda: model.fit(x_tr, y_tr), exp["min_phase_seconds"])
                    pred = model.predict(x_te)
                    record(phase="training", work_units=calls, seconds=secs, energy_j=joules,
                           val_accuracy=accuracy_score(y_val, model.predict(x_val)),
                           test_accuracy=accuracy_score(y_te, pred),
                           test_macro_f1=f1_score(y_te, pred, average="macro"))

                    for size in exp["inference_batch_sizes"]:
                        # Cycle through the test set, one batch per call.
                        position = [0]

                        def one_batch():
                            i = position[0]
                            model.predict(x_te[i:i + size])
                            position[0] = (i + size) % len(x_te)

                        time.sleep(exp["cooldown_seconds"])
                        calls, secs, joules = measure(meter, one_batch, exp["min_phase_seconds"])
                        record(phase="inference", batch_size=size, work_units=calls * size,
                               seconds=secs, energy_j=joules)
    finally:
        if meter:
            with open(out / "power_trace.csv", "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["t_seconds", "cpu_w", "gpu_w", "ane_w", "total_w"])
                t0 = meter.samples[0].end
                for s in meter.samples:
                    w.writerow([round(s.end - t0, 3), s.cpu_w, s.gpu_w, s.ane_w, s.total_w])
            meter.close()
    print(f"Done. Results are in {out}")


if __name__ == "__main__":
    main()
