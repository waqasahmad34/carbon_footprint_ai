# Carbon Footprint of AI Model Training and Inference

Experimental study for topic 56. The code measures the energy used to train and run
three machine learning models on Fashion MNIST and converts it to carbon emissions
with the official Turkish grid emission factor.

| Model | Role |
|---|---|
| Logistic regression | Baseline |
| Random forest | Tree ensemble |
| Convolutional neural network (CPU, plus GPU if available) | Deep learning |

## Requirements

1. A Mac with Apple Silicon (power is read with the built in `powermetrics` tool)
2. An administrator password (`powermetrics` needs it)
3. [uv](https://docs.astral.sh/uv/) and an internet connection for the first run

## Step by step

Open Terminal in this folder.

**1. Install uv** (skip if installed)

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Then open a new Terminal window.

**2. Install Python and all packages**

```bash
uv sync
```

**3. Prepare the Mac.** Plug in the charger, close other apps (browsers, editors,
video, cloud sync), turn off Low Power Mode, and do not use the Mac during the run.

**4. Short check (a few minutes)**

```bash
sudo -v && uv run run_experiments.py --quick
```

Every line should end with a number (joules). If it does, continue.

**5. Full experiment** (5 repetitions, about 40 minutes or more, depending on the Mac)

```bash
sudo -v && uv run run_experiments.py
```

**6. Analysis**

```bash
uv run analyze.py
```

## Flow

```
config.toml          settings and emission factors
   │
run_experiments.py   download data > check and split > measure idle power
   │                 > train each model > run inference > save raw results
   ▼
results/             measurements.csv, power_trace.csv, environment.json, data_report.json
   │
analyze.py           joules > kWh > g CO2e > statistics > figures
   ▼
results/analysis/    tables (CSV) and figures (PNG)
```

## Files

| File | Purpose |
|---|---|
| `src/carbonfp/data.py` | Download, checksum, cleaning, leakage check, split |
| `src/carbonfp/models.py` | The three models |
| `src/carbonfp/power.py` | Power sampling and energy integration |
| `run_experiments.py` | Experiment protocol |
| `analyze.py` | Emissions, statistics and figures |

## Method and limits

1. **Functional units:** one training run, and 1,000 inferences (batch sizes 1 and 1,000).
2. **System boundary:** CPU, GPU and Neural Engine power of the Mac. Display, memory,
   storage, charger losses, cooling and hardware manufacturing are not included.
3. **Scopes:** electricity use is Scope 2. There is no Scope 1 source. Embodied
   emissions of the hardware (Scope 3) are excluded.
4. **Accuracy of the meter:** `powermetrics` values are Apple's own estimates, not
   readings from an external wall meter.
5. **Uncertainty:** five repetitions, reported as mean and 95% confidence interval.

## Troubleshooting

| Message | Fix |
|---|---|
| `powermetrics produced no data` | Run `sudo -v` in the same Terminal, then retry |
| `Checksum mismatch` | Delete the `data` folder and retry |
| Code test without power data | `uv run run_experiments.py --dry-run --quick` |
