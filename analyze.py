"""Convert measured joules into kWh and CO2e, then build tables and figures.

    uv run analyze.py                 analyse results/
    uv run analyze.py results_quick   analyse another folder

Two values are reported for every phase:
  gross : all processor package energy during the phase
  net   : gross minus idle power x duration (energy caused by the workload)
"""
import sys
import tomllib
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy import stats

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).parent
J_PER_KWH = 3_600_000
LABELS = {"logreg": "Logistic regression", "forest": "Random forest",
          "cnn_cpu": "CNN (CPU)", "cnn_gpu": "CNN (GPU)"}
BASELINE = "logreg"


def summarise(values):
    """Mean, standard deviation and half width of the 95% confidence interval."""
    v = np.asarray(values, float)
    sd = v.std(ddof=1) if len(v) > 1 else np.nan
    half = stats.t.ppf(0.975, len(v) - 1) * sd / np.sqrt(len(v)) if len(v) > 1 else np.nan
    return pd.Series({"mean": v.mean(), "sd": sd, "ci95": half, "n": len(v)})


def per_unit(df, factor):
    """Add energy and emissions per training run or per 1,000 inferences."""
    net_j = (df.energy_j - df.idle_w * df.seconds).clip(lower=0)
    scale = np.where(df.phase == "training", 1.0, 1000.0) / df.work_units
    for kind, joules in {"gross": df.energy_j, "net": net_j}.items():
        df[f"{kind}_kwh"] = joules * scale / J_PER_KWH
        df[f"{kind}_gco2e"] = df[f"{kind}_kwh"] * factor * 1000
    df["seconds_per_unit"] = df.seconds * scale
    return df


def bar_figure(table, metric, title, ylabel, path):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar([LABELS[m] for m in table.index], table["mean"], yerr=table["ci95"].fillna(0),
           capsize=5, color="#2f6f8f")
    ax.set_yscale("log")  # models differ by orders of magnitude
    ax.set_title(title)
    ax.set_ylabel(ylabel + " (log scale)")
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def main():
    folder = ROOT / (sys.argv[1] if len(sys.argv) > 1 else "results")
    df = pd.read_csv(folder / "measurements.csv")
    if df.energy_j.isna().any():
        raise SystemExit("This folder has no power data (dry run). Nothing to analyse.")
    cfg = tomllib.loads((ROOT / "config.toml").read_text(encoding="utf-8"))
    factors = cfg["emission"]["factors"]
    factor = factors[cfg["emission"]["primary"]]
    df = per_unit(df, factor)
    df["phase_key"] = np.where(df.phase == "training", "training",
                               "inference_batch" + df.batch_size.fillna(0).astype(int).astype(str))
    out = folder / "analysis"
    out.mkdir(exist_ok=True)
    df.to_csv(out / "all_runs.csv", index=False)

    metrics = ["seconds_per_unit", "gross_kwh", "net_kwh", "gross_gco2e", "net_gco2e"]
    rows = []
    for (key, model), group in df.groupby(["phase_key", "model"]):
        base = df[(df.phase_key == key) & (df.model == BASELINE)]
        for metric in metrics:
            row = {"phase": key, "model": model, "metric": metric, **summarise(group[metric])}
            row["ratio_to_baseline"] = group[metric].mean() / base[metric].mean()
            # Welch's t test against the baseline (unequal variances).
            row["p_vs_baseline"] = (stats.ttest_ind(group[metric], base[metric], equal_var=False).pvalue
                                    if model != BASELINE and len(group) > 1 else np.nan)
            rows.append(row)
    summary = pd.DataFrame(rows)
    summary.to_csv(out / "summary.csv", index=False)

    accuracy = df[df.phase == "training"].groupby("model")[
        ["val_accuracy", "test_accuracy", "test_macro_f1"]].agg(["mean", "std"])
    accuracy.to_csv(out / "accuracy.csv")

    # Emissions under each emission factor (sensitivity analysis).
    energy = df.groupby(["phase_key", "model"]).gross_kwh.mean()
    pd.DataFrame({name: energy * value * 1000 for name, value in factors.items()}).to_csv(
        out / "sensitivity_gco2e.csv")

    # Number of inferences after which inference emissions equal one training run.
    g = df.groupby(["phase_key", "model"]).gross_gco2e.mean()
    breakeven = pd.DataFrame({k: g["training"] / g[k] * 1000
                              for k in g.index.get_level_values(0).unique() if k != "training"})
    breakeven.to_csv(out / "breakeven_inferences.csv")

    for key in df.phase_key.unique():
        t = summary[(summary.phase == key) & (summary.metric == "gross_gco2e")].set_index("model")
        unit = "g CO2e per training run" if key == "training" else "g CO2e per 1,000 inferences"
        bar_figure(t, "gross_gco2e", f"Carbon footprint: {key.replace('_', ' ')}", unit,
                   out / f"fig_carbon_{key}.png")

    train = df[df.phase == "training"].groupby("model")[["gross_gco2e", "test_accuracy"]].mean()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.scatter(train.gross_gco2e, train.test_accuracy, s=80, color="#2f6f8f")
    for model, r in train.iterrows():
        ax.annotate(LABELS[model], (r.gross_gco2e, r.test_accuracy),
                    xytext=(6, 4), textcoords="offset points")
    ax.set_xscale("log")
    ax.set_xlabel("g CO2e per training run (log scale)")
    ax.set_ylabel("Test accuracy")
    ax.set_title("Accuracy against training emissions")
    ax.margins(0.2)
    fig.tight_layout()
    fig.savefig(out / "fig_accuracy_vs_carbon.png", dpi=300)

    trace_file = folder / "power_trace.csv"
    if trace_file.exists():
        trace = pd.read_csv(trace_file)
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(trace.t_seconds / 60, trace.total_w, lw=0.7, color="#2f6f8f")
        ax.set_xlabel("Time (minutes)")
        ax.set_ylabel("Processor package power (W)")
        ax.set_title("Measured power during the experiment")
        fig.tight_layout()
        fig.savefig(out / "fig_power_trace.png", dpi=300)

    print(summary[summary.metric == "gross_gco2e"].to_string(index=False))
    print(f"\nTables and figures saved in {out}")


if __name__ == "__main__":
    main()
