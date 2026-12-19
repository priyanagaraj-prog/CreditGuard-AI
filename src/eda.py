"""Exploratory data analysis: numeric summary (JSON), insights and figures.

The JSON summary is what the dashboard reads, so the dashboard works even on
machines that do not have the 150 MB CSV (e.g. Streamlit Community Cloud).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

from src import config  # noqa: E402
from src.data_loader import ValidationReport, load_dataset  # noqa: E402
from src.utils import save_json, utc_now_iso  # noqa: E402

CAUSAL_NOTE = ("V1-V28 are anonymised PCA components. Everything above is a statistical "
               "association observed in this dataset; it does not explain WHY fraud occurs.")


def _cohens_d(a: pd.Series, b: pd.Series) -> float:
    pooled = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
    return float((b.mean() - a.mean()) / pooled) if pooled else 0.0


def compute_eda_summary(df: pd.DataFrame, report: ValidationReport) -> dict:
    cols = config.EXPECTED_COLUMNS
    target = config.TARGET_COLUMN
    legit, fraud = df[df[target] == 0], df[df[target] == 1]
    n_fraud = len(fraud)

    describe = df[cols].describe().T[["count", "mean", "std", "min", "25%", "50%", "75%", "max"]]

    # Amount histogram on a log1p scale (amounts are extremely skewed).
    log_amount = np.log1p(df[config.AMOUNT_COLUMN].clip(lower=0))
    edges = np.linspace(0, max(log_amount.max(), 1e-9), 41)
    amount_hist = {
        "scale": "log1p", "edges": edges.tolist(),
        "legit": np.histogram(np.log1p(legit[config.AMOUNT_COLUMN].clip(lower=0)), bins=edges)[0].tolist(),
        "fraud": np.histogram(np.log1p(fraud[config.AMOUNT_COLUMN].clip(lower=0)), bins=edges)[0].tolist(),
    }

    # Hourly counts since the start of the recording window.
    hours = (df[config.TIME_COLUMN] // 3600).astype(int)
    n_hours = int(hours.max()) + 1 if len(hours) else 0
    hour_idx = np.arange(n_hours)
    time_hourly = {
        "hour": hour_idx.tolist(),
        "legit": np.bincount(hours[df[target] == 0], minlength=n_hours).tolist(),
        "fraud": np.bincount(hours[df[target] == 1], minlength=n_hours).tolist(),
    }

    corr = df[cols].corr()
    feature_stats = {}
    for c in config.PCA_COLUMNS + [config.AMOUNT_COLUMN, config.TIME_COLUMN]:
        feature_stats[c] = {
            "legit_mean": float(legit[c].mean()), "fraud_mean": float(fraud[c].mean()),
            "legit_median": float(legit[c].median()), "fraud_median": float(fraud[c].median()),
            "legit_std": float(legit[c].std()), "fraud_std": float(fraud[c].std()),
            "cohens_d": _cohens_d(legit[c], fraud[c]) if n_fraud > 1 else 0.0,
            "corr_with_class": float(corr.loc[c, target]) if n_fraud else 0.0,
        }
    top = sorted(({"feature": c, **{k: feature_stats[c][k] for k in ("cohens_d", "corr_with_class")}}
                  for c in config.PCA_COLUMNS + [config.AMOUNT_COLUMN]),
                 key=lambda d: -abs(d["cohens_d"]))[:10]

    summary = {
        "generated_at": utc_now_iso(),
        "n_rows": report.n_rows, "n_columns": report.n_columns,
        "dtypes": {c: str(t) for c, t in df.dtypes.items()},
        "missing_per_column": {c: int(v) for c, v in df.isna().sum().items()},
        "missing_total": report.missing_values,
        "duplicates": report.duplicate_rows,
        "invalid_values": report.invalid_values,
        "class_counts": {str(k): v for k, v in report.class_counts.items()},
        "fraud_percentage": report.fraud_percentage,
        "imbalance_ratio": (len(legit) / n_fraud) if n_fraud else None,
        "validation_warnings": report.warnings,
        "describe": describe.round(6).to_dict(orient="index"),
        "amount_hist": amount_hist, "time_hourly": time_hourly,
        "correlation": {"columns": cols, "matrix": corr.round(3).values.tolist()},
        "feature_stats": feature_stats, "top_features_by_effect": top,
    }
    summary["insights"] = generate_insights(df, summary)
    return summary


def generate_insights(df: pd.DataFrame, s: dict) -> list[str]:
    """Plain-language observations computed from the data (no hardcoded numbers)."""
    target, amt = config.TARGET_COLUMN, config.AMOUNT_COLUMN
    n, nf = s["n_rows"], s["class_counts"].get("1", 0)
    out = []
    if nf:
        out.append(f"Severe imbalance: {nf:,} of {n:,} transactions ({s['fraud_percentage']:.3f}%) are fraud, "
                   f"roughly 1 in {s['imbalance_ratio'] + 1:,.0f}. A model that always predicts 'legitimate' "
                   f"would reach {1 - nf / n:.2%} accuracy while detecting no fraud, so accuracy is misleading.")
    if s["duplicates"]:
        out.append(f"{s['duplicates']:,} exact duplicate rows exist; they are removed before splitting "
                   "so identical rows cannot leak between train and test.")
    if s["missing_total"] == 0:
        out.append("No missing values were found in the feature or target columns.")
    if nf:
        fa, la = df.loc[df[target] == 1, amt], df.loc[df[target] == 0, amt]
        out.append(f"Median amount: fraud {fa.median():,.2f} vs legitimate {la.median():,.2f}; "
                   f"mean: fraud {fa.mean():,.2f} vs legitimate {la.mean():,.2f}. "
                   f"Amount alone separates the classes poorly (Cohen's d = {s['feature_stats'][amt]['cohens_d']:.2f}).")
        t3 = s["top_features_by_effect"][:3]
        out.append("Features with the largest standardised difference between fraud and legitimate: "
                   + ", ".join(f"{d['feature']} (d={d['cohens_d']:+.2f})" for d in t3) + ".")
        th = s["time_hourly"]
        tot = np.array(th["legit"]) + np.array(th["fraud"])
        ok = tot >= max(200, 0.005 * n)
        if ok.any():
            rate = np.where(ok, np.array(th["fraud"]) / np.maximum(tot, 1), np.nan)
            hi, lo = int(np.nanargmax(rate)), int(np.nanargmin(rate))
            out.append(f"Fraud rate varies by hour of the recording window: highest in hour {hi} "
                       f"({100 * rate[hi]:.2f}%), lowest in hour {lo} ({100 * rate[lo]:.2f}%). Hours with few "
                       "transactions are excluded; small counts make this noisy.")
    out.append(CAUSAL_NOTE)
    return out


# ------------------------------------------------------------- figures
def save_eda_figures(df: pd.DataFrame, summary: dict, out_dir: Path) -> list[Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    target, amt = config.TARGET_COLUMN, config.AMOUNT_COLUMN
    saved: list[Path] = []

    def _save(fig, name):
        p = out_dir / name
        fig.tight_layout()
        fig.savefig(p, dpi=150)
        plt.close(fig)
        saved.append(p)

    counts = df[target].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.bar(["Legitimate", "Fraud"], counts.reindex([0, 1], fill_value=0).values, color=["#3B82F6", "#F43F5E"])
    ax.set_yscale("log")
    ax.set(ylabel="Transactions (log scale)", title=f"Class distribution - fraud = {summary['fraud_percentage']:.3f}%")
    _save(fig, "class_distribution.png")

    fig, ax = plt.subplots(figsize=(7, 4))
    for cls, color, label in ((0, "#3B82F6", "Legitimate"), (1, "#F43F5E", "Fraud")):
        vals = np.log1p(df.loc[df[target] == cls, amt].clip(lower=0))
        if len(vals):
            ax.hist(vals, bins=50, density=True, alpha=0.55, color=color, label=label)
    ax.set(xlabel="log(1 + Amount)", ylabel="Density", title="Transaction amount by class")
    ax.legend()
    _save(fig, "amount_distribution.png")

    th = summary["time_hourly"]
    fig, ax = plt.subplots(2, 1, figsize=(8, 5.5), sharex=True)
    ax[0].bar(th["hour"], th["legit"], color="#3B82F6")
    ax[0].set(ylabel="Legitimate", title="Transactions per hour since start")
    ax[1].bar(th["hour"], th["fraud"], color="#F43F5E")
    ax[1].set(ylabel="Fraud", xlabel="Hours since first transaction")
    _save(fig, "time_distribution.png")

    cols = summary["correlation"]["columns"]
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(pd.DataFrame(summary["correlation"]["matrix"], index=cols, columns=cols),
                cmap="coolwarm", center=0, ax=ax, xticklabels=True, yticklabels=True)
    ax.set_title("Feature correlation heatmap")
    _save(fig, "correlation_heatmap.png")

    top = [d["feature"] for d in summary["top_features_by_effect"] if d["feature"] != amt][:6]
    if top and (df[target] == 1).sum() > 1:
        sample = pd.concat([df[df[target] == 1], df[df[target] == 0].sample(min(20000, int((df[target] == 0).sum())), random_state=config.RANDOM_SEED)])
        fig, axes = plt.subplots(2, 3, figsize=(11, 6))
        for ax, f in zip(axes.ravel(), top):
            sns.kdeplot(data=sample, x=f, hue=target, common_norm=False, fill=True,
                        palette={0: "#3B82F6", 1: "#F43F5E"}, ax=ax, legend=False)
            ax.set_title(f)
        fig.suptitle("Top discriminating features (fraud = red)")
        _save(fig, "top_feature_distributions.png")
    return saved


def write_eda_report(summary: dict, path: Path) -> None:
    lines = ["# CreditGuard AI - Exploratory Data Analysis", f"_Generated {summary['generated_at']}_", "",
             "## Dataset overview",
             f"- Rows: {summary['n_rows']:,} | Columns: {summary['n_columns']}",
             f"- Class counts: {summary['class_counts']} | Fraud: {summary['fraud_percentage']:.4f}%",
             f"- Missing values: {summary['missing_total']:,} | Duplicate rows: {summary['duplicates']:,}", "",
             "## Key observations"]
    lines += [f"- {i}" for i in summary["insights"]]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(lines), encoding="utf-8")


def run_eda(dataset_path: Path | str | None = None, make_figures: bool = True, log=print) -> dict:
    df, report = load_dataset(dataset_path)
    log(report.summary())
    summary = compute_eda_summary(df, report)
    save_json(config.artifact_path("eda_summary.json"), summary)
    write_eda_report(summary, config.REPORTS_DIR / "eda_report.md")
    if make_figures:
        files = save_eda_figures(df, summary, config.REPORTS_DIR / "figures")
        log(f"Saved {len(files)} figures to {config.REPORTS_DIR / 'figures'}")
    log("EDA summary written to " + str(config.artifact_path("eda_summary.json")))
    return summary
