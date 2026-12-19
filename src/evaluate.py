"""Metrics, threshold tuning, curves, figures and the generated model report."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import (average_precision_score, classification_report,  # noqa: E402
                             confusion_matrix, precision_recall_curve, roc_auc_score,
                             roc_curve)

from src import config  # noqa: E402

CONFUSION_EXPLANATIONS = {
    "True Positive (TP)": "A fraudulent transaction correctly identified as fraud.",
    "True Negative (TN)": "A legitimate transaction correctly identified as legitimate.",
    "False Positive (FP)": "A legitimate transaction wrongly flagged as fraud - an annoyed "
                           "customer, a blocked purchase and manual-review cost.",
    "False Negative (FN)": "A fraudulent transaction wrongly accepted as legitimate - direct "
                           "financial loss, so usually the costlier error in fraud detection.",
}


def best_threshold(y_true, proba, beta: float = config.THRESHOLD_BETA) -> tuple[float, float]:
    """Return (threshold, best F-beta) maximising F-beta on the given data.

    Intended to be called on VALIDATION data only. Ties resolve to the highest
    threshold (fewer false positives for the same score).
    """
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    p, r = precision[:-1], recall[:-1]
    denom = (beta ** 2) * p + r
    f = np.divide((1 + beta ** 2) * p * r, denom, out=np.zeros_like(denom), where=denom > 0)
    best = float(f.max())
    idx = np.flatnonzero(np.isclose(f, best))[-1]
    return float(thresholds[idx]), best


def compute_metrics(y_true, proba, threshold: float) -> dict:
    y_true = np.asarray(y_true).astype(int)
    proba = np.asarray(proba, dtype=float)
    y_pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    tn, fp, fn, tp = int(tn), int(fp), int(fn), int(tp)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    single_class = len(np.unique(y_true)) < 2
    return {
        "threshold": float(threshold),
        "accuracy": (tp + tn) / len(y_true),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": None if single_class else float(roc_auc_score(y_true, proba)),
        "auprc": None if single_class else float(average_precision_score(y_true, proba)),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "n": int(len(y_true)),
        "n_fraud": int(y_true.sum()),
        "prevalence": float(y_true.mean()),
    }


def classification_report_text(y_true, proba, threshold: float) -> str:
    y_pred = (np.asarray(proba) >= threshold).astype(int)
    return classification_report(y_true, y_pred, labels=[0, 1],
                                 target_names=["Legitimate", "Fraud"], zero_division=0)


def _downsample(*arrays, max_points: int = 400):
    n = len(arrays[0])
    if n <= max_points:
        return arrays
    idx = np.unique(np.linspace(0, n - 1, max_points).astype(int))
    return tuple(a[idx] for a in arrays)


def curve_points(y_true, proba, max_points: int = 400) -> dict:
    """ROC and precision-recall points (downsampled) for plotting in the dashboard."""
    fpr, tpr, _ = roc_curve(y_true, proba)
    precision, recall, _ = precision_recall_curve(y_true, proba)
    fpr, tpr = _downsample(fpr, tpr, max_points=max_points)
    recall, precision = _downsample(recall, precision, max_points=max_points)
    r = lambda a: np.round(a, 5).tolist()  # noqa: E731
    return {"roc": {"fpr": r(fpr), "tpr": r(tpr)},
            "pr": {"recall": r(recall), "precision": r(precision)},
            "prevalence": float(np.mean(y_true))}


# ------------------------------------------------------------- figures
def save_evaluation_figures(results: dict, out_dir: Path) -> list[Path]:
    """Static PNGs for reports. ``results[name] = {y_true, proba, metrics, label}``."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = []
    names = list(results)

    # ROC + PR curves
    for kind in ("roc", "pr"):
        fig, ax = plt.subplots(figsize=(7, 5.5))
        for n in names:
            y, p = results[n]["y_true"], results[n]["proba"]
            if kind == "roc":
                fpr, tpr, _ = roc_curve(y, p)
                ax.plot(fpr, tpr, label=f"{results[n]['label']} (AUC={results[n]['metrics']['roc_auc']:.3f})")
            else:
                pr, rc, _ = precision_recall_curve(y, p)
                ax.plot(rc, pr, label=f"{results[n]['label']} (AP={results[n]['metrics']['auprc']:.3f})")
        if kind == "roc":
            ax.plot([0, 1], [0, 1], "k--", lw=0.8)
            ax.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curves (test set)")
        else:
            prev = float(np.mean(results[names[0]]["y_true"]))
            ax.axhline(prev, color="k", ls="--", lw=0.8, label=f"No-skill (prevalence {prev:.4f})")
            ax.set(xlabel="Recall", ylabel="Precision", title="Precision-Recall curves (test set)")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        path = out_dir / f"{kind}_curves.png"
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)
        saved.append(path)

    # Confusion matrices
    fig, axes = plt.subplots(1, len(names), figsize=(3.4 * len(names), 3.4), squeeze=False)
    for ax, n in zip(axes[0], names):
        cm = results[n]["metrics"]["confusion_matrix"]
        mat = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
        ax.imshow(mat, cmap="Blues")
        for (i, j), v in np.ndenumerate(mat):
            ax.text(j, i, f"{v:,}", ha="center", va="center",
                    color="white" if v > mat.max() / 2 else "black")
        ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Legit", "Fraud"],
               yticklabels=["Legit", "Fraud"], xlabel="Predicted", ylabel="Actual")
        ax.set_title(results[n]["label"], fontsize=9)
    fig.tight_layout()
    path = out_dir / "confusion_matrices.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    saved.append(path)

    # Metric bars
    metrics = ["precision", "recall", "f1", "auprc", "roc_auc"]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    width = 0.8 / len(names)
    for k, n in enumerate(names):
        vals = [results[n]["metrics"][m] or 0 for m in metrics]
        ax.bar(np.arange(len(metrics)) + k * width, vals, width, label=results[n]["label"])
    ax.set_xticks(np.arange(len(metrics)) + 0.4 - width / 2)
    ax.set_xticklabels(["Precision", "Recall", "F1", "AUPRC", "ROC-AUC"])
    ax.set(ylim=(0, 1.05), title="Test-set metrics by model")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    path = out_dir / "metric_comparison.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    saved.append(path)
    return saved


# -------------------------------------------------------------- report
def _md_table(df: pd.DataFrame, floatfmt: str = "{:.4f}") -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, row in df.iterrows():
        cells = []
        for v in row:
            if isinstance(v, (float, np.floating)):
                cells.append("-" if np.isnan(v) else floatfmt.format(v))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_model_report(path: Path, metrics: dict, comparison: pd.DataFrame,
                       strategy_table: pd.DataFrame) -> None:
    """Write reports/model_report.md using ONLY numbers from this training run."""
    final = metrics["final"]
    t = final["test"]
    cm = t["confusion_matrix"]
    lines = [
        "# CreditGuard AI - Model Report",
        f"_Generated automatically at {metrics['generated_at']} from the training run. "
        "Every number below was computed by the code; none is hand-written._",
        "",
        "## Selected model",
        f"**{final['display_name']}** with imbalance strategy **{final['strategy_label']}**, "
        f"decision threshold **{final['threshold']:.4f}** (tuned on validation data).",
        "",
        metrics["selection_rationale"],
        "",
        "## Final test-set performance (untouched until final evaluation)",
        f"- Test transactions: {t['n']:,} (fraud: {t['n_fraud']:,}, prevalence {100 * t['prevalence']:.3f}%)",
        f"- Precision {t['precision']:.4f} | Recall {t['recall']:.4f} | F1 {t['f1']:.4f}",
        f"- AUPRC {t['auprc']:.4f} | ROC-AUC {t['roc_auc']:.4f} | Accuracy {t['accuracy']:.4f}",
        f"- Confusion matrix: TN={cm['tn']:,}, FP={cm['fp']:,}, FN={cm['fn']:,}, TP={cm['tp']:,}",
        f"- For comparison, a model that always answers 'legitimate' would score "
        f"{metrics['naive_baseline']['accuracy_always_legit']:.4f} accuracy with 0.0 recall - "
        "which is why accuracy alone never decides the winner here.",
        "",
        "### What the confusion-matrix cells mean",
    ]
    lines += [f"- **{k}**: {v}" for k, v in CONFUSION_EXPLANATIONS.items()]
    lines += ["", "## All tuned models (test set, thresholds tuned on validation)",
              _md_table(comparison), "",
              "## Imbalance-strategy comparison (validation AUPRC, default parameters)",
              _md_table(strategy_table), ""]
    rob = metrics.get("robustness_chronological")
    if rob and rob.get("status") == "ok":
        rt = rob["test"]
        lines += ["## Robustness: chronological split (train on past, test on future)",
                  f"- Same model/strategy retrained on the first 60% of time, threshold tuned on the next 20%, "
                  f"evaluated on the final 20% ({rt['n_fraud']} fraud cases).",
                  f"- Precision {rt['precision']:.4f} | Recall {rt['recall']:.4f} | F1 {rt['f1']:.4f} | "
                  f"AUPRC {rt['auprc']:.4f} | ROC-AUC {rt['roc_auc']:.4f}", ""]
    elif rob:
        lines += ["## Robustness: chronological split", f"Skipped: {rob.get('reason')}", ""]
    lines += ["## Caveats",
              "- Fraud is rare, so metrics rest on few positive cases and carry sampling noise; "
              "small differences between models may not be meaningful.",
              "- Probabilities from models trained with resampling or class weights are not calibrated.",
              "- This is an educational prototype on a public, anonymised dataset."]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(lines), encoding="utf-8")
