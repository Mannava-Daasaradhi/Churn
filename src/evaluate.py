"""Evaluation metrics, threshold tuning and plots.

The deck's argument: accuracy is misleading under class imbalance, and a missed
churner costs far more than a false alarm. So recall on the churn class is the
primary metric and every model is also reported with PR-AUC, which (unlike
ROC-AUC) is sensitive to the minority class.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

METRIC_ORDER = [
    "recall", "precision", "f1", "roc_auc", "pr_auc", "accuracy", "brier",
]


def compute_metrics(y_true, y_prob, threshold: float = 0.5) -> dict:
    """All headline metrics at a given decision threshold."""
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_prob) if len(set(y_true)) > 1 else float("nan"),
        "pr_auc": average_precision_score(y_true, y_prob),
        "accuracy": (tp + tn) / max(len(y_true), 1),
        "brier": brier_score_loss(y_true, y_prob),
        "threshold": threshold,
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    }


def best_f1_threshold(y_true, y_prob) -> float:
    """Threshold maximising F1 on the *validation* split only."""
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros_like(denom), where=denom > 0)
    if len(thresholds) == 0:
        return 0.5
    return float(thresholds[int(np.argmax(f1[:-1]))])


def threshold_for_recall(y_true, y_prob, target_recall: float = 0.90) -> float:
    """Lowest threshold that still achieves ``target_recall`` on churners.

    Answers the retention team's actual question: "catch 90% of leavers - what
    does that cost me in false alarms?"
    """
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    ok = np.where(recall[:-1] >= target_recall)[0]
    if len(ok) == 0 or len(thresholds) == 0:
        return 0.0
    return float(thresholds[ok[-1]])


def metrics_table(results: dict[str, dict]) -> pd.DataFrame:
    """Tidy comparison table across model x feature-set runs."""
    rows = []
    for name, m in results.items():
        row = {"model": name}
        row.update({k: m[k] for k in METRIC_ORDER if k in m})
        row.update({k: m[k] for k in ("tp", "fp", "fn", "tn") if k in m})
        rows.append(row)
    df = pd.DataFrame(rows)
    return df.sort_values("recall", ascending=False).reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Plots
# --------------------------------------------------------------------------- #
def _mpl():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def plot_confusion(y_true, y_prob, threshold, title, out_path: Path) -> None:
    plt = _mpl()
    y_pred = (np.asarray(y_prob) >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    ax.imshow(cm, cmap="Blues")
    labels = ["Retained", "Churn risk"]
    ax.set_xticks([0, 1], labels)
    ax.set_yticks([0, 1], labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title, fontsize=10)
    total = cm.sum()
    for i in range(2):
        for j in range(2):
            pct = cm[i, j] / total * 100
            ax.text(
                j, i, f"{cm[i, j]}\n{pct:.1f}%", ha="center", va="center",
                color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=10,
            )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_curves(runs: dict[str, tuple], out_dir: Path, tag: str = "") -> None:
    """Overlay ROC and precision-recall curves for every run."""
    plt = _mpl()
    for kind in ("roc", "pr"):
        fig, ax = plt.subplots(figsize=(5.6, 4.6))
        for name, (y_true, y_prob) in runs.items():
            if kind == "roc":
                fpr, tpr, _ = roc_curve(y_true, y_prob)
                ax.plot(fpr, tpr, lw=1.8,
                        label=f"{name} (AUC={roc_auc_score(y_true, y_prob):.3f})")
            else:
                prec, rec, _ = precision_recall_curve(y_true, y_prob)
                ax.plot(rec, prec, lw=1.8,
                        label=f"{name} (AP={average_precision_score(y_true, y_prob):.3f})")
        if kind == "roc":
            ax.plot([0, 1], [0, 1], "k--", lw=0.8, label="chance")
            ax.set_xlabel("False positive rate")
            ax.set_ylabel("True positive rate")
            ax.set_title("ROC - churn risk")
        else:
            base = float(np.mean(list(runs.values())[0][0]))
            ax.axhline(base, ls="--", c="k", lw=0.8, label=f"chance={base:.2f}")
            ax.set_xlabel("Recall (churners caught)")
            ax.set_ylabel("Precision")
            ax.set_title("Precision-Recall - churn risk")
        ax.legend(fontsize=7, loc="lower left" if kind == "roc" else "upper right")
        ax.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(out_dir / f"{kind}_curves{tag}.png", dpi=150)
        plt.close(fig)


def plot_metric_comparison(table: pd.DataFrame, out_path: Path) -> None:
    """Grouped bar chart of recall / F1 / PR-AUC per run."""
    plt = _mpl()
    metrics = ["recall", "precision", "f1", "pr_auc"]
    tbl = table.set_index("model")[metrics]
    fig, ax = plt.subplots(figsize=(max(7.0, 1.5 * len(tbl)), 4.4))
    x = np.arange(len(tbl))
    width = 0.2
    for i, m in enumerate(metrics):
        ax.bar(x + (i - 1.5) * width, tbl[m], width, label=m)
    ax.set_xticks(x, [t.replace(" + ", "\n+ ") for t in tbl.index], fontsize=7.5)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("score")
    ax.set_title("Model x feature-set comparison (test set)")
    ax.legend(fontsize=8, ncol=4)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
