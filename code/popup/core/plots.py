"""Figures for the validation results. Each function returns a matplotlib figure;
saving, logging and closing it is up to the caller."""
import numpy as np
from matplotlib import pyplot as plt
from sklearn.metrics import precision_score, recall_score, f1_score


def reliability_diagram(accuracies, confidences, bins):
    """Per-bin accuracy (bars) against mean confidence (line), from expected_calibration_error."""
    bin_centers = 0.5 * (bins[:-1] + bins[1:])

    fig = plt.figure(figsize=(10, 6))
    ax = fig.add_subplot(111)
    ax.bar(bin_centers, accuracies, width=0.1, edgecolor="black", alpha=0.7, label="Accuracy")
    ax.plot(bin_centers, confidences, marker="o", linestyle="-", color="red", label="Confidence")
    ax.set_xlabel("Confidence")
    ax.set_ylabel("Accuracy")
    ax.grid(True)
    fig.tight_layout()
    ax.set_aspect("equal")
    return fig


def threshold_sweep(probs, labels, thresholds=np.linspace(0.1, 0.9, 20)):
    """Precision, recall and F1 as the decision threshold moves."""
    probs, labels = probs.numpy(), labels.numpy()
    precision, recall, f1 = [], [], []
    for t in thresholds:
        preds = (probs >= t).astype(int)
        precision.append(precision_score(labels, preds, zero_division=0))
        recall.append(recall_score(labels, preds, zero_division=0))
        f1.append(f1_score(labels, preds, zero_division=0))

    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111)
    ax.plot(thresholds, precision, label="Precision")
    ax.plot(thresholds, recall, label="Recall")
    ax.plot(thresholds, f1, label="F1 Score")
    ax.set_xlabel("Threshold")
    ax.set_ylabel("Score")
    ax.set_title("Threshold Sweep for Classification")
    ax.grid(True)
    ax.legend()
    fig.tight_layout()
    return fig


# (metric key, panel title, colour)
_PER_OBJECT_PANELS = [
    ("accuracy", "Accuracy", "skyblue"),
    ("precision", "Precision", "lightgreen"),
    ("recall", "Recall", "lightcoral"),
    ("f1", "F1-Score", "gold"),
    ("ece", "ECE", "purple"),
    ("pos_ratio", "Positive Ratio", "orange"),
]


def per_object_bars(per_object):
    """One bar chart per metric, objects on the x axis; `per_object` from per_object_metrics."""
    names = list(per_object)
    fig, axes = plt.subplots(2, 3, figsize=(26, 12))
    fig.suptitle("Per-Object Performance Metrics", fontsize=16, fontweight="bold")

    for ax, (key, title, colour) in zip(axes.flat, _PER_OBJECT_PANELS):
        values = [per_object[n][key] for n in names]
        ax.bar(names, values, color=colour, alpha=0.7)
        ax.set_title(f"{title} by Object")
        ax.set_ylabel(title)
        ax.tick_params(axis="x", rotation=60)
        # ECE is small, so its axis follows the data; the others are fractions in [0, 1]
        ax.set_ylim(0, max(values) * 1.1 if key == "ece" else 1)
        ax.grid(True, alpha=0.3)

    fig.tight_layout()
    return fig
