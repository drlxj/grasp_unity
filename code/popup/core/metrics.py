"""Scores for the grasp classifier.

Plain functions: probabilities and labels go in, numbers come out. Nothing here
touches the model, the data loader or the disk.

probs and labels are 1-D CPU tensors, one entry per sample.
"""
from collections import defaultdict

import numpy as np
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score


def classification_metrics(labels, probs, threshold=0.5):
    """Accuracy, precision, recall, F1 at `threshold`, plus AUC and two confidence counts."""
    y_true = labels.numpy()
    y_prob = probs.numpy()
    y_pred = (y_prob >= threshold).astype(int)

    mask_pos = y_true == 1
    mask_neg = y_true == 0
    # share of positives the model is unsure about, and of negatives it accepts
    low_conf_pos = (y_prob[mask_pos] < 0.7).sum() / mask_pos.sum() if mask_pos.sum() > 0 else 0.0
    high_conf_neg = (y_prob[mask_neg] > 0.5).sum() / mask_neg.sum() if mask_neg.sum() > 0 else 0.0

    return {
        "Precision": precision_score(y_true, y_pred),
        "Recall": recall_score(y_true, y_pred),
        "F1-Score": f1_score(y_true, y_pred),
        "AUC-ROC": roc_auc_score(y_true, y_prob),
        "Low Confidence on Positives (<0.7)": low_conf_pos,
        "High Confidence on Negatives (>0.5)": high_conf_neg,
        "Accuracy": (y_true == y_pred).mean(),
    }


def expected_calibration_error(probs, labels, n_bins=10):
    """ECE over `n_bins` equal-width confidence bins.

    Returns (ece, accuracy per bin, mean confidence per bin, bin edges); empty bins get 0.
    A probability of exactly 1.0 falls in no bin.
    """
    bins = np.linspace(0, 1, n_bins + 1)

    ece = 0.0
    accuracies, confidences = [], []
    for bin_lower, bin_upper in zip(bins[:-1], bins[1:]):
        in_bin = (probs >= bin_lower) & (probs < bin_upper)
        prop_in_bin = in_bin.float().mean().item()

        if prop_in_bin > 0:
            accuracy_in_bin = labels[in_bin].float().mean().item()
            avg_confidence_in_bin = probs[in_bin].mean().item()
            ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin
            accuracies.append(accuracy_in_bin)
            confidences.append(avg_confidence_in_bin)
        else:
            accuracies.append(0)
            confidences.append(0)

    return ece, accuracies, confidences, bins


def per_object_metrics(probs, labels, objects, threshold=0.5):
    """{object name: {accuracy, precision, recall, f1, pos_ratio, ece}}, sorted by name."""
    names = np.array(objects)
    result = {}
    for name in sorted(set(objects)):
        idx = np.flatnonzero(names == name)
        obj_probs, obj_labels = probs[idx], labels[idx]
        y_true = obj_labels.numpy().astype(int)
        y_pred = (obj_probs.numpy() >= threshold).astype(int)
        result[name] = {
            "accuracy": (y_true == y_pred).mean(),
            "precision": precision_score(y_true, y_pred),
            "recall": recall_score(y_true, y_pred),
            "f1": f1_score(y_true, y_pred),
            "pos_ratio": y_true.sum() / len(idx),
            "ece": expected_calibration_error(obj_probs, obj_labels)[0],
        }
    return result


def trial_ranking_accuracy(probs, objects, trial_ids):
    """Top-1 / top-3 accuracy of picking a trial's target object.

    Samples are grouped by trial_id ("s1/apple_0"); within a group they are ranked by
    probability, and a sample is the target when its object name occurs in the trial_id.
    """
    groups = defaultdict(list)
    for prob, obj, trial_id in zip(probs.tolist(), objects, trial_ids):
        groups[trial_id].append((prob, obj in trial_id))

    top1_correct, top3_correct = 0, 0
    for entries in groups.values():
        entries.sort(key=lambda e: e[0], reverse=True)
        top1_correct += entries[0][1]
        top3_correct += any(is_target for _, is_target in entries[:3])

    n = len(groups)
    top1 = top1_correct / n if n > 0 else 0.0
    top3 = top3_correct / n if n > 0 else 0.0
    print(f"[Trial Ranking Eval] Top-1: {top1:.2%}, Top-3: {top3:.2%}")
    return top1, top3
