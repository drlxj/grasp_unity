"""Run a model over a data loader and score it.

Shared by training (validation after every epoch, see Trainer.validate) and by
eval_ckpt.py, so both report exactly the same numbers.
"""
from collections import defaultdict

import torch
import tqdm

from . import metrics, plots
from .losses import compute_loss


@torch.no_grad()
def run_inference(model, loader, device, loss_weights=None, pos_weight=1.5):
    """Probabilities for every sample in `loader`, in loader order.

    Returns a dict with 1-D CPU tensors "probs" and "labels", the lists "objects" and
    "trial_ids", and "losses": loss terms averaged over batches (empty without loss_weights).
    """
    model.eval()
    probs, labels, objects, trial_ids = [], [], [], []
    losses = defaultdict(float)

    bar = tqdm.tqdm(loader, total=len(loader), ncols=80, leave=False)
    for batch in bar:
        inputs = model.get_inputs(batch, device)
        batch_logits = model(inputs)["obj_logit"]
        batch_probs = torch.sigmoid(batch_logits)
        batch_labels = batch["label"].to(device)

        if loss_weights is not None:
            _, batch_losses = compute_loss(model, batch_logits, batch_labels, loss_weights, pos_weight=pos_weight)
            bar.set_description("Loss: {:.3f}".format(batch_losses["total"]))
            for k, v in batch_losses.items():
                losses[k] += v

        probs.append(batch_probs)
        labels.append(batch_labels)
        objects.extend(batch["object"])
        trial_ids.extend(batch["trial_id"])

    return {
        "probs": torch.cat(probs).cpu().flatten(),
        "labels": torch.cat(labels).cpu().flatten(),
        "objects": objects,
        "trial_ids": trial_ids,
        "losses": {k: v / len(loader) for k, v in losses.items()},
    }


def evaluate(model, loader, device, loss_weights=None, pos_weight=1.5):
    """All validation numbers and figures for `model` on `loader`.

    Returns (log, figures):
      log      {"VAL_<loss term>", "VAL_<metric>", "VAL_ece", "trial_top1", "trial_top3"}
      figures  {"ece_histogram", "threshold_plot", "per_object_metrics"}: matplotlib figures
               the caller has to close
    """
    out = run_inference(model, loader, device, loss_weights=loss_weights, pos_weight=pos_weight)
    probs, labels = out["probs"], out["labels"]

    log = {f"VAL_{k}": v for k, v in out["losses"].items()}
    for k, v in metrics.classification_metrics(labels, probs).items():
        log[f"VAL_{k}"] = v

    ece, accuracies, confidences, bins = metrics.expected_calibration_error(probs, labels)
    log["VAL_ece"] = ece
    log["trial_top1"], log["trial_top3"] = metrics.trial_ranking_accuracy(probs, out["objects"], out["trial_ids"])

    figures = {
        "ece_histogram": plots.reliability_diagram(accuracies, confidences, bins),
        "threshold_plot": plots.threshold_sweep(probs, labels),
        "per_object_metrics": plots.per_object_bars(
            metrics.per_object_metrics(probs, labels, out["objects"])
        ),
    }
    return log, figures
