"""Run a model over a data loader and score it.

Shared by training (validation after every epoch, see Trainer.validate) and by
eval_ckpt.py, so both report exactly the same numbers.
"""
from collections import defaultdict

import torch
import tqdm

from . import metrics, plots


@torch.no_grad()
def run_inference(model, loader, device, loss_fn=None):
    """Probabilities for every sample in `loader`, in loader order.

    Returns a dict with 1-D CPU tensors "probs" and "labels", the lists "objects" and
    "trial_ids", and "losses": loss_fn's terms averaged over batches (empty without loss_fn).
    """
    model.eval()
    probs, labels, objects, trial_ids = [], [], [], []
    losses = defaultdict(float)

    bar = tqdm.tqdm(loader, total=len(loader), ncols=80, leave=False)
    for batch in bar:
        inputs = model.get_inputs(batch, device)
        batch_probs = torch.sigmoid(model(inputs)["obj_logit"])
        batch_labels = batch["label"].to(device)

        if loss_fn is not None:
            # KNOWN BUG, kept so the numbers match the original code: loss_fn expects
            # logits, but gets probabilities, so the sigmoid is applied twice.
            _, batch_losses = loss_fn(model, batch_probs, batch_labels)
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


def evaluate(model, loader, device, loss_fn=None):
    """All validation numbers and figures for `model` on `loader`.

    Returns (log, figures):
      log      {"VAL_<loss term>", "VAL_<metric>", "VAL_ece", "trial_top1", "trial_top3"}
      figures  {"ece_histogram", "threshold_plot", "per_object_metrics"}: matplotlib figures
               the caller has to close
    """
    out = run_inference(model, loader, device, loss_fn)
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
