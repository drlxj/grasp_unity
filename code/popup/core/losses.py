import torch
import torch.nn as nn


class GraspLoss:
    """Weighted sum of the terms listed in a scenario's [loss_weights].

    obj_logit: BCE on the logits, positives weighted by `pos_weight`
    regular:   sum of squared parameters (L2)
    """

    def __init__(self, loss_weights, pos_weight=1.5):
        self.loss_weights = loss_weights
        self.bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight))

    def __call__(self, model, logits, labels):
        """Returns the loss to backpropagate and a {term: value} dict for logging."""
        loss = 0
        log = {}
        for key, weight in self.loss_weights.items():
            if key == "obj_logit":
                term = self.bce(logits.squeeze(), labels.float())
            elif key == "regular":
                term = sum(torch.sum(torch.square(param)) for param in model.parameters())
            else:
                raise NotImplementedError(f"No implementation for {key} loss.")

            term = term.mean()
            loss += weight * term
            log[key] = term.detach().cpu().item()

        log["total"] = loss.detach().cpu().item()
        return loss, log
