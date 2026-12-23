import torch
import torch.nn.functional as F


def compute_loss(model, logits, labels, loss_weights, pos_weight=1.5):
    """Weighted sum of the loss terms listed in `loss_weights`.

    obj_logit: BCE with logits, positives weighted by `pos_weight`
    regular:   sum of squared parameters (L2)

    Returns (loss_tensor, {term: value, ..., "total": value}).
    """
    loss = 0
    log = {}
    pos_weight_tensor = torch.tensor(pos_weight, device=logits.device, dtype=logits.dtype)
    for key, weight in loss_weights.items():
        if key == "obj_logit":
            term = F.binary_cross_entropy_with_logits(
                logits.squeeze(), labels.float(), pos_weight=pos_weight_tensor
            )
        elif key == "regular":
            term = sum(torch.sum(torch.square(param)) for param in model.parameters())
        else:
            raise NotImplementedError(f"No implementation for {key} loss.")

        term = term.mean()
        loss += weight * term
        log[key] = term.detach().cpu().item()

    log["total"] = loss.detach().cpu().item()
    return loss, log
