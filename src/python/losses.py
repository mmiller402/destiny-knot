"""
Losses for the Destiny Knot networks (see MODELS.md).

Every policy-style loss is "-log of the probability of the observed set": a fully observed
choice is a set of one, a partly observed one is every option consistent with what was seen.
Rows with nothing usable have weight 0. All losses are averaged over the rows that count.
"""

import torch
from torch.nn import functional as F

from models import NEG


def _weighted_mean(values: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return (values * weight).sum() / weight.sum().clamp(min=1.0)


def set_nll(logits: torch.Tensor, label_set: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """-log P(label set) for masked logits [..., N], label_set [..., N] (bool), weight [...]."""
    log_probs = logits.log_softmax(dim=-1)
    picked = log_probs.masked_fill(~label_set, NEG).logsumexp(dim=-1)
    return _weighted_mean(-picked, weight)


def set_accuracy(logits: torch.Tensor, label_set: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Share of fully observed labels (a set of one) that are the top-scoring option."""
    single = (label_set.sum(-1) == 1).float() * weight
    hit = label_set.gather(-1, logits.argmax(-1, keepdim=True)).squeeze(-1).float()
    return _weighted_mean(hit, single)


def team_preview_losses(out: dict, b: dict) -> dict[str, torch.Tensor]:
    """Leads in order (slot a then b), back as an unordered pair (a pair with one unknown member
    sums over every possible partner), for both players; plus the win-probability loss."""
    losses = {"tp_value": F.binary_cross_entropy_with_logits(out["value"], b["won"])}
    for prefix in ("", "opp_"):
        leads, back = b[f"{prefix}tp_leads"], b[f"{prefix}tp_back"]
        rows = torch.arange(leads.shape[0], device=leads.device)
        leads_known = (leads >= 0).all(-1).float()
        a, bb = leads[:, 0].clamp(min=0), leads[:, 1].clamp(min=0)
        log_a = out[f"{prefix}lead_a"].log_softmax(-1)[rows, a]
        log_b = out[f"{prefix}lead_b"][rows, a].log_softmax(-1)[rows, bb]
        losses[f"{prefix}tp_leads"] = _weighted_mean(-(log_a + log_b), leads_known)

        # log P(first = x, second = y), then unordered: P(x, y) + P(y, x)
        joint = out[f"{prefix}back_1"].log_softmax(-1).unsqueeze(-1) + out[f"{prefix}back_2"].log_softmax(-1)
        pair = torch.logaddexp(joint, joint.transpose(1, 2))
        x, y = back[:, 0].clamp(min=0), back[:, 1].clamp(min=0)
        both = (back >= 0).all(-1)
        one = (back[:, 0] >= 0) & (back[:, 1] < 0)
        log_both = pair[rows, x, y]
        log_one = pair[rows, x].logsumexp(-1)
        log_p = torch.where(both, log_both, log_one)
        weight = ((both | one) & (leads_known == 1)).float()
        losses[f"{prefix}tp_back"] = _weighted_mean(-log_p, weight)
    return losses


def battle_losses(out: dict, b: dict) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Returns (losses, metrics) for a battle batch."""
    losses = {
        "policy": set_nll(out["policy"], b["label_set"], b["label_weight"]),
        "opp_policy": set_nll(out["opp_policy"], b["opp_label_set"], b["opp_label_weight"]),
        "value": F.binary_cross_entropy_with_logits(out["value"], b["won"]),
        "belief": _weighted_mean(
            F.binary_cross_entropy_with_logits(out["belief"], b["belief_target"], reduction="none"), b["belief_weight"]
        ),
    }
    with torch.no_grad():
        metrics = {
            "policy_acc": set_accuracy(out["policy"], b["label_set"], b["label_weight"]),
            "opp_policy_acc": set_accuracy(out["opp_policy"], b["opp_label_set"], b["opp_label_weight"]),
            "value_acc": ((out["value"] > 0).float() == b["won"]).float().mean(),
        }
    return losses, metrics


def total(losses: dict[str, torch.Tensor], weights: dict[str, float] | None = None) -> torch.Tensor:
    """Weighted sum of loss components (weight 1 unless given)."""
    weights = weights or {}
    return sum(weights.get(name, 1.0) * value for name, value in losses.items())
