"""Ranking objective on one lipid-specific buffer of protein scores."""
import torch
from torch.nn import functional as F


def ranking_loss(scores, abundance, eps, cfg, generator):
    pos = torch.where(abundance > eps)[0]
    neg = torch.where(abundance <= eps)[0]
    if not len(pos) or not len(neg):
        raise ValueError("Both detected and undetected proteins are required")
    pos = pos[abundance[pos].argsort(descending=True)]
    detected, values = scores[pos], abundance[pos]

    # Sample without replacement within each positive's comparison set.
    count = min(cfg["max_neg_per_pos"], len(neg))
    keys = torch.rand((len(pos), len(neg)), generator=generator)
    sampled = neg[keys.topk(count, dim=1).indices]
    du = F.softplus(scores[sampled] - detected[:, None]).mean()
    ordered = values[:-1] > values[1:]
    dd = (F.softplus(detected[1:] - detected[:-1])[ordered].mean()
          if ordered.any() else scores.new_zeros(()))
    target = values / values.sum()
    listwise = -(target * F.log_softmax(detected, dim=0)).sum()
    log_prob = F.log_softmax(scores, dim=0)
    entropy = (log_prob.exp() * log_prob).sum()
    loss = du + dd + cfg["list_weight"] * listwise + cfg["entropy_weight"] * entropy
    return loss, dict(du=du.item(), dd=dd.item(), listwise=listwise.item(), entropy=entropy.item())


def aggregate(pocket_scores, alpha):
    return torch.logsumexp(pocket_scores * alpha, dim=0) / alpha


def backward_pockets(scores, protein_score, gradient, alpha):
    # d LSE / d pocket = exp(alpha * (pocket - LSE)). Pass 1 supplied the
    # normalizer, so even a multi-pocket protein needs only one graph batch.
    weights = torch.exp(alpha * (scores.detach() - protein_score))
    scores.backward(weights * gradient)
