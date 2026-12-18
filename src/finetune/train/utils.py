"""Model loading, deterministic pocket scoring and within-lipid statistics."""
import logging

import numpy as np
import torch

from finetune.common import correlations, load_tensors, use_shared_model
from finetune.train.loss import ranking_loss


def load_model(path, device, *, pretrained=False):
    use_shared_model()
    from model import build_genshin

    model = build_genshin(0, logging, device)
    state = load_tensors(path)
    if pretrained:
        missing, extra = model.load_state_dict(state, strict=False)
        expected = {k for k in model.state_dict()
                    if k.startswith(("score_readout_mlp.", "legacy_readout_mlp."))}
        if extra or set(missing) != expected:
            raise ValueError(f"Unexpected pretraining keys: missing={missing}, extra={extra}")
    else:
        model.load_state_dict(state, strict=True)
    # Disable backbone dropout and running-stat updates in both passes.
    model.eval().requires_grad_(False)
    if pretrained:
        model.score_readout_mlp.requires_grad_(True)
    return model


def predict_batches(model, dataset, lipid, protein, batch_size, device):
    for batch in dataset.batches(lipid, protein, batch_size):
        scores = model(batch.to(device)).reshape(-1)
        if scores.numel() != batch.num_graphs:
            raise RuntimeError(f"Expected one score per pocket for {lipid}/{protein}")
        yield scores


def pocket_scores(model, dataset, lipid, protein, batch_size, device):
    return torch.cat(list(predict_batches(model, dataset, lipid, protein, batch_size, device)))


@torch.no_grad()
def validate(model, dataset, lipid, eps, settings, device):
    values, scores = [], []
    for protein, abundance in dataset.targets[lipid].items():
        predicted = pocket_scores(model, dataset, lipid, protein, settings["micro_batch_size"], device)
        values.append(abundance)
        scores.append(predicted.max().item())
    values = np.asarray(values)
    detected = values > eps
    result = correlations(values[detected], np.asarray(scores)[detected])
    # The diagnostic loss includes the background. Keep its comparisons fixed.
    if (~detected).any():
        loss, _ = ranking_loss(torch.tensor(scores), torch.from_numpy(values), eps, settings,
                               torch.Generator().manual_seed(settings["seed"]))
        result["loss"] = loss.item()
    return result
