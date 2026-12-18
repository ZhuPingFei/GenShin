"""Protein-level buffers. A protein always contributes all of its pockets."""
from finetune.common import TRAIN


def ranking_buffers(targets, settings, eps, rng):
    lipids = list(TRAIN)
    rng.shuffle(lipids)
    min_pos, min_neg = settings["min_pos"], settings["min_neg"]
    for lipid in lipids:
        labels = targets[lipid]
        pos = [p for p, value in labels.items() if value > eps]
        neg = [p for p, value in labels.items() if value <= eps]
        if len(pos) < min_pos or len(neg) < min_neg:
            raise ValueError(f"{lipid}: {len(pos)} detected, {len(neg)} undetected. "
                             f"Need at least {min_pos} and {min_neg} per update.")
        # Accumulate all detections first so every truly adjacent pair is
        # represented and the listwise target sums over the entire lipid.
        # Finish the buffer with a fresh sample from the full background.
        yield lipid, pos + rng.sample(neg, min_neg)
