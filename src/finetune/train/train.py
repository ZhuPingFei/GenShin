"""Fit the GenShin scoring head. Only lipid9 can influence checkpoint selection."""
import csv
from datetime import datetime
import json
import random
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch

from finetune.common import TRAIN, VALID, config, parser
from finetune.train.dataset import RankingDataset
from finetune.train.loss import aggregate, backward_pockets, ranking_loss
from finetune.train.sampler import ranking_buffers
from finetune.train.utils import load_model, pocket_scores, predict_batches, validate


def train_buffer(model, dataset, optimizer, lipid, proteins, alpha, cfg, eps, device, generator):
    size = cfg["micro_batch_size"]
    # Pass 1 retains just one scalar per protein on the host.
    with torch.no_grad():
        values = [aggregate(pocket_scores(model, dataset, lipid, p, size, device), alpha)
                  for p in proteins]
        scores = torch.stack(values).cpu()
    if not torch.isfinite(scores).all():
        raise FloatingPointError(f"Invalid scores in {lipid}")
    abundance = torch.tensor([dataset.targets[lipid][p] for p in proteins], dtype=torch.float64)
    scores.requires_grad_()
    loss, parts = ranking_loss(scores, abundance, eps, cfg, generator)
    gradient, = torch.autograd.grad(loss, scores)
    if not torch.isfinite(gradient).all():
        raise FloatingPointError(f"Invalid ranking gradient in {lipid}")

    # Pass 2 uses the same structures, centers, readout and weights as pass 1.
    optimizer.zero_grad(set_to_none=True)
    for i, protein in enumerate(proteins):
        for batch in predict_batches(model, dataset, lipid, protein, size, device):
            backward_pockets(batch, scores[i].item(), gradient[i].item(), alpha)
    optimizer.step()
    return dict(loss=loss.item(), **parts)


def main():
    cli = parser(__doc__)
    cli.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    cli.add_argument("--epochs", type=int)
    cli.add_argument("--run-dir", type=Path, help="New directory for this run")
    args = cli.parse_args()
    cfg = config(args.config)
    settings = cfg["training"]
    if args.epochs is not None:
        settings["epochs"] = args.epochs
    for key in ("epochs", "micro_batch_size", "min_pos", "min_neg", "max_neg_per_pos",
                "patience", "lr", "alpha_start", "alpha_end"):
        if settings[key] <= 0:
            cli.error(f"{key} must be positive")
    seed = settings["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    generator = torch.Generator().manual_seed(seed)
    rng = random.Random(seed)
    device = torch.device(args.device)
    eps = cfg["data"]["eps"]
    dataset = RankingDataset(cfg["data"]["processed"])
    # Check all eight buffers before any expensive forwards or optimizer steps.
    for _ in ranking_buffers(dataset.targets, settings, eps, random.Random(seed)):
        pass
    model = load_model(settings["pretrained"], device, pretrained=True)
    optimizer = torch.optim.Adam(model.score_readout_mlp.parameters(), lr=settings["lr"],
                                 weight_decay=0.0)
    run = args.run_dir or settings["output"] / datetime.now().strftime("run_%Y%m%d_%H%M%S")
    run.mkdir(parents=True, exist_ok=False)
    print(f"Run directory: {run}", flush=True)
    meta = dict(cfg, train_lipids=TRAIN, validation_lipid=VALID, device=str(device))
    (run / "config.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    best_rho = best_r = best_tie = float("-inf")
    stale = 0
    with (run / "training_log.csv").open("w", newline="", encoding="utf-8") as log:
        writer = None
        for epoch in range(1, settings["epochs"] + 1):
            progress = (epoch - 1) / max(1, settings["epochs"] - 1)
            alpha = settings["alpha_start"] + progress * (
                settings["alpha_end"] - settings["alpha_start"])
            steps = []
            for lipid, proteins in ranking_buffers(dataset.targets, settings, eps, rng):
                metrics = train_buffer(model, dataset, optimizer, lipid, proteins, alpha,
                                       settings, eps, device, generator)
                steps.append(metrics)
                print(f"Epoch {epoch} | {lipid} | n={len(proteins)} | "
                      f"loss={metrics['loss']:.6f}", flush=True)
            val = validate(model, dataset, VALID, eps, settings, device)
            rho, r = val["spearman"], val["pearson"]
            is_best = (rho, r) > (best_rho, best_tie)
            stale = 0 if rho > best_rho or r > best_r else stale + 1
            best_r = max(best_r, r)
            if is_best:
                best_rho, best_tie = rho, r
                torch.save(model.state_dict(), run / "best.pt")
            torch.save(model.state_dict(), run / "last.pt")
            row = dict(epoch=epoch, alpha=alpha, updates=len(steps),
                       **{k: np.mean([s[k] for s in steps]) for k in steps[0]},
                       **{f"valid_{k}": v for k, v in val.items()}, best=is_best)
            if writer is None:
                writer = csv.DictWriter(log, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            log.flush()
            print(f"Epoch {epoch} | {VALID} | Spearman={rho:.5f} | Pearson={r:.5f} | "
                  f"best={is_best} | stale={stale}", flush=True)
            if stale >= settings["patience"]:
                break
    print(f"Best checkpoint: {run / 'best.pt'}")


if __name__ == "__main__":
    main()
