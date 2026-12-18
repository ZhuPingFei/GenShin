import argparse
import logging
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.nn import functional as F
from torch.utils.data import RandomSampler
from torch_geometric.loader import DataLoader
from tqdm import tqdm

from .data import get_data
from .metrics import affinity_metrics, contact_metrics, print_metrics

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATASET_DIR = PROJECT_ROOT / "data" / "PDBbind" / "dataset"
CONFIG = PROJECT_ROOT / "configs" / "pretrain.yml"
RESULT_DIR = PROJECT_ROOT / "results" / "pretrain" / "train"


def parse_args():
    parser = argparse.ArgumentParser(description="Train GenShin on PDBbind.")
    parser.add_argument("--config", type=Path, default=CONFIG)
    config_path = parser.parse_known_args()[0].config
    settings = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    parser.add_argument("-d", "--data", choices=["0"])
    parser.add_argument("-m", "--mode", type=int, choices=[0])
    parser.add_argument("--restart", type=Path, help="Initialize from a model state dictionary")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resultFolder", type=Path, default=RESULT_DIR)
    parser.add_argument("--label", default="baseline")
    parser.add_argument("--optimizer", choices=["Adam"])
    parser.add_argument("--affinity_loss_mode", type=int, choices=[0, 1])
    parser.add_argument("-r", "--relative_k_mode", type=int, choices=[0, 1])
    for key in (
        "seed",
        "batch_size",
        "eval_batch_size",
        "num_workers",
        "sample_n",
        "warm_up_epochs",
        "data_warm_up_epochs",
        "max_epochs",
        "patience",
    ):
        parser.add_argument("--" + key, type=int)
    for key in ("lr", "addNoise", "decoy_gap", "relative_k"):
        parser.add_argument("--" + key, type=float)
    masks = parser.add_mutually_exclusive_group()
    masks.add_argument("--use_y_mask", action="store_true")
    masks.add_argument("--use_equivalent_native_y_mask", action="store_true")
    masks.add_argument("--no_y_mask", action="store_true")
    # Resolve the mask separately so a CLI switch can override the YAML default.
    equivalent = settings.pop("use_equivalent_native_y_mask")
    native = settings.pop("use_y_mask")
    parser.set_defaults(**settings)
    args = parser.parse_args()
    if not (args.use_y_mask or args.use_equivalent_native_y_mask or args.no_y_mask):
        args.use_y_mask, args.use_equivalent_native_y_mask = native, equivalent
    if args.use_y_mask and args.use_equivalent_native_y_mask:
        parser.error("Choose only one distance mask")
    if args.data != "0" or args.mode != 0 or args.optimizer != "Adam":
        parser.error("This trainer uses data 0, model 0 and Adam")
    if args.affinity_loss_mode not in (0, 1) or args.relative_k_mode not in (0, 1):
        parser.error("Invalid affinity or warm-up mode")
    return args


def affinity_weight(args, epoch):
    if args.restart or epoch >= args.warm_up_epochs:
        return args.relative_k
    if args.relative_k_mode == 1:
        return args.relative_k * epoch / args.warm_up_epochs
    return args.relative_k * 2.0 ** (epoch - args.warm_up_epochs)


def make_loader(dataset, batch_size, workers, sample_n=None):
    sampler = None
    if sample_n is not None:
        sampler = RandomSampler(dataset, replacement=True, num_samples=sample_n)
    return DataLoader(
        dataset,
        sampler=sampler,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        follow_batch=["x", "compound_pair"],
    )


def affinity_loss(prediction, data, decoy_gap):
    if decoy_gap is None:
        return F.mse_loss(prediction, data.affinity)
    error = prediction - data.affinity
    penalty = torch.where(data.is_equivalent_native_pocket, error, (error + decoy_gap).relu())
    return penalty.square().mean()


def run_epoch(
    model, loader, device, relative_k, *, optimizer=None, mask=None, decoy_gap=None, output=None
):
    training = optimizer is not None
    model.train(training)
    labels, scores, targets, predictions = [], [], [], []
    distance_total = affinity_total = 0.0

    with torch.set_grad_enabled(training):
        for batch in tqdm(loader, leave=False):
            batch = batch.to(device)
            if training:
                optimizer.zero_grad()
            distance, prediction = model(batch)
            if distance.shape != batch.dis_map.shape or prediction.shape != batch.affinity.shape:
                raise ValueError(
                    "Prediction shapes do not match the batched distance and affinity labels"
                )
            contacts, truth = batch.y, batch.dis_map
            if mask:
                keep = getattr(batch, mask)
                distance, truth, contacts = distance[keep], truth[keep], contacts[keep]
            distance_loss = F.mse_loss(distance, truth) if truth.numel() else distance.sum()
            weighted_loss = relative_k * affinity_loss(prediction, batch, decoy_gap)
            if training:
                (distance_loss + weighted_loss).backward()
                optimizer.step()

            distance_total += distance_loss.item() * len(truth)
            affinity_total += weighted_loss.item() * len(prediction)
            labels.append(contacts.cpu())
            scores.append((1 - distance.detach().cpu() / 10).clamp(1e-6, 0.99999))
            targets.append(batch.affinity.cpu())
            predictions.append(prediction.detach().cpu())

    if not targets:
        raise ValueError("Empty data loader")
    y, y_pred, affinity, affinity_pred = map(torch.cat, (labels, scores, targets, predictions))
    distance_mean = distance_total / max(len(y), 1)
    affinity_mean = affinity_total / len(affinity)
    metrics = {
        "loss": distance_mean + affinity_mean,
        "y loss": distance_mean,
        "affinity loss": affinity_mean,
    }
    metrics.update(contact_metrics(y_pred, y))
    metrics.update(affinity_metrics(affinity_pred, affinity))
    if output is not None:
        torch.save((y, y_pred, affinity, affinity_pred), output)
    return metrics


def main():
    args = parse_args()
    run = args.resultFolder / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    (run / "models").mkdir(parents=True)
    (run / "results").mkdir()
    logging.basicConfig(
        level=logging.INFO, handlers=[logging.StreamHandler(), logging.FileHandler(run / "train.log")]
    )
    settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    (run / "config.yml").write_text(yaml.safe_dump(settings), encoding="utf-8")
    logging.info("Run %s in %s", args.label, run)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.set_num_threads(1)
    torch.multiprocessing.set_sharing_strategy("file_system")

    train, train_after_warm_up, valid, test = get_data(
        DATASET_DIR, add_noise_to_com=args.addNoise
    )
    native_loader = make_loader(train, args.batch_size, args.num_workers, args.sample_n)
    train_loader = make_loader(train_after_warm_up, args.batch_size, args.num_workers, args.sample_n)
    valid_loader = make_loader(valid, args.eval_batch_size, args.num_workers)
    test_loader = make_loader(test, args.eval_batch_size, args.num_workers)

    # Load TorchDrug after PyG has constructed the datasets.
    from ...model.model import build_pretrain_model

    model = build_pretrain_model(args.mode, logging, args.device)
    if args.restart:
        state = torch.load(args.restart, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    mask = None
    if args.use_equivalent_native_y_mask:
        mask = "equivalent_native_y_mask"
    elif args.use_y_mask:
        mask = "real_y_mask"

    history = ([], [], [])
    best = {}
    stale = 0
    for epoch in range(args.max_epochs):
        loader = native_loader if epoch < args.data_warm_up_epochs else train_loader
        train_metrics = run_epoch(
            model,
            loader,
            args.device,
            affinity_weight(args, epoch),
            optimizer=optimizer,
            mask=mask,
            decoy_gap=args.decoy_gap if args.affinity_loss_mode == 1 else None,
        )
        valid_metrics = run_epoch(model, valid_loader, args.device, args.relative_k)
        test_metrics = run_epoch(
            model,
            test_loader,
            args.device,
            args.relative_k,
            output=run / "results" / f"test_output_epoch_{epoch}.pt",
        )
        for records, split, metrics in zip(
            history, ("train", "valid", "test"), (train_metrics, valid_metrics, test_metrics)
        ):
            records.append(metrics)
            logging.info("Epoch %d %s %s", epoch, split, print_metrics(metrics))
        torch.save(model.state_dict(), run / "models" / f"model_epoch_{epoch}.pt")
        torch.save(history, run / "metrics.pt")

        improved = False
        for key in ("auroc", "f1_1", "mae"):
            value = valid_metrics[key]
            if key not in best or (value < best[key][0] if key == "mae" else value > best[key][0]):
                best[key] = (value, epoch)
                if key != "mae":
                    improved = True
        stale = 0 if improved else stale + 1
        logging.info("Best validation values and epochs: %s", best)
        if stale > args.patience:
            logging.info("Stopping after %d epochs without validation AUROC or F1 improvement", stale)
            break


if __name__ == "__main__":
    main()
