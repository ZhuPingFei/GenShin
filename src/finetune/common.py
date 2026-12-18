"""Repository paths and shared data conventions for fine-tuning."""
import argparse
import csv
import inspect
import math
from pathlib import Path
import re
import sys

import yaml

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "src" / "model"
TRAIN = tuple(f"lipid{i}" for i in range(1, 9))
VALID = "lipid9"
TEST = "lipid10"
LIPIDS = TRAIN + (VALID, TEST)
TABLES = {"lipid1-3.csv": LIPIDS[:3], "lipid4-6.csv": LIPIDS[3:6],
          "lipid7-10.csv": LIPIDS[6:]}


def parser(description):
    cli = argparse.ArgumentParser(description=description)
    cli.add_argument("--config", type=Path, default=ROOT / "configs" / "finetune.yml")
    return cli


def config(path):
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    for group, fields in [("data", ("raw", "proteins", "processed", "p2rank")),
                          ("training", ("pretrained", "output")), ("test", ("output",))]:
        for key in fields:
            cfg[group][key] = (ROOT / cfg[group][key]).resolve()
    if cfg["data"]["eps"] < 0 or cfg["data"]["pocket_radius"] <= 0:
        raise ValueError("Invalid detection threshold or pocket radius")
    return cfg


def accession(value):
    name = value.strip().upper()
    match = re.fullmatch(r"AF-([A-Z0-9]+(?:-\d+)?)-F\d+-MODEL_V\d+", name)
    if match:
        return match[1]
    return name.split("_", 1)[0]


def read_labels(raw, lipids=LIPIDS):
    """Keep measured zeros distinct from malformed or missing numeric cells."""
    labels = {lipid: {} for lipid in lipids}
    for filename, group in TABLES.items():
        selected = [lipid for lipid in group if lipid in labels]
        if not selected:
            continue
        with (raw / filename).open(encoding="utf-8-sig", newline="") as stream:
            rows = csv.DictReader(stream)
            required = {"Accession", *(lipid + "hardcorona" for lipid in selected)}
            missing = required.difference(rows.fieldnames or [])
            if missing:
                raise ValueError(f"{filename}: missing columns {sorted(missing)}")
            for row in rows:
                protein = accession(row["Accession"])
                if not protein or protein in labels[selected[0]]:
                    raise ValueError(f"{filename}: empty or duplicate Accession {protein!r}")
                for lipid in selected:
                    value = float(row[lipid + "hardcorona"])
                    if not math.isfinite(value) or value < 0:
                        raise ValueError(f"{filename}: invalid abundance for {protein}, {lipid}")
                    labels[lipid][protein] = value
    if not all(labels.values()):
        raise ValueError("No measured proteins for one or more lipids")
    return labels


def write_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def correlations(abundance, predictions):
    """Spearman uses average ranks for ties. Pearson uses raw abundances and scores."""
    import numpy as np
    from scipy.stats import pearsonr, spearmanr

    if len(abundance) < 2:
        raise ValueError("At least two matched detections are needed")
    if not np.isfinite(abundance).all() or not np.isfinite(predictions).all():
        raise ValueError("Non-finite abundance or prediction")
    if np.ptp(abundance) == 0 or np.ptp(predictions) == 0:
        raise ValueError("Correlation is undefined for constant values")
    rho, p = spearmanr(abundance, predictions)
    r, _ = pearsonr(abundance, predictions)
    return dict(n=len(abundance), spearman=float(rho), spearman_p=float(p), pearson=float(r))


def load_tensors(path):
    import torch
    # These files contain only tensors and primitive Python containers.
    if "weights_only" in inspect.signature(torch.load).parameters:
        return torch.load(path, map_location="cpu", weights_only=True)
    return torch.load(path, map_location="cpu")


def use_shared_model():
    # The shared model imports its sibling modules by their top-level names.
    if str(MODEL_DIR) not in sys.path:
        sys.path.insert(0, str(MODEL_DIR))
