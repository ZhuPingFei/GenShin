"""Expand measured lipids against the available protein panel and index pockets."""
import csv
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
import torch

from finetune.common import (LIPIDS, TEST, TRAIN, config, load_tensors, parser,
                             read_labels, write_csv)


def main():
    args = parser(__doc__).parse_args()
    cfg = config(args.config)["data"]
    out = cfg["processed"]
    labels = read_labels(cfg["raw"])
    compounds = load_tensors(out / "compound_dict.pt")
    proteins = load_tensors(out / "protein_dict.pt")
    if set(compounds) != set(LIPIDS):
        raise ValueError("Expected exactly lipid1 through lipid10")
    pockets = {}
    with (out / "protein_pockets.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            protein = row["protein_name"]
            key = row["structure"]
            if not (out / proteins[key]).is_file():
                raise FileNotFoundError(out / proteins[key])
            center = [float(row[f"center_{axis}"]) for axis in "xyz"]
            pockets.setdefault(protein, []).append((key, row["pocket_name"], center))
    if not pockets:
        raise ValueError("Empty protein panel")

    # One label per protein, independent of the number of subgraphs.
    summary, targets = [], {}
    with (out / "finetune_info.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["protein_name", "compound_name", "structure", "pocket_name",
                         "pocket_com", "proportion", "rank", "group"])
        for lipid, measured in labels.items():
            split = "train" if lipid in TRAIN else ("test" if lipid == TEST else "valid")
            values = {p: measured.get(p, 0.0) for p in pockets}
            ranks = pd.Series(values).rank(method="average", ascending=False)
            for protein, value in values.items():
                for structure, name, center in pockets[protein]:
                    writer.writerow([protein, lipid, structure, name, ",".join(map(str, center)),
                                     value, ranks[protein], split])
            detected = sum(v > cfg["eps"] for v in values.values())
            summary.append(dict(lipid=lipid, split=split, proteins=len(values),
                                detected=detected, undetected=len(values) - detected))
            if lipid != TEST:
                targets[lipid] = values
    write_csv(out / "dataset_summary.csv", list(summary[0]), summary)
    # Test abundances are joined from the original CSV only after prediction.
    torch.save({"pockets": pockets, "targets": targets, "radius": cfg["pocket_radius"]},
               out / "data.pt")
    print(pd.DataFrame(summary).to_string(index=False))


if __name__ == "__main__":
    main()
