"""Predict lipid10 against every available protein, then evaluate measured detections."""
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
import torch

from finetune.common import TEST, config, parser
from finetune.test.plot_scatter import evaluate
from finetune.train.dataset import RankingDataset
from finetune.train.utils import load_model, pocket_scores


@torch.no_grad()
def predict(model, dataset, batch_size, device):
    pocket_rows, protein_rows = [], []
    for protein, entries in dataset.pockets.items():
        scores = pocket_scores(model, dataset, TEST, protein, batch_size, device).cpu()
        if not torch.isfinite(scores).all():
            raise FloatingPointError(f"Non-finite prediction for {protein}")
        for (structure, name, _), score in zip(entries, scores.tolist()):
            pocket_rows.append(dict(Accession=protein, lipid=TEST, structure=structure,
                                    pocket_name=name, predicted_score=score))
        best = scores.argmax().item()
        key, pocket, _ = entries[best]
        protein_rows.append(dict(Accession=protein, lipid=TEST, structure=key,
                                 pocket_name=pocket, predicted_score=scores[best].item()))
        if len(protein_rows) % 100 == 0:
            print(f"Scored {len(protein_rows)}/{len(dataset.pockets)} proteins", flush=True)
    return pd.DataFrame(pocket_rows), pd.DataFrame(protein_rows)


def main():
    cli = parser(__doc__)
    cli.add_argument("--checkpoint", type=Path, required=True, help="Validation-selected best.pt")
    cli.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    cfg = config(args.config)
    torch.set_num_threads(1)
    output = args.output or cfg["test"]["output"]
    dataset = RankingDataset(cfg["data"]["processed"])
    model = load_model(args.checkpoint, args.device)
    pocket, protein = predict(model, dataset, cfg["training"]["micro_batch_size"], args.device)
    output.mkdir(parents=True, exist_ok=True)
    pocket.to_csv(output / "lipid10_pocket_predictions.csv", index=False)
    protein.to_csv(output / "lipid10_protein_predictions.csv", index=False)
    evaluate(protein, cfg["data"], output)
    print(f"Results: {output}")


if __name__ == "__main__":
    main()
