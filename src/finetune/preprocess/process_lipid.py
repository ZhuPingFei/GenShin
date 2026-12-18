"""Featurize the ten measured SDFs. Leave all experimental files unchanged."""
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch

from finetune.common import LIPIDS, config, parser
from finetune.preprocess.feature_utils import lipid_features


def main():
    args = parser(__doc__).parse_args()
    cfg = config(args.config)
    raw, output = cfg["data"]["raw"], cfg["data"]["processed"]
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    features = {}
    for lipid in LIPIDS:
        path = raw / f"{lipid}.sdf"
        if not path.is_file():
            raise FileNotFoundError(path)
        features[lipid] = lipid_features(path, cfg["training"]["seed"])
        print(f"{lipid}: {len(features[lipid][0])} atoms", flush=True)
    torch.save(features, output / "compound_dict.pt")


if __name__ == "__main__":
    main()
