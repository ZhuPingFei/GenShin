# Ranking Fine-tuning

GenShin is fine-tuned using experimentally measured hard-corona abundance rankings.

| Dataset | Lipids |
|---|---|
| Training | lipid1–lipid8 |
| Validation | lipid9 |
| Test | lipid10 |

Run all commands from the repository root. Hyperparameters are set in [configs/finetune.yml](../../configs/finetune.yml).

## 1. Data preprocessing

- `data/finetune/` — Lipid SDF files and experimental CSV files.
- `data/plasma_protein/` — Plasma protein structures in PDB format.

```bash
python src/finetune/preprocess/process_lipid.py
python src/finetune/preprocess/process_protein.py
python src/finetune/preprocess/build_dataset.py
```

Processed data are saved to `data/finetune/processed/`.

## 2. Fine-tuning

```bash
python src/finetune/train/train.py --run-dir checkpoints/finetune/run_01
```

The best checkpoint is selected based on validation performance.

## 3. Testing

```bash
python src/finetune/test/test.py --checkpoint checkpoints/finetune/run_01/best.pt
```

The test computes Spearman correlation between predicted and experimental rankings of detected hard-corona proteins.

Predictions and scatter plots are saved to `data/finetune/test_results/`.
