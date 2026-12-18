# GenShin

GenShin scores protein–lipid interactions and ranks candidate proteins for each lipid. The workflow starts with protein–ligand pretraining, fine-tunes a scoring head on protein-corona measurements, then screens a lipid library using the resulting protein rankings.

![](D:\论文\截图\jizhi_final.png)

## 🗺️ Workflow

| Stage | Source | Purpose |
| --- | --- | --- |
| Protein–ligand data | [PDBbind preprocessing](src/pretrain/process/process.py) | Build the unified pocket table with fixed EquiBind splits. |
| Pretraining | [Training](src/pretrain/train/train.py) | Pretrain and evaluate on PDBbind. |
| Fine-tuning data | [Preprocessing](src/finetune/preprocess/) | Build finetune dataset. |
| Fine-tuning | [Ranking](src/finetune/train/train.py) · [Test](src/finetune/test/test.py) · [Scatter](src/finetune/test/plot_scatter.py) | Rank finetune on finetune set. |
| Library scoring | [preparation](src/prediction/preprocess/) · [Inference](src/prediction/inference/predict.py) | Score all lipid against plasma protein |
| Selection | [Rank](src/selection/select_top_pocket_and_rank.py) · [Annotate](src/selection/select_ABCDE.py) · [Filter](src/selection/filter_five_rules.py) | Retain the best pocket per pair, rank proteins within each lipid, Retain functional plasma protein and apply filtering. |

## 🧠 Model and weights

| Checkpoint | Role |
| --- | --- |
| [pretrained.pt](checkpoints/pretrain/pretrained.pt) | Protein–ligand weights used to initialize fine-tuning. |
| [finetuned.pt](checkpoints/finetune/finetuned.pt) | Final state used for the library scoring run. |

---

## 📁 Data

| Directory | Expected contents |
| --- | --- |
| `data/PDBbind/` | [Input layout](data/PDBbind/README.md), bundled EquiBind split lists. |
| `data/Lipid_Library/` | Lipid fragments, assembled structures. |
| `data/Liposome_Algorithm_Experimentation_Preparation/` | Protein and lipid feature dictionaries. |

## ⚙️ Environments

```bash
conda env create -f envs/preprocess.yml
conda env create -f envs/runtime.yml
```
