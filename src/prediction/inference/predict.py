import os
import logging
import sys
from pathlib import Path

import pandas as pd
import torch
from torch_geometric.data import Batch
from torch_geometric.loader import DataLoader
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = PROJECT_ROOT / "data"
PREPARATION_DIR = DATA_DIR / "Liposome_Algorithm_Experimentation_Preparation"
sys.path.insert(0, str(PROJECT_ROOT / "src" / "model"))

if __package__:
    from .data import TankBind_prediction
else:
    from data import TankBind_prediction
from model import build_genshin

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

# Config
split = "03" 
batch_size = 4 #batch

data_pt_path = PREPARATION_DIR / "info" / "split_by_head_allprotein" / f"info_head{split}.pt"
protein_dict_path = PREPARATION_DIR / "protein_dict_2744" / "protein_dict.pt"
compound_dict_path = PREPARATION_DIR / "compound_dict_34164" / "compound_dict.pt"
output_root = Path(__file__).resolve().parent / "output_final"
model_file = PROJECT_ROOT / "checkpoints" / "finetune" / "finetuned.pt"

scale = 5
num_workers = 4
flush_every = 300
use_amp = False
follow_batch_keys = ["x", "y", "compound_pair"]


def is_oom_error(exc: RuntimeError) -> bool:
    return "out of memory" in str(exc).lower()


def is_skippable_sample_error(exc: Exception) -> bool:
    if isinstance(exc, (KeyError, ValueError, IndexError)):
        return True
    if isinstance(exc, RuntimeError):
        msg = str(exc).lower()
        fatal_cuda_markers = (
            "device-side assert",
            "illegal memory access",
            "cudnn",
            "cuda error",
        )
        if any(marker in msg for marker in fatal_cuda_markers):
            return False
        return True
    return False


def clear_cuda_cache():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def collect_pdb_ids(data_list):
    pdb_ids = []
    for item in data_list:
        sample_id = getattr(item, "pdb", None)
        if isinstance(sample_id, (list, tuple, set)):
            pdb_ids.extend(list(sample_id))
        elif sample_id is not None:
            pdb_ids.append(sample_id)
        else:
            pdb_ids.append(None)
    return pdb_ids


def run_model_on_data_list(data_list, model, device):
    batch = None
    affinity_pred = None
    try:
        batch = Batch.from_data_list(data_list, follow_batch=follow_batch_keys)
        batch = batch.to(device, non_blocking=True)
        with torch.inference_mode():
            if device.startswith("cuda"):
                with torch.autocast(device_type="cuda", enabled=use_amp):
                    affinity_pred = model(batch)
            else:
                affinity_pred = model(batch)
        if isinstance(affinity_pred, (tuple, list)):
            affinity_pred = affinity_pred[-1]
        affinity_pred = affinity_pred.reshape(-1) * scale
        return affinity_pred.detach()
    finally:
        del batch, affinity_pred


def infer_with_dynamic_downgrade(data_list, model, device, step, error_indices):
    # 1) Try full batch
    try:
        return run_model_on_data_list(data_list, model, device), 0
    except Exception as e:
        if not (is_oom_error(e) or is_skippable_sample_error(e)):
            raise e

    clear_cuda_cache()
    print(f"OOM at step={step}, fallback directly to 1+1")

    # 2) Fallback directly to 1+1
    single_preds = []
    sample_ids = collect_pdb_ids(data_list)
    single_failures = 0
    for i, item in enumerate(data_list):
        try:
            single_preds.append(run_model_on_data_list([item], model, device))
        except Exception as e:
            if not (is_oom_error(e) or is_skippable_sample_error(e)):
                raise e
            clear_cuda_cache()
            single_failures += 1
            single_preds.append(torch.tensor([999.0], dtype=torch.float32))
            sample_id = sample_ids[i]
            if sample_id is None:
                sample_id = f"step_{step}_sample_{i}"
            error_indices.add(sample_id)
            print(f"OOM single sample skipped: {sample_id}")

    return torch.cat(single_preds, dim=0), single_failures


def main():
    os.makedirs(output_root, exist_ok=True)
    os.makedirs(os.path.join(output_root, "sdf"), exist_ok=True)

    print(f"Running split: {split}")
    print("Loading dataset")
    dataset = TankBind_prediction(
        root=str(output_root),
        data_path=data_pt_path,
        protein_dict_path=protein_dict_path,
        compound_dict_path=compound_dict_path,
    )
    print(f"Dataset size: {len(dataset)}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    logging.basicConfig(level=logging.INFO)
    model = build_genshin(0, logging, device)
    model.load_state_dict(torch.load(model_file, map_location=device), strict=False)
    model.to(device)
    model.eval()
    print("Model initialized")

    data_loader = DataLoader(
        dataset,
        batch_size=batch_size,
        follow_batch=follow_batch_keys,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        prefetch_factor=2 if num_workers > 0 else None,
        persistent_workers=True if num_workers > 0 else False,
        multiprocessing_context=None,
    )

    gpu_pred_chunks = []
    cpu_pred_chunks = []
    error_indices = set()
    error_count = 0

    print("Start inference")
    for step, data in enumerate(tqdm(data_loader), start=1):
        data_list = data.to_data_list()
        affinity_pred, failures = infer_with_dynamic_downgrade(
            data_list=data_list,
            model=model,
            device=device,
            step=step,
            error_indices=error_indices,
        )
        error_count += failures
        gpu_pred_chunks.append(affinity_pred)

        del data, data_list, affinity_pred
        if step % flush_every == 0 and gpu_pred_chunks:
            cpu_pred_chunks.append(torch.cat(gpu_pred_chunks, dim=0).cpu())
            gpu_pred_chunks.clear()

    if error_count > 0:
        print(f"Warnings: {error_count} samples skipped due to OOM")
        print(f"OOM indices: {error_indices}")
        error_file = os.path.join(output_root, f"error_report_{split}.txt")
        with open(error_file, "w") as f:
            f.write(f"Total errors: {len(error_indices)}\n")
            for error_idx in sorted(error_indices):
                f.write(f"{error_idx}\n")
        print(f"Error report saved to: {error_file}")
    else:
        print("All samples processed without OOM")

    if gpu_pred_chunks:
        cpu_pred_chunks.append(torch.cat(gpu_pred_chunks, dim=0).cpu())
        gpu_pred_chunks.clear()

    if not cpu_pred_chunks:
        raise RuntimeError("No predictions were produced; check dataloader/model execution.")

    affinity_pred_tensor = torch.cat(cpu_pred_chunks, dim=0)
    torch_output_file = output_root / f"output_{split}"
    torch.save(affinity_pred_tensor, torch_output_file)
    print(f"Saved tensor: {torch_output_file}")

    affinity_pred_list = affinity_pred_tensor.numpy()
    if len(affinity_pred_list) != len(dataset):
        raise RuntimeError(
            f"Prediction count mismatch: pred={len(affinity_pred_list)} vs dataset={len(dataset)}"
        )
    info = dataset.data.copy()
    info["affinity_pred"] = affinity_pred_list
    info["index"] = range(len(info))

    total_info_file = os.path.join(output_root, f"info_final_{split}.csv")
    info.to_csv(total_info_file, index=False)
    print(f"Saved: {total_info_file}")


if __name__ == "__main__":
    main()
