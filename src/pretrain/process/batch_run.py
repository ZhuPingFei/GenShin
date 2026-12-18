import logging
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from functools import partial

import torch
from Bio.PDB.PDBExceptions import PDBConstructionException
from tqdm import tqdm

from .feature_utils import compound_features, protein_features, read_ligand


def extract_complex(pdb, raw_dir, chain_dir):
    folder = raw_dir / pdb
    try:
        ligand = read_ligand(folder, pdb)
        compound = compound_features(ligand)
        name = f"{pdb}_protein.pdb"
        output = chain_dir / name if chain_dir else None
        protein = protein_features(folder / name, compound[0], output)
        return pdb, protein, compound, None
    except (ValueError, PDBConstructionException, StopIteration) as exc:
        return pdb, None, None, str(exc) or "Empty structure"


def batch_run(ids, raw_dir, chain_dir=None, workers=1, allow_skips=False):
    torch.set_num_threads(1)
    if chain_dir:
        chain_dir.mkdir(parents=True, exist_ok=True)
    missing = [p for p in ids if not (raw_dir / p / f"{p}_protein.pdb").is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing {len(missing)} proteins under {raw_dir}, starting with {missing[:5]}"
        )
    extract = partial(extract_complex, raw_dir=raw_dir, chain_dir=chain_dir)
    proteins, compounds = {}, {}
    if workers < 1:
        raise ValueError("workers must be positive")
    executor = ProcessPoolExecutor(max_workers=workers) if workers > 1 else nullcontext()
    with executor as pool:
        # Bound queued results and release worker-backed shared storage promptly.
        for start in tqdm(range(0, len(ids), 128), desc="Structure batches"):
            batch = ids[start : start + 128]
            results = pool.map(extract, batch) if pool else map(extract, batch)
            for pdb, protein, compound, error in results:
                if error:
                    if not allow_skips:
                        raise ValueError(f"{pdb}: {error}")
                    logging.warning("Skipping %s: %s", pdb, error)
                    continue
                if workers > 1:
                    protein = tuple(t.clone() for t in protein)
                    compound = (compound[0], *(t.clone() for t in compound[1:]))
                proteins[pdb] = protein
                compounds[pdb] = compound
    if not proteins:
        raise ValueError(f"No usable complexes in {raw_dir}")
    return proteins, compounds
