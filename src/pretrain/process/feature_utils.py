import re

import numpy as np
import torch
from Bio.PDB import PDBIO, PDBParser, Select
from Bio.SeqUtils import seq1
from rdkit import Chem
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from torch.nn import functional as F
from torchdrug import data as td

from ...model.gvp.data import ProteinGraphDataset


AMINO_ACIDS = frozenset("ACDEFGHIKLMNPQRSTVWY")


def read_ligand(folder, pdb):
    for suffix, reader in (("sdf", Chem.MolFromMolFile), ("mol2", Chem.MolFromMol2File)):
        path = folder / f"{pdb}_ligand.{suffix}"
        if not path.is_file():
            continue
        try:
            mol = reader(str(path), sanitize=False)
            if mol is None:
                continue
            Chem.SanitizeMol(mol)
            mol = Chem.RemoveHs(mol)
            if not mol.GetNumBonds() or not mol.GetNumConformers():
                continue
            Chem.MolToSmiles(mol)
            order = [int(i) for i in re.findall(r"\d+", mol.GetProp("_smilesAtomOutputOrder"))]
            return Chem.RenumberAtoms(mol, order)
        except (ValueError, RuntimeError):
            continue
    raise ValueError(f"No usable ligand for {pdb} in {folder}")


def compound_features(mol):
    # Keep the crystallographic coordinates aligned with the TorchDrug atom order.
    coords = mol.GetConformer().GetPositions()
    if not np.isfinite(coords).all():
        raise ValueError("Non-finite ligand coordinates")
    graph = td.Molecule.from_molecule(mol, atom_feature="property_prediction")
    nodes = graph.node_feature.float()
    edges = graph.edge_list.long()
    bonds = graph.edge_feature.float()
    if bonds.shape[1] == 18:
        # Match the 19th bond column used by the shared fine-tuning encoder.
        bonds = F.pad(bonds, (0, 1), value=1.5)
    if nodes.shape != (len(coords), 56) or bonds.shape != (len(edges), 19):
        raise RuntimeError(f"Unsupported TorchDrug shapes: {nodes.shape}, {bonds.shape}")

    local = Chem.GetDistanceMatrix(mol) <= 2
    for ring in Chem.GetSymmSSSR(mol):
        local[np.ix_(list(ring), list(ring))] = True
    distances = cdist(coords, coords)
    distances[~local] = 15.0
    np.fill_diagonal(distances, 0.0)
    bins = (torch.as_tensor(distances, dtype=torch.float32).clamp(max=15) + 0.5).long()
    return coords, nodes, edges, bonds, F.one_hot(bins, num_classes=16).float()


def protein_features(path, ligand_coords, output):
    model = next(PDBParser(QUIET=True).get_structure(path.stem, str(path)).get_models())
    residues = [
        r
        for r in model.get_residues()
        if r.id[0] == " " and "CA" in r and seq1(r.resname) in AMINO_ACIDS
    ]
    atoms = [a for r in residues for a in r]
    if not atoms:
        raise ValueError(f"No standard residues in {path}")
    nearest, _ = cKDTree(ligand_coords).query([a.coord for a in atoms])
    chains = {a.full_id[2] for a, distance in zip(atoms, nearest) if distance < 10.0}

    class ContactChains(Select):
        def accept_chain(self, chain):
            return chain.id in chains

    residues = [
        r for r in residues if r.full_id[2] in chains and all(k in r for k in ("N", "CA", "C", "O"))
    ]
    coords = np.asarray([[r[k].coord for k in ("N", "CA", "C", "O")] for r in residues])
    if len(residues) < 2 or not np.isfinite(coords).all():
        raise ValueError(f"No usable protein backbone near the ligand in {path}")
    if output is not None:
        writer = PDBIO()
        writer.set_structure(model)
        writer.save(str(output), ContactChains())

    structure = {"name": path.stem, "seq": "".join(seq1(r.resname) for r in residues), "coords": coords}
    graph = ProteinGraphDataset([structure], top_k=min(30, len(residues) - 1))[0]
    return graph.x, graph.seq, graph.node_s, graph.node_v, graph.edge_index, graph.edge_s, graph.edge_v
