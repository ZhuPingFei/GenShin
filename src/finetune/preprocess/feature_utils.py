"""Features matching the shared GenShin encoders."""
import numpy as np
import torch
from torch.nn import functional as F

from finetune.common import use_shared_model


def lipid_features(path, seed):
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from torchdrug import data as td

    mol = Chem.MolFromMolFile(str(path), removeHs=True)
    if mol is None or mol.GetNumBonds() == 0:
        raise ValueError(f"Invalid SDF: {path}")
    if not mol.GetNumConformers() or not mol.GetConformer().Is3D():
        mol = Chem.AddHs(mol)
        params = AllChem.ETKDGv2()
        params.randomSeed = seed
        params.maxIterations = 30
        if AllChem.EmbedMolecule(mol, params) < 0:
            params.useRandomCoords = True
            if AllChem.EmbedMolecule(mol, params) < 0:
                raise ValueError(f"Cannot generate 3D coordinates: {path}")
        if AllChem.MMFFHasAllMoleculeParams(mol):
            status = AllChem.MMFFOptimizeMolecule(mol, maxIters=1500)
        else:
            status = AllChem.UFFOptimizeMolecule(mol, maxIters=1500)
        if status < 0:
            raise ValueError(f"Cannot optimize geometry: {path}")
        if status > 0:
            print(f"Warning: minimization reached the iteration limit for {path.name}")
        mol = Chem.RemoveHs(mol)

    # from_molecule keeps the atom order used by the coordinate matrix.
    graph = td.Molecule.from_molecule(mol, atom_feature="property_prediction")
    xyz = torch.tensor(mol.GetConformer().GetPositions(), dtype=torch.float32)
    nodes, edges = graph.node_feature.float(), graph.edge_list.long()
    bonds = graph.edge_feature.float()
    if bonds.shape[1] == 18:
        # Match column 19 in the original TankBind 6hd6 feature tensors.
        bonds = F.pad(bonds, (0, 1), value=1.5)
    if nodes.shape != (len(xyz), 56) or bonds.shape != (len(edges), 19):
        raise ValueError(f"{path}: incompatible atom/bond shapes {nodes.shape}, {bonds.shape}")
    if not torch.isfinite(xyz).all():
        raise ValueError(f"Non-finite coordinates in {path}")

    # Local atomic structures include one/two-hop neighbors and ring members.
    mask = Chem.GetDistanceMatrix(mol) <= 2
    for ring in Chem.GetSymmSSSR(mol):
        mask[np.ix_(list(ring), list(ring))] = True
    distances = torch.cdist(xyz, xyz)
    distances[~torch.from_numpy(mask)] = 15
    distances.fill_diagonal_(0)
    bins = (distances.clamp(max=15) + 0.5).long()
    return xyz, nodes, edges, bonds, F.one_hot(bins, num_classes=16).float()


def protein_features(path):
    from Bio.PDB import PDBParser
    from Bio.SeqUtils import seq1
    use_shared_model()
    from gvp.data import ProteinGraphDataset

    model = next(PDBParser(QUIET=True).get_structure(path.stem, str(path)).get_models())
    seq, coords = [], []
    for residue in model.get_residues():
        code = seq1(residue.resname)
        if residue.id[0] != " " or len(code) != 1 or code not in "ACDEFGHIKLMNPQRSTVWY":
            continue
        if not all(atom in residue for atom in ("N", "CA", "C", "O")):
            continue
        seq.append(code)
        coords.append([residue[atom].coord for atom in ("N", "CA", "C", "O")])
    if len(seq) < 2 or not np.isfinite(coords).all():
        raise ValueError(f"No usable backbone in {path.name}")
    structure = {"name": path.stem, "seq": "".join(seq), "coords": np.asarray(coords)}
    graph = ProteinGraphDataset([structure], top_k=min(30, len(seq) - 1))[0]
    return (graph.x, graph.seq, graph.node_s, graph.node_v, graph.edge_index,
            graph.edge_s, graph.edge_v)
