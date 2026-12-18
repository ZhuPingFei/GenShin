"""Lazily materialize pocket subgraphs, grouped by accession."""
from functools import lru_cache

import torch
from torch_geometric.data import Batch, HeteroData

from finetune.common import TRAIN, VALID, load_tensors


def pocket_graph(protein, compound, center, radius):
    xyz, seq, node_s, node_v, edge_index, edge_s, edge_v = protein
    keep = (xyz - xyz.new_tensor(center)).norm(dim=1) <= radius
    if not keep.any():
        raise ValueError(f"Empty subgraph at {center}. Re-run preprocessing.")
    # Renumber the induced graph, preserving the original GVP features.
    edge_keep = keep[edge_index].all(dim=0)
    local = keep.long().cumsum(0) - 1
    data = HeteroData()
    data.node_xyz = xyz[keep]
    data.seq = seq[keep]
    data["protein"].num_nodes = len(data.seq)
    data["protein"].node_s = node_s[keep]
    data["protein"].node_v = node_v[keep]
    p2p = data["protein", "p2p", "protein"]
    p2p.edge_index = local[edge_index[:, edge_keep]]
    p2p.edge_s, p2p.edge_v = edge_s[edge_keep], edge_v[edge_keep]

    _, nodes, edges, bonds, pair = compound
    data["compound"].x = nodes
    c2c = data["compound", "c2c", "compound"]
    c2c.edge_index = edges[:, :2].T.contiguous()
    c2c.edge_attr = bonds
    c2c.edge_weight = torch.ones(len(edges))
    data.compound_pair = pair.reshape(-1, 16)
    return data


class RankingDataset:
    def __init__(self, directory):
        self.directory = directory
        packed = load_tensors(directory / "data.pt")
        self.pockets = packed["pockets"]
        self.targets = packed["targets"]
        self.radius = packed["radius"]
        self.compounds = load_tensors(directory / "compound_dict.pt")
        self.graphs = load_tensors(directory / "protein_dict.pt")
        if set(self.targets) != set(TRAIN + (VALID,)):
            raise ValueError("Expected training and validation labels for lipid1 through lipid9")

    @lru_cache(maxsize=32)
    def protein_graph(self, key):
        return load_tensors(self.directory / self.graphs[key])

    def batches(self, lipid, protein, batch_size):
        entries = self.pockets[protein]
        for start in range(0, len(entries), batch_size):
            graphs = [pocket_graph(self.protein_graph(key), self.compounds[lipid],
                                   center, self.radius)
                      for key, _, center in entries[start:start + batch_size]]
            yield Batch.from_data_list(graphs, follow_batch=["compound_pair"])
