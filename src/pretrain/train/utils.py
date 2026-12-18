import numpy as np
import torch
from scipy.spatial.distance import cdist
from torch_geometric.data import HeteroData


def construct_data_from_graph_gvp(protein, coords, nodes, edges, bonds, center, noise=None):
    xyz, sequence, node_s, node_v, edge_index, edge_s, edge_v = protein
    center = np.asarray(center).reshape(1, 3)
    if noise:
        center = center + np.random.uniform(-noise, noise, center.shape)
    keep = torch.from_numpy(cdist(xyz.numpy(), center)[:, 0] < 20.0)
    if keep.sum() < 5:
        keep[:100] = True

    data = HeteroData()
    data.node_xyz = xyz[keep]
    data.coords = torch.as_tensor(coords, dtype=torch.float32)
    distances = cdist(data.node_xyz.numpy(), coords).ravel()
    data.dis_map = torch.tensor(distances.clip(max=10), dtype=torch.float32)
    data.y = torch.tensor(distances < 8.0, dtype=torch.float32)
    data.seq = sequence[keep]
    data["protein"].num_nodes = len(data.seq)
    data["protein"].node_s = node_s[keep]
    data["protein"].node_v = node_v[keep]

    keep_edges = keep[edge_index].all(dim=0)
    new_indices = keep.long().cumsum(0) - 1
    p2p = data["protein", "p2p", "protein"]
    p2p.edge_index = new_indices[edge_index[:, keep_edges]]
    p2p.edge_s = edge_s[keep_edges]
    p2p.edge_v = edge_v[keep_edges]

    data["compound"].x = nodes
    c2c = data["compound", "c2c", "compound"]
    c2c.edge_index = edges[:, :2].long().t().contiguous()
    c2c.edge_weight = torch.ones(len(edges))
    c2c.edge_attr = bonds
    return data
