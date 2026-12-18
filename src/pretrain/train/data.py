import logging

import torch
from torch_geometric.data import Dataset

from .utils import construct_data_from_graph_gvp


class TankBindDataSet(Dataset):
    # Adapted from tankbind/Mydata.py. PyG subsets share these dictionaries.
    def __init__(self, info, protein_dict, compound_dict, add_noise_to_com=None):
        super().__init__()
        self.data = info.reset_index(drop=True)
        self.protein_dict = protein_dict
        self.compound_dict = compound_dict
        self.add_noise_to_com = add_noise_to_com

    @classmethod
    def load(cls, root, add_noise_to_com=None):
        processed = root / "processed"
        # The local feature cache contains a DataFrame and NumPy arrays.
        def read(name):
            return torch.load(processed / name, map_location="cpu", weights_only=False)

        return cls(read("data.pt"), read("protein.pt"), read("compound.pt"), add_noise_to_com)

    def save(self, root):
        processed = root / "processed"
        processed.mkdir(parents=True, exist_ok=True)
        torch.save(self.protein_dict, processed / "protein.pt")
        torch.save(self.compound_dict, processed / "compound.pt")
        torch.save(self.data, processed / "data.pt")

    def len(self):
        return len(self.data)

    def get(self, idx):
        row = self.data.iloc[idx]
        protein = self.protein_dict[row.protein_name]
        coords, nodes, edges, bonds, pair_distances = self.compound_dict[row.compound_name]
        native = bool(row.use_compound_com)
        data = construct_data_from_graph_gvp(
            protein,
            coords,
            nodes,
            edges,
            bonds,
            center=coords.mean(axis=0) if native else row.pocket_com,
            noise=self.add_noise_to_com if row.group == "train" else None,
        )
        data.affinity = torch.tensor([float(row.affinity)], dtype=torch.float32)
        data.compound_pair = pair_distances.reshape(-1, 16)
        data.pdb = row.pdb
        data.group = row.group
        data.real_affinity_mask = torch.tensor([native])
        data.real_y_mask = torch.full_like(data.y, native, dtype=torch.bool)
        if "native_num_contact" in row.index:
            count = int(row.native_num_contact)
            equivalent = count > 0 and int(data.y.sum()) >= 0.9 * count
            data.is_equivalent_native_pocket = torch.tensor([equivalent])
            data.equivalent_native_y_mask = torch.full_like(data.y, equivalent, dtype=torch.bool)
        return data


def get_data(dataset_dir, add_noise_to_com=None):
    dataset = TankBindDataSet.load(dataset_dir, add_noise_to_com)
    info = dataset.data
    if not info.group.isin(["train", "valid", "test"]).all():
        raise ValueError("Invalid split labels. Regenerate the PDBbind dataset.")
    if info.groupby("protein_name").group.nunique().gt(1).any():
        raise ValueError("Pockets from the same complex span multiple splits.")

    dataset.data = info.query("c_length < 100 and native_num_contact > 5").reset_index(drop=True)
    d = dataset.data

    def subset(group, native_only):
        mask = d.group.eq(group)
        if native_only:
            mask &= d.use_compound_com
        indices = d.index[mask].tolist()
        if not indices:
            raise ValueError(f"No {group} examples after filtering")
        logging.info("%s (native_only=%s): %d pockets", group, native_only, len(indices))
        return dataset[indices]

    train = subset("train", True)
    train_after_warm_up = subset("train", False)
    valid = subset("valid", True)
    test = subset("test", True)
    return train, train_after_warm_up, valid, test
