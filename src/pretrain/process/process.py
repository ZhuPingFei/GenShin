import argparse
import logging
import os
import subprocess
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from ..train.data import TankBindDataSet
from .batch_run import batch_run

PROJECT_ROOT = Path(__file__).resolve().parents[3]
PDBBIND = PROJECT_ROOT / "data" / "PDBbind"
P2RANK = PROJECT_ROOT / "third_party" / "p2rank_2.3"


def load_splits():
    folder = PDBBIND / "splits"
    groups = {}
    for group, filename in (("valid", "timesplit_no_lig_overlap_val"), ("test", "timesplit_test")):
        ids = (folder / filename).read_text(encoding="ascii").lower().split()
        if not ids or len(set(ids)) != len(ids) or groups.keys() & set(ids):
            raise ValueError(f"Empty, repeated or overlapping PDB IDs in {filename}")
        groups.update(dict.fromkeys(ids, group))
    return groups


def read_index():
    def records(kind):
        path = PDBBIND / "index" / f"INDEX_general_PL_{kind}.2020"
        with path.open(encoding="latin-1") as handle:
            for line in handle:
                if line.strip() and not line.lstrip().startswith("#"):
                    yield line.split("//", 1)[0].split()

    uids = {fields[0].lower(): fields[2] for fields in records("name")}
    groups = load_splits()
    rows = []
    for fields in records("data"):
        pdb = fields[0].lower()
        if pdb == "2r1w":  # Excluded by the original chain-filtering pipeline.
            continue
        rows.append((pdb, uids[pdb], float(fields[3]), groups.get(pdb, "train")))
    index = pd.DataFrame(rows, columns=["pdb", "uid", "affinity", "group"])
    if index.empty or not index.pdb.is_unique:
        raise ValueError("PDBbind index must contain unique PDB IDs")
    return index


def predict_pockets(ids, work, threads, java):
    manifest = work / "proteins.ds"
    manifest.write_text("".join(f"chains/{pdb}_protein.pdb\n" for pdb in ids), encoding="utf-8")
    output = work / "p2rank"
    jar = P2RANK / "bin" / "p2rank.jar"
    classpath = os.pathsep.join([str(jar), str(jar.parent / "lib" / "*")])
    command = [
        java,
        "-Xmx2G",
        "-cp",
        classpath,
        "cz.siret.prank.program.Main",
        "predict",
        str(manifest),
        "-o",
        str(output),
        "-threads",
        str(threads),
        "-visualizations",
        "0",
    ]
    log = work / "p2rank.log"
    with log.open("w", encoding="utf-8") as stream:
        result = subprocess.run(command, cwd=work, stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"P2Rank failed. See {log}")
    return output


def build_info(index, proteins, pockets):
    rows = []
    for pdb, uid, affinity, group in tqdm(index.itertuples(index=False, name=None), total=len(index)):
        predictions = pd.read_csv(pockets / f"{pdb}_protein.pdb_predictions.csv", nrows=10)
        predictions.columns = predictions.columns.str.strip()
        centers = predictions[["center_x", "center_y", "center_z"]].to_numpy(dtype=float)
        protein_center = proteins[pdb][0].numpy().mean(axis=0).reshape(1, 3)
        candidates = [(pdb, None), (f"{pdb}_c", protein_center)]
        candidates.extend((f"{pdb}_{i}", center.reshape(1, 3)) for i, center in enumerate(centers))
        for name, center in candidates:
            rows.append((pdb, pdb, name, "", affinity, uid, center, center is None, False, group))
    return pd.DataFrame(
        rows,
        columns=[
            "protein_name",
            "compound_name",
            "pdb",
            "smiles",
            "affinity",
            "uid",
            "pocket_com",
            "use_compound_com",
            "use_whole_protein",
            "group",
        ],
    )


def add_contact_counts(dataset):
    stats = []
    for i in tqdm(range(len(dataset)), desc="Pocket contacts"):
        sample = dataset[i]
        stats.append((len(sample.node_xyz), len(sample.coords), len(sample.y), int(sample.y.sum())))
    info = dataset.data
    info[["p_length", "c_length", "y_length", "num_contact"]] = pd.DataFrame(stats)
    native = info[info.use_compound_com].set_index("protein_name").num_contact
    info["native_num_contact"] = info.protein_name.map(native)


def main():
    parser = argparse.ArgumentParser(description="Build the shared PDBbind pocket dataset.")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--p2rank-threads", type=int, default=16)
    parser.add_argument("--java", default="java")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    work = PDBBIND / "intermediate"
    index = read_index()
    logging.info("Indexed complexes by split: %s", index.group.value_counts().to_dict())
    proteins, compounds = batch_run(
        index.pdb.tolist(), PDBBIND / "general set", work / "chains", args.workers, allow_skips=True
    )
    index = index[index.pdb.isin(proteins)]
    logging.info("Usable complexes by split: %s", index.group.value_counts().to_dict())
    pockets = predict_pockets(proteins, work, args.p2rank_threads, args.java)
    info = build_info(index, proteins, pockets)
    dataset = TankBindDataSet(info, proteins, compounds)
    add_contact_counts(dataset)
    dataset.save(PDBBIND / "dataset")


if __name__ == "__main__":
    main()
