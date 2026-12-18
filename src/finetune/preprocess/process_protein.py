"""Run P2Rank and extract a reusable GVP graph for each usable plasma PDB."""
import csv
import math
import os
import subprocess
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch

from finetune.common import accession, config, parser, write_csv
from finetune.preprocess.feature_utils import protein_features


def predict_pockets(paths, output, installation, java, threads):
    # Use a relative dataset list so the same format works on Windows and Linux.
    dataset = output / "proteins.ds"
    names = [Path(os.path.relpath(path, output)).as_posix() for path in paths]
    if any("#" in name or any(c.isspace() for c in name) for name in names):
        raise ValueError("P2Rank dataset entries cannot contain spaces or #")
    dataset.write_text("".join(name + "\n" for name in names), encoding="utf-8")
    jar = installation / "bin" / "p2rank.jar"
    if not jar.is_file():
        raise FileNotFoundError(jar)
    cp = os.pathsep.join([str(jar), str(jar.parent / "lib" / "*")])
    cmd = [java, "-Xmx2G", "-cp", cp, "cz.siret.prank.program.Main",
           "predict", str(dataset), "-o", str(output / "p2rank"),
           "-threads", str(threads), "-visualizations", "0"]
    log = output / "p2rank.log"
    with log.open("w", encoding="utf-8") as handle:
        result = subprocess.run(cmd, cwd=output, stdout=handle, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"P2Rank failed. Check {log} and use --java with Java 8 or 11.")


def read_pockets(path, xyz, radius):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream, skipinitialspace=True):
            row = {k.strip(): v.strip() for k, v in row.items()}
            center = [float(row[f"center_{axis}"]) for axis in "xyz"]
            if not all(map(math.isfinite, center)):
                continue
            mask = (xyz - xyz.new_tensor(center)).norm(dim=1) <= radius
            if mask.any():
                yield row["name"], center


def main():
    cli = parser(__doc__)
    cli.add_argument("--java", default="java", help="Path to the Java executable")
    cli.add_argument("--threads", type=int, default=2)
    cli.add_argument("--reuse-pockets", action="store_true",
                     help="Read existing processed/p2rank/*.pdb_predictions.csv")
    args = cli.parse_args()
    cfg = config(args.config)["data"]
    output = cfg["processed"]
    paths = sorted(p for p in cfg["proteins"].iterdir()
                   if p.is_file() and p.suffix.lower() == ".pdb")
    if not paths:
        raise FileNotFoundError(f"No PDB files in {cfg['proteins']}")
    if len({p.stem.casefold() for p in paths}) != len(paths):
        raise ValueError("PDB filenames must be unique ignoring case")
    output.mkdir(parents=True, exist_ok=True)
    graph_dir = output / "protein_graphs"
    graph_dir.mkdir(exist_ok=True)
    if not args.reuse_pockets:
        print(f"Running P2Rank on {len(paths)} PDB files", flush=True)
        predict_pockets(paths, output, cfg["p2rank"], args.java, args.threads)

    torch.set_num_threads(1)
    index, pockets, rejected = {}, [], []
    for i, path in enumerate(paths, 1):
        key = path.stem
        protein = accession(key)
        prediction = output / "p2rank" / f"{path.name}_predictions.csv"
        try:
            if not prediction.exists():
                raise ValueError("missing P2Rank output")
            graph = protein_features(path)
            centers = list(read_pockets(prediction, graph[0], cfg["pocket_radius"]))
            if not centers:
                raise ValueError("no valid P2Rank centers")
        except (ValueError, OSError, KeyError, RuntimeError, StopIteration, IndexError) as exc:
            rejected.append({"pdb": path.name, "reason": str(exc)})
            continue
        # Store individual graphs so workers need not load the whole protein library.
        graph_path = graph_dir / f"{key}.pt"
        torch.save(graph, graph_path)
        index[key] = graph_path.relative_to(output).as_posix()
        for name, (x, y, z) in centers:
            pockets.append(dict(protein_name=protein, structure=key, pocket_name=name,
                                center_x=x, center_y=y, center_z=z))
        if i % 50 == 0:
            print(f"Processed {i}/{len(paths)} structures", flush=True)

    write_csv(output / "excluded_structures.csv", ["pdb", "reason"], rejected)
    if not pockets:
        raise RuntimeError("No valid pockets. Check excluded_structures.csv and p2rank.log")
    fields = ["protein_name", "structure", "pocket_name", "center_x", "center_y", "center_z"]
    write_csv(output / "protein_pockets.csv", fields, pockets)
    torch.save(index, output / "protein_dict.pt")
    print(f"{len(index)} structures, {len(pockets)} pockets, {len(rejected)} exclusions")


if __name__ == "__main__":
    main()
