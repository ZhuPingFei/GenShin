from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
RANK_DIR = BASE_DIR / "output_rank"
PROTEIN_LIST_PATH = BASE_DIR / "protein_ABCDE.csv"
OUTPUT_DIR = BASE_DIR / "output_ABCDE"

RANK_REQUIRED_COLUMNS = [
    "protein_name",
    "lipid_name",
    "pocket_name",
    "score",
    "rank",
]


def normalize_protein_name(series: pd.Series) -> pd.Series:
    return (
        series.astype(str)
        .str.strip()
        .str.split("_", n=1)
        .str[0]
        .str.upper()
    )


def load_protein_df() -> pd.DataFrame:
    if not PROTEIN_LIST_PATH.exists():
        raise FileNotFoundError(f"Cannot find protein list file: {PROTEIN_LIST_PATH}")

    protein_df = pd.read_csv(PROTEIN_LIST_PATH)
    if "protein_name" not in protein_df.columns:
        raise ValueError("protein_ABCDE.csv missing column: protein_name")
    if "type" not in protein_df.columns:
        raise ValueError("protein_ABCDE.csv missing column: type")

    protein_df = protein_df.copy()
    protein_df["protein_name"] = normalize_protein_name(protein_df["protein_name"])
    protein_df = protein_df.dropna(subset=["protein_name", "type"])
    protein_df = protein_df.drop_duplicates(subset=["protein_name"], keep="first")
    return protein_df


def process_one_file(rank_path: Path, protein_df: pd.DataFrame):
    output_path = OUTPUT_DIR / f"{rank_path.stem}_ABCDE.csv"
    rank_df = pd.read_csv(rank_path)

    missing_rank_columns = [col for col in RANK_REQUIRED_COLUMNS if col not in rank_df.columns]
    if missing_rank_columns:
        raise ValueError(f"Rank file missing columns {missing_rank_columns} in {rank_path}")

    rank_df = rank_df.copy()
    rank_df["protein_name"] = normalize_protein_name(rank_df["protein_name"])

    filtered_df = rank_df.merge(
        protein_df[["protein_name", "type"]].rename(columns={"type": "protein_type"}),
        on="protein_name",
        how="inner",
    ).reset_index(drop=True)

    filtered_df.to_csv(output_path, index=False, encoding="utf-8-sig")

    print(f"Rank file: {rank_path}")
    print(f"Output file: {output_path}")
    print(f"Protein list rows: {len(protein_df)}")
    print(f"Filtered rows: {len(filtered_df)}")


def main():
    rank_paths = sorted(RANK_DIR.glob("*.csv"))
    if not rank_paths:
        raise FileNotFoundError(f"No csv files found in {RANK_DIR}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    protein_df = load_protein_df()

    for rank_path in rank_paths:
        process_one_file(rank_path, protein_df)


if __name__ == "__main__":
    main()
