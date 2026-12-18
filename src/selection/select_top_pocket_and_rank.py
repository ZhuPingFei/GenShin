from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
INPUT_DIR = "../prediction/inference/output_final"
OUTPUT_DIR = BASE_DIR / "output_rank"

REQUIRED_COLUMNS = ["protein_name", "compound_name", "pocket_name", "affinity_pred"]


def process_one_file(input_path: Path):
    output_path = OUTPUT_DIR / f"{input_path.stem}_rank.csv"
    df = pd.read_csv(input_path)

    missing_columns = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_columns:
        raise ValueError(f"Missing required columns {missing_columns} in {input_path}")

    work_df = df.copy()
    work_df["protein_name"] = (
        work_df["protein_name"]
        .astype(str)
        .str.strip()
        .str.split("_", n=1)
        .str[0]
        .str.upper()
    )
    work_df["affinity_pred"] = pd.to_numeric(work_df["affinity_pred"], errors="coerce")
    work_df = work_df.dropna(subset=["compound_name", "protein_name", "pocket_name", "affinity_pred"])

    pair_best_df = (
        work_df.sort_values(
            by=["compound_name", "protein_name", "affinity_pred"],
            ascending=[True, True, False],
            kind="stable",
        )
        .drop_duplicates(subset=["compound_name", "protein_name"], keep="first")
        .reset_index(drop=True)
    )

    ranked_df = (
        pair_best_df.sort_values(
            by=["compound_name", "affinity_pred", "protein_name"],
            ascending=[True, False, True],
            kind="stable",
        )
        .reset_index(drop=True)
    )
    ranked_df["rank"] = ranked_df.groupby("compound_name").cumcount() + 1
    ranked_df = ranked_df.rename(columns={"compound_name": "lipid_name", "affinity_pred": "score"})

    ranked_df.to_csv(output_path, index=False, encoding="utf-8-sig")

    print(f"Input file: {input_path}")
    print(f"Output file: {output_path}")
    print(f"Original rows: {len(df)}")
    print(f"Ranked rows: {len(ranked_df)}")


def main():
    input_paths = sorted(INPUT_DIR.glob("*.csv"))
    if not input_paths:
        raise FileNotFoundError(f"No csv files found in {INPUT_DIR}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for input_path in input_paths:
        process_one_file(input_path)


if __name__ == "__main__":
    main()
