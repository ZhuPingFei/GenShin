import argparse
from pathlib import Path

import numpy as np
import pandas as pd


WINDOWS = [50, 100, 200, 300, 500, 700, 800, 1000]
REQUIRED_ALIASES = {
    "liposome_name": ["liposome_name", "lipid_name"],
    "protein_name": ["protein_name"],
    "rank": ["rank"],
    "type": ["type", "protein_type"],
}


def parse_args():
    base_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Filter liposomes by three A-vs-unfavorable rules."
    )
    parser.add_argument(
        "--input-dir",
        default=str(base_dir / "output_ABCDE"),
        help="Input CSV directory.",
    )
    parser.add_argument(
        "--pattern",
        default="*.csv",
        help="Glob pattern for input CSV files.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(base_dir / "filter_results"),
        help="Output directory for passed liposome CSV files.",
    )
    return parser.parse_args()


def resolve_columns(df: pd.DataFrame) -> dict:
    mapping = {}
    for canonical_name, candidates in REQUIRED_ALIASES.items():
        for candidate in candidates:
            if candidate in df.columns:
                mapping[canonical_name] = candidate
                break
        if canonical_name not in mapping:
            raise KeyError(f"missing required column for {canonical_name}: tried {candidates}")
    return mapping


def load_input_tables(input_dir: Path, pattern: str) -> pd.DataFrame:
    csv_paths = sorted(input_dir.glob(pattern))
    if not csv_paths:
        raise FileNotFoundError(f"no csv files found in {input_dir} with pattern {pattern}")

    tables = []
    for csv_path in csv_paths:
        df = pd.read_csv(csv_path)
        column_map = resolve_columns(df)
        renamed = df.rename(columns={value: key for key, value in column_map.items()}).copy()
        tables.append(renamed[["liposome_name", "protein_name", "rank", "type"]])
    return pd.concat(tables, ignore_index=True)


def preprocess_table(df: pd.DataFrame) -> pd.DataFrame:
    cleaned = df.dropna(subset=["liposome_name", "protein_name", "rank", "type"]).copy()
    cleaned["liposome_name"] = cleaned["liposome_name"].astype(str).str.strip()
    cleaned["protein_name"] = cleaned["protein_name"].astype(str).str.strip()
    cleaned["rank"] = pd.to_numeric(cleaned["rank"], errors="coerce")
    cleaned = cleaned.dropna(subset=["rank"]).copy()
    cleaned["rank"] = cleaned["rank"].astype(int)
    cleaned["type"] = cleaned["type"].astype(str).str.upper().str.replace(" ", "", regex=False)

    for label in ["A", "B", "C", "D", "E"]:
        cleaned[f"has_{label}"] = cleaned["type"].str.contains(label, regex=False)

    cleaned["has_unfav"] = cleaned["has_B"] | cleaned["has_D"]
    return cleaned.sort_values(["liposome_name", "rank", "protein_name"]).reset_index(drop=True)


def order_stat_rank(df_one: pd.DataFrame, flag_col: str, k: int) -> float:
    ranks = df_one.loc[df_one[flag_col], "rank"].sort_values().tolist()
    if len(ranks) < k:
        return np.nan
    return ranks[k - 1]


def mean_rank_with_special_rules(df_one: pd.DataFrame, flag_col: str, k: int, empty_value: float) -> float:
    ranks = df_one.loc[df_one[flag_col], "rank"].sort_values().tolist()
    if not ranks:
        return float(empty_value)
    if k <= 0:
        return float(empty_value)
    if len(ranks) >= k:
        return float(np.mean(ranks[:k]))
    return float(np.mean(ranks))


def compute_features_for_one_liposome(df_one: pd.DataFrame) -> dict:
    df_one = df_one.sort_values(["rank", "protein_name"]).reset_index(drop=True)
    feature_dict = {}

    for window in WINDOWS:
        subset = df_one.loc[df_one["rank"] <= window]
        feature_dict[f"N_A_{window}"] = int(subset["has_A"].sum())
        feature_dict[f"N_C_{window}"] = int(subset["has_C"].sum())
        feature_dict[f"N_E_{window}"] = int(subset["has_E"].sum())
        feature_dict[f"N_unfav_{window}"] = int(subset["has_unfav"].sum())

    x = int(feature_dict["N_unfav_50"])
    feature_dict["N_Agood_50"] = feature_dict["N_A_50"]
    feature_dict["r_A_1"] = order_stat_rank(df_one, "has_A", 1)
    feature_dict["r_unfav_1"] = order_stat_rank(df_one, "has_unfav", 1)
    feature_dict["A_best_rank"] = feature_dict["r_A_1"]
    feature_dict["unfav_best_rank"] = feature_dict["r_unfav_1"]
    feature_dict["A_best_before_unfav_best"] = bool(
        not pd.isna(feature_dict["A_best_rank"])
        and not pd.isna(feature_dict["unfav_best_rank"])
        and feature_dict["A_best_rank"] < feature_dict["unfav_best_rank"]
    )

    feature_dict["unfav_topx_mean_rank"] = mean_rank_with_special_rules(
        df_one, "has_unfav", x, empty_value=51.0
    )
    feature_dict["A_topx_mean_rank"] = mean_rank_with_special_rules(
        df_one, "has_A", x, empty_value=52.0
    )

    feature_dict["pass_common"] = (
        feature_dict["N_Agood_50"] >= feature_dict["N_unfav_50"]
        and feature_dict["A_best_before_unfav_best"]
        and feature_dict["N_E_300"] >= 5
        and feature_dict["N_C_50"] >= 1
    )
    feature_dict["pass_rule_1"] = (
        feature_dict["pass_common"]
        and feature_dict["A_topx_mean_rank"] <= feature_dict["unfav_topx_mean_rank"]
    )
    feature_dict["pass_rule_2"] = (
        feature_dict["pass_common"]
        and feature_dict["A_topx_mean_rank"] <= (feature_dict["unfav_topx_mean_rank"] / 2.0)
    )
    feature_dict["pass_rule_3"] = (
        feature_dict["pass_common"]
        and feature_dict["A_topx_mean_rank"] <= (feature_dict["unfav_topx_mean_rank"] / 3.0)
    )
    feature_dict["pass_rule_4"] = (
        feature_dict["pass_common"]
        and feature_dict["A_topx_mean_rank"] <= (feature_dict["unfav_topx_mean_rank"] / 4.0)
    )
    feature_dict["pass_rule_5"] = (
        feature_dict["pass_common"]
        and feature_dict["A_topx_mean_rank"] <= (feature_dict["unfav_topx_mean_rank"] / 5.0)
    )
    return feature_dict


def build_feature_table(df: pd.DataFrame) -> pd.DataFrame:
    feature_rows = []
    for liposome_name, df_one in df.groupby("liposome_name", sort=True):
        feature_dict = compute_features_for_one_liposome(df_one)
        feature_dict["liposome_name"] = liposome_name
        feature_rows.append(feature_dict)
    return pd.DataFrame(feature_rows).sort_values("liposome_name").reset_index(drop=True)


def export_rule_outputs(feature_table: pd.DataFrame, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    keep_columns = [
        "liposome_name",
        "N_Agood_50",
        "N_unfav_50",
        "A_topx_mean_rank",
        "unfav_topx_mean_rank",
        "A_best_rank",
        "unfav_best_rank",
        "N_E_300",
        "N_C_50",
    ]

    outputs = [
        ("passed_rule_1.csv", "pass_rule_1"),
        ("passed_rule_2.csv", "pass_rule_2"),
        ("passed_rule_3.csv", "pass_rule_3"),
        ("passed_rule_4.csv", "pass_rule_4"),
        ("passed_rule_5.csv", "pass_rule_5"),
    ]
    for filename, rule_column in outputs:
        passed_df = feature_table.loc[feature_table[rule_column], keep_columns].copy()
        passed_df.to_csv(output_dir / filename, index=False, encoding="utf-8-sig")


def main():
    args = parse_args()
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)

    raw_df = load_input_tables(input_dir, args.pattern)
    cleaned_df = preprocess_table(raw_df)
    feature_table = build_feature_table(cleaned_df)
    export_rule_outputs(feature_table, output_dir)

    print(f"loaded rows: {len(raw_df)}")
    print(f"cleaned rows: {len(cleaned_df)}")
    print(f"liposome count: {feature_table.shape[0]}")
    print(f"output dir: {output_dir}")


if __name__ == "__main__":
    main()
