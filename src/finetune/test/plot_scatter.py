"""Compare lipid10 predictions with detected hard-corona proteins only."""
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from finetune.common import TEST, accession, config, correlations, parser, read_labels


def rank_comparison(predictions, measurements, eps):
    """Filter first, then compute both ranks within exactly the same proteins."""
    scores = predictions.loc[predictions["lipid"] == TEST,
                             ["Accession", "lipid", "predicted_score"]].copy()
    scores["Accession"] = scores["Accession"].map(accession)
    if scores["Accession"].duplicated().any():
        raise ValueError("Expected one aggregated score per lipid10 accession")
    scores["proportion"] = scores["Accession"].map(measurements)
    scores = scores.loc[(scores["proportion"] > eps) &
                        np.isfinite(scores["predicted_score"])].copy()
    for source, target in (("proportion", "true_rank"), ("predicted_score", "predicted_rank")):
        scores[target] = scores[source].rank(method="average", ascending=False)
    scores["rank_difference"] = scores["predicted_rank"] - scores["true_rank"]
    return scores.sort_values(["true_rank", "Accession"]).reset_index(drop=True)


def plot_scatter(comparison, metrics, output):
    x = comparison["true_rank"].to_numpy()
    y = comparison["predicted_rank"].to_numpy()
    with plt.rc_context({"font.sans-serif": ["DejaVu Sans"], "svg.fonttype": "none",
                         "pdf.fonttype": 42, "axes.unicode_minus": False}):
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.scatter(x, y, alpha=0.6, s=40, c=x, cmap="viridis")
        ax.plot(x, np.polyval(np.polyfit(x, y, 1), x), "r--", alpha=0.8, linewidth=2)
        ax.set_xlabel("Proportion Rank")
        ax.set_ylabel("Predict Rank")
        ax.set_title(f"Spearman ρ={metrics['spearman']:.3f}, "
                     f"p={metrics['spearman_p']:.3e}, n={len(x)}",
                     fontsize=12, fontweight="bold")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        for extension in ("png", "svg", "pdf"):
            fig.savefig(output / f"lipid10_scatter.{extension}", dpi=300, bbox_inches="tight")
        plt.close(fig)


def evaluate(predictions, data, output):
    measured = read_labels(data["raw"], [TEST])[TEST]
    comparison = rank_comparison(predictions, measured, data["eps"])
    output.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(output / "lipid10_rank_comparison.csv", index=False)
    metrics = correlations(comparison["proportion"].to_numpy(),
                           comparison["predicted_score"].to_numpy())
    metrics.update(lipid=TEST, eps=data["eps"],
                   measured_detections=sum(v > data["eps"] for v in measured.values()))
    pd.DataFrame([metrics]).to_csv(output / "metrics.csv", index=False)
    plot_scatter(comparison, metrics, output)
    print(f"{TEST} | n={metrics['n']} | Spearman={metrics['spearman']:.6f} | "
          f"p={metrics['spearman_p']:.3e} | Pearson={metrics['pearson']:.6f}")
    return metrics


def main():
    cli = parser(__doc__)
    cli.add_argument("--output", type=Path, help="Directory containing the protein predictions")
    args = cli.parse_args()
    cfg = config(args.config)
    output = args.output or cfg["test"]["output"]
    predictions = pd.read_csv(output / "lipid10_protein_predictions.csv",
                              dtype={"Accession": str}, float_precision="round_trip")
    evaluate(predictions, cfg["data"], output)


if __name__ == "__main__":
    main()
