import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import LinearRegression
from torch.nn import functional as F
from torchmetrics.functional.classification import binary_auroc


def contact_metrics(scores, labels):
    if not labels.numel():
        return {}
    positive = labels.bool()
    predicted = scores > 0.2
    tp = int((predicted & positive).sum())
    fp = int((predicted & ~positive).sum())
    fn = int((~predicted & positive).sum())
    tn = len(labels) - tp - fp - fn
    metrics = {
        "BCEloss": F.binary_cross_entropy(scores, labels).item(),
        "acc": (tp + tn) / len(labels),
        "auroc": float(binary_auroc(scores, labels.long())),
    }
    for label, correct, extra, missed in ((1, tp, fp, fn), (0, tn, fn, fp)):
        metrics[f"precision_{label}"] = correct / max(correct + extra, 1)
        metrics[f"recall_{label}"] = correct / max(correct + missed, 1)
        metrics[f"f1_{label}"] = 2 * correct / max(2 * correct + extra + missed, 1)
    return metrics


def affinity_metrics(prediction, target):
    x = prediction.double().numpy()
    y = target.double().numpy()
    metrics = {"rmse": float(np.sqrt(np.mean((x - y) ** 2))), "mae": float(np.abs(x - y).mean())}
    if len(y) > 1:
        fitted = LinearRegression().fit(x[:, None], y).predict(x[:, None])
        metrics["SD"] = float(np.sqrt(((y - fitted) ** 2).sum() / (len(y) - 1)))
        if np.ptp(x) and np.ptp(y):
            metrics["pearson"] = float(np.corrcoef(x, y)[0, 1])
            metrics["spearman"] = float(spearmanr(x, y).statistic)
    return metrics


def print_metrics(metrics):
    return ", ".join(f"{name}={value:.4f}" for name, value in metrics.items())
