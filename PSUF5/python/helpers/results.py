"""Read and write the aggregate test results used in the PSUF5 notebook."""

import csv
from collections import defaultdict

import numpy as np


def save_results(directory, metrics, curves):
    """Export model metrics and ROC points without individual labels or scores."""
    with (directory / "metrics.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=metrics[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(metrics)
    with (directory / "roc_points.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["model", "fpr", "tpr"])
        for row, (fpr, tpr) in zip(metrics, curves):
            writer.writerows((row["model"], x, y) for x, y in zip(fpr, tpr))


def load_results(directory):
    """Reconstruct the table, confusion matrices and ROC curves from CSV files."""
    with (directory / "roc_points.csv").open(encoding="utf-8") as file:
        points = defaultdict(list)
        for row in csv.DictReader(file):
            points[row["model"]].append((float(row["fpr"]), float(row["tpr"])))

    metrics, matrices, curves = [], [], []
    with (directory / "metrics.csv").open(encoding="utf-8") as file:
        for row in csv.DictReader(file):
            name = row.pop("model")
            record = {"model": name}
            for key, value in row.items():
                record[key] = int(value) if key in {"epoch", "TN", "FP", "FN", "TP"} else float(value)
            cm = np.array([[record["TN"], record["FP"]], [record["FN"], record["TP"]]])
            fpr, tpr = np.array(points[name]).T
            area = np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2)
            if not np.allclose([area, cm.trace() / cm.sum()], [record["test_auc"], record["accuracy"]]):
                raise ValueError(f"Neskladni testni rezultati za model {name}.")
            metrics.append(record)
            matrices.append(cm)
            curves.append((fpr, tpr))
    return metrics, matrices, curves
