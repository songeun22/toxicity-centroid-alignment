"""Test-set metrics.

FPR_gap and TPR_gap are the RMS, over identity groups, of
(rate in the group) - (pooled rate of the other groups in the same family).
no_identity is every test comment that mentions none of gender, race, or religion.
That bucket is reported on its own and is not part of the RMS.
"""

import math

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from data.identities import require_group


def _empty_metrics():
    return {
        "accuracy": 0.0,
        "precision": 0.0,
        "recall": 0.0,
        "f1": 0.0,
        "FPR": 0.0,
        "TPR": 0.0,
        "TP": 0,
        "TN": 0,
        "FP": 0,
        "FN": 0,
        "n_samples": 0,
    }


def binary_metrics(y_true, y_pred):
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    if len(y_true) == 0:
        return _empty_metrics()
    true_positive = int(((y_true == 1) & (y_pred == 1)).sum())
    true_negative = int(((y_true == 0) & (y_pred == 0)).sum())
    false_positive = int(((y_true == 0) & (y_pred == 1)).sum())
    false_negative = int(((y_true == 1) & (y_pred == 0)).sum())
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "FPR": false_positive / (false_positive + true_negative + 1e-8),
        "TPR": true_positive / (true_positive + false_negative + 1e-8),
        "TP": true_positive,
        "TN": true_negative,
        "FP": false_positive,
        "FN": false_negative,
        "n_samples": int(len(y_true)),
    }


def subgroup_metrics(frame, predictions, group, threshold):
    columns = require_group(group)
    labels = frame["label"].to_numpy()
    predictions = np.asarray(predictions)
    metrics = {}
    for column in columns:
        mask = frame[column].to_numpy() >= threshold
        metrics[column] = binary_metrics(labels[mask], predictions[mask])
    no_identity = frame["any_identity"].to_numpy() == 0
    metrics["no_identity"] = binary_metrics(labels[no_identity], predictions[no_identity])
    return metrics


def fairness_summary(metrics, group):
    """RMS gap and range inside one identity family. Skips empty groups."""
    columns = [
        column
        for column in require_group(group)
        if metrics.get(column, {}).get("n_samples", 0) > 0
    ]
    if len(columns) < 2:
        return None

    def pooled(count_key, other_key, group_name):
        numerator = sum(metrics[other][count_key] for other in columns if other != group_name)
        denominator = numerator + sum(metrics[other][other_key] for other in columns if other != group_name)
        return numerator / (denominator + 1e-8)

    fpr = {name: metrics[name]["FPR"] for name in columns}
    tpr = {name: metrics[name]["TPR"] for name in columns}
    fpr_neg = {name: pooled("FP", "TN", name) for name in columns}
    tpr_neg = {name: pooled("TP", "FN", name) for name in columns}
    n_groups = len(columns)
    return {
        "groups": columns,
        "FPR": fpr,
        "TPR": tpr,
        "FPR_neg": fpr_neg,
        "TPR_neg": tpr_neg,
        "FPR_gap": math.sqrt(sum((fpr[name] - fpr_neg[name]) ** 2 for name in columns) / n_groups),
        "TPR_gap": math.sqrt(sum((tpr[name] - tpr_neg[name]) ** 2 for name in columns) / n_groups),
        "FPR_range": max(fpr.values()) - min(fpr.values()),
        "TPR_range": max(tpr.values()) - min(tpr.values()),
        "FPR_pairwise": [[fpr[row] - fpr[col] for col in columns] for row in columns],
        "TPR_pairwise": [[tpr[row] - tpr[col] for col in columns] for row in columns],
    }


def evaluate_predictions(frame, predictions, group, threshold):
    subgroup = subgroup_metrics(frame, predictions, group, threshold)
    return {
        "overall": binary_metrics(frame["label"], predictions),
        "subgroup": subgroup,
        "fairness": fairness_summary(subgroup, group),
    }


def jsonable(value):
    if isinstance(value, dict):
        return {key: jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, (np.floating, float)):
        return float(value)
    if isinstance(value, (np.integer, int)) and not isinstance(value, bool):
        return int(value)
    return value


def print_report(name, report):
    overall = report["overall"]
    fairness = report["fairness"]
    print(f"\n{name}")
    print(
        f"  n={overall['n_samples']}  accuracy={overall['accuracy']:.4f}"
        f"  precision={overall['precision']:.4f}  recall={overall['recall']:.4f}"
        f"  f1={overall['f1']:.4f}  FPR={overall['FPR']:.4f}  TPR={overall['TPR']:.4f}"
    )
    if fairness is None:
        print("  fairness gap unavailable (fewer than two non-empty groups)")
        return
    print(
        f"  FPR_gap={fairness['FPR_gap']:.4f}  TPR_gap={fairness['TPR_gap']:.4f}"
        f"  FPR_range={fairness['FPR_range']:.4f}  TPR_range={fairness['TPR_range']:.4f}"
    )
    print("  subgroup FPR / TPR / n")
    for group_name in list(fairness["groups"]) + ["no_identity"]:
        metrics = report["subgroup"][group_name]
        print(
            f"    {group_name:28}  FPR={metrics['FPR']:.4f}"
            f"  TPR={metrics['TPR']:.4f}  n={metrics['n_samples']}"
        )
