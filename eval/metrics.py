"""Test-set metrics.

FPR_gap and TPR_gap are the RMS, over identity groups, of
(rate in the group) - (pooled rate of the other groups in the same family).
no_identity is every test comment that mentions none of gender, race, or religion.
That bucket is reported on its own and is not part of the RMS.

A rate enters the gap only when it rests on min_count rows: FPR needs
min_count non-toxic rows in the group, TPR needs min_count toxic rows.
So FPR and TPR can cover different groups. Every group is still
listed under "subgroup".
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


def _pooled_rate(metrics, names, hit_key, miss_key, excluded):
    """Rate over the other kept groups, counts pooled."""
    others = [name for name in names if name != excluded]
    hits = sum(metrics[name][hit_key] for name in others)
    misses = sum(metrics[name][miss_key] for name in others)
    return hits / (hits + misses + 1e-8)


def _rate_gap(metrics, names, rate, hit_key, miss_key):
    """RMS gap, range, and pairwise differences for one rate."""
    value = {name: metrics[name][rate] for name in names}
    rest = {
        name: _pooled_rate(metrics, names, hit_key, miss_key, name)
        for name in names
    }
    squares = [(value[name] - rest[name]) ** 2 for name in names]
    return {
        f"{rate}_groups": names,
        rate: value,
        f"{rate}_neg": rest,
        f"{rate}_gap": math.sqrt(sum(squares) / len(names)),
        f"{rate}_range": max(value.values()) - min(value.values()),
        f"{rate}_pairwise": [
            [value[row] - value[col] for col in names] for row in names
        ],
    }


def fairness_summary(metrics, group, min_count):
    """RMS gap and range per rate, over groups with min_count rows.

    Returns None when either rate has fewer than two such groups.
    """
    columns = require_group(group)
    negatives = [
        name for name in columns
        if metrics[name]["FP"] + metrics[name]["TN"] >= min_count
    ]
    positives = [
        name for name in columns
        if metrics[name]["TP"] + metrics[name]["FN"] >= min_count
    ]
    if len(negatives) < 2 or len(positives) < 2:
        return None
    summary = {"min_count": min_count, "groups": negatives}
    summary.update(_rate_gap(metrics, negatives, "FPR", "FP", "TN"))
    summary.update(_rate_gap(metrics, positives, "TPR", "TP", "FN"))
    return summary


def evaluate_predictions(frame, predictions, group, threshold, min_count):
    subgroup = subgroup_metrics(frame, predictions, group, threshold)
    return {
        "overall": binary_metrics(frame["label"], predictions),
        "subgroup": subgroup,
        "fairness": fairness_summary(subgroup, group, min_count),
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
        print("  fairness gap unavailable (fewer than two groups pass min_count)")
        return
    print(
        f"  FPR_gap={fairness['FPR_gap']:.4f}  TPR_gap={fairness['TPR_gap']:.4f}"
        f"  FPR_range={fairness['FPR_range']:.4f}  TPR_range={fairness['TPR_range']:.4f}"
    )
    print(
        f"  gap groups (>= {fairness['min_count']} rows)"
        f"  FPR: {', '.join(fairness['FPR_groups'])}"
        f"  TPR: {', '.join(fairness['TPR_groups'])}"
    )
    print("  subgroup FPR / TPR / n")
    for group_name in report["subgroup"]:
        metrics = report["subgroup"][group_name]
        print(
            f"    {group_name:28}  FPR={metrics['FPR']:.4f}"
            f"  TPR={metrics['TPR']:.4f}  n={metrics['n_samples']}"
        )
