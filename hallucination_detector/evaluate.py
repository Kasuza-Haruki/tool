from __future__ import annotations

from typing import Any


def calculate_metrics(predictions: list[dict[str, Any]], truth: list[dict[str, Any]]) -> dict[str, Any]:
    truth_by_id = {item["id"]: item for item in truth}
    tp = fp = fn = tn = 0
    false_positives: list[str] = []
    false_negatives: list[str] = []

    for pred in predictions:
        item_id = pred["id"]
        expected = bool(truth_by_id[item_id]["is_hallucination"])
        actual = bool(pred["is_hallucination"])

        if actual and expected:
            tp += 1
        elif actual and not expected:
            fp += 1
            false_positives.append(item_id)
        elif not actual and expected:
            fn += 1
            false_negatives.append(item_id)
        else:
            tn += 1

    total = tp + fp + fn + tn
    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    accuracy = (tp + tn) / total if total else 0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0

    return {
        "total": total,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "accuracy": round(accuracy, 4),
        "f1": round(f1, 4),
        "false_positives": false_positives,
        "false_negatives": false_negatives,
    }


def attach_truth_comparison(
    predictions: list[dict[str, Any]], truth: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    truth_by_id = {item["id"]: item for item in truth}
    compared: list[dict[str, Any]] = []

    for pred in predictions:
        gt = truth_by_id[pred["id"]]
        row = dict(pred)
        row["ground_truth_is_hallucination"] = gt["is_hallucination"]
        row["ground_truth_type"] = gt["hallucination_type"]
        row["is_correct"] = bool(pred["is_hallucination"]) == bool(gt["is_hallucination"])
        compared.append(row)

    return compared
