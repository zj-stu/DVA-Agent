#!/usr/bin/env python3
"""Merge four full-validation shards and compute preregistered metrics."""

from __future__ import annotations

import argparse
import glob
import json
import os
import re

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)


LABELS = [
    "original",
    "textual_veracity_distortion",
    "visual_veracity_distortion",
    "cross_modal_consistency_distortion",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-root", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    files = sorted(
        glob.glob(os.path.join(args.input_root, "shard*", "results_records.jsonl"))
    )
    rows = []
    for path in files:
        match = re.search(r"/shard(\d+)/", path)
        if not match:
            raise ValueError(f"cannot identify shard from {path}")
        shard = int(match.group(1))
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                row["shard_idx"] = int(row["idx"])
                row["idx"] = shard * 250 + int(row["idx"])
                rows.append(row)
    rows.sort(key=lambda row: int(row["idx"]))
    if len(rows) != 1000:
        raise ValueError(f"expected 1000 records, got {len(rows)}")

    y_true = [row["gt"] for row in rows]
    y_pred = [row.get("pred_final") for row in rows]
    invalid = sum(
        bool(row.get("parse_failed")) or row.get("pred_final") not in LABELS
        for row in rows
    )
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=LABELS,
        zero_division=0,
    )
    accuracy = float(accuracy_score(y_true, y_pred) * 100)
    macro_f1 = float(f1.mean() * 100)
    metrics = {
        "records": len(rows),
        "invalid": invalid,
        "accuracy": accuracy,
        "macro_precision": float(precision.mean() * 100),
        "macro_recall": float(recall.mean() * 100),
        "macro_f1": macro_f1,
        "threshold": {
            "accuracy_gt_63": accuracy > 63.0,
            "macro_f1_gt_63": macro_f1 > 63.0,
            "invalid_eq_0": invalid == 0,
            "passed": accuracy > 63.0 and macro_f1 > 63.0 and invalid == 0,
        },
        "per_class": {
            label: {
                "precision": float(precision[index] * 100),
                "recall": float(recall[index] * 100),
                "f1": float(f1[index] * 100),
                "support": int(support[index]),
            }
            for index, label in enumerate(LABELS)
        },
        "confusion_matrix": {
            "labels": LABELS,
            "matrix": confusion_matrix(y_true, y_pred, labels=LABELS).tolist(),
            "row_gt_col_pred": True,
        },
        "method_invariants": {
            "training_free": True,
            "ground_truth_used_during_decision": False,
            "baseline_prediction_consumed": False,
            "label_producing_paths": 1,
            "external_search_mode": "offline_cached_only",
        },
    }
    os.makedirs(args.output_dir, exist_ok=True)
    with open(
        os.path.join(args.output_dir, "results_records.jsonl"),
        "w",
        encoding="utf-8",
    ) as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    with open(
        os.path.join(args.output_dir, "metrics.json"),
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(metrics, handle, ensure_ascii=False, indent=2)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
