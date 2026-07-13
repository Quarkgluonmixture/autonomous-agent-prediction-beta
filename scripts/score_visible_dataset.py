#!/usr/bin/env python3
"""Score a prediction file against a visible meta-dataset solution."""

from __future__ import annotations

import argparse
import json

import pandas as pd
from sklearn.metrics import roc_auc_score


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--solution", required=True)
    parser.add_argument("--prediction", required=True)
    parser.add_argument("--id-column", default="row_id")
    parser.add_argument("--target", default="target")
    args = parser.parse_args()

    solution = pd.read_csv(args.solution)
    prediction = pd.read_csv(args.prediction)
    required_solution = {args.id_column, args.target}
    required_prediction = {args.id_column, args.target}
    if not required_solution.issubset(solution.columns):
        raise ValueError(f"Solution is missing {sorted(required_solution - set(solution.columns))}")
    if not required_prediction.issubset(prediction.columns):
        raise ValueError(f"Prediction is missing {sorted(required_prediction - set(prediction.columns))}")
    if prediction[args.id_column].duplicated().any():
        raise ValueError("Prediction contains duplicate IDs")

    merged = solution.merge(
        prediction[[args.id_column, args.target]],
        on=args.id_column,
        how="left",
        validate="one_to_one",
        suffixes=("_truth", "_prediction"),
    )
    prediction_column = f"{args.target}_prediction"
    truth_column = f"{args.target}_truth"
    if merged[prediction_column].isna().any():
        raise ValueError("Prediction is missing one or more solution IDs")

    scores = {
        "all": float(roc_auc_score(merged[truth_column], merged[prediction_column]))
    }
    if "Usage" in merged.columns:
        for split, rows in merged.groupby("Usage"):
            scores[str(split)] = float(
                roc_auc_score(rows[truth_column], rows[prediction_column])
            )
    print(json.dumps(scores, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
