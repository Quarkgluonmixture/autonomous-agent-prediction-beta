#!/usr/bin/env python3
"""Deterministic, fold-safe feature engineering for tabular binary classification.

Produces train_engineered.csv / test_engineered.csv next to the input data:

1. Mixed-type repair: object columns whose non-null values mostly parse as
   numbers become numeric columns (unparseable values -> NaN); the original
   string column is kept as categorical only if it still carries levels.
2. Missing indicators for columns with meaningful missingness.
3. Fold-safe target encoding for categorical columns: out-of-fold m-estimate
   encoding on train, full-train encoding applied to test. Never leaks the
   row's own label.

Run afterwards: train_baselines.py --train train_engineered.csv --test
test_engineered.csv (plus the usual sample argument).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold


def resolve_input(path_str: str) -> Path:
    """Resolve an input path even when run via run_skill_script.

    The ADK skill runner materializes scripts into a throwaway temp dir and
    chdirs there, so relative data paths break. The original working
    directory (where train.csv lives) is still on sys.path because the exec
    wrapper was launched from it — search there as a fallback.
    """
    path = Path(path_str)
    if path.exists() or path.is_absolute():
        return path
    for entry in [os.getcwd(), *sys.path]:
        candidate = Path(entry) / path
        if candidate.exists():
            return candidate
    return path


def resolve_target(
    explicit: str | None, target_file: str, train: pd.DataFrame, test: pd.DataFrame
) -> str:
    if explicit:
        return explicit
    path = resolve_input(target_file)
    if path.is_file():
        return path.read_text(encoding="utf-8").strip()
    train_only = [column for column in train.columns if column not in test.columns]
    if len(train_only) == 1:
        return train_only[0]
    raise ValueError(
        f"Could not infer target column (train-only columns: {train_only}); pass --target"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", default="train.csv")
    parser.add_argument("--test", default="test.csv")
    parser.add_argument("--target-file", default="target_col.txt")
    parser.add_argument("--target")
    parser.add_argument("--numeric-coerce-threshold", type=float, default=0.9)
    parser.add_argument("--missing-indicator-min-fraction", type=float, default=0.01)
    parser.add_argument("--target-encode-min-cardinality", type=int, default=25)
    parser.add_argument("--smoothing", type=float, default=20.0)
    parser.add_argument("--folds", type=int, default=5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_path = resolve_input(args.train)
    data_dir = train_path.resolve().parent
    train = pd.read_csv(train_path)
    test = pd.read_csv(resolve_input(args.test))
    target = resolve_target(args.target, args.target_file, train, test)

    y = train[target]
    features = [c for c in train.columns if c != target and c in test.columns]
    report: dict = {"target": target, "coerced_numeric": [], "missing_indicators": [],
                    "target_encoded": [], "dropped_identifier_like": []}

    identifier_like = [
        c for c in features
        if c.lower() in {"id", "index", "row_id"}
        or (not pd.api.types.is_numeric_dtype(train[c])
            and train[c].nunique(dropna=True) / max(len(train), 1) >= 0.995)
    ]
    report["dropped_identifier_like"] = identifier_like

    train_out = train.copy()
    test_out = test.copy()

    # 1. Mixed-type repair
    for c in features:
        if c in identifier_like or pd.api.types.is_numeric_dtype(train[c]):
            continue
        as_num = pd.to_numeric(train[c], errors="coerce")
        non_null = train[c].notna()
        if non_null.sum() == 0:
            continue
        parse_rate = float(as_num.notna()[non_null].mean())
        if parse_rate >= args.numeric_coerce_threshold:
            train_out[f"{c}__num"] = as_num
            test_out[f"{c}__num"] = pd.to_numeric(test[c], errors="coerce")
            residual_levels = train.loc[as_num.isna() & non_null, c].nunique()
            if residual_levels == 0:
                train_out = train_out.drop(columns=[c])
                test_out = test_out.drop(columns=[c])
            report["coerced_numeric"].append(
                {"column": c, "parse_rate": round(parse_rate, 4),
                 "kept_categorical_residual": residual_levels > 0}
            )

    # 2. Missing indicators
    for c in features:
        if c in identifier_like or c not in train_out.columns and f"{c}__num" not in train_out.columns:
            continue
        frac = float(train[c].isna().mean())
        if frac >= args.missing_indicator_min_fraction:
            train_out[f"{c}__missing"] = train[c].isna().astype(np.int8)
            test_out[f"{c}__missing"] = test[c].isna().astype(np.int8)
            report["missing_indicators"].append({"column": c, "train_missing_fraction": round(frac, 4)})

    # 3. Fold-safe target encoding for higher-cardinality categoricals
    global_mean = float(y.mean())
    categorical = [
        c for c in features
        if c not in identifier_like
        and c in train_out.columns
        and not pd.api.types.is_numeric_dtype(train_out[c])
        and train[c].nunique(dropna=True) >= args.target_encode_min_cardinality
    ]
    folds = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=42)
    for c in categorical:
        keys_train = train[c].astype(str).fillna("__nan__")
        keys_test = test[c].astype(str).fillna("__nan__")
        encoded = pd.Series(np.nan, index=train.index)
        for fit_idx, transform_idx in folds.split(train, y):
            stats = y.iloc[fit_idx].groupby(keys_train.iloc[fit_idx]).agg(["sum", "count"])
            smoothed = (stats["sum"] + args.smoothing * global_mean) / (stats["count"] + args.smoothing)
            encoded.iloc[transform_idx] = keys_train.iloc[transform_idx].map(smoothed).values
        encoded = encoded.fillna(global_mean)
        stats_full = y.groupby(keys_train).agg(["sum", "count"])
        smoothed_full = (stats_full["sum"] + args.smoothing * global_mean) / (
            stats_full["count"] + args.smoothing
        )
        train_out[f"{c}__te"] = encoded
        test_out[f"{c}__te"] = keys_test.map(smoothed_full).fillna(global_mean)
        report["target_encoded"].append({"column": c, "cardinality": int(train[c].nunique(dropna=True))})

    train_out.to_csv(data_dir / "train_engineered.csv", index=False)
    test_out.to_csv(data_dir / "test_engineered.csv", index=False)
    (data_dir / "feature_engineering_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    print(f"\nWrote {data_dir / 'train_engineered.csv'} ({train_out.shape}) and "
          f"{data_dir / 'test_engineered.csv'} ({test_out.shape})")


if __name__ == "__main__":
    main()
