#!/usr/bin/env python3
"""Create a compact JSON profile for an unknown binary tabular dataset."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd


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


def resolve_output(path_str: str, data_dir: Path) -> Path:
    """Anchor relative outputs next to the data; the temp cwd gets deleted."""
    path = Path(path_str)
    if path.is_absolute():
        return path
    return data_dir / path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", default="train.csv")
    parser.add_argument("--test", default="test.csv")
    parser.add_argument("--sample", default="sample_submission.csv")
    parser.add_argument("--target-file", default="target_col.txt")
    parser.add_argument("--target")
    parser.add_argument("--output", default="dataset_profile.json")
    return parser.parse_args()


def resolve_target(
    explicit: str | None,
    target_file: str,
    train: pd.DataFrame,
    test: pd.DataFrame,
    sample: pd.DataFrame | None,
) -> str:
    """Resolve the target column without assuming target_col.txt exists.

    The evaluation sandbox only guarantees train.csv, test.csv, and
    sample_submission.csv, so fall back to schema inference.
    """
    if explicit:
        return explicit
    path = resolve_input(target_file)
    if path.is_file():
        return path.read_text(encoding="utf-8").strip()
    train_only = [column for column in train.columns if column not in test.columns]
    if len(train_only) == 1:
        return train_only[0]
    if sample is not None:
        candidates = [column for column in sample.columns[1:] if column in train_only]
        if len(candidates) == 1:
            return candidates[0]
    raise ValueError(
        f"Could not infer target column (train-only columns: {train_only}); pass --target explicitly"
    )


def scalar(value):
    if pd.isna(value):
        return None
    if isinstance(value, np.generic):
        return value.item()
    return value


def main() -> None:
    args = parse_args()
    train_path = resolve_input(args.train)
    data_dir = train_path.resolve().parent
    train = pd.read_csv(train_path)
    test = pd.read_csv(resolve_input(args.test))
    sample = None
    sample_path = resolve_input(args.sample) if args.sample else None
    if sample_path is not None and sample_path.is_file():
        sample = pd.read_csv(sample_path)
    target = resolve_target(args.target, args.target_file, train, test, sample)
    if target not in train.columns:
        raise ValueError(f"Target {target!r} is absent from training columns")

    features = [column for column in train.columns if column != target]
    common = [column for column in features if column in test.columns]
    missing_from_test = sorted(set(features) - set(test.columns))
    extra_in_test = sorted(set(test.columns) - set(features))
    numeric = train[common].select_dtypes(include=[np.number]).columns.tolist()
    categorical = [column for column in common if column not in numeric]

    column_profiles = {}
    identifier_like = []
    high_cardinality = []
    for column in common:
        series = train[column]
        unique = int(series.nunique(dropna=True))
        unique_ratio = unique / max(len(series), 1)
        is_named_identifier = column.lower() in {"id", "index", "row_id"}
        is_string_identifier = column in categorical and unique_ratio >= 0.98
        if is_named_identifier or is_string_identifier:
            identifier_like.append(column)
        if column in categorical and unique >= 100:
            high_cardinality.append(column)
        column_profiles[column] = {
            "dtype": str(series.dtype),
            "unique": unique,
            "unique_ratio": round(unique_ratio, 6),
            "train_missing_fraction": round(float(series.isna().mean()), 6),
            "test_missing_fraction": round(float(test[column].isna().mean()), 6),
        }

    numeric_drift = []
    for column in numeric:
        train_values = pd.to_numeric(train[column], errors="coerce")
        test_values = pd.to_numeric(test[column], errors="coerce")
        scale = float(train_values.std())
        standardized_mean_shift = (
            abs(float(train_values.mean()) - float(test_values.mean())) / scale
            if np.isfinite(scale) and scale > 0
            else 0.0
        )
        numeric_drift.append(
            {"column": column, "standardized_mean_shift": round(standardized_mean_shift, 6)}
        )
    numeric_drift.sort(key=lambda item: item["standardized_mean_shift"], reverse=True)

    unseen_categories = []
    for column in categorical:
        train_values = set(train[column].dropna().astype(str).unique())
        test_values = test[column].dropna().astype(str)
        unseen = ~test_values.isin(train_values)
        unseen_categories.append(
            {"column": column, "test_unseen_fraction": round(float(unseen.mean()), 6)}
        )
    unseen_categories.sort(key=lambda item: item["test_unseen_fraction"], reverse=True)

    numeric_correlations = []
    if pd.api.types.is_numeric_dtype(train[target]):
        correlations = train[numeric + [target]].corr(numeric_only=True)[target].drop(target)
        numeric_correlations = [
            {"column": column, "correlation": round(float(value), 6)}
            for column, value in correlations.abs().sort_values(ascending=False).head(20).items()
            if np.isfinite(value)
        ]

    target_counts = train[target].value_counts(dropna=False, normalize=True)
    profile = {
        "train_shape": list(train.shape),
        "test_shape": list(test.shape),
        "target": target,
        "target_distribution": {str(key): round(float(value), 6) for key, value in target_counts.items()},
        "feature_count": len(common),
        "numeric_feature_count": len(numeric),
        "categorical_feature_count": len(categorical),
        "missing_from_test": missing_from_test,
        "extra_in_test": extra_in_test,
        "duplicate_train_rows": int(train.duplicated().sum()),
        "identifier_like": identifier_like,
        "high_cardinality_categoricals": high_cardinality,
        "largest_numeric_mean_shifts": numeric_drift[:20],
        "largest_unseen_category_fractions": unseen_categories[:20],
        "largest_absolute_numeric_target_correlations": numeric_correlations,
        "columns": column_profiles,
    }
    output_path = resolve_output(args.output, data_dir)
    output_path.write_text(json.dumps(profile, indent=2, default=scalar) + "\n", encoding="utf-8")
    print(f"Profile written to {output_path}")
    print(json.dumps({key: profile[key] for key in ("train_shape", "test_shape", "target", "feature_count", "numeric_feature_count", "categorical_feature_count", "identifier_like", "high_cardinality_categoricals")}, indent=2))


if __name__ == "__main__":
    main()
