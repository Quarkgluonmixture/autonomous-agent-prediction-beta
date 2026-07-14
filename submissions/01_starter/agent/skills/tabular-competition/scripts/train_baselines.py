#!/usr/bin/env python3
"""Train CPU-friendly, fold-safe baselines and emit valid prediction files."""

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
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", default="train.csv")
    parser.add_argument("--test", default="test.csv")
    parser.add_argument("--sample", default="sample_submission.csv")
    parser.add_argument("--target-file", default="target_col.txt")
    parser.add_argument("--target")
    parser.add_argument("--output-dir", default="baseline_outputs")
    parser.add_argument("--folds", type=int, default=5)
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


def prediction_column(sample: pd.DataFrame, test: pd.DataFrame, target: str) -> str:
    if target in sample.columns:
        return target
    candidates = [column for column in sample.columns if column not in test.columns]
    if len(candidates) == 1:
        return candidates[0]
    if len(sample.columns) == 1:
        return sample.columns[0]
    raise ValueError(
        "Could not infer prediction column; inspect sample_submission.csv before continuing"
    )


def main() -> None:
    args = parse_args()
    np.random.seed(42)

    train_path = resolve_input(args.train)
    data_dir = train_path.resolve().parent
    output_dir = resolve_output(args.output_dir, data_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(train_path)
    test = pd.read_csv(resolve_input(args.test))
    sample = pd.read_csv(resolve_input(args.sample))
    target = resolve_target(args.target, args.target_file, train, test, sample)
    if target not in train.columns:
        raise ValueError(f"Target {target!r} is absent from training columns")
    if len(sample) != len(test):
        raise ValueError("Sample submission row count does not match test row count")

    features = [column for column in train.columns if column != target and column in test.columns]
    identifier_like = [
        column
        for column in features
        if column.lower() in {"id", "index", "row_id"}
        or (
            not pd.api.types.is_numeric_dtype(train[column])
            and train[column].nunique(dropna=True) / max(len(train), 1) >= 0.995
        )
    ]
    model_features = [column for column in features if column not in identifier_like]
    if not model_features:
        model_features = features

    x = train[model_features]
    x_test = test[model_features]
    y = train[target]
    numeric = x.select_dtypes(include=[np.number, "bool"]).columns.tolist()
    categorical = [column for column in model_features if column not in numeric]

    numeric_pipe = Pipeline([("imputer", SimpleImputer(strategy="median"))])
    categorical_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
            ),
        ]
    )
    preprocessor = ColumnTransformer(
        [("numeric", numeric_pipe, numeric), ("categorical", categorical_pipe, categorical)],
        remainder="drop",
    )

    # Gradient-boosting models handle NaN natively; imputing would erase the
    # missingness signal, which is often informative in this dataset family.
    nan_native_preprocessor = ColumnTransformer(
        [
            ("numeric", "passthrough", numeric),
            (
                "categorical",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                    encoded_missing_value=np.nan,
                ),
                categorical,
            ),
        ],
        remainder="drop",
    )

    scaled_numeric_pipe = Pipeline(
        [("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
    )
    onehot_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", max_categories=50, sparse_output=True),
            ),
        ]
    )
    linear_preprocessor = ColumnTransformer(
        [("numeric", scaled_numeric_pipe, numeric), ("categorical", onehot_pipe, categorical)],
        remainder="drop",
    )

    models = {
        "extra_trees": ExtraTreesClassifier(
            n_estimators=400,
            min_samples_leaf=2,
            max_features="sqrt",
            class_weight="balanced",
            n_jobs=-1,
            random_state=42,
        ),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            learning_rate=0.05,
            max_iter=300,
            max_leaf_nodes=31,
            l2_regularization=1.0,
            random_state=42,
        ),
        "logistic": LogisticRegression(C=1.0, max_iter=3000, random_state=42),
    }
    if len(train) < 3000:
        # Heavily regularized variant; on small data the default HGB sometimes
        # collapses and sometimes wins, so train both and let CV decide.
        models["hist_gradient_boosting_small"] = HistGradientBoostingClassifier(
            learning_rate=0.03,
            max_iter=1000,
            max_leaf_nodes=15,
            min_samples_leaf=30,
            l2_regularization=10.0,
            early_stopping=True,
            validation_fraction=0.15,
            random_state=42,
        )
    try:
        from lightgbm import LGBMClassifier

        # Spread wide (balanced + deep-aggressive); CV picks per dataset. A
        # shallow/regularized region is already covered by hist_gradient_boosting_small.
        models["lightgbm"] = LGBMClassifier(
            n_estimators=500,
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=20,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        )
        models["lightgbm_deep"] = LGBMClassifier(
            n_estimators=800,
            learning_rate=0.03,
            num_leaves=63,
            min_child_samples=10,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.7,
            reg_lambda=0.5,
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        )
    except ImportError:
        pass
    try:
        from catboost import CatBoostClassifier

        models["catboost"] = CatBoostClassifier(
            iterations=600,
            learning_rate=0.05,
            depth=6,
            l2_leaf_reg=3.0,
            random_seed=42,
            verbose=False,
            allow_writing_files=False,
            thread_count=-1,
        )
        models["catboost_deep"] = CatBoostClassifier(
            iterations=900,
            learning_rate=0.03,
            depth=8,
            l2_leaf_reg=1.0,
            random_seed=42,
            verbose=False,
            allow_writing_files=False,
            thread_count=-1,
        )
    except ImportError:
        pass
    folds = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=42)
    prediction_name = prediction_column(sample, test, target)
    metrics = {"target": target, "prediction_column": prediction_name, "dropped_identifier_like": identifier_like, "models": {}}
    test_predictions = {}

    preprocessors = {
        "logistic": linear_preprocessor,
        "hist_gradient_boosting": nan_native_preprocessor,
        "hist_gradient_boosting_small": nan_native_preprocessor,
        "lightgbm": nan_native_preprocessor,
        "lightgbm_deep": nan_native_preprocessor,
        "catboost": nan_native_preprocessor,
        "catboost_deep": nan_native_preprocessor,
    }
    for name, estimator in models.items():
        pipeline = Pipeline(
            [("preprocess", clone(preprocessors.get(name, preprocessor))), ("model", estimator)]
        )
        fold_scores = []
        fold_test_predictions = []
        for train_index, valid_index in folds.split(x, y):
            fold_pipeline = clone(pipeline)
            fold_pipeline.fit(x.iloc[train_index], y.iloc[train_index])
            valid_prediction = fold_pipeline.predict_proba(x.iloc[valid_index])[:, 1]
            fold_scores.append(float(roc_auc_score(y.iloc[valid_index], valid_prediction)))
            fold_test_predictions.append(fold_pipeline.predict_proba(x_test)[:, 1])
        prediction = np.mean(fold_test_predictions, axis=0)
        test_predictions[name] = prediction
        submission = sample.copy()
        submission[prediction_name] = prediction
        submission.to_csv(output_dir / f"submission_{name}.csv", index=False)
        metrics["models"][name] = {
            "fold_auc": fold_scores,
            "mean_auc": float(np.mean(fold_scores)),
            "std_auc": float(np.std(fold_scores)),
        }

    top2 = sorted(
        test_predictions, key=lambda name: metrics["models"][name]["mean_auc"], reverse=True
    )[:2]
    blend = np.mean([test_predictions[name] for name in top2], axis=0)
    metrics["blend_components"] = top2
    blend_submission = sample.copy()
    blend_submission[prediction_name] = blend
    blend_submission.to_csv(output_dir / "submission_blend.csv", index=False)
    Path(output_dir / "cv_metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
