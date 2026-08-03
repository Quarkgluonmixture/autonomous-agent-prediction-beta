#!/usr/bin/env python3
"""Train CPU-friendly, fold-safe baselines and emit valid prediction files."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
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


def read_csv(path: Path) -> pd.DataFrame:
    """Read a CSV, preferring pyarrow.

    pandas 2.3.3 segfaults outright on at least one test file in this dataset
    family (exit -11, no traceback, with the C engine, the python engine and
    chunked reads alike). pyarrow reads the same bytes to identical values.
    """
    try:
        return pd.read_csv(path, engine="pyarrow")
    except Exception:
        return pd.read_csv(path)
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OneHotEncoder,
    OrdinalEncoder,
    SplineTransformer,
    StandardScaler,
)


def rank_unit(values: np.ndarray) -> np.ndarray:
    """Map scores to ranks in [0, 1]; AUC only reads the ordering."""
    series = pd.Series(np.asarray(values, dtype=float))
    return (series.rank(method="average").to_numpy() - 1) / max(len(series) - 1, 1)


def combine(members: dict[str, np.ndarray], weights: dict[str, int]) -> np.ndarray:
    total = sum(weights.values())
    stacked = sum(members[name] * count for name, count in weights.items())
    return stacked / max(total, 1)


def hillclimb(
    members: dict[str, np.ndarray], truth: np.ndarray, rounds: int = 12
) -> dict[str, int]:
    """Greedy forward ensemble selection with replacement (Caruana et al.).

    Each round adds the single member that most improves AUC of the running
    average; repeated picks act as integer weights. Stops as soon as no member
    helps, so a lone strong model stays alone.
    """
    if len(np.unique(truth)) < 2:
        return {}
    weights: dict[str, int] = {}
    current = np.zeros(len(truth))
    best = -np.inf
    for _ in range(max(rounds, 1)):
        contender, contender_score = None, best
        for name, values in members.items():
            candidate = (current * sum(weights.values()) + values) / (sum(weights.values()) + 1)
            score = roc_auc_score(truth, candidate)
            if score > contender_score + 1e-9:
                contender, contender_score = name, score
        if contender is None:
            break
        weights[contender] = weights.get(contender, 0) + 1
        current = combine(members, weights)
        best = contender_score
    return weights


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", default="train.csv")
    parser.add_argument("--test", default="test.csv")
    parser.add_argument("--sample", default="sample_submission.csv")
    parser.add_argument("--target-file", default="target_col.txt")
    parser.add_argument("--target")
    parser.add_argument("--output-dir", default="baseline_outputs")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--hillclimb-rounds", type=int, default=12)
    parser.add_argument(
        "--max-seconds",
        type=float,
        default=600.0,
        help="Stop starting new models past this elapsed time; blends still run.",
    )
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

    train = read_csv(train_path)
    test = read_csv(resolve_input(args.test))
    sample = read_csv(resolve_input(args.sample))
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
    except ImportError:
        pass
    try:
        from xgboost import XGBClassifier

        models["xgboost"] = XGBClassifier(
            n_estimators=600,
            learning_rate=0.04,
            max_depth=6,
            min_child_weight=2.0,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=2.0,
            tree_method="hist",
            eval_metric="auc",
            random_state=42,
            n_jobs=-1,
        )
    except ImportError:
        pass

    # Model families outside the boosted-tree region. The visible sweep showed
    # tree variants land on nearly identical predictions, so extra parameter
    # settings add no diversity; a different function class does.
    models["mlp"] = MLPClassifier(
        hidden_layer_sizes=(64, 32),
        alpha=1e-3,
        learning_rate_init=3e-3,
        max_iter=400,
        early_stopping=True,
        n_iter_no_change=15,
        random_state=42,
    )
    if numeric:
        # Additive splines on the numeric columns: a linear model that can bend,
        # which is where logistic regression loses on this dataset family.
        models["spline_logistic"] = LogisticRegression(C=0.5, max_iter=3000, random_state=42)
    if len(model_features) >= 8:
        models["extra_trees_subspace"] = ExtraTreesClassifier(
            n_estimators=600,
            min_samples_leaf=4,
            max_features=0.35,
            bootstrap=True,
            max_samples=0.8,
            class_weight="balanced",
            n_jobs=-1,
            random_state=1234,
        )
    folds = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=42)
    prediction_name = prediction_column(sample, test, target)
    metrics = {"target": target, "prediction_column": prediction_name, "dropped_identifier_like": identifier_like, "models": {}}
    test_predictions = {}

    spline_preprocessor = ColumnTransformer(
        [
            (
                "numeric",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        (
                            "spline",
                            SplineTransformer(n_knots=5, degree=3, include_bias=False),
                        ),
                    ]
                ),
                numeric,
            ),
            ("categorical", onehot_pipe, categorical),
        ],
        remainder="drop",
    )

    preprocessors = {
        "logistic": linear_preprocessor,
        "spline_logistic": spline_preprocessor,
        "mlp": linear_preprocessor,
        "hist_gradient_boosting": nan_native_preprocessor,
        "hist_gradient_boosting_small": nan_native_preprocessor,
        "lightgbm": nan_native_preprocessor,
        "catboost": nan_native_preprocessor,
        "xgboost": nan_native_preprocessor,
    }
    fold_index = list(folds.split(x, y))
    y_values = y.to_numpy()
    oof_predictions: dict[str, np.ndarray] = {}

    def write(name: str, prediction: np.ndarray) -> None:
        submission = sample.copy()
        submission[prediction_name] = prediction
        submission.to_csv(output_dir / f"submission_{name}.csv", index=False)

    def fold_mean_auc(values: np.ndarray) -> float:
        """Fold-averaged AUC, so blends are comparable with single models.

        Single models report the mean of their per-fold scores; a blend scored
        as one pooled OOF vector is not the same quantity, and mixing the two
        would tilt every comparison toward the blends.
        """
        return float(
            np.mean(
                [
                    roc_auc_score(y_values[valid], values[valid])
                    for _, valid in fold_index
                    if len(np.unique(y_values[valid])) > 1
                ]
            )
        )

    # Cheapest and most reliable families first, so a wall-clock stop drops only
    # the extras. The agent submits this script's output as its floor, so the
    # floor arriving early matters more than the last model existing.
    priority = [
        "logistic",
        "extra_trees",
        "hist_gradient_boosting",
        "hist_gradient_boosting_small",
        "lightgbm",
        "catboost",
        "xgboost",
        "spline_logistic",
        "mlp",
        "extra_trees_subspace",
    ]
    ordered = sorted(models, key=lambda name: (priority.index(name) if name in priority else 99, name))
    started_at = time.monotonic()

    for name in ordered:
        estimator = models[name]
        elapsed = time.monotonic() - started_at
        if test_predictions and elapsed > args.max_seconds:
            metrics["models"][name] = {"skipped": f"time budget reached at {elapsed:.0f}s"}
            print(f"SKIPPED {name}: {elapsed:.0f}s elapsed > {args.max_seconds:.0f}s", flush=True)
            continue
        pipeline = Pipeline(
            [("preprocess", clone(preprocessors.get(name, preprocessor))), ("model", estimator)]
        )
        fold_scores = []
        fold_test_predictions = []
        oof = np.full(len(x), np.nan)
        try:
            for train_index, valid_index in fold_index:
                fold_pipeline = clone(pipeline)
                fold_pipeline.fit(x.iloc[train_index], y.iloc[train_index])
                valid_prediction = fold_pipeline.predict_proba(x.iloc[valid_index])[:, 1]
                oof[valid_index] = valid_prediction
                fold_scores.append(float(roc_auc_score(y.iloc[valid_index], valid_prediction)))
                fold_test_predictions.append(fold_pipeline.predict_proba(x_test)[:, 1])
        except Exception as error:  # one model must never sink the whole run
            metrics["models"][name] = {"error": f"{type(error).__name__}: {error}"}
            print(f"MODEL_FAILED {name}: {type(error).__name__}: {error}", flush=True)
            continue
        prediction = np.mean(fold_test_predictions, axis=0)
        test_predictions[name] = prediction
        oof_predictions[name] = oof
        write(name, prediction)
        metrics["models"][name] = {
            "fold_auc": fold_scores,
            "mean_auc": float(np.mean(fold_scores)),
            "std_auc": float(np.std(fold_scores)),
            "oof_auc": float(roc_auc_score(y_values, oof)),
        }

    if not test_predictions:
        raise RuntimeError("every model failed; cannot produce a submission")

    ranked = {name: rank_unit(values) for name, values in test_predictions.items()}
    ranked_oof = {name: rank_unit(values) for name, values in oof_predictions.items()}
    cv_of = {name: metrics["models"][name]["mean_auc"] for name in test_predictions}
    order = sorted(test_predictions, key=lambda name: cv_of[name], reverse=True)

    # Probability mean of the CV-best two: kept unchanged so the visible-sweep
    # history stays comparable across versions.
    top2 = order[:2]
    metrics["blend_components"] = top2
    write("blend", np.mean([test_predictions[name] for name in top2], axis=0))
    metrics["models"]["blend"] = {
        "mean_auc": fold_mean_auc(np.mean([ranked_oof[n] for n in top2], axis=0)),
        "components": top2,
    }

    # Rank averages. ROC AUC only reads the ordering, so averaging ranks rather
    # than probabilities keeps a well-separated model from being flattened by a
    # differently-calibrated peer.
    for label, members in (
        ("rank_top2", top2),
        ("rank_top3", order[:3]),
        ("rank_near_best", [n for n in order if cv_of[n] >= cv_of[order[0]] - 0.01]),
    ):
        members = list(dict.fromkeys(members))
        if len(members) < 2:
            continue
        write(label, rank_unit(np.mean([ranked[n] for n in members], axis=0)))
        metrics["models"][label] = {
            "mean_auc": fold_mean_auc(np.mean([ranked_oof[n] for n in members], axis=0)),
            "components": members,
        }

    # Greedy hill-climb on the out-of-fold ranks, with replacement so repeated
    # picks act as weights. Scored by cross-validated hill-climbing (weights
    # fitted on four folds, read on the fifth) because the in-sample selection
    # score is optimistic by construction.
    if len(ranked_oof) >= 2:
        weights = hillclimb(ranked_oof, y_values, rounds=args.hillclimb_rounds)
        if weights:
            honest = []
            for train_index, valid_index in fold_index:
                fold_weights = hillclimb(
                    {n: v[train_index] for n, v in ranked_oof.items()},
                    y_values[train_index],
                    rounds=args.hillclimb_rounds,
                )
                if not fold_weights:
                    continue
                held = combine({n: ranked_oof[n][valid_index] for n in fold_weights}, fold_weights)
                honest.append(float(roc_auc_score(y_values[valid_index], held)))
            write("hillclimb", rank_unit(combine(ranked, weights)))
            metrics["models"]["hillclimb"] = {
                "mean_auc": float(np.mean(honest)) if honest else float("nan"),
                "in_sample_auc": float(roc_auc_score(y_values, combine(ranked_oof, weights))),
                "weights": weights,
            }

    Path(output_dir / "cv_metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
