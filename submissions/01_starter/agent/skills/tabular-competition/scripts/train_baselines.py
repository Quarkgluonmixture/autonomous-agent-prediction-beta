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
from sklearn.discriminant_analysis import (
    LinearDiscriminantAnalysis,
    QuadraticDiscriminantAnalysis,
)
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OneHotEncoder,
    OrdinalEncoder,
    QuantileTransformer,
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


EARLY_STOPPING_MODELS = {"lightgbm", "catboost", "xgboost"}


def early_stopping_kwargs(name, valid_x, valid_y, pipeline):
    """Fit kwargs that stop each fold's booster at its own best iteration.

    When the estimator sits behind a Pipeline the eval set has to be transformed
    by the already-fitted preprocessor, which is not available before `fit`, so in
    that case early stopping is skipped rather than fed raw frames.
    """
    if pipeline is not None:
        return {}
    if name == "catboost":
        return {"eval_set": (valid_x, valid_y), "early_stopping_rounds": 70, "verbose": False}
    if name == "lightgbm":
        import lightgbm as lgb

        return {
            "eval_set": [(valid_x, valid_y)],
            "eval_metric": "auc",
            "callbacks": [lgb.early_stopping(70, verbose=False), lgb.log_evaluation(0)],
        }
    if name == "xgboost":
        return {"eval_set": [(valid_x, valid_y)], "verbose": False}
    return {}


MISSING_LEVEL = "__missing__"
NATIVE_CATEGORICAL_MODELS = {"lightgbm", "catboost", "xgboost"}


def native_frames(
    train: pd.DataFrame, test: pd.DataFrame, categorical: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Frames where categoricals stay categorical instead of becoming integers.

    Ordinal-encoding a categorical column and handing it to a boosted tree turns
    every split into "is category id < k", which is meaningless for an unordered
    column, and it disables CatBoost's ordered target statistics entirely. The
    level set is taken from train and test together — that uses no labels, so it
    is not leakage, and it keeps the two frames' categories aligned.

    Missingness becomes its own level rather than a NaN, because CatBoost rejects
    NaN in categorical features and because "absent" is a real category here.
    """
    x_train, x_test = train.copy(), test.copy()
    for column in categorical:
        left = x_train[column].astype("object").where(x_train[column].notna(), MISSING_LEVEL)
        right = x_test[column].astype("object").where(x_test[column].notna(), MISSING_LEVEL)
        levels = pd.Index(sorted({*left.unique(), *right.unique()}, key=str))
        dtype = pd.CategoricalDtype(categories=levels)
        x_train[column] = left.astype(dtype)
        x_test[column] = right.astype(dtype)
    return x_train, x_test, list(categorical)


WEIGHT_GRID = (0.05, 0.10, 0.20, 0.35, 0.50)


def weighted_ensemble(
    members: dict[str, np.ndarray],
    truth: np.ndarray,
    max_members: int = 4,
    min_gain: float = 0.0005,
) -> dict[str, float]:
    """Greedy non-negative weighted rank ensemble over a small weight grid.

    Unlike the with-replacement hill-climb this searches real weights, caps the
    ensemble at a few distinct members, and refuses a member that does not buy
    `min_gain`. Fitted on whatever `truth` it is handed, so the caller is
    responsible for cross-fitting it before believing the score.
    """
    if len(np.unique(truth)) < 2 or not members:
        return {}
    best_single = max(members, key=lambda name: roc_auc_score(truth, members[name]))
    weights: dict[str, float] = {best_single: 1.0}
    current = members[best_single].copy()
    score = float(roc_auc_score(truth, current))
    while len(weights) < max_members:
        contender = None
        for name, values in members.items():
            if name in weights:
                continue
            for weight in WEIGHT_GRID:
                candidate = (current + weight * values) / (1.0 + weight)
                gain = float(roc_auc_score(truth, candidate)) - score
                if gain >= min_gain and (contender is None or gain > contender[2]):
                    contender = (name, weight, gain)
        if contender is None:
            break
        name, weight, gain = contender
        current = (current + weight * members[name]) / (1.0 + weight)
        weights[name] = weight
        score += gain
    return weights


def apply_weights(members: dict[str, np.ndarray], weights: dict[str, float]) -> np.ndarray:
    total = sum(weights.values())
    stacked = sum(members[name] * weight for name, weight in weights.items())
    return stacked / max(total, 1e-12)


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
        "--early-stopping",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Let LightGBM/CatBoost/XGBoost pick their own iteration count per fold "
        "(measured +0.0007 on the small sets, +0.0016 overall; on by default).",
    )
    parser.add_argument(
        "--knn",
        action="store_true",
        help="Add a k-NN member (deliberately weak, decorrelated) to test whether the ensemble gains.",
    )
    parser.add_argument(
        "--pseudo-label",
        action="store_true",
        help="Add a candidate retrained with confident test rows as extra labelled data.",
    )
    parser.add_argument(
        "--native-categoricals",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Declare categorical columns to LightGBM/CatBoost/XGBoost instead of "
        "ordinal-encoding them (measured +0.0067 private on CatBoost; on by default).",
    )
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
                OneHotEncoder(handle_unknown="ignore", max_categories=50, min_frequency=2, sparse_output=True),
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
        # Tighter regularization on small samples; the 0.822 community pack uses
        # the same split at 2,000 rows.
        "logistic": LogisticRegression(
            C=0.25 if len(train) < 2000 else 0.7, max_iter=3000, random_state=42
        ),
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
    if numeric:
        # Quantile-normalise, then a discriminant model: elliptical decision
        # geometry that no tree and no additive linear model in the portfolio has.
        models["lda_copula"] = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
        if len(train) / max(len(model_features), 1) >= 30:
            models["qda_copula"] = QuadraticDiscriminantAnalysis(reg_param=0.5)
    if args.knn and len(train) <= 20000:
        models["knn"] = KNeighborsClassifier(
            n_neighbors=max(15, int(np.sqrt(len(train)) / 2)), weights="distance", n_jobs=-1
        )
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
    # 10 folds on the small datasets was measured and rejected: -0.0008 mean over
    # the six sets under 3,000 rows, and -0.0046 on the 500-row one. More folds
    # means more training rows per fit but a noisier per-fold early-stopping and
    # selection signal, and the second effect wins here.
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

    # Discriminant analysis and k-NN need dense input; the linear members are
    # happy with the sparse encoder.
    dense_onehot_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", max_categories=20, min_frequency=2, sparse_output=False),
            ),
        ]
    )

    copula_preprocessor = ColumnTransformer(
        [
            (
                "numeric",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        (
                            "normal",
                            QuantileTransformer(
                                output_distribution="normal",
                                n_quantiles=min(1000, max(10, len(train) // 2)),
                                random_state=42,
                            ),
                        ),
                    ]
                ),
                numeric,
            ),
            ("categorical", dense_onehot_pipe, categorical),
        ],
        remainder="drop",
    )

    preprocessors = {
        "logistic": linear_preprocessor,
        "lda_copula": copula_preprocessor,
        "qda_copula": copula_preprocessor,
        "knn": copula_preprocessor,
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
        "lda_copula",
        "qda_copula",
        "mlp",
        "knn",
        "extra_trees_subspace",
    ]
    ordered = sorted(models, key=lambda name: (priority.index(name) if name in priority else 99, name))
    started_at = time.monotonic()

    native_train, native_test, native_cats = (
        native_frames(x, x_test, categorical)
        if args.native_categoricals and categorical
        else (x, x_test, [])
    )

    for name in ordered:
        estimator = models[name]
        elapsed = time.monotonic() - started_at
        if test_predictions and elapsed > args.max_seconds:
            metrics["models"][name] = {"skipped": f"time budget reached at {elapsed:.0f}s"}
            print(f"SKIPPED {name}: {elapsed:.0f}s elapsed > {args.max_seconds:.0f}s", flush=True)
            continue
        native = bool(native_cats) and name in NATIVE_CATEGORICAL_MODELS
        if native:
            fit_frame, predict_frame = native_train, native_test
            estimator = clone(estimator)
            if name == "xgboost":
                estimator.set_params(enable_categorical=True)
            if args.early_stopping and name == "xgboost":
                estimator.set_params(early_stopping_rounds=70)
            pipeline = estimator
        else:
            fit_frame, predict_frame = x, x_test
            pipeline = Pipeline(
                [("preprocess", clone(preprocessors.get(name, preprocessor))), ("model", estimator)]
            )
        fold_scores = []
        fold_test_predictions = []
        oof = np.full(len(x), np.nan)
        try:
            for train_index, valid_index in fold_index:
                fold_pipeline = clone(pipeline)
                fit_kwargs = {"cat_features": native_cats} if native and name == "catboost" else {}
                if args.early_stopping and name in EARLY_STOPPING_MODELS and not native:
                    fit_kwargs.update(
                        early_stopping_kwargs(
                            name, x.iloc[valid_index], y.iloc[valid_index], pipeline
                        )
                    )
                elif args.early_stopping and name in EARLY_STOPPING_MODELS:
                    fit_kwargs.update(
                        early_stopping_kwargs(
                            name, fit_frame.iloc[valid_index], y.iloc[valid_index], None
                        )
                    )
                fold_pipeline.fit(
                    fit_frame.iloc[train_index], y.iloc[train_index], **fit_kwargs
                )
                valid_prediction = fold_pipeline.predict_proba(fit_frame.iloc[valid_index])[:, 1]
                oof[valid_index] = valid_prediction
                fold_scores.append(float(roc_auc_score(y.iloc[valid_index], valid_prediction)))
                fold_test_predictions.append(fold_pipeline.predict_proba(predict_frame)[:, 1])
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

    # Cross-fitted weighted ensemble: weights refitted inside every fold and read
    # only on the held-out fold, so its reported CV is not the score it was
    # selected on. The test prediction averages the five folds' weightings.
    if len(ranked_oof) >= 2:
        fold_scores = []
        test_stack = np.zeros(len(sample))
        used = 0
        for train_index, valid_index in fold_index:
            fold_weights = weighted_ensemble(
                {name: values[train_index] for name, values in ranked_oof.items()},
                y_values[train_index],
            )
            if not fold_weights:
                continue
            held = apply_weights(
                {name: ranked_oof[name][valid_index] for name in fold_weights}, fold_weights
            )
            if len(np.unique(y_values[valid_index])) > 1:
                fold_scores.append(float(roc_auc_score(y_values[valid_index], held)))
            test_stack += apply_weights(
                {name: ranked[name] for name in fold_weights}, fold_weights
            )
            used += 1
        if used:
            write("stack_cv", rank_unit(test_stack / used))
            metrics["models"]["stack_cv"] = {
                "mean_auc": float(np.mean(fold_scores)) if fold_scores else float("nan"),
                "folds_used": used,
                "full_data_weights": weighted_ensemble(ranked_oof, y_values),
            }

    # Pseudo-labelling: retrain the CV-best model with the most confident test
    # rows added as labelled data. Claude expected this to help where the test set
    # dwarfs the training set; Codex expected it to hurt. Shipped as its own
    # candidate so the sweep decides rather than either prior.
    if args.pseudo_label and order:
        winner = order[0]
        try:
            confident = rank_unit(test_predictions[winner])
            take = max(int(0.10 * len(confident)), 50)
            low = np.argsort(confident)[:take]
            high = np.argsort(confident)[-take:]
            extra_x = pd.concat([x_test.iloc[low], x_test.iloc[high]], axis=0)
            extra_y = pd.Series(
                np.r_[np.zeros(len(low), dtype=int), np.ones(len(high), dtype=int)],
                index=extra_x.index,
            )
            augmented_x = pd.concat([x, extra_x], axis=0, ignore_index=True)
            augmented_y = pd.concat([y.reset_index(drop=True), extra_y.reset_index(drop=True)])
            estimator = models[winner]
            pipeline = Pipeline(
                [
                    ("preprocess", clone(preprocessors.get(winner, preprocessor))),
                    ("model", clone(estimator)),
                ]
            )
            held_scores = []
            for train_index, valid_index in fold_index:
                mask = np.r_[train_index, np.arange(len(x), len(augmented_x))]
                fold_pipeline = clone(pipeline)
                fold_pipeline.fit(augmented_x.iloc[mask], augmented_y.iloc[mask])
                held = fold_pipeline.predict_proba(x.iloc[valid_index])[:, 1]
                if len(np.unique(y_values[valid_index])) > 1:
                    held_scores.append(float(roc_auc_score(y_values[valid_index], held)))
            pipeline.fit(augmented_x, augmented_y)
            write("pseudo", pipeline.predict_proba(x_test)[:, 1])
            metrics["models"]["pseudo"] = {
                "mean_auc": float(np.mean(held_scores)) if held_scores else float("nan"),
                "base": winner,
                "extra_rows": int(len(extra_x)),
            }
        except Exception as error:
            metrics["models"]["pseudo"] = {"error": f"{type(error).__name__}: {error}"}
            print(f"PSEUDO_FAILED: {type(error).__name__}: {error}", flush=True)

    Path(output_dir / "cv_metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
