#!/usr/bin/env python3
"""Run the bundled baseline skill across all visible datasets and score them.

Produces a per-dataset table of CV / Public / Private AUC for each candidate,
saved as JSON and Markdown under submissions/01_starter/output/sweep/.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
from sklearn.metrics import roc_auc_score

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "competition_data" / "data"
TRAINER = (
    REPO
    / "submissions/01_starter/agent/skills/tabular-competition/scripts/train_baselines.py"
)
OUT = REPO / "submissions/01_starter/output/sweep"


def score(solution_path: Path, prediction_path: Path) -> dict[str, float]:
    solution = pd.read_csv(solution_path)
    prediction = pd.read_csv(prediction_path)
    merged = solution.merge(
        prediction[["row_id", "target"]],
        on="row_id",
        how="left",
        validate="one_to_one",
        suffixes=("_truth", "_prediction"),
    )
    scores = {
        "all": float(roc_auc_score(merged["target_truth"], merged["target_prediction"]))
    }
    for split, rows in merged.groupby("Usage"):
        scores[str(split)] = float(
            roc_auc_score(rows["target_truth"], rows["target_prediction"])
        )
    return scores


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--only",
        help="Comma-separated dataset names; results merge into any existing summary.json",
    )
    parser.add_argument(
        "--out",
        default=str(OUT),
        help="Output directory (use a fresh one when trialling a trainer change)",
    )
    parser.add_argument(
        "--trainer-arg",
        action="append",
        default=[],
        help="Extra flag passed through to train_baselines.py, repeatable",
    )
    cli = parser.parse_args()
    # Absolute: the trainer anchors relative output paths next to the data (its
    # skill-runner workaround), which would scatter results into the dataset dirs.
    out_root = Path(cli.out).resolve()

    datasets = sorted(d.name for d in DATA.iterdir() if d.name.startswith("train_"))
    if cli.only:
        wanted = set(cli.only.split(","))
        datasets = [d for d in datasets if d in wanted]
    results: dict[str, dict] = {}
    summary_path = out_root / "summary.json"
    if cli.only and summary_path.exists():
        results.update(json.loads(summary_path.read_text()))
    for name in datasets:
        dataset_dir = DATA / name
        out_dir = out_root / name
        out_dir.mkdir(parents=True, exist_ok=True)
        started = time.time()
        proc = subprocess.run(
            [
                sys.executable,
                str(TRAINER),
                "--train", str(dataset_dir / "train.csv"),
                "--test", str(dataset_dir / "test.csv"),
                "--sample", str(dataset_dir / "sample_submission.csv"),
                "--target", "target",
                "--output-dir", str(out_dir),
                *cli.trainer_arg,
            ],
            capture_output=True,
            text=True,
        )
        elapsed = time.time() - started
        if proc.returncode != 0:
            results[name] = {"error": proc.stderr[-2000:], "seconds": round(elapsed, 1)}
            print(f"{name}: FAILED after {elapsed:.0f}s", flush=True)
            continue
        cv = json.loads((out_dir / "cv_metrics.json").read_text())
        entry: dict = {
            "seconds": round(elapsed, 1),
            "cv": cv["models"],
            "blend_components": cv.get("blend_components"),
            "scores": {},
        }
        for candidate in cv["models"]:
            prediction_path = out_dir / f"submission_{candidate}.csv"
            if "error" in cv["models"][candidate] or not prediction_path.is_file():
                continue
            entry["scores"][candidate] = score(dataset_dir / "solution.csv", prediction_path)
        results[name] = entry
        best = max(entry["scores"], key=lambda c: entry["scores"][c]["Private"])
        print(
            f"{name}: done in {elapsed:.0f}s; "
            f"best private = {entry['scores'][best]['Private']:.5f} ({best})",
            flush=True,
        )

    out_root.mkdir(parents=True, exist_ok=True)
    results = dict(sorted(results.items()))
    (out_root / "summary.json").write_text(json.dumps(results, indent=2) + "\n")

    candidates: list[str] = []
    for entry in results.values():
        for candidate in entry.get("scores", {}):
            if candidate not in candidates:
                candidates.append(candidate)

    header = "| Dataset | " + " | ".join(
        [f"{c} CV" for c in candidates]
        + [f"{c} Priv" for c in candidates]
        + ["CV-best Priv", "Best", "Sec"]
    ) + " |"
    lines = [header, "|---|" + "---:|" * (header.count("|") - 2)]
    for name, entry in results.items():
        if "error" in entry:
            lines.append(f"| {name} | FAILED ({entry['seconds']}s) |")
            continue
        s = entry["scores"]
        cv = entry["cv"]

        def cell(candidate: str, field: str) -> str:
            if field == "cv":
                value = cv.get(candidate, {}).get("mean_auc")
            else:
                value = s.get(candidate, {}).get(field)
            return f"{value:.4f}" if isinstance(value, float) and value == value else "—"

        best = max(s, key=lambda c: s[c]["Private"])
        cv_best = max(s, key=lambda c: cv.get(c, {}).get("mean_auc", -1))
        cells = (
            [cell(c, "cv") for c in candidates]
            + [cell(c, "Private") for c in candidates]
            + [f"{s[cv_best]['Private']:.4f}", best, str(entry["seconds"])]
        )
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    (out_root / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
