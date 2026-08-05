#!/usr/bin/env python3
"""Run the community 0.822 portfolio script across the visible datasets.

Our sweep measures our own trainer; the leaderboard measures a whole agent. When
their agent outscores ours by more than the public half's noise, the first thing
worth knowing is whether their *models* are better on data we can actually check,
or whether the difference lives somewhere else entirely.

Their script discovers its inputs by globbing the working directory, so each
dataset is staged into a temp dir holding exactly the three files the sandbox
provides, and the emitted candidates are scored against `solution.csv` the same
way `sweep_baselines.py` scores ours.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pandas as pd
from sklearn.metrics import roc_auc_score

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "competition_data" / "data"
SKILL = REPO / "submissions/03_community_freeroll/agent/skills/robust-tabular/scripts"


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
    scores = {"all": float(roc_auc_score(merged["target_truth"], merged["target_prediction"]))}
    for split, rows in merged.groupby("Usage"):
        scores[str(split)] = float(roc_auc_score(rows["target_truth"], rows["target_prediction"]))
    return scores


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="submissions/01_starter/output/sweep_community")
    parser.add_argument("--only")
    cli = parser.parse_args()

    out_root = Path(cli.out).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    datasets = sorted(d.name for d in DATA.iterdir() if d.name.startswith("train_"))
    if cli.only:
        wanted = set(cli.only.split(","))
        datasets = [d for d in datasets if d in wanted]

    results: dict[str, dict] = {}
    for name in datasets:
        dataset_dir = DATA / name
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            for filename in ("train.csv", "test.csv", "sample_submission.csv"):
                shutil.copy(dataset_dir / filename, work / filename)
            for script in ("common.py", "run_portfolio.py", "quick_baseline.py"):
                shutil.copy(SKILL / script, work / script)
            started = time.time()
            proc = subprocess.run(
                [sys.executable, str(work / "run_portfolio.py")],
                cwd=work,
                capture_output=True,
                text=True,
                env={"ROBUST_TABULAR_WORKDIR": str(work), "PATH": "/usr/bin:/bin"},
            )
            elapsed = time.time() - started
            if proc.returncode != 0:
                results[name] = {"error": proc.stderr[-1500:], "seconds": round(elapsed, 1)}
                print(f"{name}: FAILED after {elapsed:.0f}s\n{proc.stderr[-500:]}", flush=True)
                continue
            manifest = {}
            for line in proc.stdout.splitlines():
                if line.startswith("PORTFOLIO_MANIFEST"):
                    payload = line.split(" ", 1)
                    if len(payload) == 2:
                        manifest = json.loads(payload[1])
            entry: dict = {"seconds": round(elapsed, 1), "scores": {}, "cv": {}}
            for candidate in sorted(work.glob("portfolio_*.csv")):
                key = candidate.stem.replace("portfolio_", "")
                entry["scores"][key] = score(dataset_dir / "solution.csv", candidate)
            for item in manifest.get("candidates", []):
                if isinstance(item, dict) and "kind" in item:
                    entry["cv"][item["kind"]] = {"mean_auc": item.get("cv_auc")}
            results[name] = entry
            best = max(entry["scores"], key=lambda c: entry["scores"][c]["Private"])
            print(
                f"{name}: done in {elapsed:.0f}s; best private = "
                f"{entry['scores'][best]['Private']:.5f} ({best}); "
                f"candidates = {len(entry['scores'])}",
                flush=True,
            )

    (out_root / "summary.json").write_text(json.dumps(dict(sorted(results.items())), indent=2) + "\n")


if __name__ == "__main__":
    main()
