#!/usr/bin/env python3
"""Compare two sweep summary.json files and simulate the two-final selection policy."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def achieved(entry: dict) -> tuple[float, str]:
    """Private AUC achieved by finals = {CV-best single, blend} (best of the two)."""
    cv_best = max(entry["cv"], key=lambda m: entry["cv"][m]["mean_auc"])
    score = max(entry["scores"][cv_best]["Private"], entry["scores"]["blend"]["Private"])
    return score, cv_best


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--old", default="submissions/01_starter/output/sweep_v1/summary.json")
    parser.add_argument("--new", default="submissions/01_starter/output/sweep/summary.json")
    args = parser.parse_args()

    old = json.loads((REPO / args.old).read_text())
    new = json.loads((REPO / args.new).read_text())

    print(f"{'dataset':<10} {'v1_policy':>9} {'v2_policy':>9} {'delta':>8}  {'v2_oracle':>9} {'gap':>7}  v2_cv_best")
    deltas, gaps = [], []
    for name in sorted(old):
        if "error" in old[name] or "error" in new.get(name, {"error": 1}):
            print(f"{name:<10} ERROR")
            continue
        v1, _ = achieved(old[name])
        v2, cv_best = achieved(new[name])
        oracle = max(v["Private"] for v in new[name]["scores"].values())
        deltas.append(v2 - v1)
        gaps.append(oracle - v2)
        print(
            f"{name:<10} {v1:>9.4f} {v2:>9.4f} {v2 - v1:>+8.4f}  {oracle:>9.4f} {oracle - v2:>7.4f}  {cv_best}"
        )
    n = len(deltas)
    print(f"\nmean policy delta v2-v1: {sum(deltas)/n:+.5f}   improved on {sum(d > 1e-6 for d in deltas)}/{n}, regressed on {sum(d < -1e-6 for d in deltas)}/{n}")
    print(f"mean oracle gap (v2 policy vs v2 best candidate): {sum(gaps)/n:.5f}")


if __name__ == "__main__":
    main()
