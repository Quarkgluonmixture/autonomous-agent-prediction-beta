#!/usr/bin/env python3
"""Price the final-selection policies on the visible datasets.

The harness grades `max(Private)` over at most two selected submissions, and
fills any slot the agent did not claim with the best *public* score. Because
`solution.csv` ships the competition's own 5,000/5,000 Public/Private split, the
whole policy question is measurable offline: for every candidate the sweep
already recorded CV, Public and Private AUC.

Reads `submissions/01_starter/output/sweep/summary.json` (or --sweep) and reports
what each policy would have scored, plus a dataset bootstrap for sign stability.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
DEFAULT_SWEEP = REPO / "submissions/01_starter/output/sweep/summary.json"


def candidates(entry: dict) -> dict[str, dict]:
    """Return {name: {cv, public, private}} for one dataset.

    `blend` carries no CV score of its own; the agent's own rule treats it as a
    peer of the CV-best single model, so it is ranked by the mean CV of its two
    components — the number the agent could actually compute.
    """
    cv = entry["cv"]
    scores = entry["scores"]
    components = entry.get("blend_components") or []
    out: dict[str, dict] = {}
    for name, s in scores.items():
        if name == "blend":
            cv_proxy = (
                float(np.mean([cv[c]["mean_auc"] for c in components if c in cv]))
                if components
                else float("nan")
            )
        else:
            cv_proxy = cv[name]["mean_auc"]
        out[name] = {"cv": cv_proxy, "public": s["Public"], "private": s["Private"]}
    return out


def graded(picks: list[str], pool: dict[str, dict]) -> float:
    """The harness score: the better of the selected submissions on Private."""
    return max(pool[p]["private"] for p in picks)


def top_by(pool: dict[str, dict], key: str, n: int) -> list[str]:
    return sorted(pool, key=lambda name: pool[name][key], reverse=True)[:n]


def policies(pool: dict[str, dict]) -> dict[str, float]:
    by_public = top_by(pool, "public", len(pool))
    cv_best = top_by(pool, "cv", 1)[0]
    cv_top2 = top_by(pool, "cv", 2)

    # What our system.md step 8 actually prescribes: CV-best single + the blend.
    ours = [cv_best] + (["blend"] if "blend" in pool and "blend" != cv_best else cv_top2[1:2])

    # override_one: the agent claims one slot, the harness fills the other with
    # the best public submission it did not claim.
    filler = next((c for c in by_public if c != cv_best), cv_best)

    return {
        "harness_default(pub top2)": graded(by_public[:2], pool),
        "ours(CV-best + blend)": graded(ours, pool),
        "override_both(CV top2)": graded(cv_top2, pool),
        "override_one(CV-best + pub filler)": graded([cv_best, filler], pool),
        "single_best_public": graded(by_public[:1], pool),
        "oracle(best candidate)": graded(list(pool), pool),
    }


def bootstrap_sign(diffs: np.ndarray, draws: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Resample the datasets: mean, and the 5th/95th percentile of that mean."""
    rng = np.random.default_rng(seed)
    means = diffs[rng.integers(0, len(diffs), size=(draws, len(diffs)))].mean(axis=1)
    return float(diffs.mean()), float(np.percentile(means, 5)), float(np.percentile(means, 95))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sweep", default=str(DEFAULT_SWEEP))
    parser.add_argument("--baseline", default="harness_default(pub top2)")
    args = parser.parse_args()

    results = json.loads(Path(args.sweep).read_text())
    rows: dict[str, dict[str, float]] = {}
    n_train: dict[str, int] = {}
    for name, entry in sorted(results.items()):
        if "error" in entry or not entry.get("scores"):
            continue
        pool = candidates(entry)
        rows[name] = policies(pool)
        train_csv = REPO / "competition_data" / "data" / name / "train.csv"
        if train_csv.exists():
            with train_csv.open() as handle:
                n_train[name] = sum(1 for _ in handle) - 1

    names = list(next(iter(rows.values())))
    header = ["Dataset", "n_train"] + [n.split("(")[0] for n in names]
    print("| " + " | ".join(header) + " |")
    print("|---" * len(header) + "|")
    for dataset, scored in rows.items():
        cells = [dataset, str(n_train.get(dataset, "?"))] + [f"{scored[n]:.4f}" for n in names]
        print("| " + " | ".join(cells) + " |")

    print(f"\nMeans over {len(rows)} datasets (vs {args.baseline}):")
    base = np.array([scored[args.baseline] for scored in rows.values()])
    for policy in names:
        values = np.array([scored[policy] for scored in rows.values()])
        mean, low, high = bootstrap_sign(values - base)
        wins = int((values > base + 1e-9).sum())
        losses = int((values < base - 1e-9).sum())
        flag = "" if policy == args.baseline else f"  [90% {low:+.5f} .. {high:+.5f}]  {wins}W/{losses}L"
        print(f"  {policy:36s} {values.mean():.5f}   diff {mean:+.5f}{flag}")

    small = [d for d in rows if n_train.get(d, 10**9) < 5000]
    if small:
        print(f"\nSmall training sets (n_train < 5000 public rows): {', '.join(small)}")
        for policy in names:
            values = np.array([rows[d][policy] for d in small])
            base_small = np.array([rows[d][args.baseline] for d in small])
            print(f"  {policy:36s} {values.mean():.5f}   diff {values.mean() - base_small.mean():+.5f}")


if __name__ == "__main__":
    main()
