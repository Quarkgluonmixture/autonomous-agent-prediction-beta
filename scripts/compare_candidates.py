#!/usr/bin/env python3
"""Per-candidate private-AUC diff between two sweeps, plus a dev/holdout split.

`compare_sweeps.py` prices what we would actually ship. This one attributes the
change: it shows, candidate by candidate, whether a trainer change moved that
model's own private AUC — so "CatBoost got better" and "the ensemble picked
differently" do not get confused for each other.

The dev/holdout columns implement the protocol Codex proposed: decide on eight
datasets, then read the other eight as a held-out check on the decision itself.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
DEV = {f"train_{i:02d}" for i in range(1, 9)}


def load(path: str) -> dict:
    return json.loads((REPO / path).read_text())


def private(entry: dict, candidate: str) -> float | None:
    scores = entry.get("scores", {}).get(candidate)
    return scores["Private"] if scores else None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--old", default="submissions/01_starter/output/sweep/summary.json")
    parser.add_argument("--new", default="submissions/01_starter/output/sweep_v10_native/summary.json")
    args = parser.parse_args()

    old, new = load(args.old), load(args.new)
    shared = [n for n in sorted(old) if n in new and "error" not in old[n] and "error" not in new[n]]
    candidates: list[str] = []
    for name in shared:
        for candidate in new[name].get("scores", {}):
            if candidate not in candidates:
                candidates.append(candidate)

    print(f"{'candidate':<26} {'old':>8} {'new':>8} {'diff':>9} {'W/L':>7} {'dev':>9} {'holdout':>9}  n")
    for candidate in candidates:
        pairs = [
            (name, private(old[name], candidate), private(new[name], candidate))
            for name in shared
        ]
        both = [(n, o, v) for n, o, v in pairs if o is not None and v is not None]
        if both:
            diffs = np.array([v - o for _, o, v in both])
            dev = np.array([v - o for n, o, v in both if n in DEV])
            hold = np.array([v - o for n, o, v in both if n not in DEV])
            wins = int((diffs > 1e-6).sum())
            losses = int((diffs < -1e-6).sum())
            print(
                f"{candidate:<26} {np.mean([o for _, o, _ in both]):>8.4f} "
                f"{np.mean([v for _, _, v in both]):>8.4f} {diffs.mean():>+9.5f} "
                f"{wins:>3}/{losses:<3} {dev.mean() if len(dev) else float('nan'):>+9.5f} "
                f"{hold.mean() if len(hold) else float('nan'):>+9.5f}  {len(both)}"
            )
        else:
            only_new = [v for _, _, v in pairs if v is not None]
            if only_new:
                print(
                    f"{candidate:<26} {'—':>8} {np.mean(only_new):>8.4f} {'new':>9} "
                    f"{'':>7} {'':>9} {'':>9}  {len(only_new)}"
                )

    print("\nper-dataset best candidate (new sweep):")
    for name in shared:
        scores = new[name].get("scores", {})
        if not scores:
            continue
        best = max(scores, key=lambda c: scores[c]["Private"])
        tag = "dev" if name in DEV else "holdout"
        print(f"  {name:<10} {tag:<8} {best:<24} {scores[best]['Private']:.4f}")


if __name__ == "__main__":
    main()
