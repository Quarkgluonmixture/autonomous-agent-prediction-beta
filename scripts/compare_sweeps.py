#!/usr/bin/env python3
"""Compare two sweeps and split the change into candidates vs selection policy.

`--old-policy` is what the older pack's prompt prescribed (CV-best single plus
the blend); `--new-policy` is what the harness does on its own when the agent
never claims a slot (better of the two best public scores). Running both
policies on both candidate pools separates "we built better candidates" from "we
stopped overriding the harness".
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_policies import bootstrap_sign, candidates, policies  # noqa: E402

REPO = Path(__file__).resolve().parent.parent


def score(entry: dict, policy: str) -> float:
    return policies(candidates(entry))[policy]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--old", default="submissions/01_starter/output/sweep_v6_backup/summary.json")
    parser.add_argument("--new", default="submissions/01_starter/output/sweep/summary.json")
    parser.add_argument("--old-policy", default="ours(CV-best + blend)")
    parser.add_argument("--new-policy", default="harness_default(pub top2)")
    args = parser.parse_args()

    old = json.loads((REPO / args.old).read_text())
    new = json.loads((REPO / args.new).read_text())
    shared = [
        name
        for name in sorted(old)
        if "error" not in old[name] and "error" not in new.get(name, {"error": 1})
    ]

    print(f"{'dataset':<10} {'old_pack':>9} {'new_pack':>9} {'total':>8} "
          f"{'policy':>8} {'models':>8}  {'new_oracle':>10} {'gap':>7}  best_candidate")
    columns: dict[str, list[float]] = {"total": [], "policy": [], "models": []}
    for name in shared:
        shipped_old = score(old[name], args.old_policy)
        shipped_new = score(new[name], args.new_policy)
        # Policy effect priced on the old pool, model effect on the new policy.
        policy_only = score(old[name], args.new_policy) - shipped_old
        model_only = shipped_new - score(old[name], args.new_policy)
        pool = candidates(new[name])
        best = max(pool, key=lambda c: pool[c]["private"])
        oracle = pool[best]["private"]
        columns["total"].append(shipped_new - shipped_old)
        columns["policy"].append(policy_only)
        columns["models"].append(model_only)
        print(f"{name:<10} {shipped_old:>9.4f} {shipped_new:>9.4f} {shipped_new - shipped_old:>+8.4f} "
              f"{policy_only:>+8.4f} {model_only:>+8.4f}  {oracle:>10.4f} "
              f"{oracle - shipped_new:>7.4f}  {best}")

    print(f"\nover {len(shared)} datasets:")
    for label, values in columns.items():
        array = np.array(values)
        mean, low, high = bootstrap_sign(array)
        print(f"  {label:<7} {mean:+.5f}  [90% {low:+.5f} .. {high:+.5f}]  "
              f"{int((array > 1e-6).sum())}W/{int((array < -1e-6).sum())}L")


if __name__ == "__main__":
    main()
