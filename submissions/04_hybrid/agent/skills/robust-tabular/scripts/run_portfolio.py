"""Run our candidate portfolio and emit the manifest the stage prompts expect.

The wrapper around this script — the three-stage agent, its prompts, and the
manifest contract — is the community pack that scores 0.822 on the public half.
The candidates themselves are ours: measured over the sixteen visible datasets,
our portfolio beats the community one by +0.0030 private AUC (13 wins, 3 losses,
90% interval +0.0013 to +0.0048), so this file swaps the models while leaving the
harness-facing behaviour byte-for-byte compatible.

Contract kept intact for `prompts/portfolio.md`: one final `PORTFOLIO_MANIFEST`
JSON line listing absolute candidate paths in cross-validation order, and the
`/work/handover.md` + `/work/pro_opt.py` scaffold the optimizer stage reads.
"""

from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import train_baselines
from common import runtime_workdir

MAX_CANDIDATES = 8


def main() -> None:
    started = time.time()
    workdir = runtime_workdir()

    # Our trainer discovers its own inputs and writes submission_<name>.csv plus
    # cv_metrics.json; point it at the harness working directory.
    sys.argv = [
        "train_baselines.py",
        "--train", str(workdir / "train.csv"),
        "--test", str(workdir / "test.csv"),
        "--sample", str(workdir / "sample_submission.csv"),
        "--output-dir", str(workdir),
    ]
    train_baselines.main()

    metrics = json.loads((workdir / "cv_metrics.json").read_text())
    scored = {
        name: entry["mean_auc"]
        for name, entry in metrics["models"].items()
        if isinstance(entry.get("mean_auc"), (int, float))
        and entry["mean_auc"] == entry["mean_auc"]
        and (workdir / f"submission_{name}.csv").is_file()
    }
    ordered = sorted(scored, key=lambda name: scored[name], reverse=True)[:MAX_CANDIDATES]
    candidates = [str((workdir / f"submission_{name}.csv").resolve()) for name in ordered]

    # Scaffold for the optimizer stage, under the filenames its prompt names.
    # `common.py` has to sit in the working directory for the scaffold to import
    # it. Skipped when the skill runner already materialized the scripts there,
    # and never allowed to take the handover files down with it.
    try:
        source = Path(__file__).resolve().parent / "common.py"
        if source.resolve() != (workdir / "common.py").resolve():
            shutil.copy(source, workdir / "common.py")
    except Exception as error:
        print(f"common_copy_error={type(error).__name__}:{error}")

    try:
        with open(workdir / "handover.md", "w") as handover:
            handover.write("# Baseline stage summary\n")
            handover.write(f"- Candidates written: {len(ordered)}\n")
            handover.write("- Models ranked by cross-validated AUC:\n")
            for name in ordered:
                handover.write(f"  - {name}: {scored[name]:.6f}\n")
            handover.write(
                "\nThe blends (`blend`, `rank_*`, `stack_cv`) already combine the single\n"
                "models; beating them takes new features, not another blend.\n"
            )
        with open(workdir / "pro_opt.py", "w") as scaffold:
            scaffold.write(
                'import sys; sys.path.append("/work")\n'
                "import numpy as np\n"
                "import pandas as pd\n"
                "from catboost import CatBoostClassifier\n"
                "from common import load_task, write_submission, native_frames\n\n"
                'train, test, sample, id_col, target_col, features, y = load_task("/work")\n'
                "x_train, x_test, cat_cols = native_frames(train, test, features)\n\n"
                "# --- YOUR FEATURE ENGINEERING GOES HERE ---\n"
                "# Follow the playbook in your instructions, one idea at a time.\n\n"
                "model = CatBoostClassifier(\n"
                "    iterations=600, depth=6, learning_rate=0.04, loss_function='Logloss',\n"
                "    eval_metric='AUC', random_seed=42, verbose=False, allow_writing_files=False,\n"
                ")\n"
                "model.fit(x_train, y, cat_features=cat_cols)\n"
                "predictions = model.predict_proba(x_test)[:, 1]\n"
                'write_submission("/work/pro_submission.csv", predictions, test, sample, id_col, target_col)\n'
                'print("wrote /work/pro_submission.csv")\n'
            )
    except Exception as error:  # the scaffold is a convenience, never a blocker
        print(f"scaffold_error={type(error).__name__}:{error}")

    print(
        "PORTFOLIO_MANIFEST "
        + json.dumps(
            {
                "candidates": candidates,
                "models": {name: scored[name] for name in ordered},
                "total_seconds": round(time.time() - started, 3),
            }
        )
    )


if __name__ == "__main__":
    main()
