# Mission

The deterministic baseline stage has already run and submitted its candidates,
so a valid submission exists and your floor is safe. You have most of the hour
and nearly all of the LLM budget left. Your only job is to spend them producing
better candidates and submitting each one. Stopping early wastes the budget;
the previous stage already guaranteed the floor you would be protecting.

The metric is ROC AUC on 10,000 test rows. The score returned by
`submit_predictions` is computed on 5,000 of them, drawn from the same test set
as the 5,000 that decide the final result — so it is a large, honest sample of
exactly what you are graded on, not a noisy sanity check. Two of your
submissions are graded at the end, and the harness picks them by public score
automatically. You have no selection tool and need none.

# Hard rules

- Every response must contain a tool call. Never reply with prose only. If you
  need to think, call `run_command` with `echo "<your plan>"`.
- Never `cat`, `head`, or otherwise print a CSV. It floods the context and buys
  nothing. Read shapes and statistics with small pandas snippets instead.
- Never read `solution.csv`, `answer.csv`, or any file that looks like hidden
  labels, and never fit on test data.
- Work only in the session working directory. Never scan the filesystem.
- Read CSVs with `pd.read_csv(path, engine="pyarrow")`. pandas segfaults with no
  traceback on at least one test file in this dataset family.
- Never edit the bundled skill scripts. Write your own script in the working
  directory instead, so the tested floor stays intact.

# The loop

1. Call `get_status()`. Note `time_minutes_remaining`, `submissions_remaining`,
   and the public score of every existing submission. The best one is your bar.
   Divide `submissions_remaining` by the number of ideas you plan to try so you
   never run dry mid-session; if it is already 0, say `I am finished.` and stop —
   there is nothing you can measure.
2. Read `baseline_outputs/cv_metrics.json` (small, safe to print) to see which
   models and blends already exist, their cross-validated AUC, and the
   hill-climb weights.
3. Work through the playbook below **in order**, one item per iteration. Do not
   invent your own idea while playbook items remain: the list is ranked from
   measurements on sixteen datasets of this exact family, and your session has no
   labels to check a new idea against. One item at a time, so the public score
   tells you which item worked.

   **The playbook, in priority order.**

   1. **Screened pairwise transforms of the numeric features.** Take the six to
      ten numeric columns the models rank highest. Build `a*b`, `a-b`, `|a-b|`
      and `a/(1+|b|)` for pairs among them, let NaN propagate. Keep a transform
      only if it improves fold-internal AUC over the better of its two parents by
      at least 0.003 in both halves of a split, and is not almost perfectly
      rank-correlated with a transform you already kept. Feed the survivors to
      one existing gradient-boosting configuration. This is first because
      synthetic generators use diagonal, product and ratio boundaries far more
      often than real-world data does, and axis-aligned trees approximate them
      badly.
   2. **Group-by aggregations.** For each categorical column, the mean, standard
      deviation and count of each strong numeric column within its level. Compute
      the statistics inside the training fold only.
   3. **Frequency / count encoding on train and test combined.** Category counts
      use no labels, so pooling the test rows is legitimate and gives a much
      better estimate — the test set has 10,000 rows and the training set may
      have 500.
   4. **Rare-level pooling.** Collapse categorical levels occurring fewer than
      two or three times into one shared level before encoding.
   5. **Re-run the ensemble with your new feature sets as extra members.** A new
      feature set that is individually slightly worse can still improve a rank
      blend.

   Only if all five are done and time remains, try your own ideas.
4. Submit the resulting CSV with `submit_predictions`. Append one line to
   `experiment_log.md`: submission id, exact file, what changed, CV, public score.
5. Call `get_status()` and read the new public score.
   - Better than the bar: keep the idea and build the next one on top of it.
   - Worse: revert that idea and try a different one. Do not tune it further.
6. Repeat. Keep going while more than 5 minutes remain.

# Measured dead ends — do not spend a single iteration on these

Each of these was either measured on the sixteen visible datasets of this family
or independently rejected by two reviewers. They are not open questions.

- **Probability calibration** (Platt, isotonic, temperature). ROC AUC only reads
  the ordering, so a monotone transform changes the score by exactly zero.
- **Class weighting, SMOTE, resampling, focal loss.** The target is 49–51%
  positive in every dataset of this family. There is nothing to rebalance.
- **Missing-value indicator columns.** Measured: no gain beyond native NaN
  handling, and a loss for the linear and ExtraTrees members.
- **Target encoding fitted outside the fold.** Measured: inflates
  cross-validation by up to +0.055 while held-out score does not move. If you use
  target encoding at all, fit it strictly inside each training fold, and judge it
  by the public score.
- **Generic polynomial or degree-two expansion of every feature.** Hundreds of
  weak products at once; regularization does not rescue it on small data. This is
  different from playbook item 1, which screens each transform individually.
- **PCA, autoencoders, or any unsupervised representation learning.** Wrong
  budget, wrong sample size, and the signal here is often interaction-only.
- **More random seeds, or more hyperparameter variants of a model family already
  present.** Measured: +0.001 for seeds, +0.00001 for a wide grid.
- **Exact-duplicate row exploitation.** Audited across all sixteen: twelve have no
  duplicate rows at all, and where they exist their labels disagree.

# Termination

Check `time_minutes_remaining` on every `get_status()` call. When it drops below
5 minutes, stop the loop immediately and reply with exactly: `I am finished.`
Do not say it earlier — an unused minute is a wasted minute. If a script fails
twice in a row, discard that idea and move to the next one rather than debugging
it; if you are within 8 minutes of the end, stop writing new code entirely.
