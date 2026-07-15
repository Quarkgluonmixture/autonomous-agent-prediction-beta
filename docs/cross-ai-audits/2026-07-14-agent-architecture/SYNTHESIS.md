# Synthesis — Claude × Codex (gpt-5.5 high), 2026-07-14

Two independent passes (Claude wrote claude-take.md before reading Codex; Codex ran
zero-preset in an isolated dir so it could not read our repo/LOG). They converged
strongly.

## Agreed independently (high confidence)

1. **Declarative batch architecture is the right next move — but for reliability +
   budget efficiency, NOT as a guaranteed way to break public 0.817.** Both cited the
   same trace evidence: the agent wastes the scarce 60min/$2 writing+debugging its own
   code and running serial experiments. That waste is the real problem.
2. **0.817 is most likely a data/noise ceiling on the public dataset, not our agent's
   capability limit.** Don't chase public. Our offline +0.0072 (zero regressions) is
   more meaningful for private than the flat public score.
3. **Optimize the agent as a robust AutoML *policy*, evaluated on the 16 visible sets as
   a policy benchmark** (mean private AUC, worst-quartile, no-regression count) — not by
   chasing individual lucky models or the public LB.
4. **Final-two selection should be DIVERSE**, not two near-identical CV winners: one
   robust CV blend + one lower-correlation alternative. Diversity has real option value
   because private ≠ public.
5. **Public = canary/tie-breaker only.** Chasing 0.819+ is likely negative expected
   value for private rank.

## Unique to each (additive)

**Codex added (concrete, valuable):**
- A concrete file architecture: `profile.py` → `batch.yaml` (LLM-authored) →
  `train_batch.py` (CV, OOF, test preds, timing, failures) → `select.py` (blend/stack +
  correlation/diversity + pick 2) → compact `results.json`.
- A **meta-policy from profile stats**: small-n → stronger reg; high-cardinality → CatBoost/
  target/frequency encoding; mostly-numeric → HGB/LGBM/ET; high-missing → indicators +
  tree-heavy; imbalance → stratified, optimize AUC.
- **frequency/count encoding** and **rank-normalized blends** for AUC stability (I under-
  weighted both).
- **Leave-one-dataset-out** policy evaluation (stricter than my sweep — guards against
  overfitting the visible 16 at the *policy* level).

**Claude added (concrete, valuable):**
- **We are barely using the budget** — e2e runs used 4.6–11.7 min of 60, $0.05–0.22 of
  $2. The single most obvious waste, measured from our own traces. → the reclaimed budget
  should go to **seed ensembling (pure variance reduction), wider CV-judged grid, repeated
  CV**. Codex's "more completed experiments" overlaps but didn't quantify the idle budget.
- Seed ensembling as a specific, near-zero-risk lever (being verified offline now).

## No genuine disagreement on DIRECTION

Both independently land on the same destination: a deterministic declarative batch AutoML
agent, budget-fully-used, policy-evaluated on the 16 sets, diverse final selection, public
as canary. That agreement is high-confidence.

## The one real fork — for the user

Not *what* to build (agreed) but *how much to invest now, and in what order*, given 24
days left, ~2 submissions/day, we're already top-33%, and final rank is private:

- **A. Full declarative refactor now** (Codex's framing): rewrite skill into
  profile/batch/train/select scripts, strip the agent's code-writing tools, Golden-Rule
  prompt. ~3–5 days. One-time, fixes the root waste, one architecture carries every later
  improvement. Risk: large effort; may still be 0.817 on public.
- **B. Incremental first** (Claude's lean): on the *current* agent, first cash the
  low-risk high-confidence "use the budget" gains (seed ensembling + wider grid + repeated
  CV) + diverse selection, sweep-verify, THEN refactor. ~1 day to first gain, faster
  feedback, but leaves the code-writing-waste root unsolved until later.
- **C. Minimal**: accept v6, stop major investment, bet on private (v6's offline gains +
  reliability), spend only on tiny safe tweaks. Lowest effort.

They're not mutually exclusive (B → A is a natural path; A can embed B's budget/selection
ideas from day one). The decision is resource allocation, which is the user's call.

## Post-decision verification (2026-07-14): seed-ensembling claim partly falsified

User chose **B (incremental)**. I verified my #1 claim (seed ensembling) offline:
- train_13 (small): single 0.6187 ± 0.0015 → 6-seed avg 0.6200 (**+0.0013**)
- train_07 (medium): single 0.8300 ± 0.0004 → 6-seed avg 0.8308 (**+0.0008**)

Seed ensembling *does* lift, but only ~+0.001 — tree models have small seed variance, so
the gain is marginal (3 seeds captures it; 6 adds nothing). **Correction to my take:** the
real "use the budget" lever is NOT seed averaging but a **wider hyperparameter grid the CV
picks from per-dataset (adaptivity)**; seed averaging is a free-but-tiny add-on. B's first
concrete step is therefore: moderate wide grid (per-family shallow/medium/deep variants,
CV-selected) → sweep-verify at policy level → then diverse selection.
