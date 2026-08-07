# Final results and post-mortem

The competition closed 2026-08-06 23:59 UTC. This is what the private
leaderboard showed, and what it says about the strategy this repo followed.

## Outcome

| | Score | Rank |
|---|---|---|
| Public leaderboard | 0.818 | 286 / 571 |
| **Private leaderboard** (final) | **0.780** | **131 / 571** |

Top private score in the whole competition: **0.783**.

## The private leaderboard is almost flat

571 teams landed in a 0.006-wide band, while the public leaderboard spread over
0.04:

| Private score | Teams |
|---|---|
| 0.783 | 1 |
| 0.782 | 26 |
| 0.781 | 28 |
| **0.780** | **241** |
| 0.779 | 138 |
| 0.778 | 48 |
| ≤ 0.777 | the rest |

At this compression a single AUC thousandth is worth ~100 places, and the gap
between first place and the 241-team modal band is 0.003.

## Public did not predict private

Joining both leaderboards by team (all 571 teams, `scripts/leaderboard_postmortem.py`):

- Spearman(public, private) across all teams: **0.404**
- Spearman within the competitive band (public ≥ 0.80, n = 475): **0.142**

Concretely:

| Public | → Private |
|---|---|
| #1 (0.830) | #361 (0.779) |
| #2 (0.829) | #424 (0.779) |
| #3 (0.828) | #337 (0.779) |
| #4 (0.828) | **#1 (0.783)** |

And in the other direction, 17 of the private top 20 sat between public rank 55
and 513 — including teams at public 0.790, 0.791 and 0.805, and four teams whose
entire campaign was a single submission.

Returns to iterating saturate early on private, but not on public (teams
bucketed by submission count):

| Submissions | n | mean public | mean private |
|---|---|---|---|
| 1 | 205 | 0.7904 | 0.7609 |
| 2–3 | 169 | 0.8104 | 0.7775 |
| 4–5 | 68 | 0.8158 | 0.7791 |
| 6–10 | 73 | 0.8178 | 0.7799 |
| 11–20 | 44 | 0.8214 | 0.7799 |
| 21+ | 12 | 0.8240 | 0.7802 |

The first three-to-five submissions buy real generalization. Everything past
that buys public score only.

## An open question about the mechanism

Late in the competition we adopted the model that public and private are the two
halves of one 10,000-row test split — which is verifiably true of the *inner*
split the agent sees during a run (`solution.csv` carries the `Usage` column).
The final standings do not fit that model at the leaderboard level:

- Our five submissions show a public-minus-private gap of 0.037–0.039 every
  time. Two random halves of one test set would not be offset that consistently.
- Public spreads over ~0.04 across teams; private over ~0.006. Halves of one
  split should show comparable dispersion.

A private score averaged over several hidden datasets, or drawn from a different
one, would explain both. We never confirmed which, and the distinction is not
observable from a submission's score alone — recording it as an open question
rather than a finding.

## What our own submissions scored

| Version | Uploaded | Public | Private |
|---|---|---|---|
| v3 — 4-model CV baseline + blend | 2026-07-13 | 0.817 | 0.780 |
| v6 — + LightGBM, CatBoost, NaN-native | 2026-07-14 | 0.817 | 0.779 |
| **v8 — fail-safe hardening (floor-first)** | 2026-07-15 | 0.816 | **0.782** |
| v9 — model breadth, rank/hillclimb blends, 2-stage optimizer | 2026-08-03 | 0.818 | 0.779 |
| v11 — native categoricals, per-fold early stopping, cross-fitted ensemble | 2026-08-04 | 0.817 | 0.780 |

**Our best private submission was the one with the *worst* public score.** v8 at
0.782 ties for private rank 2–27 (only one team scored higher, anywhere). It was
not among the two final submissions: no manual selection was made, so Kaggle
defaulted to the two highest *public* scores — v9 and a 0.817 — and v8 was
crowded out. Cost: 0.002 AUC, ~110 places.

## Lessons

1. **Two different leaderboards were called "public" and the distinction got
   lost.** Inside a single agent run, the harness exposes a public half of the
   inner test split, and community analysis showed the agent should trust it when
   picking among its own 30 candidate submissions. That result is about choosing
   *within one run*. It was extrapolated into "chase the outer Kaggle public
   leaderboard across agent versions", which the numbers above say was wrong.
   Same word, different ruler.

2. **A conclusion written in a document is not a decision made in the system.**
   The 2026-07-15 notes already read "modelling is maxed out, 0.817 is the public
   ceiling, bet on private robustness, current final submission = v8." The
   private leaderboard confirmed every clause of that. But "final submission =
   v8" was only ever a sentence in a file — nobody clicked it on Kaggle, and the
   default overrode it.

3. **The defensive work was the work that paid.** v8's only change over v6 was
   reliability: submit a floor candidate early, fall back to the tested baseline
   instead of debugging self-written code. It scored lowest on public and highest
   on private. The most common failure mode in this competition is an agent that
   burns 60 minutes and submits nothing — 205 single-submission teams averaged
   0.7609 private.

4. **Offline sweeps beat both leaderboards as a ruler.** The 16 visible datasets
   priced changes at ±0.002 with confidence intervals; public moved ±0.001 on
   changes worth far more, and private could not be seen at all until it was too
   late to act on.

## Reproducing these numbers

```bash
.venv/bin/kaggle competitions leaderboard \
  -c autonomous-agent-prediction-beta --download -p /tmp/lb

.venv/bin/python scripts/leaderboard_postmortem.py \
  --public-csv /tmp/lb/autonomous-agent-prediction-beta-publicleaderboard-*.csv

.venv/bin/kaggle competitions submissions -c autonomous-agent-prediction-beta
```

After a competition is finalized, the API's leaderboard *view* returns private
scores while the CSV *download* still returns the public board — which is what
makes the join above possible.
