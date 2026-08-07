"""Post-mortem: did the public leaderboard predict the private one?

Pulls the final private leaderboard (Kaggle API) and the public leaderboard
(CSV export), joins them by team name, and reports rank correlation plus where
the private top-20 stood publicly.

Usage:
    .venv/bin/python scripts/leaderboard_postmortem.py \
        --public-csv /path/to/<competition>-publicleaderboard-<ts>.csv

Get the public CSV with:
    .venv/bin/kaggle competitions leaderboard -c <competition> --download -p <dir>
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import io
import re
import statistics

COMPETITION = "autonomous-agent-prediction-beta"


def fetch_private(competition: str) -> dict[str, tuple[int, float]]:
    """Rank -> (rank, score) by team name. After finalization this view is private."""
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    out: dict[str, tuple[int, float]] = {}
    token, rank = None, 0
    while True:
        buf = io.StringIO()
        # the SDK prints the next-page token to stdout instead of returning it
        with contextlib.redirect_stdout(buf):
            page = api.competition_leaderboard_view(
                competition, page_size=100, page_token=token
            )
        page = list(page or [])
        if not page:
            break
        for row in page:
            rank += 1
            out[str(row.team_name)] = (rank, float(row.score))
        match = re.search(r"Next Page Token = (\S+)", buf.getvalue())
        token = match.group(1) if match else None
        if not token:
            break
    return out


def read_public(path: str) -> dict[str, tuple[int, float, int]]:
    with open(path, encoding="utf-8-sig") as handle:
        return {
            row["TeamName"]: (
                int(row["Rank"]),
                float(row["Score"]),
                int(row["SubmissionCount"]),
            )
            for row in csv.DictReader(handle)
        }


def spearman(xs: list[float], ys: list[float]) -> float:
    def ranks(values: list[float]) -> list[int]:
        order = sorted(range(len(values)), key=lambda i: values[i])
        out = [0] * len(values)
        for position, index in enumerate(order):
            out[index] = position
        return out

    rx, ry = ranks(xs), ranks(ys)
    mx, my = statistics.mean(rx), statistics.mean(ry)
    num = sum((rx[i] - mx) * (ry[i] - my) for i in range(len(xs)))
    den = (
        sum((r - mx) ** 2 for r in rx) * sum((r - my) ** 2 for r in ry)
    ) ** 0.5
    return num / den


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--competition", default=COMPETITION)
    parser.add_argument("--public-csv", required=True)
    parser.add_argument("--band", type=float, default=0.80,
                        help="public-score floor for the 'competitive band' slice")
    args = parser.parse_args()

    private = fetch_private(args.competition)
    public = read_public(args.public_csv)
    common = [team for team in public if team in private]
    print(f"teams: public={len(public)} private={len(private)} joined={len(common)}")

    pub_scores = [public[t][1] for t in common]
    priv_scores = [private[t][1] for t in common]
    print(f"spearman(public, private), all teams = {spearman(pub_scores, priv_scores):.3f}")

    band = [t for t in common if public[t][1] >= args.band]
    print(
        f"spearman, public >= {args.band} (n={len(band)}) = "
        f"{spearman([public[t][1] for t in band], [private[t][1] for t in band]):.3f}"
    )

    print("\nprivate top-20 and where they stood on public:")
    for team in sorted(common, key=lambda t: private[t][0])[:20]:
        pr, ps = private[team]
        ur, us, subs = public[team]
        print(f"  private #{pr:>3} {ps:.3f} | public #{ur:>3} {us:.3f} | subs={subs:>2} | {team[:30]}")

    print("\npublic top-10 and where they landed on private:")
    for team in sorted(common, key=lambda t: public[t][0])[:10]:
        pr, ps = private[team]
        ur, us, _ = public[team]
        print(f"  public #{ur:>3} {us:.3f} -> private #{pr:>3} {ps:.3f} | {team[:30]}")


if __name__ == "__main__":
    main()
