# Undervisited Radar: Rank the Next Roblox Breakout

Entry for the make.fun competition
`u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4`.

`main.py` (Python 3.13, standard library only, no network) reads one
snapshot from `/input/<id>.in` and writes `{"ranked": [...]}` to
`/output/<id>.out`: the eligible games (under 25,000 visits) most likely
to pass 100,000 visits within the next 30 days, likeliest first, at most
10 picks — or an empty list when the week looks like a no-breakout week.

## How it works

1. **Per-game trend.** For each game, a spike-robust log-linear fit over
   its 14 daily visit counts gives a recent level, a growth rate, and
   fit noise. Single-day spikes (one day > 4× the median of the others)
   are excluded from the fit, since spikes fade within days; new launches
   (≤ 4 days of history) are treated as their own class.
2. **30-day forecast.** A ridge regression (fitted on the 12 public
   practice snapshots) predicts log mean daily visits over the next 30
   days from level, growth, favorites share, session length, age,
   history length, and the week's platform drift. The breakout
   probability is the normal CDF of (predicted log future − log visits
   needed per day), with a per-class residual spread — launches are
   noisier than steady growers, which are noisier than flat games.
3. **Week kind.** The platform-wide median growth rate reveals the week:
   viral weeks drift up, normal weeks are flat, quiet weeks drift down,
   and no-breakout weeks drift down hardest (confirmed by the drift in
   total daily visits). A no-breakout week gets an empty list, which is
   the only way to score on it; otherwise the number of picks maximises
   the expected score over that kind's plausible breakout-count range.

## Results on the public examples (official checker, bar 0.4)

| example | score | | example | score |
|---|---|---|---|---|
| ex1 | 1.0000 ✓ | | p07 (viral) | 0.6930 ✓ |
| p01 (quiet) | 0.4693 ✓ | | p08 (viral) | 0.7968 ✓ |
| p02 (quiet) | 0.0000 ✗ | | p09 (viral) | 0.7631 ✓ |
| p03 (quiet) | 0.7654 ✓ | | p10 (none) | 1.0000 ✓ |
| p04 (normal) | 0.4704 ✓ | | p11 (none) | 1.0000 ✓ |
| p05 (normal) | 0.5087 ✓ | | p12 (none) | 1.0000 ✓ |
| p06 (normal) | 0.4292 ✓ | | | |

12 of 13 pass. p02 is the one miss: both of its breakouts are a
4-day launch and a moderate grower outranked by flashier launches —
in a quiet week with only 2 breakouts, that is a genuinely hard draw.

Deterministic (identical output bytes across runs) and fast (~0.08 s
per snapshot, far under the 2 s cap).
