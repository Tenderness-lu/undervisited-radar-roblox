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
2. **Breakout probability.** A logistic regression (fitted on the 12
   public practice snapshots, chosen by leave-one-snapshot-out
   cross-validation) scores each eligible game from its level,
   extrapolated level, growth, favorites share, session length, age,
   history length, and the week's platform drift. In the practice data,
   breakouts concentrate in steady growers already near the needed daily
   rate with high favorites share; fading high-debut launches almost
   never break out and are heavily discounted.
3. **Week kind.** A posterior over none / quiet / normal / viral from
   three platform signals — the median growth of established games, the
   slope of total platform visits, and the summed breakout
   probabilities — with priors matching the hidden-set composition
   (6 quiet / 3 normal / 6 viral / 2 none). No-breakout weeks drift down
   hardest on every signal; the signals separate them from quiet weeks
   by a wide margin in the practice data.
4. **Pick count.** The list length maximises expected hidden-test points
   by seeded simulation: draw a week kind from the posterior, a breakout
   count from that kind's range, and which candidates break out
   (weighted by their odds), then score every list length against the
   0.2 / 0.4 / 0.6 pass bars. An empty list wins only when a
   no-breakout week is likely enough — the only way to score on one.

## Results on the public examples (official checker, bar 0.4)

| example | score | | example | score |
|---|---|---|---|---|
| ex1 | 1.0000 ✓ | | p07 (viral) | 0.6469 ✓ |
| p01 (quiet) | 0.4693 ✓ | | p08 (viral) | 0.8643 ✓ |
| p02 (quiet) | 0.2961 ✗ | | p09 (viral) | 0.7859 ✓ |
| p03 (quiet) | 0.7654 ✓ | | p10 (none) | 1.0000 ✓ |
| p04 (normal) | 0.5500 ✓ | | p11 (none) | 1.0000 ✓ |
| p05 (quiet/normal) | 0.8319 ✓ | | p12 (none) | 1.0000 ✓ |
| p06 (normal) | 0.6730 ✓ | | | |

12 of 13 pass; practice mean 0.740 (breakout weeks 0.654). p02 remains
the hard draw — a quiet week whose two breakouts are outranked by a
flashy 2-day launch that faded — but it improved from 0.0000 to 0.2961.
Leave-one-snapshot-out cross-validation (model refit without the tested
snapshot) gives mean 0.712, breakout-week mean 0.617, worst breakout
week 0.296, vs 0.658 / 0.544 / 0.000 for the previous version in-sample.

Deterministic (seeded simulation, identical output bytes across runs)
and fast (~0.2 s per snapshot, far under the 2 s cap).

Revision note: the module docstring now maps each pipeline stage to its
function, and `rank()` validates the snapshot shape up front. Both are
behavior-preserving — outputs on all 13 public cases are byte-identical
to the previous revision (dev total still 92/100).
