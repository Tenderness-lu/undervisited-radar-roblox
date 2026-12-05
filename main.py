#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot (one-line JSON) from /input/<id>.in and writes
{"ranked": [...]} to /output/<id>.out.

Approach (fitted on the 12 public practice snapshots, validated with
leave-one-snapshot-out cross-validation):
  * For every game, fit a spike-robust log-linear trend to its 14 daily
    visit counts and estimate its recent level, growth rate, and fit
    noise.  A logistic regression on level, extrapolated level, growth,
    favorites share, session length, age, history length, and the week's
    platform drift gives each eligible game's breakout probability.
    Steady growers near the needed daily rate with high favorites share
    dominate; fading high-debut launches are heavily discounted.
  * The week's kind (none / quiet / normal / viral) is a posterior from
    three platform signals -- the median growth of established games,
    the slope of total platform visits, and the summed breakout
    probabilities -- with priors matching the hidden-set composition.
    No-breakout weeks drift down hardest on every signal.
  * The number of picks maximises expected hidden-test points by
    simulation: draw a kind from the posterior, draw a breakout count
    from that kind's range, draw which candidates break out (weighted
    by their odds), and score every list length against the pass bars.
    An empty list wins only when a no-breakout week is likely enough.
Standard library only, no network, deterministic (seeded simulation).

Pipeline at a glance (one function per stage, in file order):
  1. `game_stats`  -- spike-robust per-game trend statistics: recent
     level (median of the last clean days), log-linear growth over the
     full window and the last week, fit noise, momentum, favorites
     share, and how far the level sits from the daily rate needed to
     reach 100,000 visits in 30 days.
  2. `features`    -- the 41-element feature vector fed to the logistic
     model.  Launch games (<= 4 days of history) get their own
     interaction terms throughout, because a fading high-debut launch
     behaves nothing like a steady grower at the same level.
  3. `kind_posterior` -- Bayes over the four week kinds from the three
     platform signals described above.
  4. `pick_count`  -- expected-points simulation over week kind and
     breakout outcomes; this is where the empty-list decision for
     likely no-breakout weeks comes from.
  5. `rank`        -- glue: score every eligible game, sort by
     probability, truncate to the simulated-optimal list length.
"""

import json
import math
import os
import random
import statistics
import sys

# Logistic-regression weights fitted on the 12 public practice snapshots
# (target: the game reaches 100,000 total visits within 30 days).
# Feature order is defined in `features()`.
WEIGHTS = [
    -10.375974, 0.424124, 0.573352, 0.170519,
    0.168057, 0.023510, 0.163809, -0.004248,
    0.188425, 0.125981, 0.906393, 0.465694,
    0.114596, 0.227502, 0.380522, 1.736617,
    0.455239, -0.418114, 0.186240, 0.253303,
    0.740280, 0.074195, 0.009810, 0.590709,
    0.368449, 0.088306, -0.040664, 0.084763,
    0.942127, 0.061267, 0.130777, 0.436639,
    0.931855, -0.655036, 0.222659, 0.218411,
    -0.004389, 0.162368, -0.279268, 0.007869,
    -0.905281,
]
# Week-kind model: prior, and (mean, sd) of each platform signal.
# Signals: median growth of established games, slope of log total
# platform visits, summed breakout probabilities.
KIND_PARAMS = {
    "none":   (2 / 17, (-0.0243, 0.007), (0.0008, 0.012), (2.23, 1.20)),
    "quiet":  (6 / 17, (-0.0068, 0.007), (0.0250, 0.012), (3.63, 1.27)),
    "normal": (3 / 17, (0.0010, 0.007),  (0.0215, 0.012), (5.35, 1.87)),
    "viral":  (6 / 17, (0.0255, 0.007),  (0.0560, 0.012), (11.74, 4.11)),
}
# Plausible breakout counts per week kind.
B_RANGE = {
    "quiet": (2, 3, 4),
    "normal": (4, 5, 6, 7, 8),
    "viral": (11, 12, 13, 14, 15, 16, 17, 18),
}
ELIGIBLE_MAX = 25000
BREAKOUT_TARGET = 100000


def _logslope(points):
    """Least-squares slope of log visits against day index."""
    n = len(points)
    if n < 2:
        return 0.0
    mx = sum(p[0] for p in points) / n
    my = sum(p[1] for p in points) / n
    den = sum((p[0] - mx) ** 2 for p in points)
    if den == 0:
        return 0.0
    return sum((p[0] - mx) * (p[1] - my) for p in points) / den


def _clip(x, lo, hi):
    return max(lo, min(hi, x))


def game_stats(g):
    """Spike-robust trend statistics for one game record."""
    d = g["daily_visits"]
    n = len(d)
    visits = g["visits"]
    nz_vals = [v for v in d if v > 0]
    med = statistics.median(nz_vals) if nz_vals else 0
    clean = []
    spike_last = False
    for i, v in enumerate(d):
        if v == 0:
            continue
        others = [d[j] for j in range(n) if j != i and d[j] > 0]
        omed = statistics.median(others) if others else 0
        if omed > 0 and v > 4 * omed:
            if i == n - 1:
                spike_last = True
            continue
        clean.append((i, math.log(v)))
    clean_vals = [d[i] for i, _ in clean]
    last5 = clean_vals[-5:] if clean_vals else []
    level = statistics.median(last5) if last5 else 0
    r = _logslope(clean)
    recent = [(i, y) for i, y in clean if i >= n - 7]
    r7 = _logslope(recent) if len(recent) >= 2 else r
    # Fit noise and momentum (recent level vs first-week level).
    pts = [(i, math.log(v)) for i, v in enumerate(d)
           if v > 0 and not (med > 0 and v > 4 * med)]
    if len(pts) >= 3:
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        m = len(xs)
        mx = sum(xs) / m
        my = sum(ys) / m
        den = sum((x - mx) ** 2 for x in xs)
        sl = sum((x - mx) * (y - my) for x, y in pts) / den if den else 0.0
        inter = my - sl * mx
        rsd = math.sqrt(sum((y - (inter + sl * x)) ** 2
                            for x, y in pts) / m)
    else:
        rsd = 0.0
    last3 = [v for v in d[-3:] if v > 0]
    first7 = [v for v in d[:7] if v > 0]
    if last3 and first7 and statistics.median(first7) > 0:
        mom = statistics.median(last3) / statistics.median(first7)
    else:
        mom = 1.0
    fav = (g["favorites"] / visits) if visits else 0.0
    need = (BREAKOUT_TARGET - visits) / 30.0
    return {
        "level": level,
        "r": r,
        "r7": r7,
        "fav": fav,
        "sess": g["avg_session_min"],
        "age": g["days_since_release"],
        "nz": len(nz_vals),
        "spike_last": 1.0 if spike_last else 0.0,
        "need": need,
        "rsd": rsd,
        "mom": mom,
        "log_l_need": math.log(max(level, 1) / need) if need > 0 else 0.0,
    }


def features(g, st, med_slope):
    """Feature vector for the breakout logistic regression."""
    d = g["daily_visits"]
    nz_vals = [v for v in d if v > 0]
    level = max(st["level"], 1)
    log_level = math.log(level)
    r = _clip(st["r"], -0.3, 0.3)
    r7 = _clip(st["r7"], -0.3, 0.3)
    extrap = log_level + 15.0 * _clip(st["r"], -0.15, 0.15)
    fav = st["fav"]
    sess = st["sess"] / 20.0
    launch = 1.0 if st["nz"] <= 4 else 0.0
    grow = 1.0 - launch
    log_last = math.log(max(d[-1], 1)) if d else 0.0
    log_max = math.log(max(nz_vals)) if nz_vals else 0.0
    req = _clip(-st["log_l_need"] / 15.0, -0.3, 0.3)
    return [
        1.0,
        log_level,
        extrap * grow,
        extrap * launch,
        r * grow,
        r * launch,
        r7 * grow,
        (r7 - r) * grow,
        fav,
        fav * grow,
        sess,
        sess * launch,
        math.log(st["age"]) if st["age"] > 0 else 0.0,
        st["nz"] / 14.0,
        st["spike_last"],
        med_slope * 10,
        st["log_l_need"],
        st["log_l_need"] * launch,
        max(0.0, r - 0.1) * grow,
        fav * r * 10 * grow,
        sess * r * 5 * grow,
        launch,
        st["rsd"],
        math.log(max(st["mom"], 0.05)),
        log_last * launch,
        g["visits"] / 25000.0,
        min(r, 0.0) * launch * 3,
        min(r, 0.0) * grow * 3,
        fav * 5,
        fav * sess * grow,
        fav * r * 10,
        sess * r * 5,
        1.0 if st["nz"] == 1 else 0.0,
        max(0.0, st["log_l_need"] + 1.0),
        (r - req) * grow,
        (r7 - req) * grow,
        (r - req) * launch,
        fav * fav * 10,
        sess * sess,
        log_last - log_level,
        log_max - log_last,
    ]


def _s(n):
    """Sum of 1/log2(i+1) for i = 1..n (the score denominator)."""
    return sum(1.0 / math.log2(i + 1) for i in range(1, n + 1))


def kind_posterior(med_est, total_slope, sum_p):
    """Posterior over week kinds from the three platform signals."""
    logp = {}
    for kind, (prior, me, ts, sp) in KIND_PARAMS.items():
        lp = math.log(prior)
        for val, (mu, sd) in ((med_est, me), (total_slope, ts), (sum_p, sp)):
            lp += -0.5 * ((val - mu) / sd) ** 2 - math.log(sd)
        logp[kind] = lp
    mx = max(logp.values())
    ex = {k: math.exp(v - mx) for k, v in logp.items()}
    tot = sum(ex.values())
    return {k: v / tot for k, v in ex.items()}


def pick_count(probs, post, nsim=3000):
    """Choose the list length maximising expected hidden-test points,
    by seeded simulation over week kind and breakout outcomes."""
    if not probs:
        return 0
    rng = random.Random(20261205)
    cand = probs[:40]
    odds = [p / max(1.0 - p, 1e-9) for p in cand]
    kinds = list(post)
    weights = [post[k] for k in kinds]
    max_k = min(10, len(probs))
    totals = [0.0] * 11
    for _ in range(nsim):
        kind = rng.choices(kinds, weights)[0]
        if kind == "none":
            totals[0] += 5.0
            continue
        b = rng.choice(B_RANGE[kind])
        # Exponential race: the b smallest keys are the breakouts.
        keys = [(-math.log(max(rng.random(), 1e-12)) / o if o > 0 else 1e18)
                for o in odds]
        hit = [False] * len(cand)
        for i in sorted(range(len(cand)), key=lambda i: keys[i])[:b]:
            hit[i] = True
        earned = 0.0
        for k in range(1, max_k + 1):
            if k - 1 < len(hit) and hit[k - 1]:
                earned += 1.0 / math.log2(k + 1)
            s = earned / _s(min(max(k, b), 10))
            totals[k] += 6.0 * (sum(1 for bar in (0.2, 0.4, 0.6)
                                    if s >= bar) / 3.0)
    return max(range(max_k + 1), key=lambda k: totals[k])


def rank(snapshot):
    """Rank eligible games by breakout probability, truncated to the
    expected-points-optimal list length (possibly empty).

    Raises ValueError on a malformed snapshot (not a mapping, or no
    "games" list); valid snapshots are scored exactly as before.
    """
    if not isinstance(snapshot, dict) or not isinstance(
            snapshot.get("games"), list):
        raise ValueError("snapshot must be a mapping with a 'games' list")
    games = snapshot["games"]
    if not games:
        return []
    stats = [game_stats(g) for g in games]
    med_slope = statistics.median([s["r"] for s in stats])
    est = [s["r"] for g, s in zip(games, stats)
           if g["visits"] >= ELIGIBLE_MAX]
    med_est = statistics.median(est) if est else 0.0
    ndays = len(games[0]["daily_visits"])
    totals = [sum(g["daily_visits"][day] for g in games
                  if day < len(g["daily_visits"])) for day in range(ndays)]
    total_slope = _logslope([(i, math.log(max(v, 1)))
                             for i, v in enumerate(totals)]) if totals else 0.0
    scored = []
    for g, st in zip(games, stats):
        if g["visits"] >= ELIGIBLE_MAX:
            continue
        z = sum(w * x for w, x in zip(WEIGHTS, features(g, st, med_slope)))
        p = 1.0 / (1.0 + math.exp(-_clip(z, -30.0, 30.0)))
        scored.append((p, g["id"]))
    scored.sort(key=lambda t: (-t[0], t[1]))
    probs = [p for p, _ in scored]
    post = kind_posterior(med_est, total_slope, sum(probs))
    k = pick_count(probs, post)
    return [gid for _, gid in scored[:k]]


def find_io(argv):
    """Resolve (input_path, output_path).

    Grading runs pass no arguments: /input holds exactly one <id>.in
    and the answer goes to /output/<id>.out.  Explicit paths may be
    given as argv[1] [argv[2]] (handy for local checks).
    """
    if len(argv) >= 3:
        return argv[1], argv[2]
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    if len(argv) >= 2:
        in_path = argv[1]
        stem = os.path.basename(in_path)
        if stem.endswith(".in"):
            stem = stem[:-3]
        return in_path, os.path.join(out_dir, stem + ".out")
    names = sorted(n for n in os.listdir(in_dir)
                   if n.endswith(".in") and
                   os.path.isfile(os.path.join(in_dir, n)))
    if not names:
        names = sorted(n for n in os.listdir(in_dir)
                       if n != "prompt.txt" and
                       os.path.isfile(os.path.join(in_dir, n)))
    if not names:
        raise FileNotFoundError("no input file found in %s" % in_dir)
    stem = names[0]
    if stem.endswith(".in"):
        stem = stem[:-3]
    return os.path.join(in_dir, names[0]), os.path.join(out_dir, stem + ".out")


def main(argv):
    in_path, out_path = find_io(argv)
    with open(in_path, "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)
    ranked = rank(snapshot)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": ranked}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
