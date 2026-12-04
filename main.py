#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot (one-line JSON) from /input/<id>.in and writes
{"ranked": [...]} to /output/<id>.out.

Approach (fitted on the 12 public practice snapshots):
  * For every game, fit a spike-robust log-linear trend to its 14 daily
    visit counts and estimate its recent level, growth rate, and fit noise.
  * A ridge regression predicts log(30-day future daily visits) from the
    level, growth, favorites share, session length, age, history length,
    and the week's platform drift.  The breakout probability is the
    normal CDF of (predicted log future - log needed daily visits) with a
    per-class residual spread (new launches are noisier than steady
    growers, which are noisier than flat games).
  * The week's kind is read off the platform-wide median growth rate:
    viral weeks drift up, normal weeks are flat, quiet weeks drift down,
    and no-breakout weeks drift down hardest.  A no-breakout week gets an
    empty list; otherwise the number of picks maximises the expected
    score over the breakout-count range of the week's kind.
Standard library only, no network, deterministic.
"""

import json
import math
import os
import statistics
import sys

# Ridge weights fitted on the 12 public practice snapshots (target:
# log of the game's mean daily visits over the 30 days after the
# snapshot).  Feature order is defined in `features()`.
WEIGHTS = [
    0.301736, 0.905931, 3.549304, 1.755254, 2.206047, -1.343256,
    1.563316, 0.12172, -0.045836, 0.525503, 0.583928, 0.505363,
    0.060675, 0.295123, 1.872171, 0.486607, 1.490254, 0.371598,
    -0.064306, 0.064306, -1.32909, -0.076602, -0.073327,
]
# Residual spread of the log-future fit, by game class.
SIGMA = {"launch": 0.9363, "grower": 0.6047, "flat": 0.5089}
# Plausible breakout counts per week kind (from the practice snapshots).
B_PRIOR = {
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


def features(st, med_slope):
    """Feature vector for the log-future regression (see WEIGHTS)."""
    is_launch = 1.0 if st["nz"] <= 4 else 0.0
    is_grow = 1.0 if st["nz"] >= 5 else 0.0
    r = st["r"]
    r7 = st["r7"]
    return [
        1.0,
        math.log(max(st["level"], 1)),
        r * is_grow,
        r * is_launch,
        r7 * is_grow,
        (r7 - r) * is_grow,
        st["fav"],
        st["sess"] / 20.0,
        math.log(st["age"]) if st["age"] > 0 else 0.0,
        st["nz"] / 14.0,
        st["spike_last"],
        med_slope * 10,
        st["log_l_need"],
        max(0.0, r - 0.2) * is_grow,
        st["fav"] * r * 10 * is_grow,
        (st["sess"] / 20.0) * r * 5 * is_grow,
        st["fav"] * is_launch,
        (st["sess"] / 20.0) * is_launch,
        is_launch,
        is_grow,
        st["rsd"],
        math.log(max(st["mom"], 0.05)),
        st["rsd"] * r * 5,
    ]


def _s(n):
    """Sum of 1/log2(i+1) for i = 1..n (the score denominator)."""
    return sum(1.0 / math.log2(i + 1) for i in range(1, n + 1))


def pick_count(probs, kind):
    """Choose how many top-ranked games to list, maximising the
    expected score over the week kind's plausible breakout counts."""
    if kind == "none":
        return 0
    prior = B_PRIOR[kind]
    best_k = 0
    best = -1.0
    for k in range(0, 11):
        if k > len(probs):
            break
        if k > 0 and probs[k - 1] < 0.03:
            break
        earned = sum(probs[i] / math.log2(i + 2) for i in range(k))
        exp = 0.0
        for b in prior:
            exp += earned / _s(min(max(k, b), 10))
        exp /= len(prior)
        if exp > best + 1e-12:
            best = exp
            best_k = k
    return best_k


def rank(snapshot):
    games = snapshot["games"]
    stats = [game_stats(g) for g in games]
    med_slope = statistics.median([s["r"] for s in stats]) if stats else 0.0
    # Platform-wide drift: slope of log total daily visits.
    ndays = len(games[0]["daily_visits"]) if games else 0
    totals = []
    for day in range(ndays):
        totals.append(sum(g["daily_visits"][day] for g in games
                          if day < len(g["daily_visits"])))
    total_slope = _logslope([(i, math.log(max(v, 1)))
                             for i, v in enumerate(totals)]) if totals else 0.0
    if med_slope <= -0.016 or (med_slope <= -0.010 and total_slope < 0.008):
        kind = "none"
    elif med_slope > 0.015:
        kind = "viral"
    elif med_slope > -0.002:
        kind = "normal"
    else:
        kind = "quiet"
    scored = []
    for g, st in zip(games, stats):
        if g["visits"] >= ELIGIBLE_MAX:
            continue
        pred = sum(w * x for w, x in zip(WEIGHTS, features(st, med_slope)))
        if st["nz"] <= 4:
            cls = "launch"
        elif st["r"] >= 0.05:
            cls = "grower"
        else:
            cls = "flat"
        sd = SIGMA[cls]
        p = 0.5 * (1.0 + math.erf(
            (pred - math.log(st["need"])) / (sd * math.sqrt(2.0)))) \
            if st["need"] > 0 else 0.0
        scored.append((p, g["id"]))
    scored.sort(key=lambda t: (-t[0], t[1]))
    probs = [p for p, _ in scored]
    k = pick_count(probs, kind)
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
