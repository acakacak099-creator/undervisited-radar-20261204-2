#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot of game records from /input/<id>.in (or argv[1]) and writes
a ranked shortlist of at most 10 eligible game ids (under 25,000 visits) to
/output/<id>.out (or argv[2]) — the games most likely to pass 100,000 visits
within the 30 days after the snapshot.

Method: a logistic ranker over per-game features of the 14 daily visit counts
(recent level, growth over the active window and the last 7 days, last-week vs
first-week ratio, favorites share, session length, spike/variance penalties,
the daily rate still needed to reach 100k, a 30-day projection at the recent
growth rate, acceleration, days since release). The weights were fitted on the
12 public practice snapshots. A week gate outputs an empty list when the week
looks like a no-breakout week (platform drifting down, few games growing).
The pick count (0-10) is chosen by a greedy expected-score rule against the
expected number of breakouts for the week's kind.

Python 3.13, standard library only. Deterministic: two runs on the same
snapshot write byte-identical output. Offline: no network access.
"""

import json
import math
import os
import sys

# Fitted on the 12 public practice snapshots (logistic regression, standardized
# features; LOSO-tuned lam=0.3, positive-class weight 5.0; 2000 iterations).
# Tuning pass (leave-one-snapshot-out): lam 0.3 beats 1.0/3.0/10.0; the
# pick-count shrink and expected-breakout counts below were tuned the same way.
# Feature order matches game_features() below (23 features).
WEIGHTS = [1.4186, 0.4415, 0.4235, 0.1162, 0.5306, 0.2606, -2.0293, -2.0416,
           -0.7146, -0.0866, -0.1561, -0.5695, -0.1259, 1.3530, 1.2092,
           -0.1323, -0.1323, 0.5396, 0.4415, 0.2601, 1.6298, -0.4444, -0.6597]
BIAS = -5.0960
MEAN = [4.7122, 0.0160, 0.1791, 1.0811, 0.0525, 13.8987, 2.1344, 0.7400,
        0.0999, 8.0458, 0.0897, 3.5728, 8.0603, 0.3517, 4.6248, 14.1986,
        2.6857, 1.4755, 0.4796, 2.3533, 0.1756, 0.1235, 0.1427]
STD = [1.5461, 0.1002, 0.4147, 1.9313, 0.0298, 7.7481, 2.7336, 0.7916,
       0.1673, 0.0715, 0.5376, 1.5817, 1.3150, 0.2664, 1.5022, 10.9288,
       10.9288, 2.4219, 3.0053, 0.6220, 1.0154, 0.2043, 0.1788]
SHRINK = 1.5


def slope_log(xs):
    """Slope of log(x + 1) against day index (per-day log growth rate)."""
    n = len(xs)
    if n < 2:
        return 0.0
    ys = [math.log(x + 1.0) for x in xs]
    mx = (n - 1) / 2.0
    my = sum(ys) / n
    num = sum((i - mx) * (y - my) for i, y in enumerate(ys))
    den = sum((i - mx) ** 2 for i in range(n))
    return num / den if den else 0.0


def game_features(g):
    """19 features from one game record. Order matches WEIGHTS/MEAN/STD."""
    d = [float(x) for x in g["daily_visits"]]
    n = len(d)
    visits = float(g["visits"])
    fav = float(g["favorites"])
    sess = float(g["avg_session_min"])
    days = float(g["days_since_release"])
    last3 = sum(d[-3:]) / min(3, n)
    last7 = sum(d[-7:]) / min(7, n)
    first7 = sum(d[:7]) / min(7, n)
    first3 = sum(d[:3]) / min(3, n)
    mean_d = sum(d) / n
    first_nz = 0
    for i, v in enumerate(d):
        if v > 0:
            first_nz = i
            break
    active = d[first_nz:]
    g_active = slope_log(active)
    g_last7 = slope_log(d[-7:])
    g_first7 = slope_log(d[:7])
    accel = g_last7 - g_first7
    need = max((100000.0 - visits) / 30.0, 1.0)
    spike = (max(d) / last3) if last3 > 0 else 0.0
    if mean_d > 0:
        var = sum((x - mean_d) ** 2 for x in d) / n
        cv = math.sqrt(var) / mean_d
    else:
        cv = 0.0
    if g_last7 > 0.005:
        proj30 = last3 * (math.exp(30.0 * g_last7) - 1.0) / g_last7
    else:
        proj30 = last3 * 30.0
    proj_total = visits + proj30
    n_active = sum(1 for x in d if x > 0)
    prev3 = sum(d[-4:-1]) / 3.0 if n >= 4 else (sum(d[:-1]) / max(n - 1, 1))
    momentum = math.log((d[-1] + 1.0) / (prev3 + 1.0))
    g_full = slope_log(d)
    last_share = d[-1] / max(sum(d), 1.0)
    return [
        math.log(last3 + 1.0),
        g_active,
        g_last7,
        math.log((last7 + 1.0) / (first7 + 1.0)),
        fav / max(visits, 1.0),
        sess,
        spike,
        cv,
        last3 / need,
        math.log(need),
        accel,
        math.log(days),
        math.log(visits + 1.0),
        sum(d[-3:]) / max(sum(d), 1.0),
        math.log(last7 + 1.0),
        math.log(max(proj_total, 1.0)),
        math.log(max(proj_total, 1.0) / 100000.0),
        math.log((last3 + 1.0) / (first3 + 1.0)),
        g_active * 30.0,
        math.log(n_active),
        momentum,
        g_full,
        last_share,
    ]


def week_stats(games):
    """Platform drift, fraction of eligible games growing, median growth.

    Compares the first half of each game's daily counts with the second half,
    so it works for the brief's 7-day example as well as the 14-day snapshots.
    """
    elig = [g for g in games if g["visits"] < 25000]
    tot_first = 0
    tot_last = 0
    for g in games:
        d = g["daily_visits"]
        h = len(d) // 2
        tot_first += sum(d[:h])
        tot_last += sum(d[h:])
    drift = tot_last / max(tot_first, 1) - 1.0
    grows = 0
    med = []
    for g in elig:
        d = g["daily_visits"]
        h = len(d) // 2
        f = sum(d[:h]) / max(h, 1)
        l = sum(d[h:]) / max(len(d) - h, 1)
        if l > f:
            grows += 1
        med.append(math.log((l + 1.0) / (f + 1.0)))
    med.sort()
    m = med[len(med) // 2] if med else 0.0
    frac = grows / max(len(elig), 1)
    return drift, frac, m


def expected_breakouts(ws):
    """Week kind -> expected number of breakouts (0 means no-breakout week)."""
    drift, frac, med = ws
    if drift < 0.07 and frac < 0.52 and med < 0.01:
        return 0.0
    if frac > 0.80:
        return 16.0
    if frac > 0.60:
        return 6.0
    return 2.0


def pick_count(probs_sorted, exp_bo):
    """Choose k (0..10) maximizing expected score against exp_bo breakouts."""
    best_k, best_s = 0, 0.0
    kmax = min(10, len(probs_sorted))
    for k in range(0, kmax + 1):
        earned = sum(probs_sorted[i] / math.log2(i + 2) for i in range(k))
        m = max(k, round(exp_bo))
        den = sum(1.0 / math.log2(i + 2) for i in range(m))
        s = earned / den if den else 0.0
        if s > best_s:
            best_s, best_k = s, k
    return best_k


def rank(snapshot):
    games = snapshot["games"]
    elig = [g for g in games if g["visits"] < 25000]
    ws = week_stats(games)
    exp_bo = expected_breakouts(ws)
    if exp_bo <= 0.0:
        return []
    scored = []
    for g in elig:
        feats = game_features(g)
        z = BIAS
        for w, f, mu, sd in zip(WEIGHTS, feats, MEAN, STD):
            z += w * (f - mu) / sd
        if z > 30.0:
            p = 1.0
        elif z < -30.0:
            p = 0.0
        else:
            p = 1.0 / (1.0 + math.exp(-z))
        scored.append((p, g["id"]))
    scored.sort(key=lambda t: (-t[0], t[1]))
    probs = [p for p, _ in scored]
    k = pick_count(probs, SHRINK * exp_bo)
    return [gid for _, gid in scored[:k]]


def resolve_paths(argv):
    """Input/output paths: argv, then /input scan, then env vars."""
    if len(argv) >= 3:
        return argv[1], argv[2]
    inp = os.environ.get("MAKEFUN_INPUT") or os.environ.get("INPUT")
    out = os.environ.get("MAKEFUN_OUTPUT") or os.environ.get("OUTPUT")
    if len(argv) >= 2 and not inp:
        inp = argv[1]
    if inp and not out:
        base = os.path.basename(inp)
        stem = base[:-3] if base.endswith(".in") else base
        outdir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
        out = os.path.join(outdir, stem + ".out")
    if not inp:
        indir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
        try:
            names = sorted(f for f in os.listdir(indir) if f.endswith(".in"))
        except OSError:
            names = []
        if not names:
            raise SystemExit("no input snapshot found")
        inp = os.path.join(indir, names[0])
        stem = names[0][:-3]
        outdir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
        out = os.path.join(outdir, stem + ".out")
    if not out:
        outdir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
        base = os.path.basename(inp)
        stem = base[:-3] if base.endswith(".in") else base
        out = os.path.join(outdir, stem + ".out")
    return inp, out


def main(argv):
    inp, out = resolve_paths(argv)
    with open(inp, "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)
    ranked = rank(snapshot)
    text = json.dumps({"ranked": ranked}, separators=(",", ":")) + "\n"
    outdir = os.path.dirname(out)
    if outdir:
        os.makedirs(outdir, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
