"""The rule that turns a score into good, defective or "look at it", and the numbers that tell how well the rule works.

The rule, fixed before the final test: for each product, the limit is set so that at most 1% of the good
training pictures (each scored by a model that had not seen it) would be rejected.
A limit never lies below a fixed score. Down there lie nearly all good pictures, close together, and the scores of two
trainings differ a little: a limit in that crowd could reject many good parts after the next training.
"""
import math

import numpy as np

REJECT_GOOD = 0.01   # at most this share of good parts is rejected
LOOK_GOOD = 0.05     # at most this share of good parts is rejected or shown to a person
LOWEST_REJECT = -3.0  # the score at which the model itself gives a defect a chance of 5%
LOWEST_LOOK = -3.5    # 3%


def limit(good_scores, share):
    """The lowest limit at which at most `share` of the good pictures lie above it."""
    s = np.sort(np.asarray(good_scores, float))[::-1]
    allowed = int(math.floor(share * len(s) + 1e-9))
    return float((s[allowed] + s[allowed - 1]) / 2) if allowed else float(s[0] + 1e-3)


def limits(score, product, bad, reject=REJECT_GOOD, look=LOOK_GOOD):
    out = {}
    for p in sorted(set(product)):
        good = score[(product == p) & ~bad]
        top = max(limit(good, reject), LOWEST_REJECT)
        out[p] = {"reject": top, "look": min(top, max(limit(good, look), LOWEST_LOOK))}
    return out


def verdict(score, lim):
    return "defective" if score > lim["reject"] else "look" if score > lim["look"] else "good"


def held_out_verdicts(score, product, bad, fold, **kw):
    """For each fold the limits come from the other folds, so no picture helps to set the limit it is judged by."""
    out = np.empty(len(score), dtype=object)
    for f in np.unique(fold):
        lim = limits(score[fold != f], product[fold != f], bad[fold != f], **kw)
        for i in np.flatnonzero(fold == f):
            out[i] = verdict(score[i], lim[product[i]])
    return out


def interval(k, n, z=1.959964):
    """95% range for a share (Wilson)."""
    if n == 0:
        return 0.0, 1.0
    p = k / n
    mid = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z / (1 + z * z / n) * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, mid - half), min(1.0, mid + half)


def count(verdicts, product, bad):
    """Counts for each product and for all."""
    verdicts, product, bad = np.asarray(verdicts, dtype=object), np.asarray(product), np.asarray(bad, bool)
    rows = {}
    for p in sorted(set(product)) + ["all"]:
        m = np.ones(len(bad), bool) if p == "all" else product == p
        d, g = m & bad, m & ~bad
        r = {"defective": int(d.sum()), "found": int((verdicts[d] == "defective").sum()), "found_or_shown": int((verdicts[d] != "good").sum()),
             "good": int(g.sum()), "rejected": int((verdicts[g] == "defective").sum()), "shown": int((verdicts[g] == "look").sum())}
        r["found_range"] = interval(r["found"], r["defective"])
        r["rejected_range"] = interval(r["rejected"], r["good"])
        rows[p] = r
    return rows


def show(rows):
    lines = ["| Product | Defective parts found | 95% range | Good parts rejected | 95% range | Found or shown to a person | Good parts shown |",
             "|---|---|---|---|---|---|---|"]
    for p, r in rows.items():
        def pc(k, n):
            return f"{100 * k / n:.1f}%" if n else "-"
        a, b = r["found_range"]
        c, d = r["rejected_range"]
        lines.append(f"| {p} | {r['found']} of {r['defective']} ({pc(r['found'], r['defective'])}) | {100 * a:.1f} to {100 * b:.1f} | "
                     f"{r['rejected']} of {r['good']} ({pc(r['rejected'], r['good'])}) | {100 * c:.1f} to {100 * d:.1f} | "
                     f"{pc(r['found_or_shown'], r['defective'])} | {pc(r['shown'], r['good'])} |")
    return "\n".join(lines)
