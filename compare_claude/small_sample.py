"""What does the limit rule do when it is set on few good practice photos? Tried on the inspector, whose practice scores exist.

    python small_sample.py                         table: photos for each product, good parts rejected, defects found
    python small_sample.py --verdicts CSV          the inspector's score and verdict for every training photo, each by a model that had
                                                   not seen it, in the form of a predictions.csv (for tests/full_size.py)

Costs nothing: it only reads cross-validation/scores.csv.
"""
import argparse
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PARENT = os.path.dirname(HERE)
sys.path.insert(0, PARENT)
import decide  # noqa: E402


def load():
    with open(os.path.join(PARENT, "cross-validation/scores.csv"), newline="") as f:
        rows = list(csv.DictReader(f))
    return {"id": np.array([r["id"] for r in rows]), "score": np.array([float(r["inspector"]) for r in rows]),
            "product": np.array([r["product"] for r in rows]), "bad": np.array([r["label"] == "defective" for r in rows]),
            "fold": np.array([int(r["fold"]) for r in rows])}


def expected(n, share=decide.REJECT_GOOD):
    """Share of new good photos above the limit, on average, if the limit is set on n good ones (scores without ties).

    With k photos allowed above it, the limit is the highest score (k = 0) or lies half way between two scores (k > 0).
    """
    k = int(share * n + 1e-9)
    return (k + (0.5 if k else 1)) / (n + 1)


def trial(d, n, times, lowest, rng):
    """Draws n good photos for each product, sets the limits, counts on all other photos. Returns (rejected, found) in percent
    for each time; every product counts the same, as in the final sample."""
    out = []
    for _ in range(times):
        rejected, found = [], []
        for p in np.unique(d["product"]):
            g, b = d["score"][(d["product"] == p) & ~d["bad"]], d["score"][(d["product"] == p) & d["bad"]]
            pick = rng.permutation(len(g))
            top = max(decide.limit(g[pick[:n]], decide.REJECT_GOOD), lowest)
            rejected.append((g[pick[n:]] > top).mean())
            found.append((b > top).mean())
        out.append((np.mean(rejected), np.mean(found)))
    return np.array(out) * 100


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--times", type=int, default=500)
    a.add_argument("--verdicts", metavar="CSV")
    a = a.parse_args()
    d = load()
    if a.verdicts:
        v = decide.held_out_verdicts(d["score"], d["product"], d["bad"], d["fold"])
        with open(a.verdicts, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["id", "product", "score", "verdict"])
            w.writerows(zip(d["id"], d["product"], (f"{s:.5f}" for s in d["score"]), v))
        return print(f"{a.verdicts}: {len(v)} photos")
    print("| Good photos for each product | Expected rejected | Rejected, no lowest limit | Found | Rejected, lowest limit -3 | Found |\n|---|---|---|---|---|---|")
    for n in (20, 40, 60, 80, 100, 200, 250):
        cells = []
        for lowest in (-np.inf, decide.LOWEST_REJECT):
            t = trial(d, n, a.times, lowest, np.random.default_rng(n))
            lo, hi = np.percentile(t, [2.5, 97.5], axis=0)
            cells += [f"{t[:, k].mean():.1f}% ({lo[k]:.1f} to {hi[k]:.1f})" for k in (0, 1)]
        print(f"| {n} | {100 * expected(n):.1f}% | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
