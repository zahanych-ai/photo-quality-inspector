"""Does it matter to the inspector how a part lies? Every photo is judged as it is and turned by half.

    python turned.py dinov2 dinov2_turned     one model or several next to each other; reads runs/NAME/fold0..4, some minutes on the card

Every photo is judged by the model that has not seen it. The limits come from the other folds and from the photos as they are,
as in report.py. The scores of the turned photos are kept in held_out_turned.npz; delete these files to measure again.
"""
import offline  # noqa: F401
import argparse
import os
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch

from decide import limits, verdict
from folds import read_rows
from inspector import load_net
from report import DATA, HERE, load
from rescore import scores

BOARDS = ("pcb1", "pcb2", "pcb3", "pcb4")


def lies_turned(x, good, rounds=15):
    """x: small grey pictures of one product. True for those that lie turned by half, seen from the way most good ones lie."""
    x = x.astype(np.float32)
    x = (x - x.mean((1, 2), keepdims=True)) / (x.std((1, 2), keepdims=True) + 1e-6)
    back, turned = x[:, ::-1, ::-1], np.zeros(len(x), bool)
    for _ in range(rounds):
        middle = np.where(turned[:, None, None], back, x).mean(0)
        turned = (back * middle).sum((1, 2)) > (x * middle).sum((1, 2))
    return ~turned if turned[good].mean() > 0.5 else turned


def small_grey(path):
    grey = cv2.resize(cv2.cvtColor(cv2.imread(path, cv2.IMREAD_REDUCED_COLOR_4), cv2.COLOR_BGR2GRAY), (80, 60), interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(grey, (3, 3), 0)


def judged(d, score):
    """Verdicts for these scores, with the limits that the photos as they are give in the other folds."""
    out = np.empty(len(score), dtype=object)
    for f in np.unique(d["fold"]):
        other = d["fold"] != f
        lim = limits(d["cls"][other], d["name"][other], d["bad"][other])
        for i in np.flatnonzero(d["fold"] == f):
            out[i] = verdict(score[i], lim[d["name"][i]])
    return out


def turned_scores(name, d, rows, data):
    out = np.zeros(len(d["cls"]), np.float32)
    for f in range(5):
        base, here = os.path.join(HERE, "runs", name, f"fold{f}"), np.flatnonzero(d["fold"] == f)
        kept = os.path.join(base, "held_out_turned.npz")
        if not os.path.exists(kept):
            net, cfg = load_net(os.path.join(base, "model.pt"))
            net = net.to("cuda" if torch.cuda.is_available() else "cpu")
            s = scores(net, cfg, data, [rows[i] for i in d["id"][here]], turn=True)
            np.savez(kept, id=s["id"], cls=s["cls"], product=s["product"])
        s = np.load(kept)
        assert (s["id"] == d["id"][here]).all()
        out[here] = s["cls"]
    return out


def share(verdicts, group, what="defective"):
    n, k = int(group.sum()), int((verdicts[group] == what).sum())
    return f"{k} of {n} ({100 * k / max(n, 1):.1f}%)"


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("names", nargs="+")
    a.add_argument("--data", default=DATA)
    a = a.parse_args()
    cv2.setNumThreads(1)
    rows = {r["id"]: r for r in read_rows(a.data)}
    d, as_is, by_half = {}, {}, {}
    for n in a.names:
        d = load(n, a.data)
        as_is[n], by_half[n] = judged(d, d["cls"]), judged(d, turned_scores(n, d, rows, a.data))
    name, bad, ids = d["name"], d["bad"], d["id"]  # the same photos in the same order for every model
    boards = np.isin(name, BOARDS)
    groups = [(p, name == p) for p in np.unique(name)] + [("all", name != ""), ("all without part 0", d["fold"] != 0),
                                                          ("the four boards", boards), ("the other eight", ~boards)]
    for what, m, word in (("Defective parts found", bad, "found"), ("Good parts rejected", ~bad, "rejected")):
        print(f"\n{what}\n\n| Product | " + " | ".join(f"{n}, as they are | {n}, turned by half" for n in a.names) + " |")
        print("|---" * (1 + 2 * len(a.names)) + "|")
        for g, there in groups:
            print(f"| {g} | " + " | ".join(share(v[n], there & m) for n in a.names for v in (as_is, by_half)) + " |")

    with ThreadPoolExecutor(6) as pool:
        grey = np.stack(list(pool.map(small_grey, [os.path.join(a.data, rows[i]["image"]) for i in ids[boards]])))
    lies = np.zeros(len(bad), bool)
    for p in BOARDS:
        lies[name == p] = lies_turned(grey[name[boards] == p], ~bad[name == p])
    print("\nHow the boards lie\n\n| Boards | Called defective: " + " | ".join(f"{n}, as they are | {n}, turned by half" for n in a.names) + " |")
    print("|---" * (1 + 2 * len(a.names)) + "|")
    for p in BOARDS:
        for w, m in (("good", ~bad), ("defective", bad)):
            for u, side in (("the usual way", ~lies), ("the other way round", lies)):
                g = (name == p) & m & side
                if g.any():
                    print(f"| {p}, {w}, lying {u} | " + " | ".join(share(v[n], g) for n in a.names for v in (as_is, by_half)) + " |")
    print("| four boards, good, lying the usual way | " + " | ".join(share(v[n], boards & ~bad & ~lies) for n in a.names for v in (as_is, by_half)) + " |")
    for n in a.names:
        g = (name == "pcb1") & ~bad & lies
        print(f"{n}: good pcb1 boards that lie like most defective ones, shown to a person {share(as_is[n], g, 'look')}")


if __name__ == "__main__":
    main()
