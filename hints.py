"""Habits of the data: what besides the damage tells good photos from defective ones, and does the model lean on it?

    python hints.py dinov2        reads runs/dinov2/fold0..4; some minutes on the card

Light: a simple model sees each photo only as 8 x 6 blurred points. Then the five models judge photos in the light of the other group.
Damage painted over: what do the models say about a defective photo without its defect, and about a good photo painted at such a place?
Every photo is judged by the model that has not seen it, with the limits from the other folds.
"""
import offline  # noqa: F401
import argparse
import os
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch

from cooling import Card
from data import read_mask, read_picture, to_tensor
from decide import limit, limits
from folds import SEED, read_rows
from inspector import load_net
from report import DATA, HERE, load, ranking


def light_of(img, edge=0.08):
    """The usual colour of the border, where no part lies."""
    h, w = int(img.shape[0] * edge), int(img.shape[1] * edge)
    inside = np.zeros(img.shape[:2], bool)
    inside[h:-h, w:-w] = True
    return np.median(img[~inside].astype(np.float32), axis=0)


def relight(img, light):
    return np.clip(img * ((light + 1) / (light_of(img) + 1)) + 0.5, 0, 255).astype(np.uint8)


def paint_over(img, mask):
    """Fills the marked place, and a little around it, with what lies next to it."""
    return cv2.inpaint(np.ascontiguousarray(img), cv2.dilate(mask, np.ones((9, 9), np.uint8)), 5, cv2.INPAINT_TELEA)


def only_light(x, d):
    """A simple model for each product on the blurred points; found and rejected by the same rule: 1% of the good ones in the other folds."""
    from sklearn.ensemble import ExtraTreesClassifier
    score, over = np.zeros(len(x)), np.zeros(len(x), bool)
    for p in np.unique(d["name"]):
        m = np.flatnonzero(d["name"] == p)
        for f in range(5):
            learn, judge = m[d["fold"][m] != f], m[d["fold"][m] == f]
            c = ExtraTreesClassifier(300, class_weight="balanced", min_samples_leaf=3, random_state=0, n_jobs=4)
            score[judge] = c.fit(x[learn], d["bad"][learn]).predict_proba(x[judge])[:, 1]
        for f in range(5):
            over[m[d["fold"][m] == f]] = score[m[d["fold"][m] == f]] > limit(score[m[(d["fold"][m] != f) & ~d["bad"][m]]], 0.01)
    return ranking(score, d)[0], over


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("name")
    a.add_argument("--data", default=DATA)
    a.add_argument("--good", type=int, default=60, help="good photos of each product that are changed")
    a = a.parse_args()
    cv2.setNumThreads(1)
    d = load(a.name, a.data)
    bad, name = d["bad"], d["name"]
    path = {r["id"]: os.path.join(a.data, r["image"]) for r in read_rows(a.data)}
    path = [path[i] for i in d["id"]]

    with ThreadPoolExecutor(6) as pool:
        points = np.stack(list(pool.map(lambda p: cv2.resize(cv2.imread(p, cv2.IMREAD_REDUCED_COLOR_4), (8, 6), interpolation=cv2.INTER_AREA).ravel(), path)))
    auc, over = only_light(points, d)
    print(f"light only: AUROC, mean of the products {auc.mean():.2f} (lowest {auc.min():.2f}, highest {auc.max():.2f}); "
          f"found {over[bad].sum()} of {bad.sum()}, rejected {over[~bad].sum()} of {(~bad).sum()}", flush=True)

    rng, jobs, card = np.random.default_rng(SEED), [], Card()
    for p in np.unique(name):
        good, defective = np.flatnonzero((name == p) & ~bad), np.flatnonzero((name == p) & bad)
        some = rng.choice(good, a.good, replace=False)
        jobs += [("light", i, rng.choice(good)) for i in defective] + [("light", i, rng.choice(defective)) for i in some]
        jobs += [("painted", i, i) for i in defective] + [("painted", i, rng.choice(defective)) for i in some]
    above, changed = np.zeros(len(bad), bool), {}
    for f in range(5):
        net, cfg = load_net(os.path.join(HERE, "runs", a.name, f"fold{f}", "model.pt"))
        net = net.to("cuda" if torch.cuda.is_available() else "cpu")
        lim, here = limits(d["cls"][d["fold"] != f], name[d["fold"] != f], bad[d["fold"] != f]), [j for j in jobs if d["fold"][j[1]] == f]
        for i in np.flatnonzero(d["fold"] == f):
            above[i] = d["cls"][i] > lim[name[i]]["reject"]

        def picture(job):
            kind, i, other = job
            size = cfg["height"], cfg["width"]
            img = read_picture(path[i], *size)
            if kind == "painted":
                return to_tensor(paint_over(img, read_mask(os.path.join(a.data, d["mask"][other]), *size)))
            return to_tensor(relight(img, light_of(read_picture(path[other], *size))))

        with ThreadPoolExecutor(4) as pool, torch.inference_mode():
            for k in range(0, len(here), 8):
                part = here[k:k + 8]
                for j, s in zip(part, net(torch.stack(list(pool.map(picture, part))).to(next(net.parameters()).device))[0].tolist()):
                    changed[j[:2]] = s > lim[name[j[1]]]["reject"]
                card.rest_if_hot()

    def line(kind, m):
        i = [k for k in np.flatnonzero(m) if (kind, k) in changed]
        return f"{len(i)}: called defective as they are {above[i].sum()}, changed {sum(changed[kind, k] for k in i)}"

    print("in the light of the other group: defective", line("light", bad), "| good", line("light", ~bad))
    print("damage painted over: defective", line("painted", bad), "| good, painted at such a place", line("painted", ~bad))


if __name__ == "__main__":
    main()
