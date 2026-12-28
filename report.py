"""Puts the five folds together: how well does a model do on training pictures it had not seen?

    python report.py dinov2            all numbers for one model
    python report.py try_all try_head  one line for each, to compare trials
"""
import argparse
import json
import os

import numpy as np

from decide import count, held_out_verdicts, show
from folds import read_rows

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "../public/visa/train")
WAYS = ("cls", "top", "both")


def load(name, data, folds=None, views=1):
    """Scores of every fold that is finished. With views=3 the average of the picture as it is, mirrored and upside down."""
    fold_of = json.load(open(os.path.join(HERE, "folds.json")))["fold"]
    info = {r["id"]: r for r in read_rows(data)}
    parts = []
    for f in folds if folds is not None else range(5):
        base = os.path.join(HERE, "runs", name, f"fold{f}")
        if not os.path.exists(os.path.join(base, "done.json")):
            continue
        full = os.path.join(base, "held_out_full.npz")  # from rescore.py
        plain = np.load(full if views == 1 and os.path.exists(full) else os.path.join(base, "held_out.npz"))
        d = {k: plain[k] for k in plain.files}
        second = os.path.join(base, "held_out_flips.npz")
        if views == 3 and os.path.exists(second):
            two = np.load(second)
            d["cls"] = (d["cls"] + 2 * two["cls"]) / 3
            if "maps" in d:
                d["maps"] = (d["maps"].astype(np.float32) + 2 * two["maps"]) / 3
                d["top"] = np.sort(d["maps"].reshape(len(d["cls"]), -1), axis=1)[:, -5:].mean(1)
        parts.append(d)
    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    out["both"] = (out["cls"] + out["top"]) / 2 if "top" in out else out["cls"]
    out["name"] = np.array([info[i]["product"] for i in out["id"]])
    out["bad"] = np.array([info[i]["label"] == "defective" for i in out["id"]])
    out["fold"] = np.array([fold_of[i] for i in out["id"]])
    out["mask"] = [info[i]["mask"] for i in out["id"]]
    return out


def ranking(score, d):
    from sklearn.metrics import average_precision_score, roc_auc_score
    a, b = [], []
    for p in np.unique(d["name"]):
        m = d["name"] == p
        a.append(roc_auc_score(d["bad"][m], score[m]))
        b.append(average_precision_score(d["bad"][m], score[m]))
    return np.array(a), np.array(b)


MAP_WORDS = ("Strongest point on the defect", "On it or one cell beside it", "Overlap", "Overlap in cells", "AP of cells")


def map_numbers(d, data):
    """Compares the map (chances from 0 to 1) with the hand-drawn masks on the defective pictures.

    For each product, in the order of MAP_WORDS: does the strongest cell touch the mask; does it, or a cell next to it; the overlap of
    the areas at the size of the photo, as service.py draws the map; the same counted in whole cells, where a cell that the mask
    only touches is defect; the average precision of the cells. A cell is 7 x 7 of the 448 x 588 points that the model sees.
    d["point"], if given: the strongest point (x, y from 0 to 1) of each picture, None if there is no map.
    """
    import cv2
    from sklearn.metrics import average_precision_score
    from data import CELL, read_mask
    h, w = d["maps"].shape[1:]
    out = {}
    for p in np.unique(d["name"]):
        idx = np.flatnonzero((d["name"] == p) & d["bad"])
        if not len(idx):
            continue
        heat = d["maps"][idx].astype(np.float32)
        true = np.stack([read_mask(os.path.join(data, d["mask"][i]), h * CELL, w * CELL).reshape(h, CELL, w, CELL).max((1, 3)) for i in idx]) > 0
        on, near, area = [], [], []
        for i, m, t in zip(idx, heat, true):
            full = cv2.imread(os.path.join(data, d["mask"][i]), cv2.IMREAD_UNCHANGED) > 0
            full = full.any(2) if full.ndim == 3 else full
            drawn = cv2.resize(m, full.shape[::-1], interpolation=cv2.INTER_LINEAR) > 0.5
            area.append((drawn & full).sum() / max((drawn | full).sum(), 1))
            y, x = np.unravel_index(m.argmax(), m.shape)
            if "point" in d:
                y, x = (int(d["point"][i][1] * h), int(d["point"][i][0] * w)) if d["point"][i] else (-9, -9)
            on.append(y >= 0 and t[y, x])
            near.append(y >= 0 and t[max(0, y - 1):y + 2, max(0, x - 1):x + 2].any())
        cells = ((heat > 0.5) & true).sum((1, 2)) / np.maximum(((heat > 0.5) | true).sum((1, 2)), 1)
        out[p] = [float(np.mean(v)) for v in (on, near, area, cells)] + [float(average_precision_score(true.ravel(), heat.ravel()))]
    return out


def show_map(found):
    """The numbers of map_numbers as a table; the last line is the mean of the products."""
    lines = ["| Product | " + " | ".join(MAP_WORDS) + " |", "|---" * 6 + "|"]
    for p, v in (found | {"mean": np.mean(list(found.values()), axis=0)}).items():
        lines.append(f"| {p} | {100 * v[0]:.1f}% | {100 * v[1]:.1f}% | {v[2]:.2f} | {v[3]:.2f} | {v[4]:.2f} |")
    return "\n".join(lines)


def each_fold(d, way):
    """The five folds one by one. The settings were chosen on fold 0, so the others are also added up without it."""
    v, rows = held_out_verdicts(d[way], d["name"], d["bad"], d["fold"]), ["| Fold | Defective parts found | Good parts rejected |", "|---|---|---|"]
    parts = [(str(f), d["fold"] == f) for f in np.unique(d["fold"])]
    if len(parts) > 2 and parts[0][0] == "0":
        parts.append(("all without 0", d["fold"] != 0))
    for name, m in parts:
        r = count(v[m], d["name"][m], d["bad"][m])["all"]
        rows.append(f"| {name} | {r['found']} of {r['defective']} ({100 * r['found'] / r['defective']:.1f}%) | "
                    f"{r['rejected']} of {r['good']} ({100 * r['rejected'] / r['good']:.1f}%) |")
    return "\n".join(rows) + "\n"


def main():
    a = argparse.ArgumentParser()
    a.add_argument("names", nargs="+")
    a.add_argument("--data", default=DATA)
    a.add_argument("--views", type=int, default=1, choices=(1, 3))
    a.add_argument("--folds", default=None, help="for example 0,1")
    a.add_argument("--score", default="cls", choices=WAYS)
    a = a.parse_args()
    folds = [int(f) for f in a.folds.split(",")] if a.folds else None
    for name in a.names:
        d = load(name, a.data, folds, a.views)
        have = sorted(set(d["fold"].tolist()))
        print(f"{name}, folds {have}, {len(d['bad'])} pictures")
        for way in WAYS:
            if way not in d or ("maps" not in d and way != "cls"):
                continue
            auc, ap = ranking(d[way], d)
            line = f"  {way:5s} AUROC mean {auc.mean():.4f} lowest {auc.min():.4f} | AP mean {ap.mean():.4f} lowest {ap.min():.4f}"
            if len(have) > 1:
                for share in (0.01, 0.02):
                    r = count(held_out_verdicts(d[way], d["name"], d["bad"], d["fold"], reject=share), d["name"], d["bad"])["all"]
                    line += f" | limit {share:.0%}: found {100 * r['found'] / r['defective']:.1f}, rejected {100 * r['rejected'] / r['good']:.2f}"
            print(line)
        if "maps" in d:
            found = map_numbers(d | {"maps": 1 / (1 + np.exp(-d["maps"].astype(np.float32)))}, a.data)
            print("  map: " + ", ".join(f"{w} {v:.3f}" for w, v in zip(MAP_WORDS, np.mean(list(found.values()), axis=0))))
        if len(a.names) == 1 and len(have) > 1:
            print(each_fold(d, a.score))
            print(show(count(held_out_verdicts(d[a.score], d["name"], d["bad"], d["fold"]), d["name"], d["bad"])))
            if "maps" in d:
                print("\n" + show_map(found))


if __name__ == "__main__":
    main()
