"""Splits the training pictures into five parts (folds), once, by a fixed seed.

Each fold gets the same share of every product and of good and defective pictures.
Near-identical pictures stay together in one fold; otherwise a model could be
"tested" on a picture it has practically seen in training.

    python folds.py --data ../public/visa/train
"""
import argparse
import collections
import csv
import json
import os
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

SEED = 20261225
FOLDS = 5
SAME = 0.93  # correlation of two pictures after the average picture of the product is taken away


def read_rows(data):
    with open(os.path.join(data, "train.csv"), newline="") as f:
        return list(csv.DictReader(f))


def small(path):
    img = cv2.imread(path, cv2.IMREAD_REDUCED_GRAYSCALE_4)
    return cv2.resize(img, (96, 96), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()


def group_similar(vectors, limit=SAME):
    """Gives pictures that look the same one group number. vectors: one row per picture of one product."""
    x = vectors - vectors.mean(0)
    x -= x.mean(1, keepdims=True)
    x /= np.linalg.norm(x, axis=1, keepdims=True) + 1e-9
    parent = list(range(len(x)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in zip(*np.where(np.triu(x @ x.T, 1) >= limit)):
        parent[root(j)] = root(i)
    return [root(i) for i in range(len(x))]


def assign(groups, labels, rng, folds=FOLDS):
    """Puts whole groups into folds so that good and defective pictures are spread evenly."""
    members = collections.defaultdict(list)
    for i, g in enumerate(groups):
        members[g].append(i)
    order = sorted(members)
    rng.shuffle(order)
    order.sort(key=lambda g: -len(members[g]))
    count = {lab: np.zeros(folds) for lab in set(labels)}
    fold = [0] * len(groups)
    for g in order:
        need = sum(count[labels[i]] for i in members[g])
        best = rng.choice(np.flatnonzero(need == need.min()))
        for i in members[g]:
            fold[i] = int(best)
            count[labels[i]][best] += 1
    return fold


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--data", default="../public/visa/train")
    a.add_argument("--out", default="folds.json")
    a = a.parse_args()
    cv2.setNumThreads(1)
    rows = read_rows(a.data)
    with ThreadPoolExecutor(8) as pool:
        vec = np.stack(list(pool.map(lambda r: small(os.path.join(a.data, r["image"])), rows)))
    rng = np.random.default_rng(SEED)
    fold, together = {}, []
    for product in sorted({r["product"] for r in rows}):
        idx = [i for i, r in enumerate(rows) if r["product"] == product]
        groups = group_similar(vec[idx])
        for i, f in zip(idx, assign(groups, [rows[i]["label"] for i in idx], rng)):
            fold[rows[i]["id"]] = f
        by = collections.defaultdict(list)
        for i, g in zip(idx, groups):
            by[g].append(rows[i]["id"])
        together += [{"product": product, "ids": v} for v in by.values() if len(v) > 1]
    json.dump({"seed": SEED, "folds": FOLDS, "same_if_correlation_at_least": SAME, "kept_together": together, "fold": fold},
              open(a.out, "w"), indent=0)
    table = collections.Counter((r["label"], fold[r["id"]]) for r in rows)
    print("groups kept together:", len(together), "with", sum(len(t["ids"]) for t in together), "pictures")
    for lab in ("good", "defective"):
        print(lab, [table[lab, f] for f in range(FOLDS)])


if __name__ == "__main__":
    main()
