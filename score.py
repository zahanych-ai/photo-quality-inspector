"""Compares predictions with labels: how many defective parts were found, how many good parts were wrongly rejected.

    python score.py OUT_FOLDER LABELS.csv [--masks FOLDER]

OUT_FOLDER is what predict.py wrote. LABELS.csv needs the columns id or image, product, label (good or defective), and for the maps: mask.
A picture without a prediction, or a prediction without a label, is an error: nothing is left out silently.
"""
import argparse
import csv
import json
import os

import cv2
import numpy as np

from decide import count, show
from report import MAP_WORDS, map_numbers, show_map


def stem(path):
    return os.path.splitext(os.path.basename(path))[0]


def join(predictions, labels):
    """One row for each picture, in the order of the labels. The names of the files are compared without folder and ending."""
    seen = {}
    for p in predictions:
        if stem(p["image"]) in seen:
            raise SystemExit(f"{p['image']} was predicted twice")
        seen[stem(p["image"])] = p
    names = [stem(r.get("image") or r["id"]) for r in labels]
    if len(set(names)) < len(names):
        raise SystemExit("a picture has two labels")
    if set(names) != set(seen):
        raise SystemExit(f"{len(set(names) - set(seen))} pictures without a prediction, {len(set(seen) - set(names))} predictions without a label")
    if {r["label"] for r in labels} - {"good", "defective"}:
        raise SystemExit("a label is neither good nor defective")
    return [(seen[n], r) for n, r in zip(names, labels)]


def numbers(pairs):
    bad = np.array([r["label"] == "defective" for _, r in pairs])
    product = np.array([r["product"] for _, r in pairs])
    rows = count([p["verdict"] for p, _ in pairs], product, bad)
    right = sum(p["product"] == r["product"] for p, r in pairs)
    return rows, right, product, bad


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("out")
    a.add_argument("labels")
    a.add_argument("--masks", help="folder to which the column mask belongs; measures the maps too")
    a = a.parse_args()
    with open(os.path.join(a.out, "predictions.csv"), newline="") as f:
        predictions = list(csv.DictReader(f))
    with open(a.labels, newline="") as f:
        labels = list(csv.DictReader(f))
    pairs = join(predictions, labels)
    rows, right, product, bad = numbers(pairs)
    r = rows["all"]
    print(f"It found {r['found']} of {r['defective']} defective parts ({100 * r['found'] / max(r['defective'], 1):.1f}%) "
          f"and wrongly rejected {r['rejected']} of {r['good']} good ones ({100 * r['rejected'] / max(r['good'], 1):.1f}%).\n")
    print(show(rows))
    print(f"\nProduct recognised: {right} of {len(pairs)}")
    result = {"counts": rows, "product_right": right, "pictures": len(pairs)}
    if a.masks:
        maps = [cv2.imread(os.path.join(a.out, "maps", stem(p["image"]) + ".png"), cv2.IMREAD_UNCHANGED) for p, _ in pairs]
        shape = next(m.shape for m in maps if m is not None)
        maps = np.stack([np.zeros(shape, np.uint8) if m is None else m for m in maps])
        d = {"maps": maps.astype(np.float32) / 255, "name": product, "bad": bad, "mask": [r["mask"] for _, r in pairs],
             "point": [(float(p["x"]), float(p["y"])) if p["x"] else None for p, _ in pairs]}
        found = map_numbers(d, a.masks)
        print("\nThe map on the defective pictures:\n\n" + show_map(found))
        result["map"] = {p: dict(zip(MAP_WORDS, v)) for p, v in found.items()}
    with open(os.path.join(a.out, "score.json"), "w") as f:
        json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()
