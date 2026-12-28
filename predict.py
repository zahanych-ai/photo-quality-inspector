"""Looks at every picture in a folder and writes one line for each: product, score, verdict and where the defect is.

    python predict.py PICTURES_FOLDER OUT_FOLDER            OUT_FOLDER/predictions.csv, OUT_FOLDER/maps/*.png, OUT_FOLDER/run.json

It needs no labels and does not look for any. Before it starts it compares all files with FROZEN.txt and stops if one was changed.
"""
import offline  # noqa: F401
import argparse
import csv
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

import freeze
from inspector import FINAL, Checker

ENDINGS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
COLUMNS = ["image", "product", "score", "limit", "verdict", "x", "y"]


def find(folder):
    names = sorted(f for f in os.listdir(folder) if f.lower().endswith(ENDINGS))
    stems = [os.path.splitext(n)[0] for n in names]
    if not names:
        raise SystemExit(f"no pictures in {folder}")
    if len(set(stems)) < len(stems):
        raise SystemExit("two pictures have the same name with different endings")
    return names


def run(checker, folder, out, batch=8, readers=6, say=print):
    cv2.setNumThreads(1)
    names = find(folder)
    os.makedirs(os.path.join(out, "maps"), exist_ok=True)

    def read(name):
        try:
            return checker.prepare(os.path.join(folder, name))
        except (OSError, ValueError, cv2.error):
            return None

    t0, unreadable = time.time(), 0
    with ThreadPoolExecutor(readers) as pool, open(os.path.join(out, "predictions.csv.part"), "w", newline="") as f:
        table = csv.DictWriter(f, COLUMNS, extrasaction="ignore")
        table.writeheader()
        for start in range(0, len(names), batch):
            part = names[start:start + batch]
            tensors = list(pool.map(read, part))
            results = iter(checker.look([t for t in tensors if t is not None]) if any(t is not None for t in tensors) else [])
            for name, tensor in zip(part, tensors):
                if tensor is None:  # a person has to look at a picture that cannot be read
                    unreadable += 1
                    table.writerow({"image": name, "verdict": "look"})
                    continue
                r = next(results)
                table.writerow({"image": name} | r | {k: f"{r[k]:.5f}" for k in ("score", "limit", "x", "y")})
                cv2.imwrite(os.path.join(out, "maps", os.path.splitext(name)[0] + ".png"), np.round(r["map"] * 255).astype(np.uint8))
            if start // batch % 50 == 0:
                say(f"{start + len(part)} of {len(names)}", flush=True)
    os.replace(os.path.join(out, "predictions.csv.part"), os.path.join(out, "predictions.csv"))
    return {"pictures": len(names), "unreadable": unreadable, "seconds": round(time.time() - t0, 1), "engine": checker.engine}


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("pictures")
    a.add_argument("out")
    a.add_argument("--engine", choices=("card", "processor", "onnx"), help="default: the graphics card if there is one")
    a.add_argument("--model", default=FINAL)
    a.add_argument("--not-frozen", action="store_true", help="for own trials: do not compare the files with FROZEN.txt")
    a = a.parse_args()
    if not a.not_frozen:
        wrong = freeze.compare()
        if wrong:
            sys.exit("not the frozen version: " + "; ".join(wrong))
    done = run(Checker(a.model, a.engine), a.pictures, a.out)
    done["frozen"] = None if a.not_frozen else freeze.checksum(freeze.LIST)
    with open(os.path.join(a.out, "run.json"), "w") as f:
        json.dump(done, f, indent=1)
    print(json.dumps(done))


if __name__ == "__main__":
    main()
