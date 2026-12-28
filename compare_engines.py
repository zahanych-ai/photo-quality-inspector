"""Do PyTorch and the exported ONNX file give the same answers, and how long does one picture take?

    python compare_engines.py --pictures 120        takes every n-th training picture, writes final/engines.json
"""
import offline  # noqa: F401
import argparse
import json
import os
import time

import numpy as np

from cooling import Card
from folds import read_rows
from inspector import FINAL, Checker
from report import DATA


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--data", default=DATA)
    a.add_argument("--pictures", type=int, default=120)
    a.add_argument("--timed", type=int, default=20, help="pictures for measuring the time, one after the other")
    a.add_argument("--threads", type=int, default=8)
    a = a.parse_args()
    rows = read_rows(a.data)
    rows = rows[:: len(rows) // a.pictures][: a.pictures]
    paths = [os.path.join(a.data, r["image"]) for r in rows]
    card, answers, out = Card(), {}, {"pictures": len(paths), "threads": a.threads}
    for engine in ("card", "processor", "onnx"):
        c = Checker(FINAL, engine, a.threads)
        for p in paths[: a.timed // 2]:  # to warm up: a resting card first has to raise its clock
            c.look([c.prepare(p)])
        times, before = [], card.temperature()
        for p in paths[: a.timed]:
            t0 = time.perf_counter()
            x = c.prepare(p)
            t1 = time.perf_counter()
            c.look([x])  # returns numbers, so the card is finished by then
            times.append((time.perf_counter() - t0, time.perf_counter() - t1))
        whole, model = np.median(times, axis=0) * 1000
        out[engine] = {"milliseconds_for_one_picture": round(float(whole), 1), "of_it_the_model": round(float(model), 1),
                       "slowest": round(1000 * max(t for t, _ in times), 1),
                       "card_degrees_before_and_after": [before, card.temperature()], "load_of_the_computer": round(os.getloadavg()[0], 1)}
        answers[engine] = [c.look([c.prepare(p)])[0] for p in paths]
        print(engine, out[engine], flush=True)
    for one, other in (("processor", "onnx"), ("card", "onnx")):
        pairs = list(zip(answers[one], answers[other]))
        out[f"{one} against {other}"] = {
            "largest_difference_of_a_score": round(max(abs(x["score"] - y["score"]) for x, y in pairs), 6),
            "largest_difference_in_a_map": round(max(float(np.abs(x["map"] - y["map"]).max()) for x, y in pairs), 6),
            "different_verdicts": sum(x["verdict"] != y["verdict"] for x, y in pairs)}
    with open(os.path.join(FINAL, "engines.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
