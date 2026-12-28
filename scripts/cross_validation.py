"""Works out the tables of the cross-validation in docs/details.md again, from the scores of every photo in cross-validation/.

    python scripts/cross_validation.py                          reads the two CSV files; no photos and no weights needed
    python scripts/cross_validation.py --collect --data FOLDER  makes the two files again from runs/, after trainings of your own

Every score was given by the model that had not seen the photo in its training. The counting is done by decide.py, report.py and turned.py,
the same programs that were used from the start.
"""
import argparse
import csv
import json
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import offline  # noqa: E402,F401
import cv2  # noqa: E402
import numpy as np  # noqa: E402

import turned  # noqa: E402
from decide import count, held_out_verdicts, limit, limits, show  # noqa: E402
from report import DATA, MAP_WORDS, each_fold, load, map_numbers, ranking  # noqa: E402

FOLDER = os.path.join(HERE, "cross-validation")
MODELS = {"inspector": "dinov2_turned", "first_model": "dinov2", "resnet50": "resnet50_turned"}  # column: name in configs/
TURNED = ("inspector", "first_model")  # judged a second time with every photo turned by half
SCORES = ["id", "product", "label", "defect", "fold", "lies", "fc75", "inspector", "inspector_half_turn", "product_seen",
          "first_model", "first_model_half_turn", "resnet50"]
MAPS = ["id", "product", "touches", "touches_or_beside", "overlap", "overlap_cells", "marked_area", "map_area"]
PRINT = {"t06112": (105, 110), "t03421": (110, 112), "t05392": (130, 108)}  # where the print "FC-75" stands on three boards


def read(name):
    with open(os.path.join(FOLDER, name), newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write(name, columns, rows):
    os.makedirs(FOLDER, exist_ok=True)
    with open(os.path.join(FOLDER, name), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, columns)
        w.writeheader()
        w.writerows(rows)


# ---------------------------------------------------------------- making the files

def with_print(paths):
    """Which boards pcb4 have the print "FC-75": the place where it stands is compared with cut-outs from three of them."""
    def close_up(path):
        a = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        h, w = a.shape
        return cv2.resize(a[int(.15 * h):int(.75 * h), int(.2 * w):int(.65 * w)], (300, 300), interpolation=cv2.INTER_AREA)
    near = {i: close_up(p) for i, p in paths.items()}
    cuts = [near[i][y:y + 100, x:x + 40] for i, (x, y) in PRINT.items()]
    # the likeness is 0.65 to 1 with the print and at most 0.56 without it
    return {i: max(cv2.matchTemplate(a[60:240, 80:200], c, cv2.TM_CCOEFF_NORMED).max() for c in cuts) > 0.6 for i, a in near.items()}


def areas(heat, path):
    """The share of the photo that a person marked, and the share that the map marks."""
    mask = cv2.imread(path, cv2.IMREAD_UNCHANGED) > 0
    mask = mask.any(2) if mask.ndim == 3 else mask
    return mask.mean(), (cv2.resize(heat, mask.shape[::-1], interpolation=cv2.INTER_LINEAR) > 0.5).mean()


def collect(data):
    from model import PRODUCTS
    info = {r["id"]: r for r in turned.read_rows(data)}
    column = {}
    for name, run in MODELS.items():
        d = load(run, data)
        if name == "inspector":
            main = d
        assert (d["id"] == main["id"]).all()
        column[name] = d["cls"]
        if name in TURNED:
            column[name + "_half_turn"] = turned.turned_scores(run, d, info, data)
    name, bad = main["name"], main["bad"]
    lies = np.full(len(bad), "", dtype=object)
    for p in turned.BOARDS:
        m = np.flatnonzero(name == p)
        t = turned.lies_turned(np.stack([turned.small_grey(os.path.join(data, info[i]["image"])) for i in main["id"][m]]), ~bad[m])
        lies[m] = np.where(t, "turned", "usual")
    fc75 = with_print({i: os.path.join(data, info[i]["image"]) for i in main["id"][name == "pcb4"]})
    order = np.argsort(main["id"])
    write("scores.csv", SCORES, [{"id": main["id"][k], "product": name[k], "label": info[main["id"][k]]["label"], "defect": info[main["id"][k]]["defect"],
                                  "fold": main["fold"][k], "lies": lies[k], "product_seen": PRODUCTS[main["product"][k]],
                                  "fc75": {True: "yes", False: "no", None: ""}[fc75.get(main["id"][k])]}
                                 | {c: str(np.float32(v[k])) for c, v in column.items()} for k in order])
    rows = []
    for k in order[bad[order]]:
        one = {"maps": 1 / (1 + np.exp(-main["maps"][k:k + 1].astype(np.float32))), "name": name[k:k + 1], "bad": bad[k:k + 1], "mask": [main["mask"][k]]}
        on, near, area, cells, _ = map_numbers(one, data)[name[k]]
        marked, drawn = areas(one["maps"][0], os.path.join(data, main["mask"][k]))
        rows.append({"id": main["id"][k], "product": name[k], "touches": int(on), "touches_or_beside": int(near), "overlap": f"{area:.6f}",
                     "overlap_cells": f"{cells:.6f}", "marked_area": f"{marked:.6f}", "map_area": f"{drawn:.6f}"})
    write("maps.csv", MAPS, rows)
    print(f"{len(order)} photos in scores.csv, {len(rows)} defective ones in maps.csv")


# ---------------------------------------------------------------- the tables

def table():
    """The scores as report.py keeps them: one array for each column."""
    rows = read("scores.csv")
    d = {c: np.array([r[c] for r in rows]) for c in SCORES}
    d |= {c: d[c].astype(np.float32) for c in SCORES if c.startswith(tuple(MODELS))}
    return d | {"name": d["product"], "bad": d["label"] == "defective", "fold": d["fold"].astype(int)}


def share(k, n):
    return f"{k} of {n:,} ({100 * k / n:.1f}%)"


def against(d):
    """This model next to the ResNet-50."""
    lines = {w: [] for w in ("Defective parts found", "Good parts wrongly rejected", "Without fold 0", "Defective parts found or shown to a person",
                             "Good parts shown to a person", "Ranking of the photos, mean of the products (AUROC / AP)")}
    for c in ("inspector", "resnet50"):
        v = held_out_verdicts(d[c], d["name"], d["bad"], d["fold"])
        r, m = count(v, d["name"], d["bad"])["all"], d["fold"] != 0
        z = count(v[m], d["name"][m], d["bad"][m])["all"]
        auc, ap = ranking(d[c], d)
        for w, text in zip(lines, (*(f"{share(r[k], r[n])[:-1]}, range {100 * r[k + '_range'][0]:.1f} to {100 * r[k + '_range'][1]:.1f})"
                                     for k, n in (("found", "defective"), ("rejected", "good"))),
                                   f"{100 * z['found'] / z['defective']:.1f}% found, {100 * z['rejected'] / z['good']:.1f}% rejected",
                                   f"{100 * r['found_or_shown'] / r['defective']:.1f}%", f"{100 * r['shown'] / r['good']:.1f}%",
                                   f"{auc.mean():.4f} / {ap.mean():.4f}")):
            lines[w].append(text)
    return "\n".join(["| | DINOv2, fine-tuned | ResNet-50, fine-tuned |", "|---|---|---|"] + [f"| {w} | {a} | {b} |" for w, (a, b) in lines.items()])


def by_half(d):
    """The first and this model, on the photos as they are and turned by half."""
    v = {c: turned.judged(d | {"cls": d[c.removesuffix("_half_turn")]}, d[c]) for c in ("first_model", "first_model_half_turn", "inspector", "inspector_half_turn")}
    boards, bad, name = np.isin(d["name"], turned.BOARDS), d["bad"], d["name"]
    groups = [("Defective parts found", bad), ("of them boards", bad & boards), ("Good parts rejected", ~bad)]
    groups += [(p, ~bad & (name == p)) for p in turned.BOARDS] + [("the other eight products", ~bad & ~boards)]
    rows = ["| | First model, as they are | First model, turned | This model, as they are | This model, turned |", "|---|---|---|---|---|"]
    return "\n".join(rows + [f"| {w} | " + " | ".join(share(int((x[m] == "defective").sum()), int(m.sum())) for x in v.values()) + " |" for w, m in groups])


def map_table(maps):
    words, products = MAP_WORDS[:4], sorted({r["product"] for r in maps})
    values = {p: [np.mean([float(r[c]) for r in maps if r["product"] == p]) for c in MAPS[2:6]] for p in products}
    values["mean"] = np.mean(list(values.values()), axis=0)
    return "\n".join(["| Product | " + " | ".join(words) + " |", "|---|---|---|---|---|"] +
                     [f"| {p} | {100 * a:.1f}% | {100 * b:.1f}% | {c:.2f} | {e:.2f} |" for p, (a, b, c, e) in values.items()])


def no_lowest_limit(d):
    """Found and rejected if the limit were only "1 of 100 good ones", however low it lies."""
    over = np.zeros(len(d["bad"]), bool)
    for p in np.unique(d["name"]):
        for f in np.unique(d["fold"]):
            m = d["name"] == p
            over[m & (d["fold"] == f)] = d["inspector"][m & (d["fold"] == f)] > limit(d["inspector"][m & (d["fold"] != f) & ~d["bad"]], 0.01)
    return {"found": int((over & d["bad"]).sum()), "rejected": int((over & ~d["bad"]).sum())}


def single_numbers(d, maps):
    """The numbers that stand in the text."""
    from scipy.stats import binomtest, fisher_exact
    bad, name, fold = d["bad"], d["name"], d["fold"]
    v = {c: held_out_verdicts(d[c], name, bad, fold) for c in MODELS}
    hit = {c: x == "defective" for c, x in v.items()}

    def only(a, b):
        return int((hit[a] & ~hit[b] & bad).sum())

    free = no_lowest_limit(d)
    old, new = only("first_model", "inspector"), only("inspector", "first_model")
    fc = {w: (int((hit["inspector"] & ~bad & (d["fc75"] == w)).sum()), int((~bad & (d["fc75"] == w)).sum())) for w in ("yes", "no")}
    fisher = fisher_exact([[k, n - k] for k, n in fc.values()])[1]
    pcb1, lies = name == "pcb1", d["lies"] == "turned"
    missed = bad & ~hit["inspector"]
    empty = {r["id"]: float(r["map_area"]) == 0 for r in maps}
    return "\n".join([
        f"Defective parts found only by DINOv2: {only('inspector', 'resnet50')}, only by ResNet-50: {only('resnet50', 'inspector')}",
        f"Defective parts that the first model found and this one does not: {old}, the other way round: {new} (by chance: {100 * binomtest(new, old + new).pvalue:.0f} in 100)",
        f"Without the lowest limit: found {free['found']}, rejected {free['rejected']}",
        f"Product not recognised: {int((d['product_seen'] != name).sum())} of {len(bad):,}",
        f"Boards pcb1 that lie turned by half: defective {int((pcb1 & lies & bad).sum())} of {int((pcb1 & bad).sum())}, good {int((pcb1 & lies & ~bad).sum())} of {int((pcb1 & ~bad).sum())}",
        f"Boards pcb4 with the print FC-75: defective {int(((d['fc75'] == 'yes') & bad).sum())} of {int(((name == 'pcb4') & bad).sum())}, good {fc['yes'][1]} of {fc['yes'][1] + fc['no'][1]}",
        f"Good boards pcb4 rejected: with FC-75 {share(*fc['yes'])}, without {share(*fc['no'])} (by chance: {1000 * fisher:.0f} in 1,000)",
        f"Missed: {int(missed.sum())}, of them boards {int((missed & np.isin(name, turned.BOARDS)).sum())}, shown to a person {int((v['inspector'][missed] == 'look').sum())}",
        f"Empty map: {sum(empty[i] for i in d['id'][missed])} of {int(missed.sum())} missed, {sum(empty[i] for i in d['id'][bad & hit['inspector']])} of {int((bad & hit['inspector']).sum())} found",
        f"Area of the map divided by the marked area, median: {np.median([float(r['map_area']) / float(r['marked_area']) for r in maps if not empty[r['id']]]):.1f}",
        f"Defects smaller than one of 8 x 6 points: {100 * np.mean([float(r['marked_area']) < 1 / 48 for r in maps]):.0f}%",
    ])


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--collect", action="store_true", help="make the two files from runs/ and the photos")
    a.add_argument("--data", default=DATA, help="folder with train.csv, only for --collect")
    a = a.parse_args()
    if a.collect:
        return collect(a.data)
    d, maps = table(), read("maps.csv")
    whole = held_out_verdicts(d["inspector"], d["name"], d["bad"], d["fold"])
    for title, text in (("Against the ResNet-50", against(d)), ("Which way round a part lies", by_half(d)),
                        ("The five folds one by one", each_fold(d, "inspector").rstrip()), ("Each product", show(count(whole, d["name"], d["bad"]))),
                        ("The map on the defective photos", map_table(maps)), ("Single numbers", single_numbers(d, maps))):
        print(f"{title}\n\n{text}\n")
    with open(os.path.join(HERE, "final", "limits.json")) as f:
        same = json.load(f)["limits"] == limits(d["inspector"], d["name"], d["bad"])
    print("The limits in final/limits.json " + ("come out of these scores, to the last digit." if same else "DO NOT come out of these scores."))


if __name__ == "__main__":
    main()
