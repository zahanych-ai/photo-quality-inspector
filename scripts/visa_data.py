"""Makes the data folders out of the official VisA archive: photos, masks and labels under the names that folds.json and final-test/ use.

    python scripts/visa_data.py VisA_20220922.tar                the training part: ../public/visa/train, with train.csv
    python scripts/visa_data.py VisA_20220922.tar --part test    the test part: ../public/visa/test, with labels.csv
    python scripts/visa_data.py 2cls_highshot.csv --part test    from the small split file alone: labels.csv only, no photos

The names are given in an order drawn by a fixed seed, so that nobody can read the label out of a name: t00000 and so on for training,
s00000 and so on for the test. The archive is not unpacked; only the files of the wanted part are read. Nothing is downloaded.
The training part is compared with the one that the inspector learned from. If it differs in one byte, the program says so.
"""
import argparse
import collections
import csv
import hashlib
import io
import os
import random
import sys
import tarfile

SPLIT = "split_csv/2cls_highshot.csv"
SEED = 20261225
LETTER = {"train": "t", "test": "s"}
COUNTS = {"train": {"good": 5773, "defective": 720}, "test": {"good": 3848, "defective": 480}}
TRAIN_LIST = "91ce576b29284288f3165808ac3d44461f5c66daa5b61d1a37372e689042f460"  # SHA-256 of train.csv
TRAIN_FILES = "9b83ac7f9c92dca8cfbeb40368e80838c5f25c5d0261fab7305e5decf7f64d15"  # SHA-256 over the checksums of all its photos and masks
COLUMNS = ["id", "product", "label", "defect", "image", "mask"]


def name_all(split_rows):
    """The lines of the split file, each with its new name. Both parts are shuffled together and then counted on their own."""
    rows, count, out = list(split_rows), collections.Counter(), []
    random.Random(SEED).shuffle(rows)
    for r in rows:
        name = f"{LETTER[r['split']]}{count[r['split']]:05d}"
        count[r["split"]] += 1
        out.append({"id": name, "product": r["object"], "label": "good" if r["label"] == "normal" else "defective", "defect": "",
                    "image": f"images/{name}.jpg", "mask": f"masks/{name}.png" if r["mask"] else "",
                    "part": r["split"], "old_image": r["image"], "old_mask": r["mask"]})
    return out


def read_csv(raw):
    return list(csv.DictReader(io.TextIOWrapper(io.BytesIO(raw), encoding="utf-8", newline="")))


def write_csv(path, rows, columns):
    with open(path + ".part", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, columns, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    os.replace(path + ".part", path)


def checksum(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def unpack(archive, rows, out, say=print):
    """Writes the photos and masks of these rows, in the order in which they lie in the archive. Returns one checksum over all of them."""
    place, sums = {m.name: m for m in archive.getmembers()}, {}
    jobs = [(r[f"old_{k}"], r[k]) for r in rows for k in ("image", "mask") if r[k]]
    missing = [old for old, _ in jobs if old not in place]
    if missing:
        raise SystemExit(f"{len(missing)} files are not in the archive, for example {missing[0]}")
    for d in ("images", "masks"):
        os.makedirs(os.path.join(out, d), exist_ok=True)
    for n, (old, new) in enumerate(sorted(jobs, key=lambda j: place[j[0]].offset), 1):
        raw = archive.extractfile(place[old]).read()
        sums[new] = hashlib.sha256(raw).hexdigest()
        with open(os.path.join(out, new), "wb") as f:
            f.write(raw)
        if n % 1000 == 0:
            say(f"{n} of {len(jobs)} files", flush=True)
    return hashlib.sha256("".join(f"{sums[n]}  {n}\n" for n in sorted(sums)).encode()).hexdigest()


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("source", help="VisA_20220922.tar, or only the file 2cls_highshot.csv")
    a.add_argument("--part", choices=("train", "test"), default="train")
    a.add_argument("--out", help="default: ../public/visa/train or ../public/visa/test, next to this repository; train.py looks there")
    a = a.parse_args()
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = a.out or os.path.join(here, "..", "public", "visa", a.part)
    table = os.path.join(out, "train.csv" if a.part == "train" else "labels.csv")
    if os.path.exists(table):
        sys.exit(f"{os.path.normpath(table)} is already there; nothing was changed")
    os.makedirs(out, exist_ok=True)

    if not tarfile.is_tarfile(a.source):
        with open(a.source, "rb") as f:
            split = read_csv(f.read())
        if not split or not {"object", "split", "label", "image", "mask"} <= set(split[0]):
            sys.exit(f"{a.source} is not the split file. If it comes from GitHub: save the raw file, not the web page around it")
        rows = [r for r in name_all(split) if r["part"] == a.part]
        write_csv(os.path.join(out, "labels.csv"), rows, COLUMNS[:3])
        print(f"{len(rows)} labels in {os.path.normpath(out)}; no photos, because this is only the split file")
        return
    with tarfile.open(a.source) as archive:
        rows = [r for r in name_all(read_csv(archive.extractfile(SPLIT).read())) if r["part"] == a.part]
        kinds = {}  # which defect: written in one list for each product
        for m in archive.getmembers():
            if m.name.endswith("image_anno.csv"):
                kinds |= {r["image"]: r["label"] for r in read_csv(archive.extractfile(m).read())}
        for r in rows:
            r["defect"] = kinds.get(r["old_image"], "") if r["label"] == "defective" else ""
        files = unpack(archive, rows, out)
    write_csv(table, rows, COLUMNS)  # last, so that a list without its photos never lies there
    count = dict(collections.Counter(r["label"] for r in rows))
    print(f"{count} in {os.path.normpath(out)}")
    if count != COUNTS[a.part]:
        sys.exit("these are not the numbers of the official split")
    if a.part == "train":
        wrong = [w for w, same in (("the list", checksum(table) == TRAIN_LIST), ("the photos or masks", files == TRAIN_FILES)) if not same]
        if wrong:
            sys.exit(" and ".join(wrong) + " differ from the data that the inspector learned from: folds.json does not fit")
        print("the same data, byte for byte, that the inspector learned from; folds.json fits")


if __name__ == "__main__":
    main()
