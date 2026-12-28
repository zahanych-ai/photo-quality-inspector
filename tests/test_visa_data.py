"""Tests of scripts/visa_data.py with a very small invented archive.

    python -m unittest discover -s tests        (in this folder)
"""
import csv
import io
import os
import subprocess
import sys
import tarfile
import tempfile
import unittest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "scripts"))
import visa_data  # noqa: E402


def split_rows():
    rows = []
    for k in range(20):
        bad = k % 4 == 0
        kind, folder = ("anomaly", "Anomaly") if bad else ("normal", "Normal")
        rows.append({"object": "candle", "split": "test" if k % 5 == 0 else "train", "label": kind, "image": f"candle/Data/Images/{folder}/{k:03d}.JPG",
                     "mask": f"candle/Data/Masks/Anomaly/{k:03d}.png" if bad else ""})
    return rows


def as_csv(rows):
    f = io.StringIO()
    w = csv.DictWriter(f, list(rows[0]))
    w.writeheader()
    w.writerows(rows)
    return f.getvalue().encode()


class VisaData(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.rows = split_rows()
        self.tar = os.path.join(self.folder.name, "small.tar")
        with tarfile.open(self.tar, "w") as t:
            def put(name, raw):
                m = tarfile.TarInfo(name)
                m.size = len(raw)
                t.addfile(m, io.BytesIO(raw))
            put(visa_data.SPLIT, as_csv(self.rows))
            put("candle/image_anno.csv", as_csv([{"image": r["image"], "label": "melt" if r["mask"] else "normal", "mask": r["mask"]} for r in self.rows]))
            for r in self.rows:
                if r["split"] == "train":  # the photos of the test part are not even there: nobody may ask for them
                    for n in filter(None, (r["image"], r["mask"])):
                        put(n, ("content of " + n).encode())

    def run_it(self, *more):
        out = os.path.join(self.folder.name, "out")
        r = subprocess.run([sys.executable, os.path.join(HERE, "scripts", "visa_data.py"), *more, "--out", out], capture_output=True, text=True)
        return out, r

    def test_every_photo_gets_its_label_and_its_mask(self):
        out, r = self.run_it(self.tar)
        self.assertIn("not the numbers of the official split", r.stderr)  # 16 photos instead of 6,493: it says so
        with open(os.path.join(out, "train.csv"), newline="") as f:
            rows = list(csv.DictReader(f))
        old = {x["image"]: x for x in self.rows if x["split"] == "train"}
        self.assertEqual([x["id"] for x in rows], [f"t{k:05d}" for k in range(len(old))])
        for x in rows:
            with open(os.path.join(out, x["image"])) as f:
                source = old.pop(f.read().removeprefix("content of "))
            self.assertEqual((x["label"], x["defect"]), ("defective", "melt") if source["mask"] else ("good", ""))
            if source["mask"]:
                with open(os.path.join(out, x["mask"])) as f:
                    self.assertEqual(f.read(), "content of " + source["mask"])
        self.assertEqual(old, {})
        self.assertIn("already there", self.run_it(self.tar)[1].stderr)

    def test_the_labels_of_the_test_part_from_the_split_file_alone(self):
        path = os.path.join(self.folder.name, "split.csv")
        with open(path, "wb") as f:
            f.write(as_csv(self.rows))
        out, r = self.run_it(path, "--part", "test")
        self.assertEqual(r.returncode, 0, r.stderr)
        with open(os.path.join(out, "labels.csv"), newline="") as f:
            rows = list(csv.DictReader(f))
        want = [(x["id"], x["label"]) for x in visa_data.name_all(self.rows) if x["part"] == "test"]
        self.assertEqual([(x["id"], x["label"]) for x in rows], want)
        self.assertEqual(sum(x["label"] == "defective" for x in rows), sum(bool(x["mask"]) for x in self.rows if x["split"] == "test"))

    def test_a_saved_web_page_is_refused_in_words(self):
        path = os.path.join(self.folder.name, "2cls_highshot.csv")
        with open(path, "w") as f:
            f.write("<!DOCTYPE html>\n<html>\n<body>object,split,label,image,mask</body>\n</html>\n")
        out, r = self.run_it(path, "--part", "test")
        self.assertEqual(r.returncode, 1)
        self.assertIn("save the raw file", r.stderr)
        self.assertNotIn("Traceback", r.stderr)
        self.assertFalse(os.path.exists(os.path.join(out, "labels.csv")))


if __name__ == "__main__":
    unittest.main()
