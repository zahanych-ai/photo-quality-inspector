"""Do the tables in docs/details.md come out of the published scores?

    python -m unittest discover -s tests        (in this folder)
"""
import contextlib
import io
import json
import os
import sys
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [HERE, os.path.join(HERE, "scripts")]
import cross_validation  # noqa: E402


class CrossValidation(unittest.TestCase):
    def test_every_line_of_the_tables_stands_in_the_details(self):
        said = io.StringIO()
        with contextlib.redirect_stdout(said), mock.patch.object(sys, "argv", ["cross_validation.py"]):
            cross_validation.main()
        with open(os.path.join(HERE, "docs", "details.md"), encoding="utf-8") as f:
            details = set(f.read().splitlines())
        lines = [x for x in said.getvalue().splitlines() if x.startswith("|")]
        self.assertGreater(len(lines), 50)
        self.assertEqual([x for x in lines if x not in details], [])
        self.assertIn("come out of these scores, to the last digit", said.getvalue())

    def test_the_folds_are_those_of_the_training(self):
        with open(os.path.join(HERE, "folds.json")) as f:
            fold = json.load(f)["fold"]
        self.assertEqual({r["id"]: int(r["fold"]) for r in cross_validation.read("scores.csv")}, fold)


if __name__ == "__main__":
    unittest.main()
