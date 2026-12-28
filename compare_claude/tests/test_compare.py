"""Tests with small invented photos and the mock of the gate; nothing is sent out, nothing costs money.

    python -m unittest discover -s compare_claude/tests        (in the main folder, about half a minute)

The gate is the folder apigate of the repository agent-reliability-test. It is looked for next to this repository, or where the
variable APIGATE says. Without it, or without the package anthropic, only the tests of the choice of photos and of the counting run.
"""
import csv
import importlib.util
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import compare as c  # noqa: E402

GATE = os.path.join(os.environ.get("APIGATE") or os.path.join(HERE, "../../agent-reliability-test/apigate"), "gate.py")
CAN_ASK = os.path.exists(GATE) and importlib.util.find_spec("anthropic") is not None
c.PAUSE = 0


def answer(score, **more):
    return {"text": json.dumps({"reason": "a small spot", "score": score}), "thinking_tokens": 300} | more


class Gate:
    """The gate in mock mode on a free port, with its own ledger."""
    def __init__(self, folder, script=None, limit=5):
        self.ledger = os.path.join(folder, "ledger.jsonl")
        with open(os.path.join(folder, "script.json"), "w") as f:
            json.dump(script or {}, f)
        self.process = subprocess.Popen([sys.executable, GATE, "--mode", "mock", "--port", "0", "--limit-usd", str(limit), "--ledger", self.ledger,
                                         "--script", f.name], stdout=subprocess.PIPE, text=True)
        self.url = self.process.stdout.readline().split(" on ")[1].split(",")[0]

    def booked(self):
        with open(self.ledger) as f:
            return [x for x in map(json.loads, f) if x["cost_usd"]]

    def close(self):
        self.process.terminate()
        self.process.wait()
        self.process.stdout.close()


class Base(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.dir, rng, self.rows = t.name, np.random.default_rng(1), []
        for sub in ("images", "masks"):
            os.makedirs(os.path.join(self.dir, sub))
        for p in ("nut", "bolt"):
            for n in range(16):
                name, bad = f"{p}{n:02}", n >= 10
                Image.fromarray(rng.integers(0, 255, (300, 420, 3), np.uint8)).save(os.path.join(self.dir, "images", name + ".jpg"))
                if bad:
                    mask = np.zeros((300, 420), np.uint8)
                    mask[20:31, 40:61] = 1
                    Image.fromarray(mask).save(os.path.join(self.dir, "masks", name + ".png"))
                self.rows.append({"id": name, "product": p, "label": "defective" if bad else "good", "image": f"images/{name}.jpg",
                                  "defect": ("scratch", "scratch", "scratch,dent", "dent", "burnt", "hole")[n - 10] if bad else "",
                                  "mask": f"masks/{name}.png" if bad else ""})
        self.examples = c.choose_examples(self.rows, self.dir, 2, 3)
        self.settings = c.make_settings("claude-sonnet-5-6", "medium", 2000, self.examples, self.dir)
        used = {e["id"] for x in self.examples.values() for e in x}
        self.sample = c.draw(self.rows, 5, 2, without=used)

    def gate(self, script=None, **kw):
        g = Gate(tempfile.mkdtemp(dir=self.dir), script, **kw)
        self.addCleanup(g.close)
        return g

    def go(self, gate, out="out", limit=5.0, workers=1, settings=None, first=None):
        return c.run(self.sample, self.dir, os.path.join(self.dir, out), settings or self.settings, self.examples, self.dir, gate.url, "test",
                     limit, workers, first, say=lambda *a, **k: None)

    def lines(self, out="out", name="answers.jsonl"):
        return c.read_lines(os.path.join(self.dir, out, name))

    def start(self, *words):
        """The program as it is called by hand, with the invented photos as the training part."""
        with open(os.path.join(self.dir, "train.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, list(self.rows[0]))
            w.writeheader()
            w.writerows(self.rows)
        with open(os.path.join(self.dir, "sample.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, ["id", "product", "image"])
            w.writeheader()
            w.writerows(self.sample)
        with open(os.path.join(self.dir, "examples.json"), "w") as f:
            json.dump(self.examples, f)
        return subprocess.Popen([sys.executable, os.path.join(HERE, "compare.py"), "--train", self.dir, "--examples", f.name, *words],
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=self.dir)


class Choice(Base):
    def test_examples_show_different_damage_and_its_place(self):
        for x in self.examples.values():
            bad = [e for e in x if e["label"] == "defective"]
            self.assertEqual((len(x), len(bad)), (5, 3))
            kinds = [set(e["defect"].split(", ")) for e in bad]
            self.assertFalse(kinds[0] & kinds[1] or kinds[1] & kinds[2] or kinds[0] & kinds[2])
            self.assertEqual(bad[0]["box"], [40, 60, 20, 30])

    def test_near_identical_photos_are_not_both_examples(self):
        before = c.twins
        self.addCleanup(setattr, c, "twins", before)
        group = {r["id"] for r in self.rows if r["product"] == "nut" and r["label"] == "good"} - {"nut00"}
        c.twins = lambda: {i: group for i in group}
        chosen = {e["id"] for e in c.choose_examples(self.rows, self.dir, 2, 3)["nut"]}
        self.assertEqual(len(chosen & group), 1)

    def test_sample_is_repeatable_nested_and_silent_about_labels(self):
        small, large = c.draw(self.rows, 3, 2), c.draw(list(reversed(self.rows)), 6, 4)
        self.assertEqual(small, c.draw(self.rows, 3, 2))
        self.assertLess({r["id"] for r in small}, {r["id"] for r in large})
        self.assertEqual(set(small[0]), {"id", "product", "image"})
        self.assertFalse({e["id"] for x in self.examples.values() for e in x} & {r["id"] for r in self.sample})
        with self.assertRaises(SystemExit):
            c.draw(self.rows, 11, 0)

    def test_fewer_products_are_the_same_ones_in_every_sample(self):
        a, b = c.draw(self.rows, 3, 0, products=1), c.draw(self.rows, 1, 2, products=1)
        self.assertEqual((len(a), len(b), len({r["product"] for r in a + b})), (3, 3, 1))

    def test_example_photos_are_not_judged_and_the_limit_must_be_a_number(self):
        p = self.start("draw", "train.csv", "final.csv", "--good", "3", "--defective", "1")
        self.assertIn("must not be judged", p.communicate()[0])
        self.assertEqual((p.returncode, os.path.exists(os.path.join(self.dir, "final.csv"))), (1, False))
        for wrong in ("nan", "inf", "0"):
            p = self.start("run", "sample.csv", ".", "out", "--base-url", "http://127.0.0.1:9", "--limit-usd", wrong)
            self.assertIn("is not an amount", p.communicate()[0])

    @unittest.skipUnless(os.path.exists(os.path.join(c.TRAIN, "train.csv")), "needs the training photos")
    def test_delivered_samples(self):
        label = {r["id"]: r["label"] for r in c.read_table(os.path.join(c.TRAIN, "train.csv"))}
        with open(os.path.join(HERE, "examples.json")) as f:
            examples = {e["id"] for x in json.load(f).values() for e in x}
        ids = {}
        for name, products, good, defective in (("practice", 12, 100, 0), ("practice_small", 8, 100, 0), ("pilot", 12, 1, 1)):
            rows = c.read_table(os.path.join(HERE, name + ".csv"))
            ids[name] = {r["id"] for r in rows}
            count = {(p, k): sum(r["product"] == p and label[r["id"]] == k for r in rows) for p in {r["product"] for r in rows} for k in ("good", "defective")}
            self.assertEqual(count, {(p, k): good if k == "good" else defective for p, k in count})
            self.assertEqual((len(count), len(ids[name])), (2 * products, products * (good + defective)))
            self.assertFalse(ids[name] & examples)
        self.assertLess(ids["practice_small"], ids["practice"])
        self.assertEqual({i for i in ids["pilot"] if label[i] == "good"}, ids["pilot"] & ids["practice"])  # not paid twice

    def test_request(self):
        shared, tokens = c.example_blocks(self.examples["nut"], self.dir)
        body = c.request(self.settings, shared, c.photo(os.path.join(self.dir, "images/nut03.jpg"))[0])
        content = body["messages"][0]["content"]
        words = json.dumps([b.get("text") for b in content] + [body["system"]] + [sorted(b) for b in content])
        self.assertNotIn("nut", words)  # no file name and no product name: a file name might tell the label
        self.assertEqual([i for i, b in enumerate(content) if "cache_control" in b], [len(shared) - 1])
        self.assertEqual(sum(b["type"] == "image" for b in content), 6)
        self.assertGreater(tokens, 5 * 15 * 11)

    def test_photo_goes_out_unchanged_unless_too_large_or_turned(self):
        path = os.path.join(self.dir, "images/nut00.jpg")
        self.assertEqual(c.photo(path)[1], 15 * 11)
        with open(path, "rb") as f:
            self.assertEqual(c.base64.b64decode(c.photo(path)[0]["source"]["data"]), f.read())
        im = Image.new("RGB", (4000, 3000))
        im.save(os.path.join(self.dir, "large.bmp"))
        block, tokens = c.photo(os.path.join(self.dir, "large.bmp"))
        self.assertEqual(block["source"]["media_type"], "image/jpeg")
        self.assertTrue(4000 < tokens <= c.MOST_TOKENS)
        exif = Image.Exif()
        exif[274] = 6
        Image.new("RGB", (280, 56)).save(os.path.join(self.dir, "turned.jpg"), exif=exif)
        turned = Image.open(c.io.BytesIO(c.base64.b64decode(c.photo(os.path.join(self.dir, "turned.jpg"))[0]["source"]["data"])))
        self.assertEqual(turned.size, (56, 280))


@unittest.skipUnless(CAN_ASK, "needs the folder apigate and the package anthropic")
class Run(Base):
    def test_stop_at_the_limit_and_go_on_without_paying_twice(self):
        g = self.gate({"*": [answer(n) for n in range(1, 40)]})
        with self.assertRaisesRegex(c.Stop, "cost limit"):
            self.go(g, limit=0.05)
        n = len(self.lines())
        self.assertTrue(0 < n < 14)
        with open(os.path.join(self.dir, "out/answers.jsonl"), "a") as f:
            f.write('{"id": "nut0')  # as after a crash
        self.assertEqual(self.go(g, workers=3), 0)
        self.assertEqual(self.go(g), 0)
        x = self.lines()
        self.assertEqual(sorted(y["id"] for y in x), sorted(r["id"] for r in self.sample))
        self.assertEqual(len(g.booked()), 14)
        self.assertAlmostEqual(sum(y["usd"] for y in x), sum(y["cost_usd"] for y in g.booked()), places=9)
        self.assertEqual(sum(y["written"] > 0 for y in x), 2)  # the examples are written once for each product
        self.assertTrue(all(y["read"] > 500 for y in x if not y["written"]))

    def test_unusable_answers_are_asked_again_and_then_go_to_a_person(self):
        bad = [answer(400), {"stop": "refusal"}, answer(7, stop="max_tokens")]
        g = self.gate({"*": bad + [{"error": 529}, {"stop": "schema_enforcement_failed"}, answer(33)] + [answer(5)] * 20})
        self.assertEqual(self.go(g), 0)
        done, first, second = c.finished(self.lines()), *[r["id"] for r in self.sample[:2]]
        self.assertEqual((done[first], done[second]), (None, 33))
        self.assertEqual([x["reason"].split(":")[0] for x in self.lines()[:3]], ["score 400", "stopped", "stopped"])
        self.assertEqual(c.verdict(None, {"reject": 5, "look": 3}), "look")

    def test_waits_for_calls_under_way_before_it_gives_up(self):
        self.go(self.gate(), out="before")
        cost = sum(x["usd"] for x in self.lines("before"))
        # room for one call at its highest price on top of the real cost, not for three
        most = c.usd("claude-sonnet-5-6", {"input": 0, "written": 1.25 * max(x["written"] + x["read"] + x["input"] for x in self.lines("before")) + 2500,
                                           "read": 0, "output": 2000})
        self.assertEqual(self.go(self.gate({"*": [{"slow": 0.1}] * 20}), limit=cost + most, workers=3), 0)

    def test_an_error_that_may_be_billed_stops_at_once_and_is_counted(self):
        for n, step in enumerate(({"error": 500}, {"error": 504}, {"break": True})):
            with self.subTest(step):
                g, out = self.gate({"*": [answer(5)] * 3 + [step] + [answer(5)] * 20}), f"out{n}"
                with self.assertRaisesRegex(c.Stop, "may have been paid"):
                    self.go(g, out)
                self.assertEqual((len(g.booked()), len(self.lines(out)), len(self.lines(out, "unclear.jsonl"))), (4, 3, 1))
                record = c.Record(os.path.join(self.dir, out), 5)
                record.close()
                self.assertGreater(record.spent, sum(x["usd"] for x in self.lines(out)) + 0.02)  # the 2,000 tokens of an answer alone
                self.assertEqual(self.go(g, out), 0)
                self.assertEqual(sorted(x["id"] for x in self.lines(out)), sorted(r["id"] for r in self.sample))

    def test_refused_calls_cost_nothing_and_are_sent_again(self):
        g = self.gate({"*": [{"error": 529}, {"error": 429}] * 2 + [answer(5)] * 20})
        self.assertEqual(self.go(g), 0)
        self.assertEqual((len(g.booked()), self.lines(name="unclear.jsonl")), (14, []))
        with open(GATE) as f:
            self.assertIn('Refuse(502, "apigate: no connection to the API")', f.read())  # not_paid() goes by these words

    def test_no_gate(self):
        g = self.gate()
        g.close()
        with self.assertRaisesRegex(c.Stop, "no gate at"):
            self.go(g)
        self.assertEqual(self.lines(name="unclear.jsonl"), [])

    def test_stops_after_five_useless_answers(self):
        g = self.gate({"*": [answer(5, stop="max_tokens")] * 30})
        for paid in (5, 6):  # a second start pays one more, not five
            with self.assertRaisesRegex(c.Stop, "5 answers in a row"):
                self.go(g)
            self.assertEqual(len(self.lines()), paid)

    def test_a_stop_from_outside_loses_no_paid_answer(self):
        for n, (kind, before) in enumerate(((signal.SIGINT, 0), (signal.SIGTERM, 0), (signal.SIGTERM, 1))):  # 0: the first call of a product
            with self.subTest(kind):
                g = self.gate({"*": [answer(5)] * before + [answer(5) | {"slow": 1.5}] * 20})
                p = self.start("run", "sample.csv", ".", f"out{n}", "--base-url", g.url, "--limit-usd", "3")
                end = time.time() + 20
                while len(self.under_way(g)) < (3 if before else 1) and time.time() < end:
                    time.sleep(0.05)
                p.send_signal(kind)
                self.assertIn("stopped by hand", p.communicate()[0])
                self.assertEqual(len(self.lines(f"out{n}")), len(g.booked()))
                self.assertGreater(len(g.booked()), before)

    def under_way(self, g):
        try:
            with open(g.ledger + ".open") as f:
                return json.load(f)["calls"]
        except (FileNotFoundError, ValueError):
            return {}

    def test_pilot_other_settings_and_limit_of_the_gate(self):
        g = self.gate(limit=0.5)
        self.assertEqual(self.go(g, first=1), 12)
        with self.assertRaisesRegex(c.Stop, "other settings"):
            self.go(g, settings=self.settings | {"effort": "high"})
        with self.assertRaisesRegex(c.Stop, "status 402"):
            self.go(self.gate(limit=0.001), out="out2")

    def test_stops_when_the_cache_does_not_work(self):
        g, before = self.gate(), c.example_blocks
        self.addCleanup(setattr, c, "example_blocks", before)

        def without_mark(*a):
            blocks, n = before(*a)
            return [{k: v for k, v in b.items() if k != "cache_control"} for b in blocks], n
        c.example_blocks = without_mark
        with self.assertRaisesRegex(c.Stop, "do not come from the cache"):
            self.go(g)
        self.assertEqual(len(self.lines()), 4)

    def test_failing_calls_leave_photos_open(self):
        g = self.gate({"*": [{"error": 400}]})
        with self.assertRaisesRegex(c.Stop, "status 400"):
            self.go(g)
        self.assertEqual(self.go(g), 0)

    def test_prices_are_those_of_the_gate(self):
        sys.path.insert(0, os.path.dirname(GATE))
        import gate
        for model, (i, w, r, o) in c.PRICES.items():
            self.assertEqual((i, w, r, o), tuple(gate.PRICES[model][gate.RATES.index(k)] for k in ("input", "write_5m", "read", "output")))


class Result(unittest.TestCase):
    def test_limits(self):
        self.assertEqual(c.set_limits([1, 2, 2, 3] * 20), {"reject": 5, "look": 3})
        lim = c.set_limits([1] * 78 + [30, 41])  # 80 photos: none may be rejected
        self.assertEqual(sum(s > lim["reject"] for s in [30, 41]), 0)
        self.assertLess(lim["reject"], 42)
        self.assertEqual(c.set_limits([1] * 98 + [30, 41])["reject"], 35.5)  # 100 photos: one
        self.assertEqual(c.set_limits([1] * 97 + [30, 30, 30])["reject"], 30)  # equal scores: rather none than three

    def test_sign_test(self):
        self.assertEqual([c.sign_test(0, 0), c.sign_test(3, 3), c.sign_test(0, 5), c.sign_test(5, 0)], [1, 1, 0.0625, 0.0625])
        self.assertAlmostEqual(c.sign_test(2, 10), 2 * (1 + 12 + 66) / 4096)

    def test_compare(self):
        ids = [f"x{n}" for n in range(8)]
        labels = {i: {"product": "nut", "label": "defective" if n < 4 else "good"} for n, i in enumerate(ids)}
        inspector = {i: {"score": str(s), "verdict": v} for i, s, v in zip(ids, (4, 3, 2, -4, -5, -5, 1, -5),
                     ("defective", "defective", "defective", "good", "good", "good", "defective", "good"))}
        claude = dict(zip(ids, (90, 4, None, 80, 1, 2, 3, 1)))
        r = c.compare(ids, labels, claude, {"nut": {"reject": 5, "look": 3}}, inspector)
        self.assertEqual({k: r["pairs"]["found"][k] for k in ("both", "only_inspector", "only_claude", "neither")},
                         {"both": 1, "only_inspector": 2, "only_claude": 1, "neither": 0})
        self.assertEqual(r["counts"]["Claude"]["all"]["found_or_shown"], 4)
        self.assertEqual(r["pairs"]["rejected"]["only_inspector"], 1)
        self.assertAlmostEqual(r["ranking"]["Inspector"], (4 + 4 + 4 + 3) / 16)
        self.assertAlmostEqual(r["ranking"]["Claude"], (4 + 4 + 0 + 4) / 16)
        self.assertIn("| nut | 3 of 4 | 2 of 4 | 1 of 4 | 0 of 4 |", c.show(r, "m"))
        other = c.compare(ids, labels, claude, {"nut": {"reject": 5, "look": 3}}, inspector, {"nut": {"reject": 2.5, "look": 0}})
        self.assertEqual(other["counts"]["Inspector"]["all"]["found"], 2)

    def test_range_counts_the_luck_of_the_limits(self):
        rng = np.random.default_rng(2)
        ids = [f"x{n}" for n in range(60)]
        labels = {i: {"product": "nut", "label": "defective" if n < 30 else "good"} for n, i in enumerate(ids)}
        good, seen = rng.normal(-4, 1, 100), rng.normal(-2, 1, 60)
        inspector, claude = {i: {"score": str(s)} for i, s in zip(ids, seen)}, dict(zip(ids, (seen + 8).tolist()))
        # Claude's scores are the inspector's plus 8, and so are the lowest limits: the same verdicts whatever is drawn
        self.assertEqual(c.redrawn(ids, labels, claude, {"nut": (good + 8, good)}, inspector, 50), [[0, 0], [0, 0]])
        (low, high), _ = c.redrawn(ids, labels, claude, {"nut": (good + 8, rng.permutation(good))}, inspector, 200)
        self.assertTrue(low < 0 < high)
        (low, high), _ = c.redrawn(ids, labels, claude | {i: None for i in ids[:30]}, {"nut": (good + 8, good)}, inspector, 200)
        self.assertLess(high, 0)

    def test_forecast_agrees_with_the_limits_of_the_run(self):
        full, small = (14.0, 4.5), (9.0, 3.0)
        self.assertEqual(c.largest({"full": full, "small": small}, (15, 5), 0.14), "full")
        self.assertEqual(c.largest({"full": (14.5, 4.5), "small": small}, (15, 5), 0.14), "small")  # 14.5 and 3% and one call: 15.08
        self.assertEqual(c.largest({"full": (14.0, 4.8), "small": small}, (15, 5), 0.14), "small")
        self.assertIsNone(c.largest({"full": full, "small": small}, (8, 5), 0.14))

    def test_forecast_by_hand(self):
        self.assertAlmostEqual(c.forecast("claude-sonnet-5-6", 100, 1, 16000, 2000, 500),
                               (100 * (2000 * 2 + 500 * 10) + 99 * 16000 * 0.1 + 16000 * 2.5) / 1e6)

    def test_table_is_read_by_name(self):
        with tempfile.NamedTemporaryFile("w", suffix=".csv", newline="") as f:
            w = csv.writer(f)
            w.writerows([["image", "product", "label"], ["a/b.jpg", "nut", "good"]])
            f.flush()
            self.assertEqual(list(c.label_of(c.read_table(f.name))), ["b"])


class Published(unittest.TestCase):
    def test_the_limits_come_out_of_the_practice_answers(self):
        with tempfile.TemporaryDirectory() as t:
            new = os.path.join(t, "limits.json")
            subprocess.run([sys.executable, os.path.join(HERE, "compare.py"), "limits", os.path.join(HERE, "answers/practice"), c.HELD_OUT,
                            os.path.join(HERE, "practice.csv"), "--file", new], check=True, capture_output=True)
            with open(new) as a, open(os.path.join(HERE, "limits.json")) as b:
                self.assertEqual(a.read(), b.read())

    def test_the_tables_stand_in_the_details(self):
        with open(os.path.join(HERE, "answers/final/result.json")) as f:
            r = json.load(f)
        with open(os.path.join(HERE, "../docs/details.md"), encoding="utf-8") as f:
            details = set(f.read().splitlines())
        said = c.show(r, "Claude Sonnet 5.6").splitlines() + c.show(r["as_delivered"], "Claude Sonnet 5.6").split("\n\n| Product")[0].splitlines()
        lines = [x for x in said if x.startswith("|")]
        self.assertEqual((len(lines), [x for x in lines if x not in details]), (7 + 15 + 7, []))


if __name__ == "__main__":
    unittest.main()
