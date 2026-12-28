"""Tests with small invented pictures and an untrained small network; no data and no graphics card needed.

    python -m unittest discover -s tests        (in this folder, under a minute)
"""
import base64
import csv
import json
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import offline  # noqa: E402,F401
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import decide  # noqa: E402
import folds  # noqa: E402
import freeze  # noqa: E402
import predict  # noqa: E402
import score  # noqa: E402
from data import CELL, PATCH, Mixed, Pictures, change, choose_cut, damage, read_mask, read_picture, to_tensor  # noqa: E402
from model import PRODUCTS, build, see  # noqa: E402

torch.set_num_threads(4)
H, W = 112, 140
SMALL = {"model": "dinov2", "height": H, "width": W, "seed": 1, "layers": [1, 2, 3], "train_blocks": 12, "weight_decay": 0.05,
         "batch": [4, 2], "cut": [56, 70], "cut_batch": [8, 3], "whole_every": 4, "steps_per_epoch": 6,
         "backbone_config": {"hidden_size": 48, "num_hidden_layers": 3, "num_attention_heads": 4, "mlp_ratio": 2, "image_size": 70,
                             "patch_size": 14, "num_register_tokens": 4}}


def photo(rng, h=200, w=260):
    return cv2.resize(rng.integers(0, 255, (h // 20, w // 20, 3), dtype=np.uint8), (w, h), interpolation=cv2.INTER_CUBIC)


def small_model(folder):
    torch.manual_seed(0)
    net = build(SMALL).eval()
    torch.save({"cfg": SMALL, "net": {k: v.half() if v.is_floating_point() else v for k, v in net.state_dict().items()}}, os.path.join(folder, "model.pt"))
    with open(os.path.join(folder, "limits.json"), "w") as f:
        json.dump({"score": "both", "views": 3, "cfg": {"height": H, "width": W}, "limits": {p: {"reject": 0.0, "look": -1.0} for p in PRODUCTS}}, f)


class Rule(unittest.TestCase):
    def test_at_most_the_share_is_rejected(self):
        rng = np.random.default_rng(0)
        for n in (50, 99, 100, 101, 300, 601):
            for share in (0.01, 0.02, 0.05):
                s = rng.normal(size=n)
                above = int((s > decide.limit(s, share)).sum())
                self.assertLessEqual(above, share * n)
                self.assertEqual(above, int(share * n + 1e-9))

    def test_a_limit_never_lies_in_the_crowd(self):
        score, product = np.linspace(-5, -4, 200), np.array(["a"] * 200)
        self.assertEqual(decide.limits(score, product, np.zeros(200, bool)), {"a": {"reject": -3.0, "look": -3.5}})

    def test_three_answers(self):
        lim = {"reject": 2.0, "look": 1.0}
        self.assertEqual([decide.verdict(s, lim) for s in (0, 1, 1.5, 2, 2.1)], ["good", "good", "look", "look", "defective"])

    def test_limits_do_not_see_the_judged_fold(self):
        n = 200
        score, product = np.arange(n) / n, np.array(["a"] * n)
        bad, fold = np.zeros(n, bool), np.arange(n) % 2
        before = decide.held_out_verdicts(score, product, bad, fold)
        score[fold == 1] += 100  # must only change the limits for fold 0
        after = decide.held_out_verdicts(score, product, bad, fold)
        self.assertTrue((after[fold == 0] == "good").all())
        self.assertTrue((after[fold == 1] == "defective").all())
        self.assertTrue((before != "defective").sum() > 190)

    def test_the_folds_one_by_one(self):
        from report import each_fold
        n = 300
        d = {"cls": np.where(np.arange(n) % 10 == 0, 5.0, -5.0), "name": np.array(["a"] * n), "bad": np.arange(n) % 10 == 0, "fold": np.arange(n) // 10 % 3}
        d["cls"][0] = -5  # one miss, in fold 0
        lines = each_fold(d, "cls").splitlines()
        self.assertEqual(lines[2], "| 0 | 9 of 10 (90.0%) | 0 of 90 (0.0%) |")
        self.assertEqual(lines[5], "| all without 0 | 20 of 20 (100.0%) | 0 of 180 (0.0%) |")

    def test_count_and_range(self):
        r = decide.count(["defective", "look", "good", "defective", "good"], ["a"] * 5, [1, 1, 1, 0, 0])["all"]
        self.assertEqual((r["defective"], r["found"], r["found_or_shown"], r["good"], r["rejected"], r["shown"]), (3, 1, 2, 2, 1, 0))
        low, high = decide.interval(95, 100)
        self.assertAlmostEqual(low, 0.8882, 3)
        self.assertAlmostEqual(high, 0.9785, 3)


class Folds(unittest.TestCase):
    def test_same_pictures_stay_together(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=(60, 400))
        x[10] = x[3] + rng.normal(size=400) * 0.1
        x[20] = x[10] + rng.normal(size=400) * 0.1
        g = folds.group_similar(x)
        self.assertEqual(g[3], g[10])
        self.assertEqual(g[3], g[20])
        self.assertEqual(len(set(g)), 58)
        labels = ["defective" if i % 6 == 0 else "good" for i in range(60)]
        f = folds.assign(g, labels, np.random.default_rng(1))
        self.assertEqual(f[3], f[20])
        self.assertTrue(all(sum(f[i] == k and labels[i] == "defective" for i in range(60)) == 2 for k in range(5)))

    def test_the_stored_folds(self):
        with open(os.path.join(HERE, "folds.json")) as f:
            s = json.load(f)
        self.assertEqual(s["seed"], folds.SEED)
        self.assertEqual(set(s["fold"].values()), set(range(5)))
        for g in s["kept_together"]:
            self.assertEqual(len({s["fold"][i] for i in g["ids"]}), 1)


class Data(unittest.TestCase):
    def test_a_thin_scratch_survives_the_smaller_size(self):
        with tempfile.TemporaryDirectory() as t:
            m = np.zeros((1000, 1500), np.uint8)
            m[500, 700] = 1
            cv2.imwrite(os.path.join(t, "m.png"), m)
            self.assertGreaterEqual(read_mask(os.path.join(t, "m.png"), 672, 896).sum(), 1)

    def test_the_mask_moves_with_the_picture(self):
        for k in range(30):
            img, mask = np.full((H, W, 3), 60, np.uint8), np.zeros((H, W), np.uint8)
            img[40:64, 60:90], mask[40:64, 60:90] = 220, 1
            a, m = change(img, mask, np.random.default_rng(k))
            inner = cv2.erode(m, np.ones((5, 5), np.uint8)) > 0
            outer = cv2.dilate(m, np.ones((5, 5), np.uint8)) == 0
            self.assertGreater(a[inner].mean(), a[outer].mean() + 80)

    def test_made_up_damage(self):
        img = np.full((H, W, 3), 20, np.uint8)
        img[20:90, 20:120] = photo(np.random.default_rng(0), 70, 100)
        visible = 0
        for k in range(20):
            out, m = damage(img, np.random.default_rng(k))
            visible += m.any()
            far = cv2.dilate(m, np.ones((9, 9), np.uint8)) == 0
            self.assertLessEqual(np.abs(out.astype(int) - img)[far].max(), 30)  # outside the mask nothing visible happened
        self.assertGreater(visible, 12)
        self.assertFalse(damage(np.full((H, W, 3), 20, np.uint8), np.random.default_rng(0))[1].any())

    def test_the_cut_holds_the_defect(self):
        mask, held = np.zeros((H, W), np.uint8), 0
        mask[100, 130] = 1
        for k in range(200):
            y, x = choose_cut(mask, (56, 70), np.random.default_rng(k))
            self.assertTrue(0 <= y * PATCH <= H - 56 and 0 <= x * PATCH <= W - 70)
            held += mask[y * PATCH:y * PATCH + 56, x * PATCH:x * PATCH + 70].any()
        self.assertGreater(held, 150)

    def test_batches(self):
        rows = [{"product": p, "label": lab} for p in PRODUCTS for lab in ["good"] * 9 + ["defective"] * 3]
        s = Mixed(rows, SMALL)
        first, again = list(s), list(s)
        self.assertEqual(first, again)
        s.epoch = 1
        self.assertNotEqual(first, list(s))
        self.assertEqual([len(b) for b in first], [4, 8, 8, 8, 4, 8])
        for b in first:
            self.assertEqual(sum(rows[i]["label"] == "defective" for i, _, _ in b), 2 if len(b) == 4 else 3)


class Network(unittest.TestCase):
    def test_a_cut_knows_its_place(self):
        net = build(SMALL).eval()
        x = torch.randn(1, 3, H, W)
        whole = net.tokens(x)[:, net.skip:].reshape(1, H // 14, W // 14, -1)
        part = net.tokens(x[..., 28:84, 42:112], torch.tensor([[2, 3]]))[:, net.skip:].reshape(1, 4, 5, -1)
        self.assertTrue(torch.allclose(whole[:, 2:6, 3:8], part, atol=1e-6))

    def test_the_views_are_turned_back(self):
        class Bright(torch.nn.Module):
            def forward(self, x):
                return x.mean((1, 2, 3)), torch.nn.functional.avg_pool2d(x, CELL).mean(1), x[:, 0, 0, :12]
        x = torch.randn(2, 3, H, W)
        s, m, _ = see(Bright(), x)
        self.assertTrue(torch.allclose(m, torch.nn.functional.avg_pool2d(x, CELL).mean(1), atol=1e-5))
        self.assertTrue(torch.allclose(s, x.mean((1, 2, 3)), atol=1e-5))

    def test_the_resnet_and_the_lora_version_build(self):
        x = torch.randn(1, 3, H, W)
        self.assertIsNone(build({"model": "resnet50"}).eval()(x)[1])
        lora = build(SMALL | {"train_blocks": "lora"})
        names = [n for n, p in lora.backbone.named_parameters() if p.requires_grad]
        self.assertEqual(len(names), 12)
        self.assertTrue(all(".down." in n or ".up." in n for n in names))


class WholeWay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.t = tempfile.TemporaryDirectory()
        cls.dir = cls.t.name
        rng = np.random.default_rng(5)
        for d in ("model", "pictures", "masks"):
            os.mkdir(os.path.join(cls.dir, d))
        small_model(os.path.join(cls.dir, "model"))
        cls.labels = []
        for k in range(10):
            name, mask = f"p{k}", ""
            cv2.imwrite(os.path.join(cls.dir, "pictures", name + ".png"), photo(rng)[..., ::-1])
            if k % 2:
                m = np.zeros((200, 260), np.uint8)
                m[50:90, 60:120], mask = 255, f"masks/{name}.png"
                cv2.imwrite(os.path.join(cls.dir, mask), m)
            cls.labels.append({"id": name, "product": PRODUCTS[k % 2], "label": "defective" if k % 2 else "good", "image": f"images/{name}.jpg", "mask": mask})

    @classmethod
    def tearDownClass(cls):
        cls.t.cleanup()

    def checker(self, engine="processor"):
        from inspector import Checker
        return Checker(os.path.join(self.dir, "model"), engine, 4)

    def test_predict_and_score(self):
        out = os.path.join(self.dir, "out")
        done = predict.run(self.checker(), os.path.join(self.dir, "pictures"), out, batch=4, say=lambda *a, **k: None)
        self.assertEqual((done["pictures"], done["unreadable"]), (10, 0))
        with open(os.path.join(out, "predictions.csv")) as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 10)
        self.assertEqual(len(os.listdir(os.path.join(out, "maps"))), 10)
        pairs = score.join(rows, self.labels)
        r = score.numbers(pairs)[0]["all"]
        self.assertEqual((r["defective"], r["good"]), (5, 5))
        self.assertEqual(r["found"], sum(float(p["score"]) > 0 for p, lab in pairs if lab["label"] == "defective"))
        with self.assertRaises(SystemExit):
            score.join(rows[1:], self.labels)
        with self.assertRaises(SystemExit):
            score.join(rows, self.labels[1:])
        old = sys.argv
        sys.argv = ["score.py", out, os.path.join(self.dir, "labels.csv"), "--masks", self.dir]
        with open(sys.argv[2], "w", newline="") as f:
            t = csv.DictWriter(f, self.labels[0])
            t.writeheader()
            t.writerows(self.labels)
        try:
            with open(os.devnull, "w") as sys.stdout:
                score.main()
        finally:
            sys.stdout, sys.argv = sys.__stdout__, old
        with open(os.path.join(out, "score.json")) as f:
            self.assertEqual(json.load(f)["pictures"], 10)

    def test_a_broken_picture_goes_to_a_person(self):
        folder = os.path.join(self.dir, "broken")
        os.mkdir(folder)
        whole = cv2.imencode(".jpg", photo(np.random.default_rng(1)))[1].tobytes()
        black = cv2.imencode(".png", np.random.default_rng(1).integers(0, 4, (200, 260, 3), dtype=np.uint8))[1].tobytes()
        broken = {"text.jpg": b"not a picture", "nothing.jpg": b"", "cut.jpg": whole[:len(whole) * 4 // 10], "cut_at_the_end.jpg": whole[:-20],
                  "black.png": black, "point.png": cv2.imencode(".png", np.zeros((1, 1, 3), np.uint8))[1].tobytes()}
        for name, raw in (broken | {"whole.jpg": whole}).items():
            with open(os.path.join(folder, name), "wb") as f:
                f.write(raw)
        os.mkdir(os.path.join(folder, "folder.jpg"))
        done = predict.run(self.checker(), folder, os.path.join(self.dir, "out2"), say=lambda *a, **k: None)
        self.assertEqual(done["unreadable"], len(broken) + 1)
        with open(os.path.join(self.dir, "out2", "predictions.csv")) as f:
            rows = {r["image"]: r for r in csv.DictReader(f)}
        for name in [*broken, "folder.jpg"]:
            self.assertEqual((rows[name]["verdict"], rows[name]["score"]), ("look", ""), name)
        self.assertNotEqual(rows["whole.jpg"]["score"], "")

    def test_onnx_gives_the_same_answers(self):
        from finish import export
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            export(os.path.join(self.dir, "model"))
        a, b = self.checker(), self.checker("onnx")
        x = [a.prepare(os.path.join(self.dir, "pictures", f"p{k}.png")) for k in range(3)]
        for p, q in zip(a.look(x), b.look(x)):
            self.assertAlmostEqual(p["score"], q["score"], 4)
            self.assertLess(np.abs(p["map"] - q["map"]).max(), 1e-4)

    def test_service(self):
        from fastapi.testclient import TestClient
        from service import make_app
        with open(os.path.join(self.dir, "pictures", "p1.png"), "rb") as f:
            raw = f.read()
        c = self.checker()
        with TestClient(make_app(checker=c)) as web:
            self.assertTrue(web.get("/health").json()["ready"])
            r = web.post("/inspect", files={"picture": ("a.png", raw)}).json()
            self.assertEqual(r["verdict"], decide.verdict(r["score"], c.limits[r["product"]]))
            heat = cv2.imdecode(np.frombuffer(base64.b64decode(r["map_png"]), np.uint8), cv2.IMREAD_UNCHANGED)
            self.assertEqual(heat.shape, (H // CELL, W // CELL))
            self.assertAlmostEqual(r["score"], c.look([c.prepare(raw)])[0]["score"], 4)
            marked = web.post("/inspect?answer=picture", files={"picture": ("a.png", raw)})
            self.assertEqual(marked.headers["content-type"], "image/png")
            self.assertEqual(web.post("/inspect", files={"picture": ("a.png", b"text")}).status_code, 422)
            self.assertEqual(web.post("/inspect?answer=x", files={"picture": ("a.png", raw)}).status_code, 422)
            black = cv2.imencode(".png", np.zeros((200, 260, 3), np.uint8))[1].tobytes()
            self.assertEqual(web.post("/inspect", files={"picture": ("a.png", black)}).status_code, 422)

    def test_the_service_stops_taking_in_a_huge_upload(self):
        import asyncio
        from service import LARGEST, make_app
        piece, taken, answer = 1 << 20, [], []
        start = b'--b\r\nContent-Disposition: form-data; name="picture"; filename="a.jpg"\r\n\r\n'

        async def receive():  # a sender that does not say how much will come, and never ends
            taken.append(piece)
            self.assertLess(len(taken), 60)
            return {"type": "http.request", "body": start if len(taken) == 1 else bytes(piece), "more_body": True}

        async def send(message):
            answer.append(message)

        scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST", "scheme": "http", "path": "/inspect", "raw_path": b"/inspect",
                 "query_string": b"", "root_path": "", "server": ("127.0.0.1", 1), "client": ("127.0.0.1", 2),
                 "headers": [(b"content-type", b"multipart/form-data; boundary=b")]}
        asyncio.run(make_app(checker=self.checker())(scope, receive, send))
        self.assertEqual(answer[0]["status"], 413)
        self.assertLessEqual(sum(taken), LARGEST + 3 * piece)

    def test_limits_come_from_scores_made_like_the_predictions(self):
        from inspector import load_net
        from model import VIEWS
        from rescore import scores
        rows = [{"id": r["id"], "product": r["product"], "label": r["label"], "image": f"pictures/{r['id']}.png", "mask": r["mask"]} for r in self.labels]
        net, cfg = load_net(os.path.join(self.dir, "model", "model.pt"))
        d = scores(net, cfg, self.dir, rows, batch=4, workers=0)
        c = self.checker()
        c.kind, c.views = "cls", VIEWS[:1]
        one_by_one = [c.look([c.prepare(os.path.join(self.dir, "pictures", r["id"] + ".png"))])[0] for r in rows]
        self.assertEqual(d["id"].tolist(), [r["id"] for r in rows])
        self.assertLess(np.abs(d["cls"] - [o["score"] for o in one_by_one]).max(), 1e-4)
        self.assertLess(np.abs(1 / (1 + np.exp(-d["maps"][3].astype(np.float32))) - one_by_one[3]["map"]).max(), 1e-3)

    def test_scores_of_pictures_turned_by_half(self):
        from inspector import load_net
        from rescore import scores
        rows = [{"id": r["id"], "product": r["product"], "label": r["label"], "image": f"pictures/{r['id']}.png", "mask": r["mask"]} for r in self.labels[:4]]
        net, cfg = load_net(os.path.join(self.dir, "model", "model.pt"))
        d = scores(net, cfg, self.dir, rows, batch=3, workers=0, turn=True)
        for r, s in zip(rows, d["cls"]):
            img = read_picture(os.path.join(self.dir, r["image"]), H, W)[::-1, ::-1]
            with torch.inference_mode():
                self.assertAlmostEqual(net(to_tensor(img)[None])[0].item(), s, 4)

    def test_training_pictures(self):
        rows = [{"product": r["product"], "label": r["label"], "image": f"pictures/{r['id']}.png", "mask": r["mask"]} for r in self.labels]
        ds = Pictures(self.dir, rows, SMALL, training=True, seed=3)
        x, grid, y, p, i, corner = ds[(1, 7, True)]
        self.assertEqual((tuple(x.shape), tuple(grid.shape)), ((3, 56, 70), (8, 10)))
        self.assertEqual(y, float(grid.any()))
        self.assertTrue(torch.equal(x, ds[(1, 7, True)][0]))
        plain = Pictures(self.dir, rows, SMALL, training=False)[1]
        self.assertEqual((plain[2], tuple(plain[1].shape)), (1.0, (16, 20)))

    def test_boards_are_turned_by_half_every_second_time(self):
        rows = [{"product": p, "label": "defective", "image": f"pictures/{self.labels[1]['id']}.png", "mask": self.labels[1]["mask"]} for p in ("pcb1", "candle")]
        cfg = SMALL | {"no_flip": ["pcb1"], "change_strength": 0.0}
        plain, turning = (Pictures(self.dir, rows, c, training=True, seed=3) for c in (cfg, cfg | {"half_turn": ["pcb1"]}))
        turned = 0
        for draw in range(60):
            a, b = plain[(0, draw, False)], turning[(0, draw, False)]
            self.assertEqual(a[2], b[2])
            if torch.equal(a[1], b[1]):
                self.assertTrue(torch.equal(a[0], b[0]))  # not turned: nothing at all is different
            else:
                turned += 1
                self.assertTrue(torch.equal(a[1].flip(0, 1), b[1]))                      # the mask is turned
                self.assertLess((a[0].flip(1, 2) - b[0]).abs().mean(), 0.05)             # and the picture with it
                self.assertGreater((a[0] - b[0]).abs().mean(), 0.2)
            self.assertTrue(torch.equal(plain[(1, draw, False)][0], turning[(1, draw, False)][0]))  # other products: as before
        self.assertTrue(20 <= turned <= 40, turned)


class Maps(unittest.TestCase):
    def test_the_numbers_of_the_map(self):
        from report import MAP_WORDS, map_numbers, show_map
        with tempfile.TemporaryDirectory() as t:
            mask = np.zeros((160, 200), np.uint8)  # ten points of the photo for each cell
            mask[42:48, 50:80] = 1                 # touches 3 cells of row 4 and fills 0.6 of them
            cv2.imwrite(os.path.join(t, "m.png"), mask)
            exact, beside, empty = np.zeros((3, 16, 20), np.float32)
            exact[4, 5:8] = 1
            beside[5, 5] = 1
            d = {"name": np.array(["a", "b", "c", "a"]), "bad": np.array([True, True, True, False]), "mask": ["m.png"] * 3 + [""],
                 "maps": np.stack([exact, beside, empty, empty])}
            r = map_numbers(d, t)
            self.assertEqual([r[p][:2] for p in "abc"], [[1, 1], [0, 1], [0, 0]])
            self.assertEqual([round(r[p][3], 3) for p in "abc"], [1, 0, 0])
            self.assertAlmostEqual(r["a"][2], 0.6, 1)
            self.assertEqual((r["c"][2], r["a"][4]), (0, 1))
            self.assertIn("| mean | 33.3% | 66.7% |", show_map(r))
            self.assertEqual(show_map(r).splitlines()[0].count("|"), len(MAP_WORDS) + 2)
            r = map_numbers(d | {"point": [(0.99, 0.99), (0.275, 0.28), None, None]}, t)
            self.assertEqual([r[p][:2] for p in "abc"], [[0, 0], [1, 1], [0, 0]])


class Hints(unittest.TestCase):
    def test_which_ones_lie_turned(self):
        rng = np.random.default_rng(0)
        board = photo(rng, 60, 80)[..., 0].astype(np.float32)
        turned = np.arange(40) % 4 == 0
        x = np.stack([(board[::-1, ::-1] if t else board) + rng.normal(0, 20, board.shape) for t in turned])
        from turned import lies_turned
        self.assertEqual(lies_turned(x, np.ones(40, bool)).tolist(), turned.tolist())
        self.assertEqual(lies_turned(x, turned).tolist(), (~turned).tolist())  # seen from the good ones

    def test_turned_photos_are_judged_by_the_limits_of_the_photos_as_they_are(self):
        from turned import judged
        rng = np.random.default_rng(0)
        d = {"cls": rng.normal(0, 1, 500), "name": np.array(["a"] * 500), "bad": np.arange(500) % 10 == 0, "fold": np.arange(500) % 5}
        self.assertEqual(judged(d, d["cls"]).tolist(), decide.held_out_verdicts(d["cls"], d["name"], d["bad"], d["fold"]).tolist())
        self.assertTrue((judged(d, d["cls"] + 10) == "defective").all())  # the limits did not move with the scores

    def test_the_light_of_another_photo(self):
        from hints import light_of, relight
        img = np.full((100, 120, 3), (40, 50, 60), np.uint8)
        img[30:60, 30:60] = 200
        self.assertEqual(light_of(img).tolist(), [40, 50, 60])
        self.assertLessEqual(np.abs(light_of(relight(img, np.array([60.0, 50, 40]))) - [60, 50, 40]).max(), 1)


class Queue(unittest.TestCase):
    def test_it_runs_on_a_computer_with_few_cores(self):
        import shutil
        import subprocess
        with tempfile.TemporaryDirectory() as t:
            for d in ("queue", "bin", "configs"):
                os.mkdir(os.path.join(t, d))
            shutil.copy(os.path.join(HERE, "queue", "run.sh"), os.path.join(t, "queue"))
            with open(os.path.join(t, "queue", "jobs.txt"), "w") as f:
                f.write("a 0\n")
            with open(os.path.join(t, "train.py"), "w") as f:
                f.write("print('trained')")
            for name, text in (("taskset", "exit 1"), ("python", f'exec "{sys.executable}" "$@"')):
                with open(os.path.join(t, "bin", name), "w") as f:
                    f.write("#!/bin/bash\n" + text + "\n")
                os.chmod(os.path.join(t, "bin", name), 0o755)
            r = subprocess.run(["bash", os.path.join(t, "queue", "run.sh")], capture_output=True, text=True, env=os.environ | {"PATH": os.path.join(t, "bin") + ":" + os.environ["PATH"]})
            self.assertIn("done a 0", r.stdout)


class Frozen(unittest.TestCase):
    def test_a_change_is_noticed(self):
        with tempfile.TemporaryDirectory() as t:
            for n in ("a.py", "b.py"):
                with open(os.path.join(t, n), "w") as f:
                    f.write(n)
            path = os.path.join(t, "FROZEN.txt")
            self.assertEqual(freeze.compare(t, path), ["FROZEN.txt is missing"])
            freeze.write(t, path)
            self.assertEqual(freeze.compare(t, path), [])
            with open(os.path.join(t, "a.py"), "a") as f:
                f.write(" ")
            os.rename(os.path.join(t, "b.py"), os.path.join(t, "c.py"))
            self.assertEqual(freeze.compare(t, path), ["b.py is missing", "c.py is new", "a.py was changed"])


class TrainingTime(unittest.TestCase):
    def test_pauses_do_not_count(self):
        from training_time import minutes
        log = ["== 2026-01-01 23:00:00 start a 0", "epoch 1/4", "== 2026-01-01 23:30:00 PAUSED by the guard", "== 2026-01-02 00:30:00 goes on: 70",
               "== 2026-01-02 00:40:00 done a 0", "== 2026-01-02 00:40:00 start a 1", "== 2026-01-02 01:10:00 PAUSED by hand (since 00:50:00): hot",
               "== 2026-01-02 01:20:00 goes on: 70", "== 2026-01-02 01:30:00 done a 1"]
        self.assertEqual(dict(minutes(log)), {"a 0": 40.0, "a 1": 20.0})


class Tracking(unittest.TestCase):
    def test_no_user_and_no_folder(self):
        import getpass
        user = getpass.getuser()
        with tempfile.TemporaryDirectory() as t:
            code = ("import sys; sys.path.insert(0, sys.argv[1]); import tracking; m = tracking.start(sys.argv[2])\n"
                    "with m.start_run(run_name='x'): m.log_metric('a', 1.0)\ntracking.clean(sys.argv[2])")
            import subprocess
            subprocess.run([sys.executable, "-c", code, HERE, os.path.join(t, "store")], check=True, capture_output=True, cwd=t)
            text = ""
            for d, _, names in os.walk(t):
                for n in names:
                    with open(os.path.join(d, n), errors="replace") as f:
                        text += f.read()
            self.assertIn("trainer", text)
            self.assertNotIn(t, text)
            if user != "trainer":
                self.assertNotIn(user, text)


if __name__ == "__main__":
    unittest.main()
