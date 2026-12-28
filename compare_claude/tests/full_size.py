"""The whole comparison at full size against the mock of the gate: pilot, stop, go on, limits, final sample, result.

    python compare_claude/tests/full_size.py NEW_FOLDER        (in the main folder; about five minutes, costs nothing)

It needs the training photos in ../public/visa/train and the gate (see test_compare.py).
The mock knows nothing about photos: its scores are invented here, so the result says nothing about Claude. The final sample
is a stand-in from the training part. What is checked: every photo paid once, own cost count equal to the ledger of the gate,
the forecast, limits and result counted a second time in another way.
"""
import collections
import json
import os
import random
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "tests"))
import compare as c  # noqa: E402
from test_compare import Gate, answer  # noqa: E402

THINKING = 440  # with the short text about 500 tokens for an answer, as in the forecast


def invented(bad, rng):
    return rng.choice([2, 3, 8, 35] + [60, 75, 88, 95] * 5) if bad else rng.choice([1, 2, 3, 4, 6] * 30 + [22])


def main():
    out = os.path.abspath(sys.argv[1])
    os.makedirs(out)
    labels = os.path.join(c.TRAIN, "train.csv")
    is_bad = {r["id"]: r["label"] == "defective" for r in c.read_table(labels)}
    product = {r["id"]: r["product"] for r in c.read_table(labels)}
    path = lambda name: os.path.join(out, name)  # noqa: E731

    def do(*words, ok=True):
        t = time.time()
        p = subprocess.run([sys.executable, os.path.join(HERE, "compare.py"), *map(str, words)], capture_output=True, text=True)
        print(f"$ compare.py {' '.join(map(str, words)).replace(out, 'OUT').replace(c.TRAIN, 'TRAIN')}   ({time.time() - t:.0f} s)")
        print("\n".join((p.stdout + p.stderr).strip().split("\n")[-32:]) + "\n", flush=True)
        assert (p.returncode == 0) == ok, p.returncode
        return p.stdout

    practice, pilot = (c.read_table(os.path.join(HERE, name)) for name in ("practice.csv", "pilot.csv"))
    chosen = {r["id"] for r in practice + pilot} | {e["id"] for x in json.load(open(os.path.join(HERE, "examples.json"))).values() for e in x}
    final = c.draw(c.read_table(labels), 15, 15, 1, without=chosen)
    with open(path("final.csv"), "w") as f:
        f.write("id,product,image\n" + "".join(f"{r['id']},{r['product']},{r['image']}\n" for r in final))

    # the mock answers in the order of the calls: first the pilot, then the practice photos that are not in it
    rng, by, steps = random.Random(5), collections.defaultdict(list), {}
    for r in practice:
        by[r["product"]].append(r["id"])
    first = [r["id"] for r in pilot]
    order = first + [i for p in sorted(by) for i in by[p] if i not in first]
    want = {i: invented(is_bad[i], rng) for i in order}
    steps["practice"] = [answer(want[i], thinking_tokens=THINKING) for i in order]
    for at, bad in ((40, answer(101)), (300, {"error": 529}), (555, answer(3, stop="max_tokens")), (800, {"stop": "refusal"})):
        steps["practice"].insert(at, bad)
    want_final = {r["id"]: invented(is_bad[r["id"]], rng) for r in final}
    steps["final"] = [answer(want_final[r["id"]], thinking_tokens=THINKING) for r in final]

    g = Gate(out, steps, limit=20)
    try:
        rest = [c.TRAIN, path("practice"), "--base-url", g.url, "--label", "practice", "--workers", 1]
        run = ["run", os.path.join(HERE, "practice.csv"), *rest]
        do("run", os.path.join(HERE, "pilot.csv"), *rest, "--limit-usd", 15)
        do("forecast", "--measured", path("practice"))
        do(*run, "--limit-usd", 5, ok=False)
        do(*run, "--limit-usd", 15)
        do("limits", path("practice"), labels, os.path.join(HERE, "practice.csv"), "--file", path("limits.json"))
        do("limits", path("practice"), labels, os.path.join(HERE, "practice.csv"), "--file", path("limits.json"), ok=False)
        do("run", path("final.csv"), c.TRAIN, path("final"), "--base-url", g.url, "--label", "final", "--workers", 1, "--limit-usd", 5)
        subprocess.run([sys.executable, os.path.join(HERE, "small_sample.py"), "--verdicts", path("held_out.csv")], check=True)
        shown = do("score", path("final"), labels, path("final.csv"), path("held_out.csv"), "--limits", path("limits.json"))
        do("forecast", "--measured", path("final"))
    finally:
        g.close()

    booked = collections.Counter()
    for x in g.booked():
        booked[x["label"]] += x["cost_usd"]
    for name, sample, unusable in (("practice", order, 3), ("final", [r["id"] for r in final], 0)):
        x = c.read_lines(path(f"{name}/answers.jsonl"))
        assert collections.Counter(y["id"] for y in x if y["score"] is not None) == collections.Counter(sample)
        assert len(x) == len(sample) + unusable
        assert abs(sum(y["usd"] for y in x) - booked[name]) < 1e-6
        print(f"{name}: {len(sample)} photos, {len(x)} paid answers, USD {booked[name]:.4f} in the ledger of the gate and in our own count")
    got = {y["id"]: y["score"] for y in c.read_lines(path("practice/answers.jsonl")) if y["score"] is not None}
    assert got == want
    limits = json.load(open(path("limits.json")))["limits"]
    for p in by:  # counted anew: 100 good photos, so one may lie above the limit
        good = sorted(want[i] for i in by[p])
        assert len(good) == 100 and sum(x > limits[p]["reject"] for x in good) <= 1 and limits[p]["reject"] == max(5, (good[-1] + good[-2]) / 2), p
    score = {y["id"]: y["score"] for y in c.read_lines(path("final/answers.jsonl"))}
    assert score == want_final
    found = sum(score[i] > limits[product[i]]["reject"] for i in score if is_bad[i])
    rejected = sum(score[i] > limits[product[i]]["reject"] for i in score if not is_bad[i])
    line = re.search(r"Defective parts found.*\| (\d+) of 180.*\n.*rejected.*\| (\d+) of 180", shown)
    assert (found, rejected) == tuple(map(int, line.groups())), (found, rejected, line.groups())
    print(f"limits and result counted a second time: {found} of 180 found, {rejected} of 180 rejected (invented scores)")


if __name__ == "__main__":
    main()
