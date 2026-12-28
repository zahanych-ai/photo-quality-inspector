"""How good is a Claude model that only sees a few example photos, on the same photos as the trained inspector?

    python compare.py examples                       4 good and 4 defective example photos for each product: examples.json
    python compare.py draw LABELS SAMPLE --good 15 --defective 15       a sample by seed, without labels
    python compare.py forecast                       what it will cost; with --measured OUT from the calls already made
    python compare.py run SAMPLE PHOTOS OUT --base-url http://127.0.0.1:PORT --limit-usd 15
    python compare.py limits OUT LABELS SAMPLE       the limits, from the good practice photos: limits.json
    python compare.py score OUT LABELS SAMPLE PREDICTIONS
                                                     both on the same photos; PREDICTIONS is what predict.py wrote

`run` never reads a label and sends no file name. It can be stopped with Ctrl-C or SIGTERM and goes on where it was: a photo
that has its answer is not asked again. Only a hard end (SIGKILL, power cut) loses the answers under way, one for each worker;
the ledger of the gate has their cost. LABELS is a table with id or image, product, label (good or defective).
The gate is a small program that holds the key for the API and stops at a cost limit: the folder apigate of the repository
agent-reliability-test. docs/details.md has the commands of the one run.
"""
import argparse
import base64
import concurrent.futures as cf
import csv
import fcntl
import hashlib
import io
import json
import math
import os
import signal
import sys
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PARENT = os.path.dirname(HERE)
sys.path.insert(0, PARENT)
import decide  # noqa: E402  the inspector's own rule and counting

TRAIN = os.path.join(PARENT, "../public/visa/train")
HELD_OUT = os.path.join(PARENT, "cross-validation/scores.csv")
SEED = 20261227

# USD for a million tokens: input, written to the 5-minute cache, read from it, output.
# https://platform.claude.com/docs/en/about-claude/pricing, read 2026-12-27
PRICES = {"claude-sonnet-5-6": (2.00, 2.50, 0.10, 10.00), "claude-opus-5-6": (4.00, 5.00, 0.20, 20.00)}
# https://platform.claude.com/docs/en/build-with-claude/vision: a photo costs one token for each 28 x 28 pixels; up to this
# size it is not made smaller
LONGEST, MOST_TOKENS = 2576, 4784

# The inspector's limits never lie below the score at which it gives a defect a chance of 5% (3% for "look").
LOWEST_REJECT, LOWEST_LOOK = 5, 3
TRIES = 3  # for an answer that cannot be used
USELESS = 5  # so many of them one after the other: something is wrong with the settings, not with a photo
PAUSE = 2  # seconds before a refused call is sent again, doubled each time, five times

SYSTEM = """You check product photos for a factory. First you see example photos of one product, each marked as good or defective. Then you see one more photo and judge it.

How to judge:
- Look at the whole photo, part by part, and compare it with the good examples: shape, edges, surface, colour, and pieces that are missing, added, bent or in the wrong place. Damage can be very small.
- A photo may show several parts. It counts as defective if one of them is.
- Light, the place of a part in the photo and the way round it lies also differ between good photos. They are not damage.
- The examples do not show every kind of damage.

Your answer:
- reason: at most 20 words: what you see, and where.
- score: a whole number from 0 to 100, how likely it is that the photo is defective: 0 surely good, 50 undecided, 100 surely defective. Use fine steps, such as 3, 8 or 64. Later the photos are ranked by this number and a limit is set on it, so a slightly doubtful photo needs a higher number than a perfect one."""
QUESTION = "This is the photo to judge:"
SCHEMA = {"type": "object", "properties": {"reason": {"type": "string"}, "score": {"type": "integer"}},
          "required": ["reason", "score"], "additionalProperties": False}


# ------------------------------------------------------------------------------------------------ photos and samples

def read_table(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def write_whole(path, text):
    with open(path + ".part", "w") as f:
        f.write(text)
    os.replace(path + ".part", path)


def stem(row):
    return os.path.splitext(os.path.basename(row.get("image") or row["id"]))[0]


def place(name, seed):
    """Orders photos by chance, the same everywhere; a larger sample contains the smaller one."""
    return hashlib.sha256(f"{seed}:{name}".encode()).hexdigest()


def twins():
    """For each photo that has near-identical ones: all of them."""
    with open(os.path.join(PARENT, "folds.json")) as f:
        return {i: set(g["ids"]) for g in json.load(f)["kept_together"] for i in g["ids"]}


def damage_box(path):
    """Left, right, top, bottom of the damage that a person has marked, in pixels."""
    from PIL import Image
    ys, xs = np.nonzero(np.asarray(Image.open(path).convert("L")))
    return [int(v) for v in (xs.min(), xs.max(), ys.min(), ys.max())]


def choose_examples(rows, folder, good=4, defective=4, seed=SEED):
    """By chance, but defective ones with different kinds of damage first, and no two near-identical photos."""
    same, out = twins(), {}
    for p in sorted({r["product"] for r in rows}):
        chosen, used, kinds = [], set(), set()
        for label, wanted in (("good", good), ("defective", defective)):
            order = sorted((r for r in rows if r["product"] == p and r["label"] == label), key=lambda r: place(r["id"], seed))
            news = [r for r in order if label == "good" or not set(r["defect"].split(",")) & kinds]
            taken = 0
            for new_kind, r in [(True, r) for r in news] + [(False, r) for r in order]:
                if taken == wanted:
                    break
                k = set(r["defect"].split(",")) if label == "defective" else set()
                if r["id"] in used or (new_kind and k & kinds):
                    continue
                e = {"id": r["id"], "image": r["image"], "label": label}
                if label == "defective":
                    e |= {"defect": r["defect"].replace(",", ", "), "box": damage_box(os.path.join(folder, r["mask"]))}
                chosen.append(e)
                used |= same.get(r["id"], {r["id"]})
                kinds |= k
                taken += 1
            if taken < wanted:
                sys.exit(f"{p}: only {taken} {label} photos for the examples")
        out[p] = chosen
    return out


def draw(labels, good, defective, seed=SEED, without=(), products=None):
    """The same number of photos for each product. The result holds no label, and its order tells nothing about it.
    products: only so many of them, by chance, the same ones in every sample."""
    out = []
    for p in sorted(sorted({r["product"] for r in labels}, key=lambda p: place(p, seed))[:products]):
        for label, wanted in (("good", good), ("defective", defective)):
            rows = sorted((r for r in labels if r["product"] == p and r["label"] == label and stem(r) not in without),
                          key=lambda r: place(stem(r), seed))
            if len(rows) < wanted:
                sys.exit(f"{p}: {wanted} {label} photos wanted, {len(rows)} there")
            out += rows[:wanted]
    out.sort(key=lambda r: (r["product"], place(stem(r), f"{seed} order")))
    return [{"id": stem(r), "product": r["product"], "image": r.get("image") or r["id"]} for r in out]


def find(folder, row):
    for name in (row["image"], os.path.basename(row["image"]), *(row["id"] + e for e in (".jpg", ".JPG", ".jpeg", ".png", ".bmp", ".webp"))):
        if os.path.isfile(os.path.join(folder, name)):
            return os.path.join(folder, name)
    sys.exit(f"no photo {row['image']} in {folder}")


def photo_tokens(w, h):
    return math.ceil(w / 28) * math.ceil(h / 28)


def photo(path):
    """(block for the request, tokens). The file goes out as it is, unless the API would refuse it, turn it or make it smaller."""
    from PIL import Image, ImageOps
    with open(path, "rb") as f:
        data = f.read()
    im = Image.open(io.BytesIO(data))
    w, h = im.size
    kind = {"JPEG": "image/jpeg", "PNG": "image/png", "WEBP": "image/webp"}.get(im.format)
    if not kind or im.getexif().get(274, 1) != 1 or max(w, h) > LONGEST or photo_tokens(w, h) > MOST_TOKENS or len(data) > 7_000_000:
        im = ImageOps.exif_transpose(im).convert("RGB")
        while max(im.size) > LONGEST or photo_tokens(*im.size) > MOST_TOKENS:
            im = im.resize([int(x * 0.98) for x in im.size], Image.LANCZOS)
        buffer, kind = io.BytesIO(), "image/jpeg"
        im.save(buffer, "JPEG", quality=95)
        data, (w, h) = buffer.getvalue(), im.size
    return {"type": "image", "source": {"type": "base64", "media_type": kind, "data": base64.b64encode(data).decode()}}, photo_tokens(w, h)


# ------------------------------------------------------------------------------------------------ the request

def text_tokens(text):
    return math.ceil(len(text) / 2.5)  # rough: https://platform.claude.com/docs/en/models/overview


def example_blocks(examples, folder):
    """(blocks, tokens) of the part that all photos of a product share. The last block carries the cache mark."""
    blocks, tokens = [], text_tokens(SYSTEM)
    for n, e in enumerate(examples, 1):
        text = f"Example {n}: {e['label']}"
        if e["label"] == "defective":
            left, right, top, bottom = e["box"]
            text += f" ({e['defect']}). The damage lies between x {left} and {right}, y {top} and {bottom}, in pixels from the top left corner."
        block, size = photo(os.path.join(folder, e["image"]))
        blocks += [{"type": "text", "text": text}, block]
        tokens += size + text_tokens(text)
    blocks[-1]["cache_control"] = {"type": "ephemeral"}
    return blocks, tokens


def request(settings, shared, block):
    # "global" is the plain price; a workspace may have the dearer "us" as its default
    return {"model": settings["model"], "max_tokens": settings["max_tokens"], "inference_geo": "global", "system": SYSTEM,
            "messages": [{"role": "user", "content": [*shared, {"type": "text", "text": QUESTION}, block]}],
            "output_config": {"effort": settings["effort"], "format": {"type": "json_schema", "schema": SCHEMA}}}


def make_settings(model, effort, max_tokens, examples, folder):
    """Everything that decides an answer. Practice and final sample must have the same."""
    h = hashlib.sha256(json.dumps([SYSTEM, QUESTION, SCHEMA, examples], sort_keys=True).encode())
    for e in (e for p in sorted(examples) for e in examples[p]):
        with open(os.path.join(folder, e["image"]), "rb") as f:
            h.update(f.read())
    return {"model": model, "effort": effort, "max_tokens": max_tokens, "prompt_and_examples": h.hexdigest()[:16]}


def usd(model, u):
    return sum(price * u[k] for price, k in zip(PRICES[model], ("input", "written", "read", "output"))) / 1e6


def read_answer(message):
    """(score, reason) or (None, why not)."""
    if message.stop_reason != "end_turn":
        return None, f"stopped: {message.stop_reason}"
    try:
        answer = json.loads(next(b.text for b in message.content if b.type == "text"))
        score = answer["score"]
        if type(score) is not int or not 0 <= score <= 100:
            return None, f"score {score!r}"
        return score, str(answer["reason"])[:400]
    except (StopIteration, ValueError, KeyError, TypeError) as e:
        return None, f"not readable: {type(e).__name__}"


# ------------------------------------------------------------------------------------------------ the run

class Stop(Exception):
    pass


class Record:
    """OUT/answers.jsonl: one line for each paid answer, on the disk before the next call starts. OUT/unclear.jsonl: one for each
    call that broke off and may have been paid, at the most it can have cost. Counts and limits the cost of both."""
    def __init__(self, out, limit=None):
        os.makedirs(out, exist_ok=True)
        self.path, self.limit, self.lock = os.path.join(out, "answers.jsonl"), limit, threading.Condition()
        self.unclear = os.path.join(out, "unclear.jsonl")
        self.lines, self.reserved = read_lines(self.path), 0.0
        if limit is not None:
            self.alone = open(os.path.join(out, "lock"), "w")
            try:
                fcntl.flock(self.alone, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise Stop(f"another run is writing to {out}") from None
            self.file = open(self.path, "a+", encoding="utf-8")
            self.file.seek(0)
            if (self.file.read() or "\n")[-1] != "\n":
                self.file.write("\n")  # half a line from a crash
        self.spent = sum(x["usd"] for x in self.lines + read_lines(self.unclear))

    def close(self):
        self.file.close()
        self.alone.close()

    def reserve(self, most):
        with self.lock:
            while self.spent + most <= self.limit < self.spent + self.reserved + most:
                self.lock.wait()  # calls under way cost less than they may: when they are done, there can be room
            if self.spent + most > self.limit:
                raise Stop(f"cost limit: USD {self.limit:g} allowed, {self.spent:.4f} spent, the next call can cost up to {most:.4f}")
            self.reserved += most

    def settle(self, most, line=None, unclear=None):
        with self.lock:
            self.reserved -= most
            self.lock.notify_all()
            if unclear:
                self.spent += unclear["usd"]
                with open(self.unclear, "a", encoding="utf-8") as f:
                    f.write(json.dumps(unclear) + "\n")
                    f.flush()
                    os.fsync(f.fileno())
            if line:
                self.file.write(json.dumps(line, ensure_ascii=False) + "\n")
                self.file.flush()
                os.fsync(self.file.fileno())
                self.lines.append(line)
                self.spent += line["usd"]


def read_lines(path):
    out = []
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    out.append(json.loads(line))
                except ValueError:
                    pass  # half a line from a crash: that photo is asked again
    return out


def finished(lines):
    """{id: score, or None after TRIES answers that could not be used}"""
    done, tries = {}, {}
    for x in lines:
        tries[x["id"]] = tries.get(x["id"], 0) + 1
        if x["score"] is not None or tries[x["id"]] >= TRIES:
            done[x["id"]] = x["score"]
    return done


def not_paid(e):
    """Refused before the model began, so a second try is no second payment. All other errors from 500 on may be billed."""
    return e.status_code in (429, 529) or e.status_code == 502 and "no connection to the API" in e.message


def run(sample, photos, out, settings, examples, folder, base_url, label, limit, workers=4, first=None, say=print):
    """Returns the number of photos that are still open."""
    import anthropic
    record = Record(out, limit)
    known = os.path.join(out, "settings.json")
    if os.path.exists(known):
        with open(known) as f:
            old = json.load(f)
        if old != settings:
            record.close()
            raise Stop(f"{out} was begun with other settings: {old}, now {settings}")
    write_whole(known, json.dumps(settings, indent=1))
    # The placeholder keeps a real key in the environment from being used: only the gate holds the key.
    client = anthropic.Anthropic(base_url=base_url, api_key="the-gate-has-the-key", max_retries=0, timeout=600,
                                 default_headers={"x-run-label": label})
    done, model, start = finished(record.lines), settings["model"], time.time()
    failed, uncached, halt = [], [], threading.Event()

    def call(body):
        """Sends it again only if the call before cost nothing."""
        for n in range(5):
            try:
                return client.messages.create(**body)
            except anthropic.APIStatusError as e:
                if not not_paid(e) or halt.wait(PAUSE * 2**n):
                    raise
        return client.messages.create(**body)

    def ask(row, shared, shared_tokens, is_first):
        while row["id"] not in done:
            block, tokens = photo(find(photos, row))
            # the most this call can cost: nothing comes from the cache, a quarter more tokens than counted here
            most = usd(model, {"input": 0, "written": 1.25 * (shared_tokens + tokens) + 2000, "read": 0, "output": settings["max_tokens"]})
            record.reserve(most)
            line, unclear, t0 = None, None, time.time()
            try:
                if halt.is_set():
                    return
                m = call(request(settings, shared, block))
                u = m.usage
                use = {"input": u.input_tokens, "written": u.cache_creation_input_tokens or 0, "read": u.cache_read_input_tokens or 0,
                       "output": u.output_tokens}
                score, reason = read_answer(m)
                line = {"id": row["id"], "product": row["product"], "score": score, "reason": reason, **use, "usd": round(usd(model, use), 9),
                        "seconds": round(time.time() - t0, 1), "message": m.id}
            except anthropic.APIError as e:
                status = getattr(e, "status_code", None)
                if status and not_paid(e):  # five times; the photo stays open
                    failed.append(f"{row['id']}: {type(e).__name__}")
                    if len(failed) < 5:
                        return
                    halt.set()
                    raise Stop(f"five calls failed, the last ones: {failed[-3:]}") from None
                halt.set()
                if type(e.__cause__).__name__ == "ConnectError":
                    raise Stop(f"no gate at {base_url}") from None
                if status and status < 500:  # 402 is the limit of the gate; 400 a request that would never work
                    raise Stop(f"status {status}: {e.message}") from None
                unclear = {"id": row["id"], "error": status or type(e).__name__, "usd": round(most, 9)}
                raise Stop(f"{type(e).__name__}: {e.message}. This call may have been paid; USD {most:.4f} are counted for it "
                           "(unclear.jsonl). If it happens again, wait before the next start") from None
            finally:
                record.settle(most, line, unclear)
            done.update(finished([x for x in record.lines if x["id"] == row["id"]]))
            last = record.lines[-USELESS:]
            if len(last) == USELESS and all(x["score"] is None for x in last):
                halt.set()
                raise Stop(f"{USELESS} answers in a row cannot be used, the last one: {last[-1]['reason']}. Other settings need a new OUT")
            if not is_first and not line["read"]:
                uncached.append(row["id"])
                if len(uncached) >= 3:
                    halt.set()
                    raise Stop("the examples do not come from the cache (three times): each photo would cost several times as much")
            is_first = False

    try:
        for p in sorted({r["product"] for r in sample}):
            rows = [r for r in sample if r["product"] == p][:first]
            rows = [r for r in rows if r["id"] not in done]
            if not rows:
                continue
            if p not in examples:
                raise Stop(f"no examples for {p}")
            shared, shared_tokens = example_blocks(examples[p], folder)
            with cf.ThreadPoolExecutor(workers) as pool:  # every call runs in it: Ctrl-C ends the waiting here, not a call
                try:
                    while rows and rows[0]["id"] not in done:  # alone: the others can only read the cache once an answer has begun
                        n = len(failed)
                        pool.submit(ask, rows[0], shared, shared_tokens, True).result()
                        if len(failed) > n:
                            rows = rows[1:]
                    for c in cf.as_completed([pool.submit(ask, r, shared, shared_tokens, False) for r in rows]):
                        c.result()
                except BaseException:
                    halt.set()  # calls under way end and are written down, no new one starts
                    pool.shutdown(wait=True, cancel_futures=True)
                    raise
            say(f"{p}: {sum(r['id'] in done for r in sample)} of {len(sample)} photos done, USD {record.spent:.4f}, {time.time() - start:.0f} s", flush=True)
    finally:
        client.close()
        record.close()
    return sum(r["id"] not in done for r in sample)


# ------------------------------------------------------------------------------------------------ limits and result

def scores_of(out, sample_ids=None):
    with open(os.path.join(out, "settings.json")) as f:
        settings = json.load(f)
    done = finished(read_lines(os.path.join(out, "answers.jsonl")))
    missing = [i for i in sample_ids or [] if i not in done]
    if missing:
        sys.exit(f"{out}: {len(missing)} photos have no answer yet, for example {missing[:3]}; let `run` finish first")
    return settings, done


def label_of(labels):
    out = {stem(r): r for r in labels}
    if len(out) < len(labels):
        sys.exit("a photo has two labels")
    return out


def set_limits(good, lowest_reject=LOWEST_REJECT, lowest_look=LOWEST_LOOK):
    """The inspector's rule: at most 1% of the good practice photos lie above the limit, at most 5% above the second one."""
    top = max(decide.limit(good, decide.REJECT_GOOD), lowest_reject)
    return {"reject": top, "look": min(top, max(decide.limit(good, decide.LOOK_GOOD), lowest_look))}


def verdict(score, lim):
    """A photo without a usable answer goes to a person, like a file that the inspector cannot read."""
    return "look" if score is None else decide.verdict(score, lim)


def sign_test(b, c):
    """Exact, two-sided: could b against c be luck, if both were equally good?"""
    n = b + c
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2**n)


def ranking(score, product, bad):
    """Mean of the products: share of pairs in which the defective photo has the higher score (AUROC). Needs no limit."""
    out = []
    for p in np.unique(product):
        d, g = score[(product == p) & bad][:, None], score[(product == p) & ~bad][None, :]
        out.append(((d > g) + 0.5 * (d == g)).mean())
    return float(np.mean(out))


def compare(ids, labels, claude, limits, inspector, inspector_limits=None):
    """All numbers. inspector: {id: row of predictions.csv}. inspector_limits: other limits than the ones it was delivered with."""
    product = np.array([labels[i]["product"] for i in ids])
    bad = np.array([labels[i]["label"] == "defective" for i in ids])
    s = [float(inspector[i]["score"]) if inspector[i]["score"] else None for i in ids]
    v = {"Inspector": [inspector[i]["verdict"] for i in ids] if inspector_limits is None else
         [verdict(x, inspector_limits[p]) for x, p in zip(s, product)],
         "Claude": [verdict(claude[i], limits[p]) for i, p in zip(ids, product)]}
    hit = {k: np.array(x) == "defective" for k, x in v.items()}
    pairs = {}
    for name, m in (("found", bad), ("rejected", ~bad)):
        a, b = hit["Inspector"][m], hit["Claude"][m]
        only = int((a & ~b).sum()), int((~a & b).sum())
        pairs[name] = {"both": int((a & b).sum()), "only_inspector": only[0], "only_claude": only[1], "neither": int((~a & ~b).sum()),
                       "p": sign_test(*only)}
    low = float("-inf")
    return {"counts": {k: decide.count(x, product, bad) for k, x in v.items()}, "pairs": pairs,
            "ranking": {"Inspector": ranking(np.array([low if x is None else x for x in s]), product, bad),
                        "Claude": ranking(np.array([low if claude[i] is None else claude[i] for i in ids], float), product, bad)}}


def redrawn(ids, labels, claude, limits_from, inspector, times=2000, seed=SEED):
    """95% range of Claude minus inspector, in points, [found, rejected], if practice and final photos were drawn anew each time.
    The exact test takes the limits as given; here their luck counts too. limits_from: {product: (practice scores of Claude, of the
    inspector)}, the same photos in the same order."""
    rng, out = np.random.default_rng(seed), np.zeros((times, 2))
    a = np.array([-np.inf if claude[i] is None else claude[i] for i in ids], float)
    b = np.array([float(inspector[i]["score"] or "-inf") for i in ids])
    kind = [np.array([labels[i]["label"] == k for i in ids]) for k in ("defective", "good")]
    for p, (x, y) in limits_from.items():
        x, y, here = np.asarray(x, float), np.asarray(y, float), np.array([labels[i]["product"] == p for i in ids])
        groups = [np.flatnonzero(here & k) for k in kind]
        for t in range(times):
            pick = rng.integers(0, len(x), len(x))
            top = set_limits(x[pick])["reject"], set_limits(y[pick], decide.LOWEST_REJECT, decide.LOWEST_LOOK)["reject"]
            for k, g in enumerate(groups):
                g = rng.choice(g, len(g))
                out[t, k] += (a[g] > top[0]).sum() - (b[g] > top[1]).sum()
    return (np.percentile(out, [2.5, 97.5], axis=0) * 100 / [max(k.sum(), 1) for k in kind]).T.tolist()


def show(r, model):
    def share(k, n, span):
        return f"{k} of {n} ({100 * k / max(n, 1):.1f}%, range {100 * span[0]:.1f} to {100 * span[1]:.1f})"
    a, b = (r["counts"][k]["all"] for k in ("Inspector", "Claude"))
    f, g = r["pairs"]["found"], r["pairs"]["rejected"]
    extra = []
    if "difference_range" in r:
        words = [f"{key} {100 * (b[key] - a[key]) / max(b[of], 1):+.1f} ({low:+.1f} to {high:+.1f})"
                 for (key, of), (low, high) in zip((("found", "defective"), ("rejected", "good")), r["difference_range"])]
        extra = [f"Claude minus inspector in points, with the range if practice and final photos were drawn anew: {', '.join(words)}."]
    lines = [f"| | Trained inspector | {model}, 8 example photos |", "|---|---|---|",
             "| Defective parts found | " + " | ".join(share(x["found"], x["defective"], x["found_range"]) for x in (a, b)) + " |",
             "| Good parts wrongly rejected | " + " | ".join(share(x["rejected"], x["good"], x["rejected_range"]) for x in (a, b)) + " |",
             "| Defective parts found or shown to a person | " + " | ".join(f"{x['found_or_shown']} of {x['defective']}" for x in (a, b)) + " |",
             "| Good parts shown to a person | " + " | ".join(f"{x['shown']} of {x['good']}" for x in (a, b)) + " |",
             f"| Ranking of the photos, mean of the products (AUROC) | {r['ranking']['Inspector']:.3f} | {r['ranking']['Claude']:.3f} |", "",
             f"Defective parts: {f['both']} found by both, {f['only_inspector']} only by the inspector, {f['only_claude']} only by Claude, "
             f"{f['neither']} by neither. Exact paired test: p = {f['p']:.2g}.",
             f"Good parts: {g['both']} rejected by both, {g['only_inspector']} only by the inspector, {g['only_claude']} only by Claude. "
             f"p = {g['p']:.2g}.", *extra, "",
             "| Product | Found: inspector | Found: Claude | Good rejected: inspector | Good rejected: Claude |", "|---|---|---|---|---|"]
    for p in r["counts"]["Claude"]:
        x, y = r["counts"]["Inspector"][p], r["counts"]["Claude"][p]
        lines.append(f"| {p} | {x['found']} of {x['defective']} | {y['found']} of {y['defective']} | {x['rejected']} of {x['good']} | "
                     f"{y['rejected']} of {y['good']} |")
    return "\n".join(lines)


# ------------------------------------------------------------------------------------------------ cost beforehand

ANSWER_TOKENS = {"low": 200, "expected": 500, "high": 1300}  # thinking and answer; an assumption until --measured replaces it


def forecast(model, photos, starts, shared, single, output):
    """USD. photos: calls; starts: how often the examples are written to the cache; the others read them."""
    each = {"input": single, "written": 0, "read": shared, "output": output}
    return photos * usd(model, each) + starts * usd(model, {"input": 0, "written": shared, "read": -shared, "output": 0})


def measured(out):
    with open(os.path.join(out, "settings.json")) as f:
        model = json.load(f)["model"]
    x = read_lines(os.path.join(out, "answers.jsonl"))
    return {"model": model, "photos": len(finished(x)), "calls": len(x), "usd": sum(a["usd"] for a in x),
            "single": sum(a["input"] for a in x) / len(x), "output": sum(a["output"] for a in x) / len(x),
            "shared": max(a["written"] + a["read"] for a in x)}


# products, good practice photos, final good and defective ones for each of them. Never fewer than 100 good practice photos: below
# that the rule lets none lie above the limit, the limit gets too high and Claude finds less than it could.
DESIGNS = {"full": (12, 100, 15, 15), "small": (8, 100, 15, 15)}
PILOT = 2  # photos for each product, one good, one defective; the good one is also a practice photo
SPARE = 1.03  # the pilot has only 24 photos


def show_forecast(shared, single, products, seen=None):
    """(table, {(model, design, case): (USD practice with the pilot, USD final)})"""
    lines = ["| Model | Sample | Photos: pilot and practice + final | Tokens of an answer | USD practice | USD final | USD together |",
             "|---|---|---|---|---|---|---|"]
    cases = [(m, k, n, shared, single) for m in PRICES for k, n in ANSWER_TOKENS.items()]
    if seen:
        cases = [(seen["model"], "measured", seen["output"], seen["shared"], seen["single"])]
    total = {}
    for design, (part, g, fg, fd) in DESIGNS.items():
        for model, case, out, sh, si in cases:
            part = min(part, products)
            a, b = products * PILOT + part * (g - 1), part * (fg + fd)
            # the examples are written twice: once in the pilot, once in practice
            one, two = forecast(model, a, products + part, sh, si, out), forecast(model, b, part, sh, si, out)
            total[model, design, case] = one, two
            lines.append(f"| {model} | {design} | {a} + {b} | {case}: {out:.0f} | {one:.2f} | {two:.2f} | {one + two:.2f} |")
    return "\n".join(lines), total


def largest(costs, limits, most):
    """The first design whose practice and final sample both stay below their limit. most: what one call can cost, which `run` keeps free."""
    return next((d for d, usds in costs.items() if all(u * SPARE + most <= x for u, x in zip(usds, limits))), None)


# ------------------------------------------------------------------------------------------------ commands

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--train", default=TRAIN, help="folder with train.csv, from which the examples come")
    p.add_argument("--examples", default=os.path.join(HERE, "examples.json"))
    c = p.add_subparsers(dest="command", required=True)
    c.add_parser("examples")

    def amount(text):
        value = float(text)
        if not 0 < value < math.inf:  # nan compares as false with everything and would switch the limit off
            raise argparse.ArgumentTypeError(f"{text} is not an amount")
        return value
    a = c.add_parser("draw")
    a.add_argument("labels")
    a.add_argument("sample")
    a.add_argument("--good", type=int, required=True, help="for each product")
    a.add_argument("--defective", type=int, required=True, help="for each product")
    a.add_argument("--seed", type=int, default=SEED)
    a.add_argument("--practice", action="store_true", help="leave out the examples and photos nearly identical to them")
    a.add_argument("--products", type=int, help="only so many products (small design: 8)")
    a = c.add_parser("forecast")
    a.add_argument("--measured", metavar="OUT")
    a.add_argument("--limits-usd", type=amount, nargs=2, default=(15, 5), metavar=("PRACTICE", "FINAL"), help="the limits that `run` will get")
    a = c.add_parser("run")
    a.add_argument("sample")
    a.add_argument("photos")
    a.add_argument("out")
    a.add_argument("--base-url", required=True, help="address of the gate")
    a.add_argument("--limit-usd", type=amount, required=True, help="for everything in OUT, earlier starts included")
    a.add_argument("--model", choices=PRICES, default="claude-sonnet-5-6")
    a.add_argument("--effort", choices=("low", "medium", "high"), default="medium")
    a.add_argument("--max-tokens", type=int, default=8000)
    a.add_argument("--label", default="photo-comparison", help="name of the account at the gate")
    a.add_argument("--workers", type=int, default=4)
    a.add_argument("--first", type=int, help="only the first N photos of each product")
    a = c.add_parser("limits")
    a.add_argument("out")
    a.add_argument("labels")
    a.add_argument("sample")
    a.add_argument("--file", default=os.path.join(HERE, "limits.json"))
    a = c.add_parser("score")
    a.add_argument("out")
    a.add_argument("labels")
    a.add_argument("sample")
    a.add_argument("predictions", help="predictions.csv of the inspector")
    a.add_argument("--limits", default=os.path.join(HERE, "limits.json"))
    a.add_argument("--held-out", metavar="CSV", default=HELD_OUT, help="the inspector's scores for the practice photos, each by a model "
                   "that had not seen it, so that its limits come from the same photos as Claude's")
    a = p.parse_args()

    if a.command == "examples":
        examples = choose_examples(read_table(os.path.join(a.train, "train.csv")), a.train)
        write_whole(a.examples, json.dumps(examples, indent=1) + "\n")
        return print(f"{a.examples}: {sum(map(len, examples.values()))} photos of {len(examples)} products")
    with open(a.examples) as f:
        examples = json.load(f)
    if a.command == "draw":
        labels = read_table(a.labels)
        if not a.practice and {x["id"] for e in examples.values() for x in e} & {stem(r) for r in labels}:
            sys.exit(f"{a.labels} holds example photos, which must not be judged: with --practice they are left out")
        same = twins()
        without = {t for e in examples.values() for x in e for t in same.get(x["id"], {x["id"]})} if a.practice else ()
        rows = draw(labels, a.good, a.defective, a.seed, without, a.products)
        with open(a.sample, "w", newline="") as f:
            w = csv.DictWriter(f, ["id", "product", "image"])
            w.writeheader()
            w.writerows(rows)
        return print(f"{a.sample}: {len(rows)} photos")
    if a.command == "forecast":
        shared = [example_blocks(e, a.train)[1] for e in examples.values()]
        single = [photo(os.path.join(a.train, e[0]["image"]))[1] for e in examples.values()]
        seen = measured(a.measured) if a.measured else None
        table, costs = show_forecast(np.mean(shared), np.mean(single) + text_tokens(QUESTION), len(examples), seen)
        print(table)
        if seen:
            print(f"\nmeasured on {seen['photos']} photos, {seen['calls']} calls, USD {seen['usd']:.4f}")
            with open(os.path.join(a.measured, "settings.json")) as f:
                output = json.load(f)["max_tokens"]
            most = usd(seen["model"], {"input": 0, "written": 1.25 * (seen["shared"] + seen["single"]) + 2000, "read": 0, "output": output})
            fits = largest({d: costs[seen["model"], d, "measured"] for d in DESIGNS}, a.limits_usd, most)
            print(f"largest sample that fits the limits USD {a.limits_usd[0]:g} for practice and {a.limits_usd[1]:g} for the final sample: "
                  f"{fits or 'none, ask before you spend more'}")
        return
    if a.command == "run":
        settings = make_settings(a.model, a.effort, a.max_tokens, examples, a.train)
        signal.signal(signal.SIGTERM, signal.default_int_handler)  # like Ctrl-C: the answers under way are written down
        try:
            left = run(read_table(a.sample), a.photos, a.out, settings, examples, a.train, a.base_url, a.label, a.limit_usd, a.workers, a.first)
        except Stop as e:
            sys.exit(f"stopped: {e}\nThe same command goes on from here.")
        except KeyboardInterrupt:
            sys.exit("stopped by hand; the answers under way are written down.\nThe same command goes on from here.")
        x, y = read_lines(os.path.join(a.out, "answers.jsonl")), read_lines(os.path.join(a.out, "unclear.jsonl"))
        print(f"{left} photos open, {len(x)} answers paid, {sum(z['score'] is None for z in x)} of them not usable, {len(y)} calls perhaps paid, "
              f"USD {sum(z['usd'] for z in x + y):.4f}")
        return
    sample = read_table(a.sample)
    ids, labels = [r["id"] for r in sample], label_of(read_table(a.labels))
    settings, claude = scores_of(a.out, ids)
    if a.command == "limits":
        if os.path.exists(a.file):
            sys.exit(f"{a.file} is there already: limits are set once")
        good = {q: {i: -1 if claude[i] is None else claude[i] for i in ids if labels[i]["product"] == q and labels[i]["label"] == "good"}
                for q in sorted({r["product"] for r in sample})}
        write_whole(a.file, json.dumps({"rule": "at most 1% of the good practice photos rejected, at most 5% rejected or shown to a person, "
                    f"never below {LOWEST_REJECT} and {LOWEST_LOOK}", "settings": settings, "good_photos": {q: len(g) for q, g in good.items()},
                    "limits": {q: set_limits(list(g.values())) for q, g in good.items()}, "good_scores": good}, indent=1) + "\n")
        return print("\n".join(f"{q}: {len(g)} good photos, {set_limits(list(g.values()))}" for q, g in good.items()))
    with open(a.limits) as f:
        frozen = json.load(f)
    if frozen["settings"] != settings:
        sys.exit(f"the limits were set with other settings: {frozen['settings']}, now {settings}")
    inspector = {stem(r): r for r in read_table(a.predictions)}
    if set(ids) - set(inspector):
        sys.exit(f"{len(set(ids) - set(inspector))} photos without a prediction of the inspector")
    held, practice = {r["id"]: float(r["inspector"]) for r in read_table(a.held_out)}, frozen["good_scores"]
    if {i for g in practice.values() for i in g} - set(held):
        sys.exit(f"{a.held_out}: practice photos without a score of the inspector")
    pairs = {q: (list(g.values()), [held[i] for i in g]) for q, g in practice.items()}
    same = {q: set_limits(y, decide.LOWEST_REJECT, decide.LOWEST_LOOK) for q, (_, y) in pairs.items()}
    result = compare(ids, labels, claude, frozen["limits"], inspector, same)
    result["difference_range"] = redrawn(ids, labels, claude, pairs, inspector)
    print("For both, the limits come from the same good practice photos.\n\n" + show(result, settings["model"]))
    result["as_delivered"] = compare(ids, labels, claude, frozen["limits"], inspector)
    print("\nThe inspector with the limits it is delivered with, from all its good practice photos (this favours the inspector):\n\n"
          + show(result["as_delivered"], settings["model"]).split("\n\n| Product")[0])
    paid = [x for x in read_lines(os.path.join(a.out, "answers.jsonl")) if x["id"] in set(ids)]
    result["one_photo"] = {"usd": sum(x["usd"] for x in paid) / len(ids), "seconds": float(np.median([x["seconds"] for x in paid]))}
    print(f"\nClaude: USD {result['one_photo']['usd']:.4f} for a photo, half of the answers came within {result['one_photo']['seconds']:.1f} s.")
    if any(i in g for g in practice.values() for i in ids):
        print("\nSome of these photos are practice photos: the limits were set on them, so the numbers of rejected good parts say nothing.")
    write_whole(os.path.join(a.out, "result.json"), json.dumps(result | {"settings": settings}, indent=1) + "\n")


if __name__ == "__main__":
    main()
