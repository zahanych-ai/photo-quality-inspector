"""Reads pictures and masks, changes them a little for training, and picks which pictures go into a batch."""
import os

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from model import MEAN, PRODUCTS, STD

PATCH, CELL = 14, 7
EMPTY = 5  # a photo whose brightness varies less than this shows nothing; in the 6,493 practice photos it is 41 or more


def read_picture(source, height, width):
    """source: a path or the bytes of a picture. Returns RGB at the size the model works with.

    A file is decoded from its bytes too: cv2.imread fills the missing part of a cut-off JPEG with grey and says nothing."""
    if not isinstance(source, (bytes, bytearray)):
        with open(source, "rb") as f:
            source = f.read()
    img = cv2.imdecode(np.frombuffer(source, np.uint8), cv2.IMREAD_COLOR) if source else None
    if img is None:
        raise ValueError("this file is not a picture that can be read")
    if cv2.meanStdDev(img)[1].max() < EMPTY:
        raise ValueError("this picture is empty: it has one colour only")
    how = cv2.INTER_AREA if img.shape[0] >= height and img.shape[1] >= width else cv2.INTER_CUBIC
    return cv2.cvtColor(cv2.resize(img, (width, height), interpolation=how), cv2.COLOR_BGR2RGB)


def read_mask(path, height, width):
    """A pixel counts as defect if any part of it was marked; a very small defect must not vanish in the smaller picture."""
    m = (cv2.imread(path, cv2.IMREAD_UNCHANGED) > 0).astype(np.float32)
    if m.ndim == 3:
        m = m.max(2)
    return (cv2.resize(m, (width, height), interpolation=cv2.INTER_AREA) > 0).astype(np.uint8)


def to_tensor(img):
    x = torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1))).float().div_(255)
    return x.sub_(torch.tensor(MEAN).view(3, 1, 1)).div_(torch.tensor(STD).view(3, 1, 1))


def change(img, mask, rng, strength=1.0, flip=True):
    """Flips, half turns, small rotations and shifts, small changes of light. Small on purpose: a strong change can look like damage."""
    h, w = mask.shape
    if rng.random() < 0.5 and flip:
        img, mask = img[:, ::-1], mask[:, ::-1]
    if rng.random() < 0.5 and flip:
        img, mask = img[::-1], mask[::-1]
    img, mask = np.ascontiguousarray(img), np.ascontiguousarray(mask)
    if rng.random() < 0.8:
        m = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-12, 12) * strength, 1 + rng.uniform(-0.08, 0.15) * strength)
        m[:, 2] += rng.uniform(-0.04, 0.04, 2) * (w, h) * strength
        img = cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        mask = cv2.warpAffine(mask, m, (w, h), flags=cv2.INTER_NEAREST)
    if rng.random() < 0.8:
        # brightness, colour and contrast are one straight line per channel, so a table of 256 values does it
        scale = rng.uniform(0.88, 1.12) * (1 + rng.uniform(-0.03, 0.03, 3))
        middle = float(np.mean(np.array(cv2.mean(img)[:3]) * scale))
        table = (np.arange(256)[:, None] * scale - middle) * rng.uniform(0.9, 1.1) + middle
        img = cv2.LUT(img, np.clip(table, 0, 255).astype(np.uint8)[None])
    if rng.random() < 0.15:
        img = cv2.GaussianBlur(img, (3, 3), rng.uniform(0.3, 0.8))
    return img, mask


def object_area(img):
    """Where the part lies: everything that differs clearly from the colour of the border of the picture."""
    small = cv2.resize(img, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA).astype(np.float32)
    edge = np.concatenate([small[:3].reshape(-1, 3), small[-3:].reshape(-1, 3), small[:, :3].reshape(-1, 3), small[:, -3:].reshape(-1, 3)])
    far = (np.abs(small - np.median(edge, 0)).max(2) > 40).astype(np.uint8)
    far = cv2.morphologyEx(far, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return cv2.resize(far, img.shape[1::-1], interpolation=cv2.INTER_NEAREST)


def damage(img, rng):
    """Turns a good picture into a defective one: something is missing, or something lies where it does not belong.

    Of these two kinds of damage the data holds only a handful of examples for each circuit board.
    Returns the picture and the mask of what was changed; the mask is empty if nothing visible came out of it.
    """
    h, w = img.shape[:2]
    none = np.zeros((h, w), np.uint8)
    spots = np.argwhere(object_area(img))
    if len(spots) < 500:
        return img, none
    for _ in range(4):
        sh, sw = (int(h * np.exp(rng.uniform(np.log(0.025), np.log(0.16)))) for _ in range(2))
        y, x = spots[rng.integers(len(spots))] - (sh // 2, sw // 2)
        y, x = int(np.clip(y, 0, h - sh)), int(np.clip(x, 0, w - sw))
        out = img.copy()
        if rng.random() < 0.5:  # take away: filled with what lies around it
            pad = 6
            y0, x0, y1, x1 = max(0, y - pad), max(0, x - pad), min(h, y + sh + pad), min(w, x + sw + pad)
            hole = none[y0:y1, x0:x1].copy()
            hole[y - y0:y - y0 + sh, x - x0:x - x0 + sw] = 1
            out[y0:y1, x0:x1] = cv2.inpaint(img[y0:y1, x0:x1], hole, 3, cv2.INPAINT_TELEA)
        else:  # add: a piece of the same part, turned at random
            piece = np.rot90(img[y:y + sh, x:x + sw], rng.integers(4))
            ph, pw = piece.shape[:2]
            v, u = spots[rng.integers(len(spots))] - (ph // 2, pw // 2)
            v, u = int(np.clip(v, 0, h - ph)), int(np.clip(u, 0, w - pw))
            out[v:v + ph, u:u + pw] = piece
        moved = (np.abs(out.astype(np.int16) - img).max(2) > 30).astype(np.uint8)
        moved = cv2.morphologyEx(moved, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        if moved.sum() > 0.0004 * h * w:
            return out, moved
    return img, none


def choose_cut(mask, size, rng):
    """Where to cut a piece out, in patches. A defect, if there is one, lies inside the piece, but not always in its middle."""
    top = np.array([(mask.shape[0] - size[0]) // PATCH, (mask.shape[1] - size[1]) // PATCH])
    if mask.any() and rng.random() < 0.85:
        spots = np.argwhere(mask)
        spot = spots[rng.integers(len(spots))]
        low = np.clip(np.ceil((spot - np.array(size) + 1) / PATCH), 0, top)
        high = np.clip(spot // PATCH, 0, top)
        return tuple(int(rng.integers(a, b + 1)) for a, b in zip(np.minimum(low, high), high))
    return tuple(int(rng.integers(0, t + 1)) for t in top)


class Pictures(Dataset):
    def __init__(self, data, rows, cfg, training, seed=0):
        self.data, self.rows, self.cfg, self.training, self.seed = data, rows, cfg, training, seed
        self.epoch = 0

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, key):
        cv2.setNumThreads(1)
        i, draw, cut = key if isinstance(key, tuple) else (key, 0, False)
        r, c = self.rows[i], self.cfg
        h, w = c["height"], c["width"]
        img = read_picture(os.path.join(self.data, r["image"]), h, w)
        mask = read_mask(os.path.join(self.data, r["mask"]), h, w) if r["mask"] else np.zeros((h, w), np.uint8)
        if self.training and r["label"] == "good":
            rng = np.random.default_rng((self.seed, draw, i, 2))
            if rng.random() < c.get("made_up", {}).get(r["product"], 0):
                img, mask = damage(img, rng)
        if self.training and r["product"] in c.get("half_turn", ()):  # its own random numbers: everything else stays as without the turn
            if np.random.default_rng((self.seed, draw, i, 3)).random() < 0.5:
                img, mask = img[::-1, ::-1], mask[::-1, ::-1]
        if self.training:
            img, mask = change(img, mask, np.random.default_rng((self.seed, draw, i)), c.get("change_strength", 1.0),
                               r["product"] not in c.get("no_flip", ()))
        corner = (0, 0)
        if cut:
            corner = choose_cut(mask, c["cut"], np.random.default_rng((self.seed, draw, i, 1)))
            y, x = corner[0] * PATCH, corner[1] * PATCH
            h, w = c["cut"]
            img, mask = img[y:y + h, x:x + w], mask[y:y + h, x:x + w]
        grid = mask.reshape(h // CELL, CELL, w // CELL, CELL).max((1, 3))
        return (to_tensor(img), torch.from_numpy(grid.astype(np.float32)), float(mask.any()), PRODUCTS.index(r["product"]), i,
                torch.tensor(corner))


class Mixed(Sampler):
    """Each batch holds a fixed number of defective pictures (they are only 11% of the data); all products come equally often.

    Most batches are made of cut-outs: a small defect fills more of a cut-out, and four cut-outs cost less than one whole picture.

    The order depends only on the seed and the epoch, so a stopped training continues with the same pictures.
    """

    def __init__(self, rows, cfg):
        self.cfg, self.steps, self.seed, self.epoch = cfg, cfg["steps_per_epoch"], cfg["seed"], 0
        self.sets = {}
        for lab in ("good", "defective"):
            self.sets[lab] = [np.array([i for i, r in enumerate(rows) if r["product"] == p and r["label"] == lab]) for p in PRODUCTS]

    def __len__(self):
        return self.steps

    def _stream(self, lab, rng):
        orders = [list(rng.permutation(s)) for s in self.sets[lab]]
        while True:
            for p in rng.permutation(len(PRODUCTS)):
                if not len(self.sets[lab][p]):
                    continue
                if not orders[p]:
                    orders[p] = list(rng.permutation(self.sets[lab][p]))
                yield int(orders[p].pop())

    def __iter__(self):
        rng = np.random.default_rng((self.seed, self.epoch))
        good, bad = self._stream("good", rng), self._stream("defective", rng)
        n = 0
        for step in range(self.steps):
            cut = "cut" in self.cfg and step % self.cfg["whole_every"] != 0
            size, defective = self.cfg["cut_batch"] if cut else self.cfg["batch"]
            out = []
            for k in range(size):
                n += 1
                out.append((next(bad if k < defective else good), self.epoch * 1_000_000 + n, cut))
            yield out
