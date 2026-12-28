"""Scores the pictures that each of the five models has not seen once more, exactly as predict.py does it.

    python rescore.py dinov2        reads runs/dinov2/fold0..4/model.pt, writes held_out_full.npz next to it

The check at the end of a training works in half precision. There the score of a picture changes with the other pictures
in the same batch. The limits must come from scores made in the same way as later in use: stored weights, full precision.
"""
import offline  # noqa: F401
import argparse
import json
import os

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from cooling import Card
from data import Pictures
from folds import read_rows
from inspector import load_net
from model import VIEWS, see, top_cells
from report import DATA, HERE


@torch.inference_mode()
def scores(net, cfg, data, rows, batch=8, workers=4, turn=False):
    """turn: every picture is turned by half before the model sees it."""
    loader, card, out = DataLoader(Pictures(data, rows, cfg, training=False), batch_size=batch, num_workers=workers), Card(), []
    for x, *_ in loader:
        x = x.flip(2, 3) if turn else x
        c, h, p = see(net, x.to(next(net.parameters()).device), VIEWS[:1])
        out.append({"cls": c.cpu(), "product": p.argmax(1).cpu()} | ({} if h is None else {"top": top_cells(h).cpu(), "maps": h.half().cpu()}))
        card.rest_if_hot()
    return {k: torch.cat([o[k] for o in out]).numpy() for k in out[0]} | {"id": np.array([r["id"] for r in rows])}


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("name")
    a.add_argument("--data", default=DATA)
    a = a.parse_args()
    cv2.setNumThreads(1)
    with open(os.path.join(HERE, "folds.json")) as f:
        fold = json.load(f)["fold"]
    rows = read_rows(a.data)
    for k in range(5):
        base = os.path.join(HERE, "runs", a.name, f"fold{k}")
        net, cfg = load_net(os.path.join(base, "model.pt"))
        d = scores(net.to("cuda" if torch.cuda.is_available() else "cpu"), cfg, a.data, [r for r in rows if fold[r["id"]] == k])
        np.savez(os.path.join(base, "held_out_full.npz"), **d)
        old = np.load(os.path.join(base, "held_out.npz"))
        assert (old["id"] == d["id"]).all()
        print(f"fold {k}: {len(d['id'])} pictures, largest difference to the check in training {np.abs(old['cls'] - d['cls']).max():.3f}", flush=True)


if __name__ == "__main__":
    main()
