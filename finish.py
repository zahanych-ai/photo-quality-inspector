"""Puts the finished model together: weights, limits from the five folds, and the ONNX file.

    python finish.py dinov2      reads runs/dinov2/fold0..4 and runs/dinov2/foldall, writes final/
"""
import offline  # noqa: F401
import argparse
import json
import os
import shutil

import torch

from decide import LOOK_GOOD, LOWEST_LOOK, LOWEST_REJECT, REJECT_GOOD, limits
from inspector import FINAL, load_net
from report import DATA, HERE, WAYS, load


def export(folder):
    """Writes model.onnx next to model.pt, in full precision. The number of pictures in one call is free, their size is fixed."""
    net, cfg = load_net(os.path.join(folder, "model.pt"))
    # PyTorch loads the package "onnx" here only to add functions from onnxscript. This network has none, so the step is left out.
    from torch.onnx._internal.torchscript_exporter import onnx_proto_utils
    onnx_proto_utils._add_onnxscript_fn = lambda proto, custom: proto
    x = torch.randn(1, 3, cfg["height"], cfg["width"])
    names = ["score", "map", "product"]
    torch.onnx.export(net, (x,), os.path.join(folder, "model.onnx"), dynamo=False, opset_version=17, input_names=["picture"],
                      output_names=names, dynamic_axes={n: {0: "pictures"} for n in ["picture"] + names})


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("name")
    a.add_argument("--score", default="cls", choices=WAYS)
    a.add_argument("--views", type=int, default=1, choices=(1, 3))
    a.add_argument("--data", default=DATA)
    a = a.parse_args()
    d = load(a.name, a.data, views=a.views)
    if sorted(set(d["fold"].tolist())) != [0, 1, 2, 3, 4]:
        raise SystemExit("not all five folds are finished")
    source = os.path.join(HERE, "runs", a.name, "foldall")
    if not os.path.exists(os.path.join(source, "done.json")):
        raise SystemExit("the model that learns from all pictures is not finished")
    os.makedirs(FINAL, exist_ok=True)
    shutil.copy(os.path.join(source, "model.pt"), os.path.join(FINAL, "model.pt"))
    cfg = torch.load(os.path.join(FINAL, "model.pt"), map_location="cpu", weights_only=True)["cfg"]
    with open(os.path.join(FINAL, "limits.json"), "w") as f:
        json.dump({"rule": f"at most {REJECT_GOOD:.0%} of the good training pictures rejected, at most {LOOK_GOOD:.0%} rejected or shown to a person, "
                           f"never below {LOWEST_REJECT} and {LOWEST_LOOK}",
                   "score": a.score, "views": a.views, "cfg": {k: cfg[k] for k in ("height", "width")},
                   "limits": limits(d[a.score], d["name"], d["bad"])}, f, indent=1)
    export(FINAL)
    print(open(os.path.join(FINAL, "limits.json")).read())


if __name__ == "__main__":
    main()
