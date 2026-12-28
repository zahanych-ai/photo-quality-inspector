"""The finished inspector: picture in; product, score, verdict and map out. predict.py and service.py both use this."""
import offline  # noqa: F401
import json
import os

import numpy as np
import torch

from data import read_picture, to_tensor
from decide import verdict
from model import PRODUCTS, VIEWS, build, see, top_cells

HERE = os.path.dirname(os.path.abspath(__file__))
FINAL = os.path.join(HERE, "final")


def load_net(path):
    """The network with its stored weights, in full precision. Returns it together with its settings."""
    saved = torch.load(path, map_location="cpu", weights_only=True)
    net = build(saved["cfg"])
    net.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in saved["net"].items()})
    return net.eval(), saved["cfg"]


class OnnxNet:
    """Runs the exported file with ONNX Runtime and answers like the PyTorch network."""

    def __init__(self, path, threads=0):
        import onnxruntime
        o = onnxruntime.SessionOptions()
        o.intra_op_num_threads = threads
        self.session = onnxruntime.InferenceSession(path, o, providers=["CPUExecutionProvider"])

    def __call__(self, x):
        return tuple(torch.from_numpy(np.asarray(v)) for v in self.session.run(None, {"picture": x.numpy()}))


class Checker:
    """engine: "card" (PyTorch on the graphics card), "processor" (PyTorch) or "onnx" (ONNX Runtime on the processor)."""

    def __init__(self, folder=FINAL, engine=None, threads=0):
        self.engine = engine or ("card" if torch.cuda.is_available() else "onnx")
        with open(os.path.join(folder, "limits.json")) as f:
            s = json.load(f)
        self.cfg, self.limits, self.kind, self.views = s["cfg"], s["limits"], s["score"], VIEWS[: s["views"]]
        self.device = "cuda" if self.engine == "card" else "cpu"
        if threads:
            torch.set_num_threads(threads)
        if self.engine == "onnx":
            self.net = OnnxNet(os.path.join(folder, "model.onnx"), threads)
        else:
            self.net = load_net(os.path.join(folder, "model.pt"))[0].to(self.device)

    def prepare(self, source):
        return to_tensor(read_picture(source, self.cfg["height"], self.cfg["width"]))

    @torch.inference_mode()
    def look(self, tensors, products=None):
        """tensors: pictures from prepare(). products: names, if known; otherwise the model tells which product it is."""
        cls, heat, prod = see(self.net, torch.stack(tensors).to(self.device), self.views)
        top = top_cells(heat)
        score = {"cls": cls, "top": top, "both": (cls + top) / 2}[self.kind].cpu().numpy()
        heat, seen = heat.cpu().numpy(), prod.argmax(1).cpu().numpy()
        out = []
        for k in range(len(tensors)):
            name = products[k] if products else PRODUCTS[seen[k]]
            y, x = np.unravel_index(heat[k].argmax(), heat[k].shape)
            out.append({"product": name, "score": float(score[k]), "verdict": verdict(score[k], self.limits[name]),
                        "limit": self.limits[name]["reject"],
                        "x": float((x + 0.5) / heat[k].shape[1]), "y": float((y + 0.5) / heat[k].shape[0]),
                        "map": 1 / (1 + np.exp(-heat[k].astype(np.float32)))})
        return out
