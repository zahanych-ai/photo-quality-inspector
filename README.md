<div align="center">

<h1>Quality inspector for product photos</h1>

<p><strong>Find damaged parts on photos, and see where the damage is</strong></p>

<p>
  <a href="#final-test-december-2026">Results</a> · <a href="#quick-start">Quick Start</a> · <a href="#limits">Limits</a>
  &nbsp;&nbsp;|&nbsp;&nbsp;
  <a href="https://zahanych-ai.github.io/photo-quality-inspector/">Full report</a> · <a href="docs/details.md">Details</a>
</p>

<p>
  <img src="https://img.shields.io/badge/Python-3.13-007ec6?logo=python&amp;logoColor=white&amp;labelColor=555" alt="Python 3.13">
  <img src="https://img.shields.io/badge/PyTorch-2.16-007ec6?logo=pytorch&amp;logoColor=white&amp;labelColor=555" alt="PyTorch 2.16">
  <img src="https://img.shields.io/badge/ONNX_Runtime-1.32-007ec6?logo=onnx&amp;logoColor=white&amp;labelColor=555" alt="ONNX Runtime 1.32">
  <a href="LICENSE"><img src="https://img.shields.io/badge/Code-MIT-green?labelColor=555" alt="Code: MIT License"></a>
  <a href="licenses/Apache-2.0.txt"><img src="https://img.shields.io/badge/Weights-Apache_2.0-green?labelColor=555" alt="Weights: Apache License 2.0"></a>
</p>

<p>
  <sub>
    <strong>Papers behind it</strong> &nbsp;
    <a href="https://arxiv.org/abs/2207.14315">VisA&nbsp;(data)</a> ·
    <a href="https://arxiv.org/abs/2304.07193">DINOv2&nbsp;(model)</a>
  </sub>
</p>

</div>

# Overview

![The inspector judges 12 photos of the final test, one of each product: eleven verdicts are right, a damaged candle passes as good](docs/inspector.gif)

*Twelve photos of the final test, drawn by lot, one of each product; six are defective. The verdict is right for eleven, a damaged candle is missed. Four of the five defects found are marked with their place, the first one is not. Made from the saved answers, 45 times slower than the model.*

![Four photos with their verdicts: chip missing, damaged capsule and piece broken off are called defective, one pin missing is sent to a person](docs/example.png)

*Four training photos, each judged by a model that had not seen it. Photos here and above: VisA, Zou et al. 2022, Amazon, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), changed: cropped, resized and marked.*

A photo goes in; **good, defective, or a person should look** comes out, with the place marked. One model does this for 12 products, from circuit boards to candles. [Try it on two photos](#quick-start), [read the full report with videos](https://zahanych-ai.github.io/photo-quality-inspector/) or [the details](docs/details.md).

## Final test, December 2026

- **Finds 96.5% of the defects**: 463 of 480 defective parts on 4,328 photos that had been locked away, with 24 of 3,848 good ones wrongly rejected (0.6%). The target, fixed beforehand, was at least 95% found and at most 2% wrongly rejected. It is met, but the 95% range for the share found begins just below it, at 94.4%.
- **No difference to Claude is shown**: on 360 of these photos, Claude Sonnet 5.6 found 170 of 180 defects after 8 examples of each product, and this inspector 168. Both rejected 5 of 180 good parts; for the inspector this is more than 0.6%, because 5 of the 24 good parts that it rejected happen to be among these photos. Training makes sense for very many photos, without internet, or if the photos must stay in the house.
- **A hidden weakness found and reduced**: the first model rejected 22.7% of the good boards when they were turned by half. After new training it is 1.0%, measured on training photos that the judging model had not seen. In the final test it rejected 22 of 1,606 good boards when turned and 14 as they were. This can be chance, or a little of the weakness is left.

![463 of 480 found, 5 shown to a person, 12 missed; 24 of 3,848 good ones rejected, 14 shown to a person](docs/result.png)

## Quick Start

> [!TIP]
> A graphics card is not needed to try it. With one a photo takes 0.04 seconds, without one about 0.7.

### Install

Made on Linux with Python 3.13. The packages take about 6 GB.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Download `model.pt` (176 MB) and `model.onnx` (352 MB) from the [release of this repository](https://github.com/zahanych-ai/photo-quality-inspector/releases/tag/v1.0) and put them into `final/`, only these two.

### Judge a Folder of Photos

```bash
python predict.py examples out      # two sample photos
cat out/predictions.csv             # defective.jpg: defective, good.jpg: good
```

`out/maps/` holds a small picture for each photo; white means "defect here". The model has learned from these two photos, so they only show that the program runs. For your own photos of these products, use `python predict.py PHOTO_FOLDER OUT_FOLDER`.

### Python

Start `python` in the folder of the repository and type this. Do not save it there as a file: `predict.py` compares the programs in this folder with `FROZEN.txt` and stops if one is new.

```python
from inspector import Checker

checker = Checker()
photo = checker.prepare("examples/defective.jpg")
answer = checker.look([photo])[0]
print(answer["product"], answer["verdict"])  # pcb3 defective
```

The answer also has the score, the limit of the product, the place of the strongest point and the map.

### Web Service

```bash
python service.py                   # runs until Ctrl+C, only for this computer
```

In a second terminal:

```bash
curl -F "picture=@examples/defective.jpg" "http://127.0.0.1:18810/inspect?answer=picture" -o marked.png
```

Without `?answer=picture`, the answer is JSON.

<details>
<summary>More commands</summary>

| Task | Command |
| --- | --- |
| Check that model, limits and programs are unchanged | `python freeze.py --check` |
| Work out the tables of the cross-validation, without photos or weights | `python scripts/cross_validation.py` |
| Run the tests, without photos or weights | `python -m unittest discover -s tests` |

</details>

[In and out](docs/details.md#in-and-out) · [Check the numbers](docs/details.md#check-the-numbers-yourself) · [Train it again](docs/details.md#train-it-again) · [Speed](docs/details.md#speed-and-the-onnx-file)

## Train a Model or Ask an AI?

| | This inspector | Claude Sonnet 5.6 |
| --- | --- | --- |
| Photos used for each product | 300 or more good, 60 defective with the damage marked | 8 examples and 100 good |
| Once, before the first photo | about an hour of training on a graphics card | USD 8.50 to set the limits of all 12 products |
| Fee for a photo | none | 0.7 US cents in a series of the same product, about 4.6 cents alone |
| Time for a photo | 0.04 seconds with a graphics card | about 2.5 seconds |
| Photos leave the house | no | yes |

Your own work, the computer and its electricity are not counted, so from how many photos on the training pays off was not worked out.

VisA has been public since 2022, so Claude may have seen these photos. [The whole comparison](docs/details.md#the-comparison-with-claude).

# Limits

- It does not replace a person where a missed defect is dangerous. It passed 12 defective parts as good, and six of them are plain to see.
- The damage in these photos was made by hand. It has not seen real production damage.
- A new product needs new photos and a new training. A photo of something else also gets an answer.
- The mark shows the place of a defect, not its outline. The exact point in the answer lies on the defect in only 58% of the defective photos.
- It was not compared with a ready-made program for finding defects.
- The final test was run by an AI agent (Claude) that had not built the program.

# License Information

The code is licensed under the [MIT License](LICENSE). The weights are a changed version of DINOv2 by Meta; they and the changes are under the [Apache License 2.0](licenses/Apache-2.0.txt). See [`NOTICE`](NOTICE) for the work of others.

# Acknowledgments

- [VisA](https://github.com/amazon-science/spot-diff) — Provides the photos, the labels and the marked damage. By Yang Zou, Jongheon Jeong, Latha Pemula, Dongqing Zhang and Onkar Dabeer, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The two photos in `examples/` are from its training part; only their names were changed.
- [DINOv2](https://github.com/facebookresearch/dinov2) — The image model that was trained further.
- [PyTorch](https://github.com/pytorch/pytorch) and [Transformers](https://github.com/huggingface/transformers) — Run and train the model.
- [ONNX Runtime](https://github.com/microsoft/onnxruntime) — Runs it without a graphics card.
- [FastAPI](https://github.com/fastapi/fastapi) — Runs the web service.

# Citation

If you use the photos or the pretrained model, cite their authors:

```bibtex
@misc{zou2022spotthedifference,
  title={SPot-the-Difference Self-Supervised Pre-training for Anomaly Detection and Segmentation},
  author={Yang Zou and Jongheon Jeong and Latha Pemula and Dongqing Zhang and Onkar Dabeer},
  year={2022},
  eprint={2207.14315},
  archivePrefix={arXiv},
  primaryClass={cs.CV}
}

@misc{oquab2024dinov2,
  title={DINOv2: Learning Robust Visual Features without Supervision},
  author={Maxime Oquab and others},
  year={2024},
  eprint={2304.07193},
  archivePrefix={arXiv},
  primaryClass={cs.CV}
}

@misc{darcet2024registers,
  title={Vision Transformers Need Registers},
  author={Timothée Darcet and Maxime Oquab and Julien Mairal and Piotr Bojanowski},
  year={2024},
  eprint={2309.16588},
  archivePrefix={arXiv},
  primaryClass={cs.CV}
}
```
