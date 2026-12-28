"""Trains one model and checks it on the pictures it did not see.

    python train.py --config configs/dinov2.json --fold 0      learns from folds 1 to 4, checks on fold 0
    python train.py --config configs/dinov2.json --fold all    learns from all pictures (the final model, no check possible)

Weights are saved after each epoch. Start the same command again after a stop and it continues.
"""
import offline  # noqa: F401
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data import Mixed, Pictures
from folds import read_rows
from model import PRODUCTS, build, see, top_cells
import tracking
from cooling import Card

HERE = os.path.dirname(os.path.abspath(__file__))


def map_loss(heat, target, hard=96):
    """Teaches the map: all defect cells, and of the clean cells the ones that look most like a defect.

    Clean cells right next to a defect do not count; the edge of a hand-drawn mask is not exact.
    """
    near = F.max_pool2d(target[:, None], 3, 1, 1)[:, 0]
    clean = near == 0
    each = F.binary_cross_entropy_with_logits(heat, target, reduction="none")
    worst = each.masked_fill(~clean, 0).flatten(1).topk(hard, dim=1).values.mean(1)
    size = target.flatten(1).sum(1)
    found = (each * target).flatten(1).sum(1) / size.clamp(min=1)
    p = torch.sigmoid(heat)
    dice = 1 - (2 * (p * target).flatten(1).sum(1) + 1) / ((p * (clean | (target > 0))).flatten(1).sum(1) + size + 1)
    has = (size > 0).float()
    return (worst + has * (found + dice)).mean()


def param_groups(net, cfg):
    """The pretrained part learns slowly, its first blocks slowest; the new parts learn faster."""
    groups = {}
    for name, p in net.named_parameters():
        if not p.requires_grad:
            continue
        lr = cfg["lr_head"]
        if name.startswith("backbone."):
            block = int(name.split("layer.")[1].split(".")[0]) + 1 if "encoder.layer." in name else 0
            lr = cfg["lr_backbone"] * (1 if ".down." in name or ".up." in name else cfg["block_decay"] ** (12 - block))
        elif name.startswith("net.") and not name.startswith("net.fc"):
            lr = cfg["lr_backbone"]
        wd = 0.0 if p.ndim < 2 else cfg["weight_decay"]
        groups.setdefault((lr, wd), []).append(p)
    return [{"params": v, "lr": lr, "base": lr, "weight_decay": wd} for (lr, wd), v in groups.items()]


@torch.no_grad()
def look(net, loader, flips):
    """Scores for each picture: the whole-picture output and the mean of the five strongest map cells. Maps are averaged over the flips."""
    net.eval()
    cls, top, maps, prod, idx = [], [], [], [], []
    for x, _, _, _, i, _ in loader:
        x = x.cuda(non_blocking=True)
        c, h, p = see(net, x, flips, half=True)
        cls.append(c.cpu())
        prod.append(p.argmax(1).cpu())
        idx.append(i)
        if h is not None:
            top.append(top_cells(h).cpu())
            maps.append(h.half().cpu())
    out = {"cls": torch.cat(cls).numpy(), "product": torch.cat(prod).numpy(), "index": torch.cat(idx).numpy()}
    if maps:
        out["top"], out["maps"] = torch.cat(top).numpy(), torch.cat(maps).numpy()
    return out


def quick_numbers(cls, y):
    from sklearn.metrics import average_precision_score, roc_auc_score
    return {"auroc": roc_auc_score(y, cls), "ap": average_precision_score(y, cls)}


def rest_while_waiting():
    """Lets the processor sleep while the card works. In a laptop both share the cooling, so this makes training faster."""
    import ctypes
    try:
        cuda = ctypes.CDLL("libcuda.so.1")
        cuda.cuInit(0)
        cuda.cuDevicePrimaryCtxSetFlags_v2(0, 4)
    except (OSError, AttributeError):
        pass


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--config", required=True)
    a.add_argument("--fold", required=True)
    a.add_argument("--data", default=os.path.join(HERE, "../public/visa/train"))
    a.add_argument("--models", default=os.path.join(HERE, "../models"))
    a.add_argument("--workers", type=int, default=4)
    a.add_argument("--stop-after", type=int, default=0, help="stop after this epoch (to test the restart)")
    a = a.parse_args()
    cfg = json.load(open(a.config))
    name = os.path.splitext(os.path.basename(a.config))[0]
    out = os.path.join(HERE, "runs", name, f"fold{a.fold}")
    os.makedirs(out, exist_ok=True)
    if os.path.exists(os.path.join(out, "done.json")):
        print("already finished:", out)
        return
    rows, fold = read_rows(a.data), json.load(open(os.path.join(HERE, "folds.json")))["fold"]
    learn = [r for r in rows if a.fold == "all" or fold[r["id"]] != int(a.fold)]
    check = [] if a.fold == "all" else [r for r in rows if fold[r["id"]] == int(a.fold)]

    rest_while_waiting()
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")
    net = build(cfg, a.models).cuda()
    layout = torch.channels_last if cfg["model"] == "resnet50" else torch.contiguous_format  # faster for ResNet
    net = net.to(memory_format=layout)
    opt = torch.optim.AdamW(param_groups(net, cfg), betas=(0.9, 0.999), fused=True)
    trained = [n for n, p in net.named_parameters() if p.requires_grad]
    total, start, spent = cfg["epochs"] * cfg["steps_per_epoch"], 0, 0.0
    last = os.path.join(out, "last.pt")
    if os.path.exists(last):
        s = torch.load(last, map_location="cuda", weights_only=True)
        net.load_state_dict(s["net"], strict=False)
        opt.load_state_dict(s["opt"])
        start, spent = s["epoch"], s["seconds"]
        torch.set_rng_state(s["rng"].cpu())
        torch.cuda.set_rng_state(s["rng_card"].cpu())
        print("continues after epoch", start, flush=True)

    fast = net if cfg["model"] == "resnet50" else torch.compile(net)
    sampler = Mixed(learn, cfg)
    ds = Pictures(a.data, learn, cfg, training=True, seed=cfg["seed"])

    mlflow = tracking.start()
    run_file = os.path.join(out, "mlflow_run.txt")
    run_id = open(run_file).read() if os.path.exists(run_file) else None
    with mlflow.start_run(run_id=run_id, run_name=f"{name}-fold{a.fold}") as run:
        open(run_file, "w").write(run.info.run_id)
        if not run_id:
            mlflow.log_params({k: str(v)[:250] for k, v in cfg.items() if k != "backbone_config"} | {"fold": a.fold})
        bce, card = torch.nn.BCEWithLogitsLoss(), Card()
        for epoch in range(start, cfg["epochs"]):
            sampler.epoch = epoch
            loader = DataLoader(ds, batch_sampler=sampler, num_workers=a.workers, pin_memory=True, prefetch_factor=3)
            net.train()
            t0, seen, before = time.time(), torch.zeros(4, device="cuda"), None
            for step, (x, grid, y, prod, _, corner) in enumerate(loader):
                now = epoch * cfg["steps_per_epoch"] + step
                warm = 0.05 * total
                f = now / warm if now < warm else 0.5 * (1 + math.cos(math.pi * (now - warm) / (total - warm)))
                for g in opt.param_groups:
                    g["lr"] = g["base"] * max(f, 0.01)
                x, grid, y, prod = x.cuda(non_blocking=True, memory_format=layout), grid.cuda(non_blocking=True), y.float().cuda(), prod.cuda()
                with torch.autocast("cuda", torch.bfloat16):
                    c, h, p = fast(x, corner.cuda())
                l_cls = bce(c.float(), y * 0.98 + 0.01)
                l_prod = F.cross_entropy(p.float(), prod)
                l_map = l_top = torch.zeros((), device="cuda")
                if h is not None:
                    l_map = map_loss(h.float(), grid)
                    l_top = bce(top_cells(h.float()), y * 0.98 + 0.01)
                loss = l_cls + 0.2 * l_prod + l_map + 0.5 * l_top
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_([q for q in net.parameters() if q.requires_grad], 2.0)
                opt.step()
                seen += torch.stack([l_cls, l_map, l_top, l_prod]).detach()
                card.rest_if_hot()
                if before and time.time() - before > 60:  # the whole program was held from outside; that is not training time
                    t0 += time.time() - before
                before = time.time()
                if step in (50, 100):
                    print(f"  step {step}: {(time.time() - t0) / (step + 1):.2f} seconds a step, resting {card.rested / 60:.1f} minutes so far", flush=True)
            means = (seen / cfg["steps_per_epoch"]).tolist()
            if not all(math.isfinite(m) for m in means):
                raise SystemExit("the training diverged")
            spent += time.time() - t0
            mlflow.log_metrics(dict(zip(["loss_picture", "loss_map", "loss_top", "loss_product"], means)) | {"minutes": spent / 60, "minutes_resting": card.rested / 60}, step=epoch + 1)
            keep = {k: v for k, v in net.state_dict().items() if k in set(trained) or "running" in k or "num_batches" in k}
            torch.save({"net": keep, "opt": opt.state_dict(), "epoch": epoch + 1, "seconds": spent,
                        "rng": torch.get_rng_state(), "rng_card": torch.cuda.get_rng_state()}, last + ".tmp")
            os.replace(last + ".tmp", last)
            print(f"epoch {epoch + 1}/{cfg['epochs']} picture {means[0]:.3f} map {means[1]:.3f} top {means[2]:.3f} minutes {spent / 60:.1f} "
                  f"card GB {torch.cuda.max_memory_allocated() / 1e9:.1f}", flush=True)
            if a.stop_after and epoch + 1 >= a.stop_after:
                return
        torch.save({"cfg": cfg, "net": {k: v.half() if v.is_floating_point() else v for k, v in net.state_dict().items()}},
                   os.path.join(out, "model.pt"))
        done = {"minutes": round(spent / 60, 1), "minutes_resting": round(card.rested / 60, 1), "pictures": len(learn)}
        if check:
            ds2 = Pictures(a.data, check, cfg, training=False)
            loader = DataLoader(ds2, batch_size=16, num_workers=a.workers, pin_memory=True)
            t0 = time.time()
            y = np.array([r["label"] == "defective" for r in check])
            for tag, flips in (("", [[]]), ("_flips", [[3], [2]]))[: cfg.get("views", 2)]:
                o = look(net, loader, flips)
                assert (o["index"] == np.arange(len(check))).all()
                np.savez(os.path.join(out, f"held_out{tag}.npz"), id=np.array([r["id"] for r in check]), **{k: v for k, v in o.items() if k != "index"})
                nums = {f"{k}{tag}": v for k, v in quick_numbers(o["cls"], y).items()}
                if "top" in o:
                    nums |= {f"map_{k}{tag}": v for k, v in quick_numbers(o["top"], y).items()}
                nums[f"product_right{tag}"] = float(np.mean([PRODUCTS[p] == r["product"] for p, r in zip(o["product"], check)]))
                done |= {k: round(float(v), 5) for k, v in nums.items()}
            done["check_minutes"] = round((time.time() - t0) / 60, 1)
            mlflow.log_metrics({k: v for k, v in done.items() if isinstance(v, float)})
        json.dump(done, open(os.path.join(out, "done.json"), "w"), indent=1)
        os.remove(last)
    tracking.clean()
    print(json.dumps(done), flush=True)


if __name__ == "__main__":
    main()
