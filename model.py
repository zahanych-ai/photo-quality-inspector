"""The two networks: the inspector (DINOv2 with registers, fine-tuned) and the simple comparison (ResNet-50)."""
import offline  # noqa: F401  (must come before transformers)
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

PRODUCTS = ["candle", "capsules", "cashew", "chewinggum", "fryum", "macaroni1",
            "macaroni2", "pcb1", "pcb2", "pcb3", "pcb4", "pipe_fryum"]
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


class LoRA(nn.Module):
    """A frozen linear layer plus a small trained correction."""

    def __init__(self, base, rank=16, alpha=32):
        super().__init__()
        self.base = base
        self.down = nn.Linear(base.in_features, rank, bias=False)
        self.up = nn.Linear(rank, base.out_features, bias=False)
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up.weight)
        self.scale = alpha / rank

    def forward(self, x):
        return self.base(x) + self.scale * self.up(self.down(x))


class Inspector(nn.Module):
    """One model for all products.

    Returns three things for a batch of pictures: one score for the whole picture,
    a map of where the defect is (two cells per 14-pixel patch side), and the product.
    It also accepts a cut-out of a picture; `corner` then says where the cut-out was taken (in patches).
    """

    def __init__(self, backbone, height, width, layers=(6, 9, 12), hidden=256):
        super().__init__()
        self.backbone = backbone
        self.layers = tuple(layers)
        d = backbone.config.hidden_size
        self.skip = 1 + backbone.config.num_register_tokens
        self.patch = backbone.config.patch_size
        self.grid = (height // self.patch, width // self.patch)
        self.norms = nn.ModuleList(nn.LayerNorm(d) for _ in self.layers)
        self.mix = nn.Conv2d(d * len(self.layers), hidden, 1)
        self.up = nn.ConvTranspose2d(hidden, hidden // 2, 2, stride=2)
        self.refine = nn.Conv2d(hidden // 2, hidden // 2, 3, padding=1)
        self.map_out = nn.Conv2d(hidden // 2, 1, 1)
        self.cls = nn.Sequential(nn.LayerNorm(3 * d), nn.Linear(3 * d, hidden), nn.GELU(), nn.Dropout(0.1), nn.Linear(hidden, 1))
        self.product = nn.Linear(2 * d, len(PRODUCTS))
        nn.init.constant_(self.map_out.bias, -4.0)

    def tokens(self, x, corner=None):
        emb = self.backbone.embeddings
        n = x.shape[0]
        t = emb.patch_embeddings(x)
        pos = emb.position_embeddings
        if corner is None:
            t = t + pos[:, 1:]
        else:
            gh, gw = x.shape[-2] // self.patch, x.shape[-1] // self.patch
            rows = corner[:, :1] + torch.arange(gh, device=x.device)[None]
            cols = corner[:, 1:] + torch.arange(gw, device=x.device)[None]
            where = (rows[:, :, None] * self.grid[1] + cols[:, None, :]).flatten(1)
            t = t + pos[0, 1:][where]
        first = (emb.cls_token + pos[:, :1]).expand(n, -1, -1)
        return torch.cat([first, emb.register_tokens.expand(n, -1, -1), t], dim=1)

    def forward(self, x, corner=None):
        n, gh, gw = x.shape[0], x.shape[-2] // self.patch, x.shape[-1] // self.patch
        t, feats = self.tokens(x, corner), []
        for number, block in enumerate(self.backbone.encoder.layer, start=1):
            t = block(t)
            t = t if torch.is_tensor(t) else t[0]
            if number in self.layers:
                feats.append(self.norms[len(feats)](t))
        last = feats[-1]
        maps = torch.cat([f[:, self.skip:] for f in feats], dim=-1)
        maps = maps.transpose(1, 2).reshape(n, maps.shape[-1], gh, gw)
        m = F.gelu(self.up(F.gelu(self.mix(maps))))
        m = m + F.gelu(self.refine(m))
        heat = self.map_out(m)[:, 0]
        patches = last[:, self.skip:]
        whole = torch.cat([last[:, 0], patches.mean(1), patches.amax(1)], dim=-1)
        return self.cls(whole)[:, 0], heat, self.product(whole[:, : 2 * last.shape[-1]].detach())


class ResNetClassifier(nn.Module):
    """The simple comparison: a standard ResNet-50 with one yes/no output, no use of the masks."""

    def __init__(self, net):
        super().__init__()
        self.net = net
        self.net.fc = nn.Linear(2048, 1)
        self.product = nn.Linear(2048, len(PRODUCTS))

    def forward(self, x, corner=None):
        n = self.net
        x = n.maxpool(n.relu(n.bn1(n.conv1(x))))
        x = n.layer4(n.layer3(n.layer2(n.layer1(x))))
        v = x.mean((2, 3))
        return n.fc(v)[:, 0], None, self.product(v.detach())


def build(cfg, models_dir=None):
    """Builds the network from the settings. With models_dir the pretrained weights are loaded, without it only the shape."""
    if cfg["model"] == "resnet50":
        from torchvision.models import resnet50
        net = resnet50(weights=None)
        if models_dir:
            net.load_state_dict(torch.load(f"{models_dir}/resnet50/resnet50-11ad3fa6.pth", map_location="cpu", weights_only=True))
        return ResNetClassifier(net)
    from transformers import Dinov2WithRegistersConfig, Dinov2WithRegistersModel
    if models_dir:
        bb = Dinov2WithRegistersModel.from_pretrained(f"{models_dir}/dinov2-reg-base", attn_implementation="sdpa")
    else:
        bb = Dinov2WithRegistersModel(Dinov2WithRegistersConfig(**cfg["backbone_config"], attn_implementation="sdpa"))
    fix_position_grid(bb, cfg["height"], cfg["width"])
    net = Inspector(bb, cfg["height"], cfg["width"], cfg.get("layers", (6, 9, 12)))
    mode = cfg.get("train_blocks", 12)
    if mode == "lora":
        for p in bb.parameters():
            p.requires_grad = False
        for block in bb.encoder.layer:
            a = block.attention
            a.q_proj, a.v_proj = LoRA(a.q_proj), LoRA(a.v_proj)
    elif mode < 12:
        for p in bb.parameters():
            p.requires_grad = False
        for block in bb.encoder.layer[12 - mode:]:
            for p in block.parameters():
                p.requires_grad = True
    for name, p in bb.named_parameters():  # not used by this network
        if name.startswith("layernorm.") or name.endswith("mask_token"):
            p.requires_grad = False
    return net


def fix_position_grid(bb, height, width):
    """Resizes the position table once to the picture size used here, so that it is not computed again for each picture."""
    emb, p = bb.embeddings, bb.config.patch_size
    gh, gw = height // p, width // p
    pos = emb.position_embeddings.detach()
    n = int(round((pos.shape[1] - 1) ** 0.5))
    grid = pos[:, 1:].reshape(1, n, n, -1).permute(0, 3, 1, 2)
    grid = F.interpolate(grid.float(), size=(gh, gw), mode="bicubic", antialias=True, align_corners=False)
    new = torch.cat([pos[:, :1], grid.permute(0, 2, 3, 1).reshape(1, gh * gw, -1)], dim=1)
    emb.position_embeddings = nn.Parameter(new)


VIEWS = ([], [3], [2])  # the picture as it is, mirrored, upside down


def top_cells(heat, k=5):
    return heat.flatten(1).topk(k, dim=1).values.mean(1)


def see(net, x, views=VIEWS, half=False):
    """Looks at each picture in every view and takes the average. Returns the picture score, the map and the product scores.

    half: half precision, only for the quick check during training. It is faster, but the score of a picture then depends a little
    on the other pictures in the batch."""
    score, heat, product = 0, None, 0
    for dims in views:
        with torch.autocast("cuda", torch.bfloat16, enabled=half and x.is_cuda):
            c, h, p = net(torch.flip(x, dims) if dims else x)
        score, product = score + c.float() / len(views), product + p.float() / len(views)
        if h is not None:
            h = (torch.flip(h, [d - 1 for d in dims]) if dims else h).float() / len(views)
            heat = h if heat is None else heat + h
    return score, heat, product
