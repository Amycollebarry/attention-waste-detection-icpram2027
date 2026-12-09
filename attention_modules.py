"""
attention_modules.py -- CBAM and CoT attention for YOLOv8s (Ultralytics 8.4.x).

Integration principle:
  1. YOLOv8s is built and its COCO-pretrained weights are loaded EXACTLY as for the
     vanilla model (same number of transferred tensors).
  2. Selected existing blocks are then WRAPPED, at the same index, in `AttnWrap`:
         y = B(x) + gamma * A(B(x)),   gamma initialized to 0
     B = original pretrained block (C2f), A = attention module (CBAM or CoT).
     At initialization the network therefore computes exactly the same function as the
     pretrained YOLOv8s; the attention branch only contributes what it learns (ReZero /
     LayerScale principle). Layer indices do not change, so neither the graph (Concat,
     Detect) nor the weight transfer is affected.

Variants (YOLOv8s, Ultralytics layer indices; A-D are the placement labels of the paper):
  - cbam          : CBAM on the backbone C2f outputs -> layers 4 (P3, 128 ch), 6 (P4, 256 ch), 8 (P5, 512 ch)
  - cot           : CoT on the neck C2f outputs, just before the Detect head -> layers 15 (P3), 18 (P4), 21 (P5)
  - cbam_cot      : both of the above
  - cot_bb        : (A) CoT on the backbone C2f outputs, layers 4, 6, 8 (same points as CBAM)
  - cot_p5        : (B) a single CoT on the SPPF output, layer 9 (like the C2PSA block of YOLO11)
  - cbam_neck     : (C) CBAM in the neck, on the backbone features just before they are fused:
                    lateral inputs of Concat 11 (from layer 6, P4) and Concat 14 (from layer 4, P3),
                    and the SPPF output (layer 9, P5, before the first Upsample/Concat). The internal
                    path of the backbone is unchanged (unlike `cbam`, which wraps layers 4/6/8).
  - cbam_neck_cot : (D) cbam_neck + CoT at layers 15/18/21, i.e. the DSYOLO-Trash configuration
                    (Ma et al., 2024: CBAM in the neck, CoTNet just before the detection outputs),
                    transposed to YOLOv8s.

Usage:
    from attention_modules import make_trainer
    YOLO('yolov8s.pt').train(trainer=make_trainer('cbam'), data=..., ...)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics.models.yolo.detect import DetectionTrainer

CBAM_LAYERS = (4, 6, 8)    # backbone, P3/P4/P5
COT_LAYERS = (15, 18, 21)  # neck, inputs of the Detect head

COT_BB_LAYERS = CBAM_LAYERS  # placement A: CoT at the same points as CBAM (backbone P3-P5)
COT_P5_LAYERS = (9,)         # placement B: a single CoT after SPPF (P5, 20x20 at 640 px)

# DSYOLO-Trash placement of CBAM: backbone features before their fusion in the neck
CBAM_NECK_P5 = (9,)                   # SPPF output (P5)
CBAM_NECK_LATERAL = {11: 6, 14: 4}    # neck Concat -> backbone layer whose lateral input is refined

VARIANTS = {
    "cbam": {"cbam": CBAM_LAYERS, "cot": ()},
    "cot": {"cbam": (), "cot": COT_LAYERS},            # CoT in the neck, before Detect
    "cbam_cot": {"cbam": CBAM_LAYERS, "cot": COT_LAYERS},
    "cot_bb": {"cbam": (), "cot": COT_BB_LAYERS},      # A: CoT in the backbone (layers 4, 6, 8)
    "cot_p5": {"cbam": (), "cot": COT_P5_LAYERS},      # B: CoT after SPPF (layer 9)
    # DSYOLO-Trash placements (C and D)
    "cbam_neck": {"cbam": CBAM_NECK_P5, "cot": (), "cbam_lat": CBAM_NECK_LATERAL},
    "cbam_neck_cot": {"cbam": CBAM_NECK_P5, "cot": COT_LAYERS, "cbam_lat": CBAM_NECK_LATERAL},
}


# ----------------------------------------------------------------------------
# CBAM -- Woo et al., ECCV 2018 (original version: average + max pooling, shared MLP
# with reduction r, 7x7 spatial attention on [mean, max] along the channels).
# Note: the CBAM of Ultralytics is not used, because it omits max pooling and the reduction.
# ----------------------------------------------------------------------------
class ChannelAttentionCBAM(nn.Module):
    def __init__(self, c, r=16):
        super().__init__()
        h = max(c // r, 8)
        self.mlp = nn.Sequential(nn.Conv2d(c, h, 1, bias=False), nn.ReLU(inplace=True), nn.Conv2d(h, c, 1, bias=False))

    def forward(self, x):
        a = self.mlp(F.adaptive_avg_pool2d(x, 1)) + self.mlp(F.adaptive_max_pool2d(x, 1))
        return x * torch.sigmoid(a)


class SpatialAttentionCBAM(nn.Module):
    def __init__(self, k=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, k, padding=k // 2, bias=False)

    def forward(self, x):
        s = torch.cat([x.mean(1, keepdim=True), x.amax(1, keepdim=True)], 1)
        return x * torch.sigmoid(self.conv(s))


class CBAMBlock(nn.Module):
    """F' = Mc(F) * F ; F'' = Ms(F') * F'  (Woo et al., 2018)."""

    def __init__(self, c, r=16, k=7):
        super().__init__()
        self.ca = ChannelAttentionCBAM(c, r)
        self.sa = SpatialAttentionCBAM(k)

    def forward(self, x):
        return self.sa(self.ca(x))


# ----------------------------------------------------------------------------
# CoT -- Contextual Transformer block, Li et al., IEEE TPAMI 2023.
#   K1 = static context (grouped k x k convolution on the keys)
#   A  = attention computed from [K1, Q] by two 1x1 convolutions
#   K2 = dynamic context = local k x k aggregation of the values V, weighted by A
#   output = selective fusion (SE / split-attention style) of K1 and K2, as in the official code.
# Implementation choices: local aggregation with F.unfold instead of the CUDA kernel of the
# official implementation, and A normalized with a softmax over the k x k neighbourhood
# (numerical stability). The weights are shared across groups of `share` channels, as in
# the original.
# ----------------------------------------------------------------------------
class CoTBlock(nn.Module):
    def __init__(self, c, k=3, share=8, factor=4):
        super().__init__()
        assert c % share == 0, "the number of channels must be divisible by `share`"
        self.k, self.share = k, share
        g = 4 if c % 4 == 0 else 1
        self.key_embed = nn.Sequential(
            nn.Conv2d(c, c, k, padding=k // 2, groups=g, bias=False), nn.BatchNorm2d(c), nn.ReLU(inplace=True)
        )
        self.value_embed = nn.Sequential(nn.Conv2d(c, c, 1, bias=False), nn.BatchNorm2d(c))
        mid = max(2 * c // factor, 32)
        self.attention_embed = nn.Sequential(
            nn.Conv2d(2 * c, mid, 1, bias=False), nn.BatchNorm2d(mid), nn.ReLU(inplace=True),
            nn.Conv2d(mid, (c // share) * k * k, 1),
        )
        self.bn = nn.BatchNorm2d(c)
        attn_c = max(c // 4, 32)
        self.se = nn.Sequential(
            nn.Conv2d(c, attn_c, 1), nn.BatchNorm2d(attn_c), nn.ReLU(inplace=True), nn.Conv2d(attn_c, 2 * c, 1)
        )

    def forward(self, x):
        b, c, h, w = x.shape
        k1 = self.key_embed(x)                                   # static context
        v = self.value_embed(x)
        a = self.attention_embed(torch.cat([k1, x], 1))          # (b, c/share * k*k, h, w)
        a = a.view(b, c // self.share, 1, self.k * self.k, h, w).softmax(3)
        v = F.unfold(v, self.k, padding=self.k // 2)             # (b, c*k*k, h*w)
        v = v.view(b, c // self.share, self.share, self.k * self.k, h, w)
        k2 = (a * v).sum(3).reshape(b, c, h, w)                  # dynamic context
        k2 = F.silu(self.bn(k2))
        # selective fusion of K1 and K2
        y = torch.stack([k1, k2], 2)                             # (b, c, 2, h, w)
        gap = y.sum(2).mean((2, 3), keepdim=True)                # (b, c, 1, 1)
        att = self.se(gap).view(b, c, 2, 1, 1).softmax(2)
        return (y * att).sum(2)


# ----------------------------------------------------------------------------
# Zero-initialized residual wrapper
# ----------------------------------------------------------------------------
class AttnWrap(nn.Module):
    """y = B(x) + gamma * A(B(x)), with gamma = 0 at initialization."""

    def __init__(self, block, attn):
        super().__init__()
        self.block, self.attn = block, attn
        self.gamma = nn.Parameter(torch.zeros(1))
        # attributes used by DetectionModel._predict_once and by the Ultralytics profiler
        for k in ("f", "i", "type", "np"):
            if hasattr(block, k):
                setattr(self, k, getattr(block, k))
        self.type = f"AttnWrap[{type(attn).__name__}]({getattr(block, 'type', type(block).__name__)})"
        self.np = sum(p.numel() for p in self.parameters())

    def forward(self, x):
        y = self.block(x)
        return y + self.gamma * self.attn(y)


class LateralAttnWrap(AttnWrap):
    """For a neck Concat: refines only the input coming from the backbone (position `pos`) before the fusion,
       x_pos <- x_pos + gamma * A(x_pos) with gamma = 0 at initialization, then applies the original Concat."""

    def __init__(self, block, attn, pos):
        super().__init__(block, attn)
        self.pos = pos
        self.type = f"LateralAttnWrap[{type(attn).__name__}]({getattr(block, 'type', type(block).__name__)})"

    def forward(self, x):
        x = list(x)
        x[self.pos] = x[self.pos] + self.gamma * self.attn(x[self.pos])
        return self.block(x)


def _out_channels(block):
    return block.cv2.conv.out_channels  # C2f and SPPF: the output convolution is cv2


def add_attention(det_model, variant):
    """Wraps, in place, the layers of `det_model` (a DetectionModel) according to `variant`."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant: {variant} (expected one of {list(VARIANTS)})")
    cfg = VARIANTS[variant]
    layers = det_model.model
    for idx in cfg["cbam"]:
        layers[idx] = AttnWrap(layers[idx], CBAMBlock(_out_channels(layers[idx])))
    for idx, src in cfg.get("cbam_lat", {}).items():
        blk = layers[idx]
        pos = list(blk.f).index(src)  # position, in the Concat, of the input coming from the backbone
        layers[idx] = LateralAttnWrap(blk, CBAMBlock(_out_channels(layers[src])), pos)
    for idx in cfg["cot"]:
        blk = layers[idx]
        inner = blk.block if isinstance(blk, AttnWrap) else blk
        layers[idx] = AttnWrap(blk, CoTBlock(_out_channels(inner)))
    det_model.attention_variant = variant
    return det_model


def gammas(det_model):
    """Learned gamma of each wrapped layer (how much attention the trained model actually uses)."""
    out = {}
    for i, m in enumerate(det_model.model):
        while isinstance(m, AttnWrap):
            out[f"{i}:{type(m.attn).__name__}"] = round(float(m.gamma.detach().float().cpu()), 4)
            m = m.block
    return out


def make_trainer(variant):
    """Returns a DetectionTrainer subclass that adds the attention AFTER the COCO weights are loaded."""

    class AttnTrainer(DetectionTrainer):
        def get_model(self, cfg=None, weights=None, verbose=True):
            model = super().get_model(cfg=cfg, weights=weights, verbose=verbose)
            add_attention(model, variant)
            return model

    AttnTrainer.__name__ = f"AttnTrainer_{variant}"
    return AttnTrainer
