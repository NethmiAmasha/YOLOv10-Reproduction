"""YOLOv10 building blocks re-implemented for the reproduction notebook."""
import copy
import math

import torch
import torch.nn as nn

from ultralytics.nn.modules import Conv, RepVGGDW
from ultralytics.nn.modules.block import C2f, Attention
from ultralytics.nn.modules.head import Detect
from ultralytics.utils import ops


class SCDown(nn.Module):
    """Spatial-channel decoupled downsampling: 1x1 pointwise conv (channels) + strided depthwise conv (space)."""

    def __init__(self, c1, c2, k, s):
        super().__init__()
        self.cv1 = Conv(c1, c2, 1, 1)                        # pointwise
        self.cv2 = Conv(c2, c2, k=k, s=s, g=c2, act=False)   # depthwise, stride s

    def forward(self, x):
        return self.cv2(self.cv1(x))


class CIB(nn.Module):
    """Compact inverted block (depthwise convs for spatial mixing, pointwise for channel mixing)."""

    def __init__(self, c1, c2, shortcut=True, e=0.5, lk=False):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = nn.Sequential(
            Conv(c1, c1, 3, g=c1),
            Conv(c1, 2 * c_, 1),
            Conv(2 * c_, 2 * c_, 3, g=2 * c_) if not lk else RepVGGDW(2 * c_),   # lk: large-kernel 7x7 (+3x3 reparam)
            Conv(2 * c_, c2, 1),
            Conv(c2, c2, 3, g=c2),
        )
        self.add = shortcut and c1 == c2

    def forward(self, x):
        return x + self.cv1(x) if self.add else self.cv1(x)


class C2fCIB(C2f):
    """C2f with its bottlenecks replaced by CIB blocks (rank-guided block design)."""

    def __init__(self, c1, c2, n=1, shortcut=False, lk=False, g=1, e=0.5):
        super().__init__(c1, c2, n, shortcut, g, e)
        self.m = nn.ModuleList(CIB(self.c, self.c, shortcut, e=1.0, lk=lk) for _ in range(n))


class PSA(nn.Module):
    """Partial self-attention: attention + FFN applied to half of the channels only."""

    def __init__(self, c1, c2, e=0.5):
        super().__init__()
        assert c1 == c2
        self.c = int(c1 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv(2 * self.c, c1, 1)
        self.attn = Attention(self.c, attn_ratio=0.5, num_heads=self.c // 64)
        self.ffn = nn.Sequential(Conv(self.c, self.c * 2, 1), Conv(self.c * 2, self.c, 1, act=False))

    def forward(self, x):
        a, b = self.cv1(x).split((self.c, self.c), dim=1)
        b = b + self.attn(b)
        b = b + self.ffn(b)
        return self.cv2(torch.cat((a, b), 1))


class v10Detect(Detect):
    """NMS-free head: one-to-many branch (training signal) + one-to-one branch (used at inference)."""

    max_det = 300

    def __init__(self, nc=80, ch=()):
        super().__init__(nc, ch)
        c3 = max(ch[0], min(self.nc, 100))
        # lightweight classification head (depthwise + pointwise)
        self.cv3 = nn.ModuleList(
            nn.Sequential(
                nn.Sequential(Conv(x, x, 3, g=x), Conv(x, c3, 1)),
                nn.Sequential(Conv(c3, c3, 3, g=c3), Conv(c3, c3, 1)),
                nn.Conv2d(c3, self.nc, 1),
            )
            for x in ch
        )
        self.one2one_cv2 = copy.deepcopy(self.cv2)
        self.one2one_cv3 = copy.deepcopy(self.cv3)

    def forward(self, x):
        one2one = self.forward_feat([xi.detach() for xi in x], self.one2one_cv2, self.one2one_cv3)
        if not self.export:
            one2many = super().forward(x)

        if not self.training:
            one2one = self.inference(one2one)
            if not self.export:
                return {"one2many": one2many, "one2one": one2one}
            assert self.max_det != -1
            boxes, scores, labels = ops.v10postprocess(one2one.permute(0, 2, 1), self.max_det, self.nc)
            return torch.cat((boxes, scores.unsqueeze(-1), labels.unsqueeze(-1).to(boxes.dtype)), dim=-1)
        return {"one2many": one2many, "one2one": one2one}

    def bias_init(self):
        super().bias_init()
        for a, b, s in zip(self.one2one_cv2, self.one2one_cv3, self.stride):
            a[-1].bias.data[:] = 1.0                                         # box
            b[-1].bias.data[: self.nc] = math.log(5 / self.nc / (640 / s) ** 2)  # cls


def register():
    """Make the model parser and exporter use the classes above instead of the repo's."""
    from ultralytics.nn import tasks
    from ultralytics.engine import exporter

    for name, cls in {"SCDown": SCDown, "C2fCIB": C2fCIB, "PSA": PSA, "v10Detect": v10Detect}.items():
        setattr(tasks, name, cls)
    exporter.v10Detect = v10Detect
