"""Small temporal network on top of frozen DINOv2 features."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from .labels import IGNORE, NUM_CLASSES, OTHER_OR_WRISTS, WRISTS


class Block(nn.Module):
    def __init__(self, d: int, dilation: int, p: float):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.conv = nn.Conv1d(d, d, 3, padding=dilation, dilation=dilation)
        self.out = nn.Linear(d, d)
        self.drop = nn.Dropout(p)

    def forward(self, x, keep):
        y = self.conv((self.norm(x) * keep).transpose(1, 2)).transpose(1, 2)
        return x + self.drop(self.out(F.gelu(y)))


class StepNet(nn.Module):
    """[B, T, 768] features at 10 fps -> step logits [B, T, 8] and rubbing logit [B, T].

    Sees 1.5 s either side of each frame. keep [B, T] is 0 on padded frames.
    """

    def __init__(self, in_dim: int = 768, d: int = 192, p: float = 0.3, dilations=(1, 2, 4, 8), skel_dim: int = 0,
                 extra: str = "skeleton"):
        super().__init__()
        self.config = dict(in_dim=in_dim, d=d, p=p, dilations=list(dilations), skel_dim=skel_dim)
        if skel_dim:
            self.config["extra"] = extra           # which extra input: "skeleton" (hand points) or "flow" (movement)
        self.inp = nn.Sequential(nn.LayerNorm(in_dim), nn.Dropout(p), nn.Linear(in_dim, d))
        # optional extra input: the last skel_dim numbers of each frame (hand skeleton or movement features)
        self.skel = nn.Sequential(nn.Linear(skel_dim, d), nn.GELU(), nn.Linear(d, d)) if skel_dim else None
        self.blocks = nn.ModuleList(Block(d, k, p) for k in dilations)
        self.norm = nn.LayerNorm(d)
        self.step = nn.Linear(d, NUM_CLASSES)
        self.active = nn.Linear(d, 1)

    def forward(self, x, keep=None):
        k = torch.ones(x.shape[:2], device=x.device) if keep is None else keep.float()
        k = k.unsqueeze(-1)
        if self.skel is not None:
            n = self.config["in_dim"]
            h = self.inp(x[..., :n]) + self.skel(x[..., n:n + self.config["skel_dim"]])
        else:
            h = self.inp(x[..., :self.config["in_dim"]])
        for b in self.blocks:
            h = b(h, k)
        h = self.norm(h)
        return self.step(h), self.active(h).squeeze(-1)


def step_loss(logits, target, class_weight, frame_weight, wrist_prior: float = 0.1, smoothing: float = 0.05):
    """Cross-entropy in which OTHER_OR_WRISTS frames accept class 0, or class 7 at a discount.

    The discount matters: without it, calling all unlabelled rubbing "wrists" would cost nothing.
    """
    logp = F.log_softmax(logits, -1)
    either = target == OTHER_OR_WRISTS
    known = (target != IGNORE) & ~either
    safe = torch.where(known, target, torch.zeros_like(target))
    nll = -(1 - smoothing) * logp.gather(-1, safe.unsqueeze(-1)).squeeze(-1) - smoothing * logp.mean(-1)
    nll_either = -torch.logaddexp(logp[..., 0], logp[..., WRISTS] + math.log(wrist_prior))
    w = class_weight[safe] * frame_weight * (known | either)
    return (w * torch.where(either, nll_either, nll)).sum() / w.sum().clamp(min=1e-6)


def active_loss(logit, target, frame_weight):
    w = (target != IGNORE).float() * frame_weight
    ce = F.binary_cross_entropy_with_logits(logit, target.clamp(min=0).float(), reduction="none")
    return (w * ce).sum() / w.sum().clamp(min=1e-6)
