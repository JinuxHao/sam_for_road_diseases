"""Loss helpers for SAM fine-tuning."""

from __future__ import annotations

import torch
from torch.nn import functional as F

from finetune.components.clDice import clDice_loss


def dice_loss(logits: torch.Tensor, target: torch.Tensor, smooth: float = 1e-7) -> torch.Tensor:
    pred = torch.sigmoid(logits)
    pred_flat = pred.view(-1)
    target_flat = target.view(-1)
    intersection = (pred_flat * target_flat).sum()
    union = pred_flat.sum() + target_flat.sum()
    dice = (2.0 * intersection + smooth) / (union + smooth)
    return 1.0 - dice


def iou_loss(logits: torch.Tensor, target: torch.Tensor, smooth: float = 1e-7) -> torch.Tensor:
    pred = torch.sigmoid(logits)
    intersection = (pred * target).sum()
    union = pred.sum() + target.sum() - intersection
    iou = (intersection + smooth) / (union + smooth)
    return 1.0 - iou


def focal_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    alpha: float = 0.7,
    gamma: float = 2.0,
    smooth: float = 1e-7,
) -> torch.Tensor:
    pred_prob = torch.sigmoid(logits)
    pt = pred_prob * target + (1 - pred_prob) * (1 - target)
    focal_weight = alpha * target + (1 - alpha) * (1 - target)
    loss = -focal_weight * (1 - pt) ** gamma * torch.log(pt + smooth)
    return loss.mean()


def tversky_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    *,
    alpha: float = 0.75,
    beta: float = 0.25,
    smooth: float = 1e-7,
) -> torch.Tensor:
    pred = torch.sigmoid(logits)
    pred_flat = pred.view(-1)
    target_flat = target.view(-1)

    tp = (pred_flat * target_flat).sum()
    fp = (pred_flat * (1 - target_flat)).sum()
    fn = ((1 - pred_flat) * target_flat).sum()
    tversky = (tp + smooth) / (tp + alpha * fp + beta * fn + smooth)
    return 1.0 - tversky


def composite_seg_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return (
        0.3 * focal_loss(logits, target)
        + 0.3 * dice_loss(logits, target)
        + 0.2 * clDice_loss(logits, target)
        + 0.2 * tversky_loss(logits, target)
    )


def bce_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return F.binary_cross_entropy_with_logits(logits, target)
