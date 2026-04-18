"""Shared evaluation utilities to avoid duplicated logic across eval modules."""

from typing import Any, Dict, Tuple

import numpy as np
import torch

from finetune.components.sam_infer import sam_forward_batch


def build_error_map(pred_mask: np.ndarray, gt_mask: np.ndarray) -> np.ndarray:
    """Error map color convention: green=TP, red=FP, blue=FN, black=TN."""
    pred_bool = pred_mask.astype(bool)
    gt_bool = gt_mask.astype(bool)

    error_map = np.zeros((*gt_bool.shape, 3), dtype=np.uint8)
    tp_mask = np.logical_and(pred_bool, gt_bool)
    fp_mask = np.logical_and(pred_bool, ~gt_bool)
    fn_mask = np.logical_and(~pred_bool, gt_bool)

    error_map[tp_mask] = [0, 200, 0]
    error_map[fp_mask] = [200, 0, 0]
    error_map[fn_mask] = [0, 0, 200]
    return error_map


def denormalize_for_vis(img_chw: torch.Tensor, sam_model) -> np.ndarray:
    """Reverse dataset normalization and map image to [0, 1] for visualization."""
    img = img_chw.detach().float().permute(1, 2, 0).cpu().numpy()

    mean = getattr(sam_model, "pixel_mean", None)
    std = getattr(sam_model, "pixel_std", None)
    if mean is None or std is None:
        mean01 = np.array([123.675, 116.28, 103.53], dtype=np.float32) / 255.0
        std01 = np.array([58.395, 57.12, 57.375], dtype=np.float32) / 255.0
    else:
        if torch.is_tensor(mean):
            mean = mean.detach().cpu().view(-1).numpy()
        if torch.is_tensor(std):
            std = std.detach().cpu().view(-1).numpy()
        mean01 = np.asarray(mean, dtype=np.float32).reshape(3) / 255.0
        std01 = np.asarray(std, dtype=np.float32).reshape(3) / 255.0

    img01 = img * std01 + mean01
    return np.clip(img01, 0.0, 1.0)


def compute_confusion_elements(pred: np.ndarray, gt: np.ndarray) -> Tuple[float, float, float, float]:
    """Compute TP, FP, FN, TN for binary masks."""
    pred = pred.astype(bool)
    gt = gt.astype(bool)
    tp = float(np.logical_and(pred, gt).sum())
    fp = float(np.logical_and(pred, ~gt).sum())
    fn = float(np.logical_and(~pred, gt).sum())
    tn = float(np.logical_and(~pred, ~gt).sum())
    return tp, fp, fn, tn


def sam_forward(
    sam_model,
    batch: Dict[str, Any],
    device: torch.device,
    use_prompt_from_batch: bool = True,
) -> torch.Tensor:
    """Run SAM forward for a pre-batched sample dictionary."""
    images = batch["image"].to(device)

    point_coords = batch.get("point_coords", None) if use_prompt_from_batch else None
    point_labels = batch.get("point_labels", None) if use_prompt_from_batch else None
    boxes = None
    if use_prompt_from_batch:
        if "boxes" in batch:
            boxes = batch.get("boxes", None)
        elif "bbox" in batch:
            boxes = batch.get("bbox", None)

    return sam_forward_batch(
        sam_model=sam_model,
        images=images,
        point_coords=point_coords,
        point_labels=point_labels,
        boxes=boxes,
        input_size=tuple(images.shape[-2:]),
        original_size=tuple(images.shape[-2:]),
    )


def forward_one_sample(model, sample: Dict[str, Any], device: torch.device) -> np.ndarray:
    """Run SAM forward for one sample dict and return uint8 binary mask."""
    image_t = sample["image"].unsqueeze(0).to(device)
    point_coords = torch.as_tensor(sample["point_coords"], dtype=torch.float32, device=device).unsqueeze(0)
    point_labels = torch.as_tensor(sample["point_labels"], dtype=torch.int64, device=device).unsqueeze(0)
    boxes = torch.as_tensor(sample.get("boxes", sample.get("bbox")), dtype=torch.float32, device=device).reshape(1, 4)

    with torch.no_grad():
        pred = sam_forward_batch(
            sam_model=model,
            images=image_t,
            point_coords=point_coords,
            point_labels=point_labels,
            boxes=boxes,
            input_size=tuple(image_t.shape[-2:]),
            original_size=tuple(image_t.shape[-2:]),
        )
    return pred[0].detach().cpu().numpy().astype(np.uint8)


def compute_dice(pred_mask: np.ndarray, gt_mask: np.ndarray, eps: float = 1e-6) -> float:
    """Compute Dice score for two binary masks."""
    pred = pred_mask.astype(np.uint8)
    gt = gt_mask.astype(np.uint8)
    return float(2 * (pred & gt).sum() / (pred.sum() + gt.sum() + eps))


def compute_iou(pred_mask: np.ndarray, gt_mask: np.ndarray, eps: float = 1e-6) -> float:
    """Compute IoU score for two binary masks."""
    pred = pred_mask.astype(np.uint8)
    gt = gt_mask.astype(np.uint8)
    inter = float((pred & gt).sum())
    union = float((pred | gt).sum())
    return inter / (union + eps)
