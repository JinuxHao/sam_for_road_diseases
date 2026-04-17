"""SAM 推理辅助函数。

目的：
- 在不完整依赖 `SamPredictor.predict()` 的情况下，复用其关键能力：
    - prompt 坐标系变换（依赖 predictor.transform）
    - 使用 `sam.postprocess_masks()` 将 logits 映射回目标尺寸
- 提供 test 侧更快的“批量 prompt_encoder”推理路径（避免按样本循环）。

约定：
- `sam_model` 为 segment_anything 的 `Sam` 实例。
"""

from __future__ import annotations

from typing import Any, Optional, Tuple

import numpy as np
import torch


def _to_tensor(x: Any, *, device: torch.device, dtype: torch.dtype) -> Optional[torch.Tensor]:
    if x is None:
        return None
    if torch.is_tensor(x):
        return x.to(device=device, dtype=dtype)
    if isinstance(x, np.ndarray):
        return torch.from_numpy(x).to(device=device, dtype=dtype)
    return torch.as_tensor(x, device=device, dtype=dtype)


def sanitize_prompts_batch(
    *,
    point_coords: Any,
    point_labels: Any,
    boxes: Any,
    device: torch.device,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
    """将 points/labels/boxes 规整为 prompt_encoder 期望的 batch 形状。

    返回：
    - point_coords_t: (B,N,2) float32 或 None
    - point_labels_t: (B,N)   int64   或 None
    - boxes_t:        (B,4)   float32 或 None

    说明：
    - 若提供 point_coords 但缺少 labels，则自动填充为 -1（ignore）。
    """
    pc = _to_tensor(point_coords, device=device, dtype=torch.float32)
    if pc is not None:
        pc = pc.reshape(pc.shape[0], -1, 2) if pc.dim() >= 3 else pc.reshape(1, -1, 2)

    pl = _to_tensor(point_labels, device=device, dtype=torch.int64)
    if pc is not None:
        if pl is None:
            pl = torch.full((pc.shape[0], pc.shape[1]), -1, device=device, dtype=torch.int64)
        else:
            pl = pl.reshape(pl.shape[0], -1) if pl.dim() >= 2 else pl.reshape(1, -1)
            # 对齐 N
            n = min(int(pc.shape[1]), int(pl.shape[1]))
            pc = pc[:, :n, :]
            pl = pl[:, :n]
    else:
        pl = None

    bx = _to_tensor(boxes, device=device, dtype=torch.float32)
    if bx is not None:
        if bx.dim() == 1 and bx.numel() == 4:
            bx = bx.view(1, 4)
        elif bx.dim() == 2 and bx.shape[-1] == 4:
            pass
        else:
            bx = None

    return pc, pl, bx


def sam_forward_batch(
    *,
    sam_model: Any,
    images: torch.Tensor,
    point_coords: Any = None,
    point_labels: Any = None,
    boxes: Any = None,
    input_size: Optional[Tuple[int, int]] = None,
    original_size: Optional[Tuple[int, int]] = None,
) -> torch.Tensor:
    """更快的 batch 推理：一次 prompt_encoder + 一次 mask_decoder。

    返回：pred_masks (B,H,W) bool。

    注意：
    - `input_size/original_size` 是 `sam.postprocess_masks()` 的参数。
      对于训练/离线评测（已经 resize 到固定大小），通常可让它们都等于 (H,W)。
    """
    device = images.device
    B, _, H, W = images.shape
    if input_size is None:
        input_size = (H, W)
    if original_size is None:
        original_size = (H, W)

    # image encoder: (B,256,64,64)
    image_embeddings = sam_model.image_encoder(images)

    pc, pl, bx = sanitize_prompts_batch(
        point_coords=point_coords,
        point_labels=point_labels,
        boxes=boxes,
        device=device,
    )

    points = (pc, pl) if (pc is not None and pl is not None) else None

    sparse_embeddings, dense_embeddings = sam_model.prompt_encoder(
        points=points,
        boxes=bx,
        masks=None,
    )

    low_res_masks, _ = sam_model.mask_decoder(
        image_embeddings=image_embeddings,
        image_pe=sam_model.prompt_encoder.get_dense_pe(),
        sparse_prompt_embeddings=sparse_embeddings,
        dense_prompt_embeddings=dense_embeddings,
        multimask_output=False,
    )  # (B,1,256,256)

    mask_logits = low_res_masks

    # 映射回目标尺寸
    # 若已经是目标尺寸且无需做 pad-crop/resize，则直接使用，省一次插值。
    if (
        tuple(mask_logits.shape[-2:]) == tuple(original_size)
        and tuple(input_size) == tuple(original_size)
    ):
        pass
    else:
        mask_logits = sam_model.postprocess_masks(
            mask_logits,
            input_size=input_size,
            original_size=original_size,
        )  # (B,1,H,W) (通常)

    return (mask_logits.squeeze(1) > 0.0)
