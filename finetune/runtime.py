"""Shared runtime helpers for finetune train/eval entrypoints.
- 负责加载SAM模型权重（支持可选的CrackHQMaskDecoder权重和预训练权重回退）。
- 负责创建训练/验证/测试DataLoader，自动处理缺失注释文件的情况（训练时抛出错误，评测时返回None）。
- 简化train.py和eval.py中的代码，集中处理模型加载和数据加载的复杂性，同时提供清晰的错误处理和用户反馈。"""

from __future__ import annotations

import os
import sys
from typing import Any, Dict, Optional, Tuple

import torch
from torch.utils.data import DataLoader


def ensure_project_imports(current_file: str) -> str:
    """验证并设置 sys.path 以确保项目模块可导入。返回项目根目录路径。"""
    current_dir = os.path.dirname(os.path.abspath(current_file))
    project_root = os.path.dirname(current_dir)
    segment_anything_dir = os.path.join(project_root, "segment_anything")

    if project_root not in sys.path:
        sys.path.insert(0, project_root)
    if segment_anything_dir not in sys.path:
        sys.path.insert(1, segment_anything_dir)
    return project_root


def _extract_state_dict(payload: Any) -> Dict[str, Any]:
    """提取checkpoint payload中的state_dict，支持多种格式（直接state_dict或包含在字典中的state_dict）。"""
    if isinstance(payload, dict) and "model_state_dict" in payload:
        return payload["model_state_dict"]
    if isinstance(payload, dict):
        return payload
    raise ValueError("Unsupported checkpoint payload format.")


def load_sam_model(
    config: Dict[str, Any],
    *,
    strict: bool,
    allow_pretrained_fallback: bool,
) -> Any:
    """加载SAM模型权重，支持可选的CrackHQMaskDecoder权重和预训练权重回退。
    根据配置自动处理不同格式的checkpoint和解码器选项。
    """

    from segment_anything import sam_model_registry  # type: ignore
    from finetune.crack_hq_decoder import (
        get_use_hq_decoder,
        load_sam_state_dict_with_optional_hq,
        state_dict_has_hq_decoder,
        upgrade_sam_mask_decoder,
    )

    model_config = config["model"]
    model_type = model_config["model_type"]
    checkpoint_path = model_config.get("checkpoint")
    pretrained_path = model_config.get("pretrained_checkpoint")
    use_hq_decoder = get_use_hq_decoder(config, False)

    map_location = "cuda" if torch.cuda.is_available() else "cpu"

    if checkpoint_path:
        payload = torch.load(checkpoint_path, map_location=map_location)
        state_dict = _extract_state_dict(payload)
        has_hq = state_dict_has_hq_decoder(state_dict)

        sam_model = sam_model_registry[model_type](checkpoint=None)
        sam_model, load_info, dropped_hq_keys = load_sam_state_dict_with_optional_hq(
            sam_model,
            state_dict,
            use_hq_decoder=use_hq_decoder,
            strict=strict,
        )

        ckpt_kind = "HQ-decoder" if has_hq else "SAM"
        print(f"Loaded {ckpt_kind} weights from: {checkpoint_path}")
        if dropped_hq_keys:
            print(f"Ignored {dropped_hq_keys} HQ decoder keys because use_hq_decoder=False")
        if load_info.missing_keys or load_info.unexpected_keys:
            print(
                "Checkpoint load info - "
                f"missing: {len(load_info.missing_keys)}, "
                f"unexpected: {len(load_info.unexpected_keys)}"
            )
    else:
        if not allow_pretrained_fallback:
            raise ValueError("model.checkpoint is required for this entrypoint.")
        if not pretrained_path:
            raise ValueError("model.pretrained_checkpoint is required when checkpoint is not provided.")
        sam_model = sam_model_registry[model_type](checkpoint=pretrained_path)
        if use_hq_decoder:
            sam_model = upgrade_sam_mask_decoder(sam_model)
        print(f"Loaded pretrained weights from: {pretrained_path}")

    decoder_kind = "CrackHQMaskDecoder" if use_hq_decoder else "SAM MaskDecoder"
    print(f"Using {decoder_kind} (use_hq_decoder={use_hq_decoder})")
    return sam_model


def create_split_dataloader(
    config: Dict[str, Any],
    sam_model: Any,
    split: str,
    *,
    batch_size: int,
    shuffle: bool,
    drop_last: bool,
    require_annotations: bool,
) -> Optional[DataLoader]:
    """对于指定数据集split创建DataLoader，自动处理缺失注释文件的情况。
    - 如果require_annotations=True且注释文件缺失，则抛出错误（适用于训练）。
    - 如果require_annotations=False且注释文件缺失，则返回None（适用于评测）。
    - batch_size/shuffle/drop_last参数优先级"""
    from Dataset import SAMDataset

    data_config = config["data"]
    ann_path = data_config["annotations"].get(split)
    if not ann_path or not os.path.exists(ann_path):
        if require_annotations:
            raise FileNotFoundError(f"Missing annotations for split='{split}': {ann_path}")
        return None

    dataset = SAMDataset(
        annotation_file=ann_path,
        image_dir=data_config["image_dir"],
        split=split,
        image_size=data_config["image_size"],
        sam_model=sam_model,
    )

    return DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=bool(shuffle),
        num_workers=int(data_config["num_workers"]),
        pin_memory=True,
        drop_last=bool(drop_last),
    )


def create_standard_dataloaders(config: Dict[str, Any], sam_model: Any) -> Tuple[DataLoader, Optional[DataLoader], Optional[DataLoader]]:
    """创建标准的训练/验证/测试DataLoader，自动处理注释文件缺失的情况。
    - train_loader: 注释文件缺失时抛出错误（必需）。
    - val_loader/test_loader: 注释文件缺失时返回None（可选）。
    """
    train_loader = create_split_dataloader(
        config,
        sam_model,
        "train",
        batch_size=int(config["data"]["batch_size"]),
        shuffle=True,
        drop_last=True,
        require_annotations=True,
    )
    if train_loader is None:
        raise ValueError("train_loader should never be None when require_annotations=True")

    val_loader = create_split_dataloader(
        config,
        sam_model,
        "val",
        batch_size=1,
        shuffle=False,
        drop_last=False,
        require_annotations=False,
    )
    test_loader = create_split_dataloader(
        config,
        sam_model,
        "test",
        batch_size=1,
        shuffle=False,
        drop_last=False,
        require_annotations=False,
    )

    val_size = len(val_loader) if val_loader else 0
    test_size = len(test_loader) if test_loader else 0
    print(f"Train: {len(train_loader)} images")
    print(f"Val: {val_size} images")
    print(f"Test: {test_size} images")

    return train_loader, val_loader, test_loader
