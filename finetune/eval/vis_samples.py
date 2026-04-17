"""根据论文所需按要求可视化训练结果。"""

import copy
import json
import os
import sys
from typing import Any, Dict, List, Tuple

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

# 确保项目根目录在 sys.path 中，方便导入项目内模块
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
sys.path.append(PROJECT_ROOT)

from finetune.Dataset import SAMDataset
from finetune.components.runtime import ensure_project_imports, load_sam_model
from finetune.components.sam_infer import sam_forward_batch

ensure_project_imports(PROJECT_ROOT)


def build_error_map(pred_mask: np.ndarray, gt_mask: np.ndarray) -> np.ndarray:
    """误差图颜色约定：绿=TP，红=FP，蓝=FN，黑=TN。"""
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
    """将 Dataset normalize 后图像反归一化到 0..1（与 test.py 一致）。"""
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


def _resolve_annotation_sources(data_config: Dict[str, Any]) -> List[Tuple[str, str]]:
    """返回 [(split, annotation_path), ...]。"""
    sources: List[Tuple[str, str]] = []
    ann_file = data_config.get("annotation_file", "")
    ann_dir = data_config.get("annotation_dir", "")
    default_split = str(data_config.get("split", "test"))

    if ann_file and os.path.exists(ann_file):
        sources.append((default_split, ann_file))

    if ann_dir and os.path.isdir(ann_dir):
        for split in ["train", "val", "test"]:
            path = os.path.join(ann_dir, f"{split}.json")
            if os.path.exists(path):
                sources.append((split, path))

    seen = set()
    out: List[Tuple[str, str]] = []
    for split, path in sources:
        key = (split, os.path.abspath(path))
        if key in seen:
            continue
        seen.add(key)
        out.append((split, path))
    return out


def collect_target_records(data_config: Dict[str, Any], img_list: List[str]) -> List[Dict[str, Any]]:
    """仅收集 img_list 对应记录，并以 image_id + annotation_id 精确绑定 annotation。"""
    targets = {name.lower() for name in img_list}
    target_stems = {os.path.splitext(name)[0].lower() for name in img_list}
    order = {name.lower(): i for i, name in enumerate(img_list)}

    records: List[Dict[str, Any]] = []
    for split, ann_path in _resolve_annotation_sources(data_config):
        with open(ann_path, "r", encoding="utf-8") as f:
            coco = json.load(f)

        image_map = {int(img["id"]): img for img in coco.get("images", []) if "id" in img}
        for ann in coco.get("annotations", []):
            if "image_id" not in ann or "id" not in ann:
                continue
            image_id = int(ann["image_id"])
            ann_id = int(ann["id"])
            image_info = image_map.get(image_id)
            if image_info is None:
                continue

            file_name = str(image_info.get("file_name", ""))
            file_name_l = file_name.lower()
            stem_l = os.path.splitext(file_name_l)[0]
            if file_name_l not in targets and stem_l not in target_stems:
                continue

            records.append(
                {
                    "split": split,
                    "annotation_path": ann_path,
                    "image_id": image_id,
                    "annotation_id": ann_id,
                    "image_info": image_info,
                    "annotation": ann,
                    "file_name": file_name,
                    "order": order.get(file_name_l, 10**9),
                }
            )

    dedup: Dict[Tuple[int, int, str, str], Dict[str, Any]] = {}
    for rec in records:
        key = (
            int(rec["image_id"]),
            int(rec["annotation_id"]),
            str(rec["split"]),
            os.path.abspath(str(rec["annotation_path"])),
        )
        dedup[key] = rec

    out = list(dedup.values())
    out.sort(key=lambda x: (x["order"], x["file_name"].lower(), int(x["annotation_id"])))
    return out


def _resolve_image_root_and_split(image_dir_cfg: str, split: str) -> Tuple[str, str]:
    """兼容 image_dir 为根目录或 split 子目录两种写法。"""
    split_dir = os.path.join(image_dir_cfg, split)
    if os.path.isdir(split_dir):
        return image_dir_cfg, split

    base_name = os.path.basename(os.path.normpath(image_dir_cfg)).lower()
    if base_name == split.lower() and os.path.isdir(image_dir_cfg):
        return os.path.dirname(image_dir_cfg), split

    return image_dir_cfg, split


def _forward_one_sample(model, sample: Dict[str, Any], device: torch.device) -> np.ndarray:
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


def compare_with_base(
    base_sam,
    finetuned_sam,
    data_config,
    img_list,
    save_dir=None,
    max_samples=None,
    show_figure=True,
    save_figure=False,
):
    """按 test.py 链路进行对比：Dataset + sam_forward_batch，并且只跑 img_list。"""
    image_dir_cfg = str(data_config.get("image_dir", ""))
    if not image_dir_cfg:
        raise ValueError("data.image_dir is required.")

    records = collect_target_records(data_config, img_list)
    if len(records) == 0:
        raise ValueError("No matched (image_id, annotation_id) records found for img_list.")

    if save_figure and save_dir is not None:
        os.makedirs(save_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_sam = base_sam.to(device).eval()
    finetuned_sam = finetuned_sam.to(device).eval()

    dataset_cache: Dict[Tuple[str, str], SAMDataset] = {}

    total = 0
    for rec in records:
        if max_samples is not None and total >= int(max_samples):
            break

        split = str(rec["split"])
        ann_path = str(rec["annotation_path"])
        image_root, use_split = _resolve_image_root_and_split(image_dir_cfg, split)
        ds_key = (os.path.abspath(ann_path), use_split)

        if ds_key not in dataset_cache:
            dataset_cache[ds_key] = SAMDataset(
                annotation_file=ann_path,
                image_dir=image_root,
                split=use_split,
                image_size=int(data_config.get("image_size", 1024)),
                sam_model=finetuned_sam,
                num_prompt_points=int(data_config.get("num_prompt_points", 10)),
            )

        dataset = dataset_cache[ds_key]
        try:
            sample = dataset.load_item(rec["image_info"], rec["annotation"])
        except FileNotFoundError as exc:
            print(f"[WARN] Skip missing file for img_id={rec['image_id']} ann_id={rec['annotation_id']}: {exc}")
            continue

        # GT 当场由同一 COCO annotation 解码并经过与 test.py 一致的 transform
        gt_mask_np = sample["mask"].squeeze(0).detach().cpu().numpy().astype(np.uint8)
        pred_base = _forward_one_sample(base_sam, sample, device)
        pred_ft = _forward_one_sample(finetuned_sam, sample, device)

        dice_base = 2 * (pred_base & gt_mask_np).sum() / (pred_base.sum() + gt_mask_np.sum() + 1e-6)
        dice_ft = 2 * (pred_ft & gt_mask_np).sum() / (pred_ft.sum() + gt_mask_np.sum() + 1e-6)

        base_error_map = build_error_map(pred_base, gt_mask_np)
        finetuned_error_map = build_error_map(pred_ft, gt_mask_np)
        image_vis = denormalize_for_vis(sample["image"], finetuned_sam)

        fig, axes = plt.subplots(1, 4, figsize=(20, 5))
        axes[0].imshow(image_vis)
        axes[0].set_title(f"Input: {rec['file_name']}")
        axes[0].axis("off")

        axes[1].imshow(gt_mask_np, cmap="gray")
        axes[1].set_title(f"GT | img_id={rec['image_id']} ann_id={rec['annotation_id']}")
        axes[1].axis("off")

        axes[2].imshow(base_error_map)
        axes[2].set_title(f"Base SAM Error Map | Dice={dice_base:.3f}")
        axes[2].axis("off")

        axes[3].imshow(finetuned_error_map)
        axes[3].set_title(f"Finetuned SAM Error Map | Dice={dice_ft:.3f}")
        axes[3].axis("off")

        legend = [
            mpatches.Patch(color=(0, 200 / 255, 0), label="TP"),
            mpatches.Patch(color=(200 / 255, 0, 0), label="FP"),
            mpatches.Patch(color=(0, 0, 200 / 255), label="FN"),
            mpatches.Patch(color="black", label="TN"),
        ]
        axes[3].legend(handles=legend, loc="lower right", fontsize=9)

        plt.tight_layout()

        if save_figure and save_dir is not None:
            out_name = f"compare_img{rec['image_id']}_ann{rec['annotation_id']}.png"
            plt.savefig(os.path.join(save_dir, out_name), dpi=150, bbox_inches="tight")

        if show_figure:
            plt.show()
        else:
            plt.close(fig)

        total += 1

    if total == 0:
        raise ValueError("No samples were visualized. Check img_list / max_samples / path settings.")



def _vis_cfg(config: Dict[str, Any]) -> Dict[str, Any]:
    vis = config.get("visualization", {})
    return {
        "save_dir": config.get("save_dir", vis.get("save_dir", None)),
        "max_samples": config.get("max_samples", vis.get("max_samples", None)),
        "show_figure": config.get("show_figure", vis.get("show_figure", True)),
        "save_figure": config.get("save_figure", vis.get("save_figure", False)),
    }


if __name__ == "__main__":
    config_path = "finetune/config/eval_config.yaml"
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    # 仅预测该列表中的图像（不会跑完整数据集）
    img_list = ["AEL_0001.jpg", "CFD_0087.jpg", "CFD_0097.jpg", "GAPS384_0224.jpg"]

    # 微调模型
    finetuned_sam = load_sam_model(config, strict=True, allow_pretrained_fallback=False)

    # 基础模型：pretrained_checkpoint + checkpoint=None + allow_pretrained_fallback=True
    base_config = copy.deepcopy(config)
    base_config.setdefault("model", {})
    base_config["model"]["checkpoint"] = None
    base_config["model"]["use_hq_decoder"] = False
    base_sam = load_sam_model(base_config, strict=False, allow_pretrained_fallback=True)

    vis_cfg = _vis_cfg(config)
    compare_with_base(
        base_sam=base_sam,
        finetuned_sam=finetuned_sam,
        data_config=config.get("data", {}),
        img_list=img_list,
        save_dir=vis_cfg["save_dir"],
        max_samples=vis_cfg["max_samples"],
        show_figure=vis_cfg["show_figure"],
        save_figure=vis_cfg["save_figure"],
    )
    