"""根据论文所需按要求可视化训练结果。"""

import copy
import json
import os
import random
import sys
from datetime import datetime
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
from finetune.components.clDice import skeleton_recall_precision
from finetune.components.runtime import ensure_project_imports, load_sam_model
from finetune.eval.shared_utils import (
    build_error_map,
    compute_dice,
    compute_iou,
    denormalize_for_vis,
    forward_one_sample,
)

ensure_project_imports(PROJECT_ROOT)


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


def _dataset_name_from_file(file_name: str) -> str:
    stem = os.path.splitext(os.path.basename(str(file_name)))[0]
    if "_" not in stem:
        return "UNKNOWN"
    name = stem.split("_", 1)[0].strip()
    return name if name else "UNKNOWN"


def _aggregate_metric(values: List[float]) -> Dict[str, float]:
    if len(values) == 0:
        return {"mean": 0.0, "std": 0.0, "count": 0}
    arr = np.asarray(values, dtype=np.float32)
    return {"mean": float(arr.mean()), "std": float(arr.std()), "count": int(arr.size)}


def compare_two_models_by_dataset(
    control_sam,
    experiment_sam,
    data_config: Dict[str, Any],
    test_json_path: str,
    metrics_json_path: str,
    vis_save_dir: str,
    control_name: str = "control",
    experiment_name: str = "experiment",
    samples_per_dataset: int = 5,
    seed: int = 110,
) -> Dict[str, Any]:
    """按数据集前缀分组，对两个模型统计 Dice/clRecall 并保存随机样本可视化。"""
    image_dir_cfg = str(data_config.get("image_dir", ""))
    if not image_dir_cfg:
        raise ValueError("data.image_dir is required.")
    if not os.path.exists(test_json_path):
        raise FileNotFoundError(f"test_json_path not found: {test_json_path}")

    with open(test_json_path, "r", encoding="utf-8") as f:
        coco = json.load(f)

    image_map = {int(img["id"]): img for img in coco.get("images", []) if "id" in img}
    ann_by_image_id: Dict[int, List[Dict[str, Any]]] = {}
    for ann in coco.get("annotations", []):
        if "image_id" not in ann or "id" not in ann:
            continue
        img_id = int(ann["image_id"])
        if img_id in image_map:
            ann_by_image_id.setdefault(img_id, []).append(ann)

    split = str(data_config.get("split", "test"))
    image_root, use_split = _resolve_image_root_and_split(image_dir_cfg, split)
    dataset = SAMDataset(
        annotation_file=test_json_path,
        image_dir=image_root,
        split=use_split,
        image_size=int(data_config.get("image_size", 1024)),
        sam_model=experiment_sam,
        num_prompt_points=int(data_config.get("num_prompt_points", 10)),
    )

    records_by_dataset: Dict[str, List[Dict[str, Any]]] = {}
    for image_id, anns in ann_by_image_id.items():
        image_info = image_map[image_id]
        file_name = str(image_info.get("file_name", ""))
        dataset_name = _dataset_name_from_file(file_name)
        bucket = records_by_dataset.setdefault(dataset_name, [])
        for ann in anns:
            bucket.append(
                {
                    "image_id": image_id,
                    "annotation_id": int(ann["id"]),
                    "file_name": file_name,
                    "image_info": image_info,
                    "annotation": ann,
                }
            )

    rng = random.Random(int(seed))
    selected_keys: Dict[str, set] = {}
    for dataset_name, records in records_by_dataset.items():
        records.sort(key=lambda x: (x["file_name"].lower(), int(x["image_id"]), int(x["annotation_id"])))
        n = min(max(int(samples_per_dataset), 0), len(records))
        picks = rng.sample(records, n) if n > 0 else []
        selected_keys[dataset_name] = {(int(r["image_id"]), int(r["annotation_id"])) for r in picks}

    os.makedirs(vis_save_dir, exist_ok=True)
    metrics_dir = os.path.dirname(metrics_json_path)
    if metrics_dir:
        os.makedirs(metrics_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    control_sam = control_sam.to(device).eval()
    experiment_sam = experiment_sam.to(device).eval()

    metric_buckets: Dict[str, Dict[str, Dict[str, List[float]]]] = {}
    sampled_visualizations: List[Dict[str, Any]] = []

    for dataset_name in sorted(records_by_dataset.keys()):
        metric_buckets[dataset_name] = {
            control_name: {"dice": [], "clrecall": []},
            experiment_name: {"dice": [], "clrecall": []},
        }
        dataset_vis_dir = os.path.join(vis_save_dir, dataset_name)
        os.makedirs(dataset_vis_dir, exist_ok=True)

        for rec in records_by_dataset[dataset_name]:
            try:
                sample = dataset.load_item(rec["image_info"], rec["annotation"])
            except FileNotFoundError as exc:
                print(f"[WARN] Skip missing file for img_id={rec['image_id']} ann_id={rec['annotation_id']}: {exc}")
                continue

            gt_mask_np = sample["mask"].squeeze(0).detach().cpu().numpy().astype(np.uint8)
            pred_control = forward_one_sample(control_sam, sample, device)
            pred_experiment = forward_one_sample(experiment_sam, sample, device)

            dice_control = compute_dice(pred_control, gt_mask_np)
            dice_experiment = compute_dice(pred_experiment, gt_mask_np)

            pred_control_t = torch.from_numpy(pred_control.astype(np.float32)).to(device).unsqueeze(0).unsqueeze(0)
            pred_experiment_t = torch.from_numpy(pred_experiment.astype(np.float32)).to(device).unsqueeze(0).unsqueeze(0)
            gt_t = torch.from_numpy(gt_mask_np.astype(np.float32)).to(device).unsqueeze(0).unsqueeze(0)
            clrecall_control, _ = skeleton_recall_precision(pred_control_t, gt_t)
            clrecall_experiment, _ = skeleton_recall_precision(pred_experiment_t, gt_t)

            metric_buckets[dataset_name][control_name]["dice"].append(dice_control)
            metric_buckets[dataset_name][control_name]["clrecall"].append(float(clrecall_control[0].item()))
            metric_buckets[dataset_name][experiment_name]["dice"].append(dice_experiment)
            metric_buckets[dataset_name][experiment_name]["clrecall"].append(float(clrecall_experiment[0].item()))

            key = (int(rec["image_id"]), int(rec["annotation_id"]))
            if key in selected_keys.get(dataset_name, set()):
                error_control = build_error_map(pred_control, gt_mask_np)
                error_experiment = build_error_map(pred_experiment, gt_mask_np)
                image_vis = denormalize_for_vis(sample["image"], experiment_sam)

                fig, axes = plt.subplots(1, 4, figsize=(20, 5))
                axes[0].imshow(image_vis)
                axes[0].set_title(f"Input: {rec['file_name']}")
                axes[0].axis("off")

                axes[1].imshow(gt_mask_np, cmap="gray")
                axes[1].set_title(f"GT | img_id={rec['image_id']} ann_id={rec['annotation_id']}")
                axes[1].axis("off")

                axes[2].imshow(error_control)
                axes[2].set_title(f"{control_name} Error | Dice={dice_control:.3f}")
                axes[2].axis("off")

                axes[3].imshow(error_experiment)
                axes[3].set_title(f"{experiment_name} Error | Dice={dice_experiment:.3f}")
                axes[3].axis("off")

                legend = [
                    mpatches.Patch(color=(0, 200 / 255, 0), label="TP"),
                    mpatches.Patch(color=(200 / 255, 0, 0), label="FP"),
                    mpatches.Patch(color=(0, 0, 200 / 255), label="FN"),
                    mpatches.Patch(color="black", label="TN"),
                ]
                axes[3].legend(handles=legend, loc="best", fontsize=9)
                plt.tight_layout()

                file_stem = os.path.splitext(rec["file_name"])[0]
                safe_stem = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in file_stem)
                out_name = (
                    f"{dataset_name}_{safe_stem}_img{rec['image_id']}_ann{rec['annotation_id']}"
                    f"_{control_name}_vs_{experiment_name}.png"
                )
                out_path = os.path.join(dataset_vis_dir, out_name)
                plt.savefig(out_path, dpi=150, bbox_inches="tight")
                plt.close(fig)

                sampled_visualizations.append(
                    {
                        "dataset": dataset_name,
                        "image_id": int(rec["image_id"]),
                        "annotation_id": int(rec["annotation_id"]),
                        "file_name": rec["file_name"],
                        "path": out_path,
                    }
                )

    datasets_summary: Dict[str, Any] = {}
    for dataset_name in sorted(metric_buckets.keys()):
        control_metrics = metric_buckets[dataset_name][control_name]
        experiment_metrics = metric_buckets[dataset_name][experiment_name]
        datasets_summary[dataset_name] = {
            control_name: {
                "dice": _aggregate_metric(control_metrics["dice"]),
                "clrecall": _aggregate_metric(control_metrics["clrecall"]),
            },
            experiment_name: {
                "dice": _aggregate_metric(experiment_metrics["dice"]),
                "clrecall": _aggregate_metric(experiment_metrics["clrecall"]),
            },
        }

    result = {
        "meta": {
            "evaluated_at": datetime.now().isoformat(),
            "test_json_path": os.path.abspath(test_json_path),
            "control_model": control_name,
            "experiment_model": experiment_name,
            "samples_per_dataset": int(samples_per_dataset),
            "seed": int(seed),
        },
        "datasets": datasets_summary,
        "samples": sampled_visualizations,
    }

    with open(metrics_json_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print(f"[INFO] Dataset-wise metrics saved: {os.path.abspath(metrics_json_path)}")
    print(f"[INFO] Dataset-wise visualizations saved: {os.path.abspath(vis_save_dir)}")
    return result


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
        pred_base = forward_one_sample(base_sam, sample, device)
        pred_ft = forward_one_sample(finetuned_sam, sample, device)

        dice_base = compute_dice(pred_base, gt_mask_np)
        dice_ft = compute_dice(pred_ft, gt_mask_np)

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


def compare_ablation_four_levels(
    sam1,
    sam2,
    sam3,
    sam4,
    data_config: Dict[str, Any],
    img_list: List[str],
    save_dir: str,
    model_names: List[str] = [],
    max_samples: int = 5,
) -> int:
    """对 img_list 执行 4 个 level SAM 消融误差图并排可视化（仅 4 列误差图）。"""
    if not img_list:
        raise ValueError("img_list is required and should not be empty.")

    image_dir_cfg = str(data_config.get("image_dir", ""))
    if not image_dir_cfg:
        raise ValueError("data.image_dir is required.")

    if model_names is None:
        model_names = ["sam1", "sam2", "sam3", "sam4"]
    if len(model_names) != 4:
        raise ValueError("model_names must contain exactly 4 names.")

    records = collect_target_records(data_config, img_list)
    if len(records) == 0:
        raise ValueError("No matched (image_id, annotation_id) records found for img_list.")

    os.makedirs(save_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = [sam1.to(device).eval(), sam2.to(device).eval(), sam3.to(device).eval(), sam4.to(device).eval()]

    dataset_cache: Dict[Tuple[str, str], SAMDataset] = {}
    saved = 0

    for rec in records:
        if max_samples is not None and saved >= int(max_samples):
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
                sam_model=models[0],
                num_prompt_points=int(data_config.get("num_prompt_points", 10)),
            )

        dataset = dataset_cache[ds_key]
        try:
            sample = dataset.load_item(rec["image_info"], rec["annotation"])
        except FileNotFoundError as exc:
            print(f"[WARN] Skip missing file for img_id={rec['image_id']} ann_id={rec['annotation_id']}: {exc}")
            continue

        gt_mask_np = sample["mask"].squeeze(0).detach().cpu().numpy().astype(np.uint8)
        preds = [forward_one_sample(model, sample, device) for model in models]
        dices = [compute_dice(pred, gt_mask_np) for pred in preds]
        error_maps = [build_error_map(pred, gt_mask_np) for pred in preds]

        fig, axes = plt.subplots(1, 4, figsize=(20, 5))
        for i, ax in enumerate(axes):
            ax.imshow(error_maps[i])
            ax.set_title(f"{model_names[i]} Error | Dice={dices[i]:.3f}")
            ax.axis("off")

        legend = [
            mpatches.Patch(color=(0, 200 / 255, 0), label="TP"),
            mpatches.Patch(color=(200 / 255, 0, 0), label="FP"),
            mpatches.Patch(color=(0, 0, 200 / 255), label="FN"),
            mpatches.Patch(color="black", label="TN"),
        ]
        axes[3].legend(handles=legend, loc="best", fontsize=9)
        plt.suptitle(f"Ablation Error Maps | {rec['file_name']} | img={rec['image_id']} ann={rec['annotation_id']}", fontsize=12)
        plt.tight_layout()

        out_name = f"ablation_img{rec['image_id']}_ann{rec['annotation_id']}.png"
        plt.savefig(os.path.join(save_dir, out_name), dpi=150, bbox_inches="tight")
        plt.close(fig)
        saved += 1

    if saved == 0:
        raise ValueError("No ablation visualizations were saved. Check img_list / max_samples / paths.")

    print(f"[INFO] 4-level ablation error maps saved: {os.path.abspath(save_dir)} (total {saved})")
    return saved


def save_failure_cases_by_iou(
    finetuned_sam,
    data_config: Dict[str, Any],
    save_dir: str,
    iou_threshold: float = 0.3,
    max_cases: int = 10,
) -> int:
    """在测试集上逐样本评估，保存 IoU 低于阈值的最差样本四联图。"""
    image_dir_cfg = str(data_config.get("image_dir", ""))
    if not image_dir_cfg:
        raise ValueError("data.image_dir is required.")

    sources = [(split, path) for split, path in _resolve_annotation_sources(data_config) if str(split).lower() == "test"]
    if not sources:
        raise ValueError("No test annotation source found from data config.")

    records: List[Dict[str, Any]] = []
    for split, ann_path in sources:
        with open(ann_path, "r", encoding="utf-8") as f:
            coco = json.load(f)
        image_map = {int(img["id"]): img for img in coco.get("images", []) if "id" in img}
        for ann in coco.get("annotations", []):
            if "image_id" not in ann or "id" not in ann:
                continue
            image_id = int(ann["image_id"])
            image_info = image_map.get(image_id)
            if image_info is None:
                continue
            records.append(
                {
                    "split": str(split),
                    "annotation_path": str(ann_path),
                    "image_id": image_id,
                    "annotation_id": int(ann["id"]),
                    "image_info": image_info,
                    "annotation": ann,
                    "file_name": str(image_info.get("file_name", "")),
                }
            )
    records.sort(key=lambda x: (x["file_name"].lower(), int(x["image_id"]), int(x["annotation_id"])))
    if len(records) == 0:
        raise ValueError("No test records resolved for failure case mining.")

    os.makedirs(save_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    finetuned_sam = finetuned_sam.to(device).eval()
    dataset_cache: Dict[Tuple[str, str], SAMDataset] = {}

    worst_cases: List[Dict[str, Any]] = []
    keep_n = max(1, int(max_cases))
    threshold = float(iou_threshold)

    for rec in records:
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

        gt_mask_np = sample["mask"].squeeze(0).detach().cpu().numpy().astype(np.uint8)
        pred_mask_np = forward_one_sample(finetuned_sam, sample, device)
        iou = compute_iou(pred_mask_np, gt_mask_np)
        if iou >= threshold:
            continue

        worst_cases.append(
            {
                "iou": float(iou),
                "image_id": int(rec["image_id"]),
                "annotation_id": int(rec["annotation_id"]),
                "file_name": rec["file_name"],
                "image_vis": denormalize_for_vis(sample["image"], finetuned_sam),
                "gt": gt_mask_np,
                "pred": pred_mask_np,
            }
        )
        worst_cases.sort(key=lambda x: x["iou"])
        if len(worst_cases) > keep_n:
            worst_cases.pop()

    if len(worst_cases) == 0:
        raise ValueError(f"No failure sample found with IoU < {threshold:.3f}")

    worst_cases.sort(key=lambda x: x["iou"])
    saved = 0
    for case in worst_cases:
        error_map = build_error_map(case["pred"], case["gt"])
        fig, axes = plt.subplots(1, 4, figsize=(20, 5))
        axes[0].imshow(case["image_vis"])
        axes[0].set_title(f"Input: {case['file_name']}")
        axes[0].axis("off")

        axes[1].imshow(case["gt"], cmap="gray")
        axes[1].set_title("Ground Truth")
        axes[1].axis("off")

        axes[2].imshow(case["pred"], cmap="gray")
        axes[2].set_title(f"Prediction | IoU={case['iou']:.3f}")
        axes[2].axis("off")

        axes[3].imshow(error_map)
        axes[3].set_title("Error Map")
        axes[3].axis("off")
        legend = [
            mpatches.Patch(color=(0, 200 / 255, 0), label="TP"),
            mpatches.Patch(color=(200 / 255, 0, 0), label="FP"),
            mpatches.Patch(color=(0, 0, 200 / 255), label="FN"),
            mpatches.Patch(color="black", label="TN"),
        ]
        axes[3].legend(handles=legend, loc="best", fontsize=9)
        plt.tight_layout()

        out_name = (
            f"failure_iou{case['iou']:.3f}_img{case['image_id']}_ann{case['annotation_id']}.png"
            .replace(".", "p", 1)
        )
        plt.savefig(os.path.join(save_dir, out_name), dpi=150, bbox_inches="tight")
        plt.close(fig)
        saved += 1

    print(f"[INFO] Failure cases saved: {os.path.abspath(save_dir)} (total {saved})")
    return saved



def _vis_cfg(config: Dict[str, Any]) -> Dict[str, Any]:
    vis = config.get("visualization", {})
    return {
        "save_dir": config.get("save_dir", vis.get("save_dir", None)),
        "max_samples": config.get("max_samples", vis.get("max_samples", None)),
        "show_figure": config.get("show_figure", vis.get("show_figure", True)),
        "save_figure": config.get("save_figure", vis.get("save_figure", False)),
        "seed": vis.get("seed", 110),
        "enable_dataset_compare": vis.get("enable_dataset_compare", False),
        "test_json_path": vis.get("test_json_path", None),
        "dataset_metrics_json": vis.get("dataset_metrics_json", None),
        "dataset_vis_dir": vis.get("dataset_vis_dir", None),
        "samples_per_dataset": vis.get("samples_per_dataset", 5),
        "enable_ablation_compare": vis.get("enable_ablation_compare", False),
        "ablation_save_dir": vis.get("ablation_save_dir", None),
        "ablation_model_names": vis.get("ablation_model_names", ["sam1", "sam2", "sam3", "sam4"]),
        "ablation_max_samples": vis.get("ablation_max_samples", None),
        "ablation_checkpoints": vis.get("ablation_checkpoints", []),
        "enable_failure_cases": vis.get("enable_failure_cases", False),
        "failure_case_save_dir": vis.get("failure_case_save_dir", None),
        "failure_iou_threshold": vis.get("failure_iou_threshold", 0.3),
        "failure_max_cases": vis.get("failure_max_cases", 10),
    }


if __name__ == "__main__":
    config_path = "finetune/config/eval_config.yaml"
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    # 仅预测该列表中的图像（不会跑完整数据集）
    # img_list = ["AEL_0001.jpg", "CFD_0087.jpg", "CFD_0097.jpg", "GAPS384_0224.jpg"]
    img_list = ["GAPS384_0445.jpg", "GAPS384_0060.jpg", "GAPS384_0028.jpg", "CRACK500_0258.jpg"]
    # ["复杂场景：路面干扰、阴影干扰、低对比度、网状"]

    # 微调模型
    finetuned_sam = load_sam_model(config, strict=True, allow_pretrained_fallback=False)

    # 基础模型：pretrained_checkpoint + checkpoint=None + allow_pretrained_fallback=True
    base_config = copy.deepcopy(config)
    # base_config.setdefault("model", {})
    # base_config["model"]["checkpoint"] = "D:\\Download\\CodeSpace\\GitFiles\\sam_for_road_diseases\\finetune\\runs\\checkpoint_epoch_61.pth"
    # # base_config["model"]["use_hq_decoder"] = False
    base_sam = load_sam_model(base_config, strict=True, allow_pretrained_fallback=False)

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

    if bool(vis_cfg["enable_dataset_compare"]):
        default_save_dir = vis_cfg["save_dir"] or "finetune/eval/outputs"
        default_test_json_path = os.path.join(
            str(config.get("data", {}).get("annotation_dir", "")),
            "test.json",
        )
        test_json_path = str(vis_cfg["test_json_path"] or default_test_json_path)
        metrics_json_path = str(
            vis_cfg["dataset_metrics_json"]
            or os.path.join(default_save_dir, "dataset_compare_metrics.json")
        )
        dataset_vis_dir = str(
            vis_cfg["dataset_vis_dir"]
            or os.path.join(default_save_dir, "dataset_compare_visualizations")
        )
        compare_two_models_by_dataset(
            control_sam=base_sam,
            experiment_sam=finetuned_sam,
            data_config=config.get("data", {}),
            test_json_path=test_json_path,
            metrics_json_path=metrics_json_path,
            vis_save_dir=dataset_vis_dir,
            control_name="base_sam",
            experiment_name="finetuned_sam",
            samples_per_dataset=int(vis_cfg["samples_per_dataset"]),
            seed=int(vis_cfg["seed"]),
        )

    if bool(vis_cfg["enable_ablation_compare"]):
        ablation_ckpts = vis_cfg["ablation_checkpoints"]
        if not isinstance(ablation_ckpts, list) or len(ablation_ckpts) != 4:
            raise ValueError("visualization.ablation_checkpoints must be a list with exactly 4 checkpoint paths.")

        sam_levels = []
        for ckpt in ablation_ckpts:
            level_cfg = copy.deepcopy(config)
            level_cfg.setdefault("model", {})
            level_cfg["model"]["checkpoint"] = ckpt
            sam_levels.append(load_sam_model(level_cfg, strict=False, allow_pretrained_fallback=True))

        compare_ablation_four_levels(
            sam1=sam_levels[0],
            sam2=sam_levels[1],
            sam3=sam_levels[2],
            sam4=sam_levels[3],
            data_config=config.get("data", {}),
            img_list=img_list,
            save_dir=str(vis_cfg["ablation_save_dir"] or os.path.join(vis_cfg["save_dir"] or "finetune/eval/outputs", "ablation_error_maps")),
            model_names=list(vis_cfg["ablation_model_names"]),
            max_samples=vis_cfg["ablation_max_samples"],
        )

    if bool(vis_cfg["enable_failure_cases"]):
        failure_save_dir = str(
            vis_cfg["failure_case_save_dir"]
            or os.path.join(vis_cfg["save_dir"] or "finetune/eval/outputs", "failure_cases")
        )
        save_failure_cases_by_iou(
            finetuned_sam=finetuned_sam,
            data_config=config.get("data", {}),
            save_dir=failure_save_dir,
            iou_threshold=float(vis_cfg["failure_iou_threshold"]),
            max_cases=int(vis_cfg["failure_max_cases"]),
        )
