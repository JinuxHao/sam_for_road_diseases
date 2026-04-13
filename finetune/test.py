import os
import sys
import json
import numpy as np
import torch
from torch.utils.data import DataLoader
import cv2
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path
import tqdm
from typing import Dict, List, Optional, Tuple, Union
from dataclasses import dataclass, field, asdict
from datetime import datetime

# 将项目根目录添加到路径
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)  # sam_for_road_diseases 目录
sys.path.insert(0, project_root) # 添加项目根目录到系统路径
# 将segment_anything 目录添加到系统路径
segment_anything_dir = os.path.join(project_root, 'segment_anything')
sys.path.insert(1, segment_anything_dir)

from segment_anything import sam_model_registry # type: ignore
from Dataset import SAMDataset
from clDice import skeleton_recall_precision  # 导入 clDice 指标计算函数
from finetune.sam_infer import sam_forward_batch
from crack_hq_decoder import (
    get_use_hq_decoder,
    load_sam_state_dict_with_optional_hq,
    state_dict_has_hq_decoder,
    upgrade_sam_mask_decoder,
)



# ─────────────────────────────────────────────────────────────────────────────
# 数据结构定义
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class SampleMetrics:
    """单张图像的评估指标"""
    image_id: str
    iou: float = 0.0
    dice: float = 0.0
    clrecall: float = 0.0
    clprecission: float = 0.0
    precision: float = 0.0 # TP / (TP + FP)
    recall: float = 0.0 # TP / (TP + FN)
    f1: float = 0.0 # 2 * (Precision * Recall) / (Precision + Recall)
    specificity: float = 0.0 # TN / (TN + FP)
    accuracy: float = 0.0 # (TP + TN) / Total


@dataclass
class EvaluationReport:
    """完整评估报告"""
    model_name: str
    dataset_name: str
    evaluated_at: str
    total_images: int
    # 各指标均值与标准差
    mean_iou: float = 0.0
    std_iou: float = 0.0
    mean_dice: float = 0.0
    std_dice: float = 0.0
    mean_clrecall: float = 0.0
    std_clrecall: float = 0.0
    mean_clprecision: float = 0.0
    std_clprecision: float = 0.0
    mean_precision: float = 0.0
    std_precision: float = 0.0
    mean_recall: float = 0.0
    std_recall: float = 0.0
    mean_f1: float = 0.0
    std_f1: float = 0.0
    mean_specificity: float = 0.0
    std_specificity: float = 0.0
    mean_accuracy: float = 0.0
    std_accuracy: float = 0.0
    per_sample: List[Dict] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return asdict(self)


# ─────────────────────────────────────────────────────────────────────────────
# 指标计算工具函数
# ─────────────────────────────────────────────────────────────────────────────

def _compute_confusion_elements(pred: np.ndarray, gt: np.ndarray) -> Tuple[float, float, float, float]:
    """
    计算混淆矩阵的四个基本元素
    Args:
        pred: 二值预测掩码 (H, W)，值为 0/1
        gt:   二值真值掩码 (H, W)，值为 0/1
    Returns:
        (TP, FP, FN, TN)
    """
    pred = pred.astype(bool)
    gt = gt.astype(bool)
    tp = float(np.logical_and(pred, gt).sum())
    fp = float(np.logical_and(pred, ~gt).sum())
    fn = float(np.logical_and(~pred, gt).sum())
    tn = float(np.logical_and(~pred, ~gt).sum())
    return tp, fp, fn, tn


def compute_all_metrics(pred: np.ndarray, gt: np.ndarray, 
                        image_id: str = "") -> SampleMetrics:
    """一次性计算所有指标，返回 SampleMetrics"""

    tp, fp, fn, tn = _compute_confusion_elements(pred, gt)
    total = tp + fp + fn + tn + 1e-7
    eps = 1e-7

    return SampleMetrics(
        image_id=image_id,
        iou=tp / (tp + fp + fn + eps),
        dice=2 * tp / (2 * tp + fp + fn + eps),
        precision=tp / (tp + fp + eps),
        recall=tp / (tp + fn + eps),
        f1=2 * tp / (2 * tp + fp + fn + eps), # 等同于 Dice
        specificity=tn / (tn + fp + eps),
        accuracy=(tp + tn) / total,
    )


# ─────────────────────────────────────────────────────────────────────────────
# SAM 前向推理辅助函数
# ─────────────────────────────────────────────────────────────────────────────

def sam_forward(
    sam_model,
    batch: Dict,
    device: torch.device,
    use_prompt_from_batch: bool = True,
) -> torch.Tensor:
    """
    对一个 batch 执行 SAM 前向推理，返回二值掩码张量。

    支持 batch 中包含以下字段（与本仓库 SAMDataset 输出兼容）：
        - image:        (B, 3, H, W) 图像张量（已按 SAM 均值方差 normalize）
        - mask:         (B, 1, H, W) 真值掩码（用于计算指标，不参与推理）
        - point_coords: (B, N, 2)   点坐标（可选）
        - point_labels: (B, N)      点标签（可选）
        - boxes/bbox:   (B, 4)      边界框 XYXY（可选；兼容两种 key）

    Returns:
        pred_masks: (B, H, W) 二值预测掩码，dtype=torch.bool
    """
    images = batch["image"].to(device)  # (B,3,H,W)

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
        # 评测在 resize 后空间进行，保持输出与 gt 同尺寸
        input_size=tuple(images.shape[-2:]),
        original_size=tuple(images.shape[-2:]),
    )


def denormalize_for_vis(img_chw: torch.Tensor, sam_model) -> np.ndarray:
    """将 Dataset 输出的 normalize 后图像反归一化到 0..1，便于可视化。

    约定：Dataset 使用与 SAM preprocess 等价的 normalize：
        (img/255 - mean01) / std01
    所以反归一化为：
        img01 = img_norm * std01 + mean01
    """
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


# ─────────────────────────────────────────────────────────────────────────────
# 可视化工具
# ─────────────────────────────────────────────────────────────────────────────

def visualize_sample(image: np.ndarray, pred_mask: np.ndarray, gt_mask: np.ndarray,
                     metrics: SampleMetrics, save_path: str,):
    """
    生成四格对比图：原图 | GT | 预测 | 误差图
    误差图颜色约定：绿=TP，红=FP，蓝=FN，黑=TN
    """
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))

    # 原图
    axes[0].imshow(image)
    axes[0].set_title("Input Image", fontsize=12, fontweight="bold")

    # Ground Truth
    axes[1].imshow(image)
    axes[1].imshow(gt_mask, alpha=0.5, cmap="Greens")
    axes[1].set_title("Ground Truth", fontsize=12, fontweight="bold")

    # 预测掩码
    axes[2].imshow(image)
    axes[2].imshow(pred_mask, alpha=0.5, cmap="Reds")
    axes[2].set_title(
        f"Prediction\nIoU={metrics.iou:.3f}  Dice={metrics.dice:.3f}",
        fontsize=12, fontweight="bold"
    )

    # 误差分析图
    error_map = np.zeros((*gt_mask.shape, 3), dtype=np.uint8)
    tp_mask = np.logical_and(pred_mask, gt_mask)
    fp_mask = np.logical_and(pred_mask, ~gt_mask.astype(bool))
    fn_mask = np.logical_and(~pred_mask.astype(bool), gt_mask)

    error_map[tp_mask] = [0, 200, 0]       # 绿：TP
    error_map[fp_mask] = [200, 0, 0]       # 红：FP
    error_map[fn_mask] = [0, 0, 200]       # 蓝：FN

    axes[3].imshow(error_map)
    legend = [
        mpatches.Patch(color=(0, 200/255, 0), label="TP"),
        mpatches.Patch(color=(200/255, 0, 0), label="FP"),
        mpatches.Patch(color=(0, 0, 200/255), label="FN"),
        mpatches.Patch(color="black", label="TN"),
    ]
    axes[3].legend(handles=legend, loc="lower right", fontsize=9)
    axes[3].set_title(
        f"Error Map\nPrec={metrics.precision:.3f}  Rec={metrics.recall:.3f}",
        fontsize=12, fontweight="bold"
    )

    for ax in axes:
        ax.axis("off")

    plt.suptitle(f"Image ID: {metrics.image_id}", fontsize=13, y=1.01)
    plt.tight_layout()
    plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def plot_metrics_distribution(all_metrics: List[SampleMetrics], save_path: str,
                               model_name: str,):
    """绘制各指标的分布直方图"""

    metric_names = ["iou", "dice", "precision", "recall", 
                    "f1", "specificity", "accuracy", "clrecall"]
    values = {m: [getattr(s, m) for s in all_metrics] for m in metric_names}

    fig, axes = plt.subplots(2, 4, figsize=(20, 8))
    axes = axes.flatten()

    cmap = plt.get_cmap("Set2") # 使用 Set2 色盘，确保颜色区分度高且美观
    colors = [cmap(i) for i in np.linspace(0, 1, len(metric_names))]
    for i, (name, vals) in enumerate(values.items()):
        ax = axes[i]
        ax.hist(vals, bins=20, color=colors[i % len(colors)], edgecolor="white", alpha=0.85)
        ax.axvline(np.mean(vals), color="red", linestyle="--", linewidth=1.5,
                   label=f"Mean={np.mean(vals):.3f}")
        title = "clRecall" if name == "clrecall" else name.upper().replace("_", " ")
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Score")
        ax.set_ylabel("Count")
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.3)

    plt.suptitle(f"Metric Distributions — {model_name}", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def _plot_comparison_radar(
    reports: List[EvaluationReport],
    save_path: str,
):
    """
    雷达图：多模型性能对比
    （至少传入 2 个 report 时才有对比意义，也支持单模型）
    """
    metric_labels = ["IoU", "Dice", "Precision", "Recall",
                     "Specificity", "Accuracy"]
    num_metrics = len(metric_labels)

    angles = np.linspace(0, 2 * np.pi, num_metrics, endpoint=False).tolist()
    angles += angles[:1]    # 闭合

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw={"polar": True})
    cmap = plt.get_cmap("tab10")
    colors = [cmap(x) for x in np.linspace(0, 1, 10)]

    for i, report in enumerate(reports):
        values = [
            report.mean_iou, report.mean_dice, report.mean_precision,
            report.mean_recall, report.mean_specificity, report.mean_accuracy,
        ]
        values += values[:1]
        ax.plot(angles, values, "o-", linewidth=2,
                color=colors[i % len(colors)], label=report.model_name)
        ax.fill(angles, values, alpha=0.12, color=colors[i % len(colors)])

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(metric_labels, fontsize=11)
    ax.set_ylim(0, 1)
    ax.set_title("Model Comparison Radar", fontsize=14, fontweight="bold", pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1), fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
# 核心评估函数
# ─────────────────────────────────────────────────────────────────────────────

def evaluate(
    sam_model,
    test_loader,
    device: Union[str, torch.device],
    model_name: str = "SAM",
    dataset_name: str = "test_dataset",
    output_dir: Union[str, Path] = "eval_results",
    save_vis_num: int = 10,
    save_report: bool = True,
    use_prompt_from_batch: bool = True,
    verbose: bool = True,
    ) -> EvaluationReport:
    """
    评估微调后的 SAM 模型，计算分割指标并生成报告。

    Args:
        sam_model:             加载了权重的 SAM 模型
        test_loader:           测试集 DataLoader，每个 batch 为包含以下键的字典:
                                   - "images":       (B, 3, H, W) float32 张量
                                   - "masks":        (B, 1, H, W) 二值真值掩码
                                   - "image_ids":    List[str]（可选，用于日志）
                                   - "point_coords": (B, N, 2)（可选）
                                   - "point_labels": (B, N)（可选）
                                   - "boxes":        (B, 4)（可选）
        device:                推理设备，如 "cuda" 或 "cpu"
        model_name:            模型标识名（写入报告、图表标题）
        dataset_name:          数据集名称
        output_dir:            评估结果输出目录
        save_vis_num:          保存可视化对比图的样本数量（-1 = 全部保存）
        save_report:           是否将报告保存为 JSON 文件
        use_prompt_from_batch: 是否使用 batch 中的 prompt 信息（点/框）
        verbose:               是否打印逐图进度

    Returns:
        EvaluationReport: 包含所有均值指标和逐样本指标的完整报告
    """
    device = torch.device(device)
    sam_model = sam_model.to(device)
    sam_model.eval()

    # 创建输出目录
    output_path = Path(output_dir) / model_name
    vis_dir = output_path / "visualizations"
    vis_dir.mkdir(parents=True, exist_ok=True)

    all_metrics: List[SampleMetrics] = []
    vis_count = 0
    global_idx = 0

    print(f"\n{'='*60}")
    print(f"  开始评估: {model_name}")
    print(f"  数据集:   {dataset_name}")
    print(f"  设备:     {device}")
    print(f"{'='*60}\n")

    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm.tqdm(test_loader, desc=f"Evaluating [{model_name}]")):
            # ── 前向推理 ──
            pred_masks = sam_forward(
                sam_model, batch, device, 
                use_prompt_from_batch
            )   # (B, H, W) bool tensor
            pred_masks = pred_masks.to(device)

            gt_masks = batch["mask"].to(device)    # (B, 1, H, W) 或 (B, H, W)
            if gt_masks.ndim == 4:
                gt_masks = gt_masks.squeeze(1)      # → (B, H, W)
            gt_masks = gt_masks.bool() # 确保为 bool 类型

            # ── clDice：按 batch 在 GPU 一次性算完（避免逐图 CPU 计算） ──
            pred01 = pred_masks.float().unsqueeze(1)  # (B,1,H,W)
            gt01 = gt_masks.float().unsqueeze(1)      # (B,1,H,W)
            clrecall, clprecision = skeleton_recall_precision(pred01, gt01) 

            image_ids = batch.get("image_id", [f"img_{global_idx + i}" for i in range(pred_masks.shape[0])])

            # ── 逐样本计算指标 ──
            for i in range(pred_masks.shape[0]):
                pred_np = pred_masks[i].cpu().numpy().astype(np.uint8)
                gt_np = gt_masks[i].cpu().numpy().astype(np.uint8)
                image_id = image_ids[i] if i < len(image_ids) else f"img_{global_idx}"

                metrics = compute_all_metrics(pred_np, gt_np, image_id=str(image_id))
                metrics.clrecall = float(clrecall[i].item())
                all_metrics.append(metrics)

                if verbose:
                    tqdm.tqdm.write(
                        f"  {str(image_id):<30} | "
                        f"IoU={metrics.iou:.4f}  "
                        f"Dice={metrics.dice:.4f}  "
                        f"Prec={metrics.precision:.4f}  "
                        f"Rec={metrics.recall:.4f}"
                    )

                # ── 保存可视化 ──
                should_save = (save_vis_num == -1) or (vis_count < save_vis_num)
                if should_save and "image" in batch:
                    img_tensor = batch["image"][i]   # (3, H, W)
                    img_np = denormalize_for_vis(img_tensor, sam_model)

                    visualize_sample(
                        image=img_np,
                        pred_mask=pred_np,
                        gt_mask=gt_np,
                        metrics=metrics,
                        save_path=str(vis_dir / f"{image_id}_vis.png"),
                    )
                    vis_count += 1

                global_idx += 1

    # ─────────────────────────────────────────────────────────────────────────
    # 汇总统计
    # ─────────────────────────────────────────────────────────────────────────
    def _mean_std(attr: str) -> Tuple[float, float]:
        vals = [getattr(m, attr) for m in all_metrics]
        return float(np.mean(vals)), float(np.std(vals))

    report = EvaluationReport(
        model_name=model_name,
        dataset_name=dataset_name,
        evaluated_at=datetime.now().isoformat(),
        total_images=len(all_metrics),
        per_sample=[asdict(m) for m in all_metrics],
    )

    for attr, (mean_field, std_field) in {
        "iou":          ("mean_iou",          "std_iou"),
        "dice":         ("mean_dice",         "std_dice"),
        "clrecall":       ("mean_clrecall",       "std_clrecall"),
        "precision":    ("mean_precision",    "std_precision"),
        "recall":       ("mean_recall",       "std_recall"),
        "f1":           ("mean_f1",           "std_f1"),
        "specificity":  ("mean_specificity",  "std_specificity"),
        "accuracy":     ("mean_accuracy",     "std_accuracy"),
    }.items():
        mean, std = _mean_std(attr)
        setattr(report, mean_field, mean)
        setattr(report, std_field, std)

    # ─────────────────────────────────────────────────────────────────────────
    # 打印汇总表格
    # ─────────────────────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  评估结果汇总 — {model_name}")
    print(f"{'='*60}")
    rows = [
        ("IoU",          report.mean_iou,          report.std_iou),
        ("Dice",         report.mean_dice,         report.std_dice),
        ("clRecall",       report.mean_clrecall,       report.std_clrecall),
        ("Recall",       report.mean_recall,       report.std_recall),
        ("F1",           report.mean_f1,           report.std_f1),
        ("Specificity",  report.mean_specificity,  report.std_specificity),
        ("Accuracy",     report.mean_accuracy,     report.std_accuracy),
    ]
    print(f"  {'Metric':<18} {'Mean':>8}  {'Std':>8}")
    print(f"  {'-'*36}")
    for name, mean, std in rows:
        print(f"  {name:<18} {mean:>8.4f}  {std:>8.4f}")
    print(f"{'='*60}\n")

    # ─────────────────────────────────────────────────────────────────────────
    # 保存结果文件
    # ─────────────────────────────────────────────────────────────────────────
    if save_report:
        # JSON 报告
        report_path = output_path / "report.json"
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report.to_dict(), f, ensure_ascii=False, indent=2)
        print(f"[INFO] 报告已保存: {report_path.resolve()}")

        # 分布图
        dist_path = output_path / "metrics_distribution.png"
        plot_metrics_distribution(all_metrics, str(dist_path), model_name)
        print(f"[INFO] 分布图已保存: {dist_path.resolve()}")

    return report


# ─────────────────────────────────────────────────────────────────────────────
# 多模型对比接口
# ─────────────────────────────────────────────────────────────────────────────
def compare_models(
    models: Dict[str, object],
    test_loader,
    device: Union[str, torch.device],
    output_dir: str = "eval_results",
    **evaluate_kwargs,
) -> Dict[str, EvaluationReport]:
    """
    对多个模型统一评估并生成雷达对比图。

    Args:
        models:          {model_name: sam_model} 字典
        test_loader:     共享同一个测试集
        device:          推理设备
        output_dir:      输出根目录
        **evaluate_kwargs: 传递给 evaluate() 的其他参数

    Returns:
        {model_name: EvaluationReport} 字典

    Usage:
        reports = compare_models(
            models={
                "SAM-Base":     sam_base,
                "SAM-FineTune": sam_finetuned,
            },
            test_loader=test_loader,
            device="cuda",
            output_dir="eval_results",
        )
    """
    reports: Dict[str, EvaluationReport] = {}

    for model_name, model in models.items():
        report = evaluate(
            sam_model=model,
            test_loader=test_loader,
            device=device,
            model_name=model_name,
            output_dir=output_dir,
            **evaluate_kwargs,
        )
        reports[model_name] = report

    # ── 雷达图对比 ──
    radar_path = Path(output_dir) / "model_comparison_radar.png"
    _plot_comparison_radar(list(reports.values()), str(radar_path))
    print(f"\n[INFO] 雷达对比图已保存: {radar_path.resolve()}")

    # ── 打印对比表格 ──
    metrics_to_show = [
        ("mean_iou",          "IoU"),
        ("mean_dice",         "Dice"),
        ("mean_precision",    "Precision"),
        ("mean_recall",       "Recall"),
    ]
    col_w = 14
    header = f"  {'Metric':<18}" + "".join(f"{n:>{col_w}}" for n in reports.keys())
    print(f"\n{'='*60}")
    print("  多模型对比")
    print(f"{'='*60}")
    print(header)
    print(f"  {'-'*(18 + col_w * len(reports))}")
    for attr, label in metrics_to_show:
        row = f"  {label:<18}"
        for report in reports.values():
            row += f"{getattr(report, attr):>{col_w}.4f}"
        print(row)
    print(f"{'='*60}\n")

    return reports


# ────────────────────────────────────────────────────────────────────────────
# 模型加载与数据准备
# ────────────────────────────────────────────────────────────────────────────
def load_model(config):
    """加载 SAM 模型（支持 Trainer 保存的 checkpoint payload）。"""
    model_config = config['model']
    checkpoint_path = model_config.get('checkpoint', None)
    pretrained_path = model_config.get(
        'pretrained_checkpoint',
        'sam_for_road_diseases/finetune/vit_model/sam_vit_b_01ec64.pth',
    )
    map_location = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    model_type = model_config['model_type']
    use_hq_decoder = get_use_hq_decoder(config, False)

    sam_model = sam_model_registry[model_type](checkpoint=pretrained_path)

    if checkpoint_path:
        checkpoint = torch.load(checkpoint_path, map_location=map_location)
        state_dict = checkpoint['model_state_dict'] if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint else checkpoint
        has_hq = state_dict_has_hq_decoder(state_dict)
        sam_model, load_info, dropped_hq_keys = load_sam_state_dict_with_optional_hq(
            sam_model,
            state_dict,
            use_hq_decoder=use_hq_decoder,
            strict=False,
        )
        ckpt_kind = 'HQ-decoder' if has_hq else 'SAM'
        print(f"Loaded fine-tuned {ckpt_kind} weights from {checkpoint_path}")
        if dropped_hq_keys:
            print(f"Ignored {dropped_hq_keys} HQ decoder keys because use_hq_decoder=False")
    else:
        if use_hq_decoder:
            sam_model = upgrade_sam_mask_decoder(sam_model)
        print(f"Loaded pretrained weights from {pretrained_path}")
    print(f"Using {'CrackHQMaskDecoder' if use_hq_decoder else 'SAM MaskDecoder'} (use_hq_decoder={use_hq_decoder})")
    return sam_model


def create_dataloader(config, sam_model):
    """创建测试数据加载器"""
    data_config = config['data']

    test_dataset = SAMDataset(
            annotation_file=data_config['annotations']['test'],
            image_dir=data_config['image_dir'],
            split='test',
            image_size=data_config['image_size'],
            sam_model=sam_model
        )
        
    test_loader = DataLoader(
        test_dataset,
        batch_size= 4, # 根据显存调整
        shuffle=True, # 测试时的顺序，如果想固定顺序可以改为 False
        num_workers=data_config['num_workers'],
        pin_memory=True # 根据系统和显卡情况调整，通常在使用 CUDA 时设置为 True 可以加速数据传输
    )

    return test_loader


if __name__ == "__main__":
    # 多个模型放置的文件夹
    pth_dir = "sam_for_road_diseases/finetune/runs/checkpoints"
    if not os.path.exists(pth_dir):
        pth_dir = "sam_for_road_diseases/finetune/runs"
    pth_files = [f for f in os.listdir(pth_dir) if f.endswith('.pth')]

    device = "cuda" if torch.cuda.is_available() else "cpu"

    config = {
        "data": {
            "annotations": {
                "test": "/root/workspace/dataset_with_prompt/annotations/test.json"
            },
            "image_dir": "/root/workspace/dataset_with_prompt/images",
            "image_size": 1024,
            "num_workers": 2
        },
        "model": {
            "pretrained_checkpoint": "sam_for_road_diseases/finetune/vit_model/sam_vit_b_01ec64.pth",
            "checkpoint": None,
            "model_type": "vit_b",
        }
    }


    # 加载初始模型（用于 Dataset 读取 pixel_mean/std）
    sam_model = load_model(config)

    # 创建数据加载器
    test_loader = create_dataloader(config, sam_model)

    for pth_file in pth_files:
        print(f"\n[INFO] Evaluating model from checkpoint: {pth_file}")
        # 加载模型
        config = {
            "data": {
                "annotations": {
                    "test": "/root/workspace/dataset_with_prompt/annotations/test.json"
                },
                "image_dir": "/root/workspace/dataset_with_prompt/images",
                "image_size": 1024,
                "num_workers": 2
            },
            "model": {
                "pretrained_checkpoint": "sam_for_road_diseases/finetune/vit_model/sam_vit_b_01ec64.pth",
                "checkpoint": pth_dir + "/" + pth_file,
                "model_type": "vit_b",
            }
        }
        sam_model = load_model(config)

        # ── 单模型评估 ──
        report = evaluate(
            sam_model=sam_model,
            test_loader=test_loader,
            device=device,
            model_name=pth_file.replace('.pth', ''),
            dataset_name="crack_test",
            output_dir="pths/test_res",
            save_vis_num=20, # 每个模型保存的可视化结果数
        )

    # ── 多模型对比 ──
    # reports = compare_models(
    #     models={
    #         "SAM-Base":     sam_base,
    #         "SAM-FineTune": finetuned_sam,
    #     },
    #     test_loader=test_loader,
    #     device=device,
    #     output_dir="eval_results",
    #     save_vis_num=10,
    # )
