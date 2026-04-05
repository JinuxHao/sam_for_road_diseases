import os
import sys
import json
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import cv2
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path
import tqdm
from typing import Dict, List, Optional, Tuple, Union
from dataclasses import dataclass, field, asdict
from datetime import datetime
from collections import defaultdict

# 将项目根目录添加到路径
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)  # sam_for_road_diseases 目录
sys.path.insert(0, project_root) # 添加项目根目录到系统路径
# 将segment_anything 目录添加到系统路径
segment_anything_dir = os.path.join(project_root, 'segment_anything')
sys.path.insert(1, segment_anything_dir)

from segment_anything import sam_model_registry, SamPredictor # type: ignore
from Dataset import SAMDataset
from ReifineHead import RefineHead



# ─────────────────────────────────────────────────────────────────────────────
# 数据结构定义
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class SampleMetrics:
    """单张图像的评估指标"""
    image_id: str
    iou: float = 0.0
    dice: float = 0.0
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


def compute_iou(pred: np.ndarray, gt: np.ndarray, eps: float = 1e-7) -> float:
    """交并比 IoU = TP / (TP + FP + FN)"""
    tp, fp, fn, _ = _compute_confusion_elements(pred, gt)
    return tp / (tp + fp + fn + eps)


def compute_dice(pred: np.ndarray, gt: np.ndarray, eps: float = 1e-7) -> float:
    """Dice 系数 = 2TP / (2TP + FP + FN)"""
    tp, fp, fn, _ = _compute_confusion_elements(pred, gt)
    return 2 * tp / (2 * tp + fp + fn + eps)


def compute_precision(pred: np.ndarray, gt: np.ndarray, eps: float = 1e-7) -> float:
    """精确率 = TP / (TP + FP)"""
    tp, fp, _, _ = _compute_confusion_elements(pred, gt)
    return tp / (tp + fp + eps)


def compute_recall(pred: np.ndarray, gt: np.ndarray, eps: float = 1e-7) -> float:
    """召回率 = TP / (TP + FN)"""
    tp, _, fn, _ = _compute_confusion_elements(pred, gt)
    return tp / (tp + fn + eps)


def compute_specificity(pred: np.ndarray, gt: np.ndarray, eps: float = 1e-7) -> float:
    """特异性 = TN / (TN + FP)"""
    _, fp, _, tn = _compute_confusion_elements(pred, gt)
    return tn / (tn + fp + eps)


def compute_accuracy(pred: np.ndarray, gt: np.ndarray, eps: float = 1e-7) -> float:
    """像素准确率 = (TP + TN) / Total"""
    tp, fp, fn, tn = _compute_confusion_elements(pred, gt)
    return (tp + tn) / (tp + fp + fn + tn + eps)


def compute_hausdorff_distance(pred: np.ndarray, gt: np.ndarray) -> float:
    """
    计算 95% Hausdorff 距离（对边界敏感，常用于医学分割评估）
    若预测或真值全为空掩码，返回 0.0
    """
    pred_bool = pred.astype(bool)
    gt_bool = gt.astype(bool)

    if not pred_bool.any() or not gt_bool.any():
        return 0.0

    # 提取边界点坐标
    pred_pts = np.argwhere(pred_bool)
    gt_pts = np.argwhere(gt_bool)

    # 计算双向最小距离（向量化，避免 O(N²) 循环）
    # pred → gt
    diff_p2g = pred_pts[:, None, :] - gt_pts[None, :, :]   # (P, G, 2)
    dist_p2g = np.sqrt((diff_p2g ** 2).sum(axis=-1)).min(axis=1)   # (P,)

    # gt → pred
    diff_g2p = gt_pts[:, None, :] - pred_pts[None, :, :]   # (G, P, 2)
    dist_g2p = np.sqrt((diff_g2p ** 2).sum(axis=-1)).min(axis=1)   # (G,)

    hd95 = max(np.percentile(dist_p2g, 95), np.percentile(dist_g2p, 95))
    return float(hd95)


def compute_boundary_iou(
    pred: np.ndarray, gt: np.ndarray, dilation_ratio: float = 0.02
) -> float:
    """
    边界 IoU：仅在掩码边界附近区域计算 IoU，对细小目标（如裂缝）更敏感。
    Args:
        dilation_ratio: 膨胀半径占图像对角线的比例
    """
    h, w = pred.shape
    diag = np.sqrt(h ** 2 + w ** 2)
    radius = max(1, int(diag * dilation_ratio))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)

    def get_boundary(mask: np.ndarray) -> np.ndarray:
        m = mask.astype(np.uint8)
        dilated = cv2.dilate(m, kernel)
        eroded = cv2.erode(m, kernel)
        return (dilated - eroded).astype(bool)

    pred_boundary = get_boundary(pred)
    gt_boundary = get_boundary(gt)

    intersection = np.logical_and(pred_boundary, gt_boundary).sum()
    union = np.logical_or(pred_boundary, gt_boundary).sum()
    return float(intersection / (union + 1e-7))


def compute_all_metrics(
    pred: np.ndarray, gt: np.ndarray, image_id: str = ""
) -> SampleMetrics:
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
        f1=2 * tp / (2 * tp + fp + fn + eps),          # 等同于 Dice
        specificity=tn / (tn + fp + eps),
        accuracy=(tp + tn) / total,
    )


# ─────────────────────────────────────────────────────────────────────────────
# SAM 前向推理辅助函数
# ─────────────────────────────────────────────────────────────────────────────

def _sam_forward(
    sam_model,
    batch: Dict,
    device: torch.device,
    use_prompt_from_batch: bool = True,
    refine_head: Optional[torch.nn.Module] = None,
) -> torch.Tensor:
    """
    对一个 batch 执行 SAM 前向推理，返回二值掩码张量。

    支持 batch 中包含以下字段（与 DatasetAnnotationBuilder 输出兼容）：
        - images:        (B, 3, H, W) 图像张量
        - point_coords:  (B, N, 2)   点坐标（可选）
        - point_labels:  (B, N)      点标签（可选）
        - boxes:         (B, 4)      边界框（可选）
        - masks:         (B, 1, H, W) 真值掩码（用于监督，不参与推理）

    Returns:
        pred_masks: (B, H, W) 二值预测掩码，dtype=torch.bool
    """
    images = batch["image"].to(device)                     # (B, 3, H, W)
    B, _, H, W = images.shape

    # ── 图像编码 ──
    image_embeddings = sam_model.image_encoder(images)      # (B, 256, 64, 64)

    # ── 准备 prompt ──
    sparse_embeddings_list, dense_embeddings_list = [], []
    for b in range(B):
        points = labels = boxes = None

        if use_prompt_from_batch:
            if "point_coords" in batch and batch["point_coords"] is not None:
                pts = batch["point_coords"][b].to(device)    # (N, 2)
                lbs = batch["point_labels"][b].to(device)    # (N,)
                points = (pts.unsqueeze(0), lbs.unsqueeze(0))   # SAM 期望带 batch 维

            if "boxes" in batch and batch["boxes"] is not None:
                boxes = batch["boxes"][b].to(device).unsqueeze(0)   # (1, 4)

        sparse_emb, dense_emb = sam_model.prompt_encoder(
            points=points,
            boxes=boxes,
            masks=None,
        )
        sparse_embeddings_list.append(sparse_emb)
        dense_embeddings_list.append(dense_emb)

    sparse_embeddings = torch.cat(sparse_embeddings_list, dim=0)
    dense_embeddings = torch.cat(dense_embeddings_list, dim=0)

    # ── 掩码解码 ──
    low_res_masks, _ = sam_model.mask_decoder(
        image_embeddings=image_embeddings,
        image_pe=sam_model.prompt_encoder.get_dense_pe(),
        sparse_prompt_embeddings=sparse_embeddings,
        dense_prompt_embeddings=dense_embeddings,
        multimask_output=False,
    )  # low_res_masks: (B, 1, 256, 256)

    # ── 上采样到原图尺寸并二值化 ──
    pred_masks = None
    if refine_head is not None:
        pred_masks = refine_head(low_res_masks,image_embeddings)
    else:
        pred_masks = sam_model.postprocess_masks(
            low_res_masks, 
            input_size=(H, W),
            original_size=(H, W)
        ) # (B, 1, H, W)
    pred_masks = (pred_masks.squeeze(1) > 0.0)   # (B, H, W)，sigmoid 阈值 = 0.5

    return pred_masks


# ─────────────────────────────────────────────────────────────────────────────
# 可视化工具
# ─────────────────────────────────────────────────────────────────────────────

def _visualize_sample(
    image: np.ndarray,
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    metrics: SampleMetrics,
    save_path: str,
    ):
    """
    生成四格对比图：原图 | GT | 预测 | 误差图
    误差图颜色约定：绿=TP，红=FP，蓝=FN，黑=TN
    """
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))

    # ── 原图 ──
    axes[0].imshow(image)
    axes[0].set_title("Input Image", fontsize=12, fontweight="bold")

    # ── Ground Truth ──
    axes[1].imshow(image)
    axes[1].imshow(gt_mask, alpha=0.5, cmap="Greens")
    axes[1].set_title("Ground Truth", fontsize=12, fontweight="bold")

    # ── 预测掩码 ──
    axes[2].imshow(image)
    axes[2].imshow(pred_mask, alpha=0.5, cmap="Reds")
    axes[2].set_title(
        f"Prediction\nIoU={metrics.iou:.3f}  Dice={metrics.dice:.3f}",
        fontsize=12, fontweight="bold"
    )

    # ── 误差分析图 ──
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


def _plot_metrics_distribution(
    all_metrics: List[SampleMetrics],
    save_path: str,
    model_name: str,
):
    """绘制各指标的分布直方图"""
    metric_names = ["iou", "dice", "precision", "recall", "f1",
                    "specificity", "accuracy"]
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
        ax.set_title(name.upper().replace("_", " "), fontweight="bold")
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
    refine_head_dict: Optional[Dict] = None,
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

    # 依情况加载 refine head 权重（如果提供）
    refine_head = None
    if refine_head_dict is not None:
        refine_head = RefineHead()
        refine_head.load_state_dict(refine_head_dict)
        refine_head = refine_head.to(device)

    print(f"\n{'='*60}")
    print(f"  开始评估: {model_name}")
    print(f"  数据集:   {dataset_name}")
    print(f"  设备:     {device}")
    print(f"{'='*60}\n")

    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm.tqdm(test_loader, desc=f"Evaluating [{model_name}]")):
            # ── 前向推理 ──
            pred_masks = _sam_forward(
                sam_model, batch, device, 
                use_prompt_from_batch, refine_head=refine_head
            )   # (B, H, W) bool tensor

            gt_masks = batch["mask"].to(device)    # (B, 1, H, W) 或 (B, H, W)
            if gt_masks.ndim == 4:
                gt_masks = gt_masks.squeeze(1)      # → (B, H, W)
            gt_masks = gt_masks.bool() # 确保为 bool 类型

            image_ids = batch.get("image_id", [f"img_{global_idx + i}" for i in range(pred_masks.shape[0])])

            # ── 逐样本计算指标 ──
            for i in range(pred_masks.shape[0]):
                pred_np = pred_masks[i].cpu().numpy().astype(np.uint8)
                gt_np = gt_masks[i].cpu().numpy().astype(np.uint8)
                image_id = image_ids[i] if i < len(image_ids) else f"img_{global_idx}"

                metrics = compute_all_metrics(pred_np, gt_np, image_id=str(image_id))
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
                    img_np = img_tensor.permute(1, 2, 0).cpu().numpy()
                    # 反归一化（假设 ImageNet 归一化，可按需修改）
                    mean = np.array([0.485, 0.456, 0.406])
                    std = np.array([0.229, 0.224, 0.225])
                    img_np = np.clip(img_np * std + mean, 0, 1)

                    _visualize_sample(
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
        ("Precision",    report.mean_precision,    report.std_precision),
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
        _plot_metrics_distribution(all_metrics, str(dist_path), model_name)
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
        ("mean_boundary_iou", "Boundary IoU"),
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

def load_model(config):
    """加载SAM模型"""
    model_config = config['model']
    checkpoint_path = model_config['checkpoint']
    checkpoint = torch.load(checkpoint_path)
    model_type = model_config['model_type']
    refine_head_dict = None
        
    # 加载模型
    basic_path = "pths/sam_vit_b_01ec64.pth" # 基础模型权重路径
    sam_model = sam_model_registry[model_type](basic_path) # 先加载基本模型
    
    if isinstance(checkpoint, dict) and 'model_state_dict' not in checkpoint:
        sam_model.load_state_dict(checkpoint)
    else:
        sam_model.load_state_dict(checkpoint['model_state_dict'], strict=False)
        refine_head_dict = checkpoint['refine_head_state_dict'] if 'refine_head_state_dict' in checkpoint else None
        

    print(f"Loaded SAM {model_type} from {checkpoint_path}")

    return sam_model, refine_head_dict


def create_dataloader(config,sam_model):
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
        shuffle=False, # 测试时不需要打乱
        num_workers=data_config['num_workers'],
        pin_memory=True
    )

    return test_loader


if __name__ == "__main__":
    # 多个模型放置的文件夹
    pth_dir = "pths"
    pth_files = [f for f in os.listdir(pth_dir) if f.endswith('.pth')]

    device = "cuda" if torch.cuda.is_available() else "cpu"

    test_list = []

    config = {
        "data": {
            "annotations": {
                "test": "dataset_with_prompt/annotations/test.json"
            },
            "image_dir": "dataset_with_prompt/images",
            "image_size": 1024,
            "num_workers": 2
        },
        "model": {
            "checkpoint": "pths/sam_vit_b_01ec64.pth",
            "model_type": "vit_b"
        }
    }


    # 加载初始模型
    sam_model = load_model(config)

    # 创建数据加载器
    test_loader = create_dataloader(config, sam_model)

    for pth_file in pth_files:
        print(f"\n[INFO] Evaluating model from checkpoint: {pth_file}")
        # 加载模型
        config = {
            "data": {
                "annotations": {
                    "test": "dataset_with_prompt/annotations/test.json"
                },
                "image_dir": "dataset_with_prompt/images",
                "image_size": 1024,
                "num_workers": 2
            },
            "model": {
                "checkpoint": "pths/" + pth_file,
                "model_type": "vit_b"
            }
        }
        sam_model , refine_head_dict = load_model(config)

        # ── 单模型评估 ──
        report = evaluate(
            sam_model=sam_model,
            test_loader=test_loader,
            device=device,
            refine_head_dict=refine_head_dict,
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
