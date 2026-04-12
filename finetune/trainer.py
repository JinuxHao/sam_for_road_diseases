"""训练器类，用于微调 SAM 模型。

目标：
- 训练/验证/测试流程一致（同一套前向+插值+损失+指标）
- 记录 hard/soft 前景 Dice
- checkpoint 保存/恢复健壮（支持旧格式权重）
- prompt 输入对齐 SAM prompt_encoder：points=[B,K,2], labels=[B,K], boxes=[B,4](XYXY)
"""
import json
import os
from datetime import datetime
from typing import Any, Dict, Optional, Tuple, Protocol, Iterable
import numpy as np
import torch
import torch.optim as optim
from torch.utils.tensorboard.writer import SummaryWriter
from tqdm import tqdm
from torch.nn import functional as F
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__))) # 添加当前目录到系统
from clDice import clDice_loss


# 静态检查模块
class _PromptEncoderLike(Protocol):
    #  让静态类型检查知道该模块可迭代参数
    def parameters(self) -> Iterable[torch.nn.Parameter]: ...

    def __call__(
        self,
        *,
        points: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        boxes: Optional[torch.Tensor] = None,
        masks: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]: ...

    def get_dense_pe(self) -> torch.Tensor: ...

class _MaskDecoderLike(Protocol):
    #  让静态类型检查知道该模块可迭代参数
    def parameters(self) -> Iterable[torch.nn.Parameter]: ...

    def __call__(
        self,
        *,
        image_embeddings: torch.Tensor,
        image_pe: torch.Tensor,
        sparse_prompt_embeddings: torch.Tensor,
        dense_prompt_embeddings: torch.Tensor,
        multimask_output: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor]: ...

class _SAMLikeModel(Protocol):
    """用于类型检查：声明本 Trainer 训练所需的 SAM 最小接口。"""
    image_encoder: torch.nn.Module
    prompt_encoder: _PromptEncoderLike
    mask_decoder: _MaskDecoderLike

    def to(self, *args: Any, **kwargs: Any) -> Any: ...

    def train(self, mode: bool = True) -> Any: ...

    def eval(self) -> Any: ...

    def state_dict(self) -> Dict[str, Any]: ...

    def load_state_dict(self, state_dict: Dict[str, Any], strict: bool = True) -> Any: ...

    def parameters(self) -> Iterable[torch.nn.Parameter]: ...

    def named_parameters(self) -> Iterable[Tuple[str, torch.nn.Parameter]]: ...


# 训练器类
class SAMTrainer:
    def __init__(self, sam_model, config: Dict[str, Any]):
        """初始化训练器。

        Args:
            sam_model: SAM 模型（需包含 image_encoder / prompt_encoder / mask_decoder）
            config: 训练配置字典（从 yaml 读入后的 dict）
        """
        self.model: _SAMLikeModel = sam_model
        self.config = config

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)

        # 冻结/解冻（训练 prompt_encoder + mask_decoder；image_encoder 按配置冻结）
        self.freeze_parameters()

        # 目录
        os.makedirs(self.config['train']['checkpoint_dir'], exist_ok=True)
        os.makedirs(self.config['train']['log_dir'], exist_ok=True)

        # 状态
        self.current_epoch = 0
        self.best_loss = float('inf')
        self.best_dice = 0.0

        # 评估间隔
        self.eval_interval = int(self.config['train']['eval_interval'])

        # 优化器/调度器（需要在 freeze_parameters 后）
        self.setup_optimizer()

        # TensorBoard
        log_dir = os.path.join(
            self.config['train']['log_dir'],
            datetime.now().strftime('%Y%m%d_%H%M%S'),
        )
        self.writer = SummaryWriter(log_dir)

    # -------------------------
    # Setup：冻结参数、优化器、调度器 
    # -------------------------
    def freeze_parameters(self) -> None:
        """根据配置冻结参数。

        约束：
        - image_encoder: 默认冻结（按 config 允许解冻，但本任务目标是冻结）
        - prompt_encoder: 一般保持冻结（按 config 可控）
        - mask_decoder: 训练
        """
        freeze_config = self.config['model']['freeze'] # 从配置中读取冻结设置

        # 先冻结 SAM 所有参数
        for _, param in self.model.named_parameters():
            param.requires_grad = False

        # image_encoder / prompt_encoder / mask_decoder 按配置决定
        if freeze_config['image_encoder'] is False:
            for param in self.model.image_encoder.parameters():
                param.requires_grad = True
            print('Training image encoder')

        if freeze_config['prompt_encoder'] is False:
            for param in self.model.prompt_encoder.parameters():
                param.requires_grad = True
            print('Training prompt encoder')

        if freeze_config['mask_decoder'] is False:
            for param in self.model.mask_decoder.parameters():
                param.requires_grad = True
            print('Training mask decoder')

    def setup_optimizer(self) -> None:
        """设置优化器和学习率调度器。"""
        optimizer_config = self.config['optimizer']

        opt_type = optimizer_config['type'] 
        lr = float(optimizer_config['learning_rate'])
        betas = tuple(optimizer_config['betas'])
        weight_decay = float(optimizer_config['weight_decay'])

        params = [p for p in self.model.parameters() if p.requires_grad] # 只优化需要训练的参数（SAM模型中）

        if opt_type == 'AdamW':
            self.optimizer = optim.AdamW(params, lr=lr, betas=betas, weight_decay=weight_decay)
        else:
            raise ValueError(f"Unsupported optimizer type: {opt_type}")

        # 学习率调度器
        scheduler_config = self.config['scheduler']
        sch_type = scheduler_config['type']

        if sch_type == 'cosine':
            self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=int(self.config['train']['epochs']),
                eta_min=float(scheduler_config['min_lr']),
                last_epoch=int(scheduler_config['last_epoch']),
            )
        else:
            raise ValueError(f"Unsupported scheduler type: {sch_type}")

    # -------------------------
    # Main loop
    # -------------------------
    def train(self, train_loader, val_loader=None) :
        self.model.train()

        num_epochs = int(self.config['train']['epochs'])

        for epoch in range(self.current_epoch, num_epochs):
            self.current_epoch = epoch

            print(f"\n{'=' * 50}")
            print(f"Epoch {epoch + 1}/{num_epochs}")
            print(f"{'=' * 50}")

            # 训练一个epoch，返回平均损失
            train_loss = self.train_epoch(train_loader)

            val_loss = 0.0
            val_iou = 0.0
            val_metrics = None
            if val_loader and (epoch + 1) % self.eval_interval == 0:
                val_metrics = self.validate(val_loader)
                val_loss = val_metrics['loss']
                val_iou = val_metrics['iou']
            
            if val_metrics is None: raise ValueError("Validation metrics is None, check validate() method for issues.")

            if self.scheduler is not None: 
                self.scheduler.step() # 在 epoch 末尾更新学习率

            self.writer.add_scalar('epoch/train_loss', train_loss, epoch)

            if val_loader and (epoch + 1) % self.eval_interval == 0:
                self.writer.add_scalar('epoch/val_loss', val_loss, epoch)
                self.writer.add_scalar('epoch/val_iou', val_metrics['iou'], epoch)
                self.writer.add_scalar('epoch/val_precision', val_metrics['precision'], epoch)
                self.writer.add_scalar('epoch/val_recall', val_metrics['recall'], epoch)

            print('\nEpoch Summary:')
            print(f'Train Loss: {train_loss:.4f}')
            if val_loader and (epoch + 1) % self.eval_interval == 0:
                print(f'Val Loss: {val_loss:.4f}')
                print(f"Val IoU: {val_metrics['iou']:.4f}")
                print(f"Val Precision: {val_metrics['precision']:.4f}")
                print(f"Val Recall: {val_metrics['recall']:.4f}")

            # 定期保存
            if (epoch + 1) % int(self.config['train']['save_interval']) == 0:
                save_loss = val_loss if val_loader and (epoch + 1) % self.eval_interval == 0 else train_loss
                self.save_checkpoint(epoch + 1, loss=save_loss, is_best=False)

            # 保存 best：仅按 val loss
            if val_loader and (epoch + 1) % self.eval_interval == 0 and val_loss < self.best_loss:
                self.best_dice = float(val_iou)
                self.best_loss = float(val_loss)
                self.save_checkpoint(epoch + 1, loss=val_loss, is_best=True)

        self.writer.close()
        print('Training completed！')


    # -------------------------
    # Metrics & Loss ：
    # -------------------------
    def BCE_loss(self, pred, target):
        """二分类交叉熵损失（输入为logits）"""
        return F.binary_cross_entropy_with_logits(pred, target)
    

    def dice_loss(self, pred, target, smooth=1e-7):
        """
        标准Dice损失（适用于二值分割，输入为logits）
        """
        pred = torch.sigmoid(pred)

        pred_flat = pred.view(-1)
        target_flat = target.view(-1)

        intersection = (pred_flat * target_flat).sum()
        union = pred_flat.sum() + target_flat.sum()
        dice = (2. * intersection + smooth) / (union + smooth)

        return 1 - dice
    

    def iou_loss(self, pred, target, smooth=1e-7):
        pred = torch.sigmoid(pred)
        intersection = (pred * target).sum()
        union = pred.sum() + target.sum() - intersection
        iou = (intersection + smooth) / (union + smooth)
        return 1 - iou


    def focal_loss(self, pred, target, alpha=0.7, gamma=2.0, smooth=1e-7):
        """
        Focal Loss（适用于极度不平衡分割，输入为logits）
        alpha: 正样本权重
        gamma: 难易样本调节因子
        """
        pred_prob = torch.sigmoid(pred)
        pt = pred_prob * target + (1 - pred_prob) * (1 - target)
        focal_weight = alpha * target + (1 - alpha) * (1 - target)
        loss = -focal_weight * (1 - pt) ** gamma * torch.log(pt + smooth)
        mean_loss = loss.mean() # 返回平均损失，保持数值稳定性

        return mean_loss

    def tversky_loss(self, pred, target, smooth=1e-7):
        """
        Tversky Loss（适用于前景稀疏、需要控制 FP/FN 权衡的二值分割）
        输入为 logits，内部会 sigmoid 转概率后计算。
        Tversky Loss 是 Dice Loss 的推广，通过 alpha/beta 参数控制 FP/FN
        recall 较高时（FP 需要更重惩罚）适合 alpha > beta；
        precision 较高时（FN 需要更重惩罚）适合 alpha < beta。
        """
        alpha = 0.75
        beta = 0.25
        pred = torch.sigmoid(pred)

        pred_flat = pred.view(-1)
        target_flat = target.view(-1)

        tp = (pred_flat * target_flat).sum()
        fp = (pred_flat * (1 - target_flat)).sum()
        fn = ((1 - pred_flat) * target_flat).sum()

        tversky = (tp + smooth) / (
            tp + alpha * fp + beta * fn + smooth
        )
        return 1 - tversky


    def total_loss(self, pred, target):
        # bce_loss = self.BCE_loss(pred, target)
        focal_loss = self.focal_loss(pred, target)
        dice_loss = self.dice_loss(pred, target)
        # iou_loss = self.iou_loss(pred, target)
        cldice_loss = clDice_loss(pred, target)
        tversky_loss = self.tversky_loss(pred, target)

        total_loss = (
            0.3 * focal_loss +
            0.2 * dice_loss +
            0.25 * cldice_loss +
            0.25 * tversky_loss
        )

        return total_loss

    @staticmethod
    def compute_segmentation_metrics(
        logits: torch.Tensor,
        target: torch.Tensor,
        threshold: float = 0.5,
    ) -> Dict[str, float]:
        prob = torch.sigmoid(logits)
        pred = (prob > threshold).float()
        target = target.float()

        pred_flat = pred.view(pred.size(0), -1)
        target_flat = target.view(target.size(0), -1)

        tp = (pred_flat * target_flat).sum(dim=1)
        fp = (pred_flat * (1 - target_flat)).sum(dim=1)
        fn = ((1 - pred_flat) * target_flat).sum(dim=1)

        eps = 1e-7
        iou = (tp + eps) / (tp + fp + fn + eps)
        precision = (tp + eps) / (tp + fp + eps)
        recall = (tp + eps) / (tp + fn + eps)

        return {
            'iou': float(iou.mean().item()),
            'precision': float(precision.mean().item()),
            'recall': float(recall.mean().item()),
        }

    # -------------------------
    # Prompt sanitize & forward：提示输入对齐 SAM prompt_encoder，前向过程统一处理输入并返回 logits 和 gt_mask
    # -------------------------
    @staticmethod
    def _to_tensor(x: Any) -> torch.Tensor:
        """将输入转换为 PyTorch 张量，支持多种输入类型。"""
        if torch.is_tensor(x): # 如果已经是张量，直接返回
            return x
        if isinstance(x, np.ndarray): # 如果是 numpy 数组，使用 torch.from_numpy 转换为张量
            return torch.from_numpy(x)
        return torch.tensor(x)

    def _sanitize_prompts(self,
        point_coords: Any,
        point_labels: Any,
        bbox: Any,
        device: torch.device,
        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """将输入的提示（点坐标、点标签、边界框）转换为适合 SAM prompt_encoder 的格式，并移动到指定设备。"""

        point_coords_t = self._to_tensor(point_coords).to(device=device, dtype=torch.float32)
        point_labels_t = self._to_tensor(point_labels).to(device=device, dtype=torch.int64)
        bbox_t = self._to_tensor(bbox).to(device=device, dtype=torch.float32)

        if point_coords_t.dim() == 2 and point_coords_t.size(-1) == 2:
            point_coords_t = point_coords_t.unsqueeze(1)  # [B,1,2]
        if point_labels_t.dim() == 1:
            point_labels_t = point_labels_t.unsqueeze(1)  # [B,1]

        if bbox_t.dim() == 1 and bbox_t.numel() == 4:
            bbox_t = bbox_t.view(1, 4)

        return point_coords_t, point_labels_t, bbox_t

    def _forward_batch(self, batch: Dict[str, Any]) -> Tuple[torch.Tensor, torch.Tensor]:
        """对单个 batch 做一次前向，返回 (logits_1024, gt_mask_1024)。"""

        image = batch['image'].to(self.device)  # [B,3,1024,1024]
        gt_mask = batch['mask'].to(self.device)  # [B,1,1024,1024]

        point_coords, point_labels, bbox = self._sanitize_prompts(
            batch['point_coords'],
            batch['point_labels'],
            batch['bbox'],
            self.device,
        )

        # image_encoder 输出: [B,256,64,64]
        image_embeddings = self.model.image_encoder(image)

        sparse_embeddings, dense_embeddings = self.model.prompt_encoder(
            points=(point_coords, point_labels),
            boxes=bbox,
            masks=None,
        )

        # mask_decoder 输出: [B,1,256,256] logits
        low_res_masks, _ = self.model.mask_decoder(
            image_embeddings=image_embeddings,
            image_pe=self.model.prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse_embeddings,
            dense_prompt_embeddings=dense_embeddings,
            multimask_output=False,
        )
        logits = F.interpolate(low_res_masks, size=gt_mask.shape[2:], mode='bilinear', align_corners=False)

        return logits, gt_mask

    # -------------------------
    # Checkpoints：保存和加载模型权重、优化器状态、调度器状态，以及训练状态（当前 epoch、最佳指标等），支持旧格式权重的兼容加载。
    # -------------------------
    def save_checkpoint(self, 
        epoch: int, 
        loss: Optional[float] = None, is_best: bool = False) -> None:
        ckpt_path = os.path.join(self.config['train']['checkpoint_dir'], f'checkpoint_epoch_{epoch}.pth'
        )
        # 保存模型权重、优化器状态、调度器状态，以及当前 epoch 和指标等训练状态，方便后续恢复训练或分析

        payload = {
            'epoch': int(epoch),
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict() if getattr(self, 'optimizer', None) else None,
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler is not None else None,
            'loss': float(loss) if loss is not None else None,
            'best_iou': float(self.best_dice),
            'config': self.config,
        }
        torch.save(payload, ckpt_path)

        if is_best:
            best_path = os.path.join(self.config['train']['checkpoint_dir'], 'best_model.pth')
            torch.save(payload, best_path)
            print(f'Saved best model with loss: {loss:.4f}')

    def load_checkpoint(self, checkpoint_path: str) -> None:
        """加载 checkpoint，恢复模型权重、优化器状态、调度器状态，以及训练状态（当前 epoch、最佳指标等）。
            支持旧格式权重的兼容加载。"""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        # 旧格式：直接是 state_dict
        if isinstance(checkpoint, dict) and 'model_state_dict' not in checkpoint:
            self.model.load_state_dict(checkpoint, strict=False)
            print(f'Loaded legacy checkpoint weights from: {checkpoint_path}')
            return

        # 新格式：包含 model_state_dict、optimizer_state_dict、scheduler_state_dict、epoch、dice_hard、loss 等信息
        self.model.load_state_dict(checkpoint['model_state_dict'], strict=False)

        opt_state = checkpoint['optimizer_state_dict']
        if opt_state and getattr(self, 'optimizer', None):
            self.optimizer.load_state_dict(opt_state)

        sch_state = checkpoint['scheduler_state_dict']
        if sch_state and self.scheduler is not None:
            self.scheduler.load_state_dict(sch_state)

        self.current_epoch = int(checkpoint['epoch'])
        # 兼容历史字段
        if checkpoint.get('best_iou') is not None:
            self.best_dice = float(checkpoint['best_iou'])
        elif checkpoint.get('dice_hard') is not None:
            self.best_dice = float(checkpoint['dice_hard'])
        elif checkpoint.get('dice_fg') is not None:
            self.best_dice = float(checkpoint['dice_fg'])

        if checkpoint.get('loss') is not None:
            self.best_loss = float(checkpoint['loss'])

        print(f'Resumed from epoch={self.current_epoch}, best_dice={self.best_dice:.4f}')


    # -------------------------
    # Train / Val / Test
    # -------------------------
    def train_epoch(self, train_loader) -> float:
        total_loss = 0.0

        pbar = tqdm(train_loader, desc=f"Epoch {self.current_epoch + 1}")
        for batch_idx, batch in enumerate(pbar):
            logits, gt_mask = self._forward_batch(batch)  # [B,1,1024,1024]

            loss = self.total_loss(logits, gt_mask)

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            total_loss += float(loss.item())

            # 实时更新进度条显示当前 batch 的 loss和 lr，方便监控训练过程
            pbar.set_postfix(ordered_dict={
                'loss': float(loss.item()),
                'lr': self.optimizer.param_groups[0]['lr'],
            })

            # 定期记录训练日志
            if batch_idx % int(self.config['train']['log_interval']) == 0:
                step = self.current_epoch * len(train_loader) + batch_idx
                self.writer.add_scalar('train/loss', float(loss.item()), step)

        n = max(1, len(train_loader)) # 计算有效的 batch 数
        avg_loss = total_loss / n

        return avg_loss

    @torch.no_grad()
    def validate(self, val_loader) -> Dict[str, float]:
        """在验证集上评估当前模型，返回损失与 IoU/Precision/Recall。"""
        self.model.eval()

        total_loss = 0.0
        total_iou = 0.0
        total_precision = 0.0
        total_recall = 0.0

        pbar = tqdm(val_loader, desc='Validation')
        for batch in pbar:
            logits, gt_mask = self._forward_batch(batch)

            loss = self.total_loss(logits, gt_mask)
            metrics = self.compute_segmentation_metrics(logits, gt_mask)

            total_loss += float(loss.item())
            total_iou += metrics['iou']
            total_precision += metrics['precision']
            total_recall += metrics['recall']

            pbar.set_postfix({
                'val_loss': float(loss.item()),
                'val_iou': metrics['iou'],
                'val_prec': metrics['precision'],
                'val_rec': metrics['recall'],
            })

        n = max(1, len(val_loader))
        return {
            'loss': total_loss / n,
            'iou': total_iou / n,
            'precision': total_precision / n,
            'recall': total_recall / n,
        }

    @torch.no_grad()
    def test(self, test_loader) -> float:
        self.model.eval()

        total_loss = 0.0
        total_dice_hard = 0.0
        results = []

        pbar = tqdm(test_loader, desc='Testing')
        for batch in pbar:
            logits, gt_mask = self._forward_batch(batch)

            loss = self.total_loss(logits, gt_mask)
            # dice_hard = 1 - self.Dice_loss(logits, gt_mask, type="hard")

            total_loss += float(loss.item())
            # total_dice_hard += float(dice_hard.item())

            pbar.set_postfix({
                'test_loss': float(loss.item()),
                # 'test_dice_hard': float(dice_hard.item()),
            })

            try:
                image_id = int(batch['image_id'].item()) if torch.is_tensor(batch['image_id']) else int(batch['image_id'])
                ann_id = int(batch['annotation_id'].item()) if torch.is_tensor(batch['annotation_id']) else int(batch['annotation_id'])
            except Exception:
                image_id, ann_id = -1, -1

            results.append({
                'image_id': image_id,
                'annotation_id': ann_id,
                'loss': float(loss.item()),
            })

        n = max(1, len(test_loader))
        avg_loss = total_loss / n
        avg_dice = total_dice_hard / n

        results_file = os.path.join(self.config['train']['checkpoint_dir'], 'test_results.json')
        with open(results_file, 'w', encoding='utf-8') as f:
            json.dump(
                {
                    'avg_loss': avg_loss,
                    'avg_dice_fg': avg_dice,
                    'results': results,
                    'config': self.config,
                },
                f,
                indent=2,
                ensure_ascii=False,
            )

        print('\nTest Results:')
        print(f'Average Loss: {avg_loss:.4f}')
        print(f'Average Dice(FG): {avg_dice:.4f}')
        print(f'Results saved to {results_file}')

        return avg_loss
