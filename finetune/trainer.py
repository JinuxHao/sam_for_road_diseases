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
from typing import Any, Dict, Optional, Tuple, Protocol, Iterable, Iterator

import numpy as np
import torch
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.tensorboard.writer import SummaryWriter
from tqdm import tqdm


class _PromptEncoderLike(Protocol):
    # ✅ 让静态类型检查知道该模块可迭代参数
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
    # ✅ 让静态类型检查知道该模块可迭代参数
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


class SAMTrainer:
    def __init__(self, model: _SAMLikeModel, config: Dict[str, Any]):
        """初始化训练器。

        Args:
            model: SAM 模型（需包含 image_encoder / prompt_encoder / mask_decoder）
            config: 训练配置字典（从 yaml 读入后的 dict）
        """
        self.model: _SAMLikeModel = model
        self.config = config

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)

        # 冻结/解冻
        self.freeze_parameters()

        # 损失
        self.criterion = self.total_loss

        # 目录
        os.makedirs(self.config['train']['checkpoint_dir'], exist_ok=True)
        os.makedirs(self.config['train']['log_dir'], exist_ok=True)

        # TensorBoard
        log_dir = os.path.join(
            self.config['train']['log_dir'],
            datetime.now().strftime('%Y%m%d_%H%M%S'),
        )
        self.writer = SummaryWriter(log_dir)

        # 状态
        self.current_epoch = 0
        self.best_loss = float('inf')
        self.best_dice = 0.0

        # 评估间隔
        self.eval_interval = int(self.config['train'].get('eval_interval', 1))

        # 动态 pos_weight 上限
        self.pos_weight_max = float(self.config.get('loss', {}).get('pos_weight_max', 30.0))

        # 优化器/调度器
        self.setup_optimizer()

    # -------------------------
    # Setup
    # -------------------------
    def freeze_parameters(self) -> None:
        """根据配置冻结参数。"""
        freeze_config = self.config['model']['freeze']

        for _, param in self.model.named_parameters():
            param.requires_grad = False

        if freeze_config.get('image_encoder') is False:
            for param in self.model.image_encoder.parameters():
                param.requires_grad = True
            print('Training image encoder')

        if freeze_config.get('prompt_encoder') is False:
            for param in self.model.prompt_encoder.parameters():
                param.requires_grad = True
            print('Training prompt encoder')

        if freeze_config.get('mask_decoder') is False:
            for param in self.model.mask_decoder.parameters():
                param.requires_grad = True
            print('Training mask decoder')

    def setup_optimizer(self) -> None:
        """设置优化器和学习率调度器。"""
        trainable_params = [p for p in self.model.parameters() if p.requires_grad]

        optimizer_config = self.config['optimizer']
        lr = float(optimizer_config.get('learning_rate', 1e-4))
        betas = tuple(optimizer_config.get('betas', [0.9, 0.999]))
        weight_decay = float(optimizer_config.get('weight_decay', 1e-4))

        opt_type = optimizer_config.get('type', 'AdamW')
        if opt_type == 'AdamW':
            self.optimizer = optim.AdamW(trainable_params, lr=lr, betas=betas, weight_decay=weight_decay)
        else:
            self.optimizer = optim.Adam(trainable_params, lr=lr, betas=betas, weight_decay=weight_decay)

        scheduler_config = self.config.get('scheduler', {})
        sch_type = scheduler_config.get('type', None)
        if sch_type == 'cosine':
            self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=int(self.config['train']['epochs']),
                eta_min=float(scheduler_config.get('min_lr', 1e-6)),
                last_epoch=int(scheduler_config.get('last_epoch', -1)),
            )
        elif sch_type is None:
            self.scheduler = None
        else:
            step_size = int(scheduler_config.get('step_size', 10))
            gamma = float(scheduler_config.get('gamma', 0.1))
            self.scheduler = optim.lr_scheduler.StepLR(self.optimizer, step_size=step_size, gamma=gamma)

    # -------------------------
    # Metrics & Loss
    # -------------------------
    @staticmethod
    def _dice_fg_hard_from_logits(logits: torch.Tensor, target: torch.Tensor, smooth: float = 1e-6) -> torch.Tensor:
        prob = torch.sigmoid(logits)
        pred_bin = (prob > 0.5).float()
        tgt = target.float()

        pred_flat = pred_bin.contiguous().view(-1)
        tgt_flat = tgt.contiguous().view(-1)

        if tgt_flat.sum() == 0:
            return torch.tensor(1.0, device=logits.device)

        inter = (pred_flat * tgt_flat).sum()
        denom = pred_flat.sum() + tgt_flat.sum()
        return (2.0 * inter + smooth) / (denom + smooth)

    @staticmethod
    def _dice_fg_soft_from_logits(logits: torch.Tensor, target: torch.Tensor, smooth: float = 1e-6) -> torch.Tensor:
        prob = torch.sigmoid(logits)
        tgt = target.float()

        pred_flat = prob.contiguous().view(-1)
        tgt_flat = tgt.contiguous().view(-1)

        if tgt_flat.sum() == 0:
            return torch.tensor(1.0, device=logits.device)

        inter = (pred_flat * tgt_flat).sum()
        denom = pred_flat.sum() + tgt_flat.sum()
        return (2.0 * inter + smooth) / (denom + smooth)

    def BCE_loss(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        target_f = target.float()
        with torch.no_grad():
            pos = target_f.sum()
            neg = target_f.numel() - pos
            pos_weight = (neg / (pos + 1e-6)).clamp(min=1.0, max=self.pos_weight_max)
        return F.binary_cross_entropy_with_logits(logits, target_f, pos_weight=pos_weight)

    @staticmethod
    def focal_loss(logits: torch.Tensor, target: torch.Tensor, alpha: float = 0.8, gamma: float = 2.0) -> torch.Tensor:
        target_f = target.float()
        prob = torch.sigmoid(logits)
        pt = prob * target_f + (1 - prob) * (1 - target_f)
        focal_weight = alpha * target_f + (1 - alpha) * (1 - target_f)
        loss = -focal_weight * (1 - pt).pow(gamma) * torch.log(pt + 1e-8)
        return loss.mean()

    @staticmethod
    def iou_loss(logits: torch.Tensor, target: torch.Tensor, smooth: float = 1e-6) -> torch.Tensor:
        prob = torch.sigmoid(logits)
        prob_flat = prob.contiguous().view(-1)
        tgt_flat = target.contiguous().view(-1).float()
        inter = (prob_flat * tgt_flat).sum()
        union = prob_flat.sum() + tgt_flat.sum() - inter
        iou = (inter + smooth) / (union + smooth)
        return 1.0 - iou

    @staticmethod
    def dice_loss(logits: torch.Tensor, target: torch.Tensor, weight_fg: float = 0.95, weight_bg: float = 0.05, smooth: float = 1e-4) -> torch.Tensor:
        prob = torch.sigmoid(logits)
        prob_flat = prob.contiguous().view(-1)
        tgt_flat = target.contiguous().view(-1).float()

        inter_fg = (prob_flat * tgt_flat).sum()
        denom_fg = prob_flat.sum() + tgt_flat.sum()
        dice_fg = (2.0 * inter_fg + smooth) / (denom_fg + smooth)

        prob_bg = 1.0 - prob_flat
        tgt_bg = 1.0 - tgt_flat
        inter_bg = (prob_bg * tgt_bg).sum()
        denom_bg = prob_bg.sum() + tgt_bg.sum()
        dice_bg = (2.0 * inter_bg + smooth) / (denom_bg + smooth)

        w_sum = float(weight_fg + weight_bg) if (weight_fg + weight_bg) > 0 else 1.0
        dice = (weight_fg * dice_fg + weight_bg * dice_bg) / w_sum
        return 1.0 - dice

    def total_loss(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        dice_w, bce_w, focal_w, iou_w = 0.45, 0.30, 0.15, 0.10
        dl = self.dice_loss(logits, target)
        bl = self.BCE_loss(logits, target)
        fl = self.focal_loss(logits, target)
        il = self.iou_loss(logits, target)
        return dice_w * dl + bce_w * bl + focal_w * fl + iou_w * il

    # -------------------------
    # Prompt sanitize & forward
    # -------------------------
    @staticmethod
    def _to_tensor(x: Any) -> torch.Tensor:
        if torch.is_tensor(x):
            return x
        if isinstance(x, np.ndarray):
            return torch.from_numpy(x)
        return torch.tensor(x)

    def _sanitize_prompts(
        self,
        point_coords: Any,
        point_labels: Any,
        bbox: Any,
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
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
        """对单个 batch 做一次前向，返回 (logits, gt_mask) 。"""
        image = batch['image'].to(self.device)
        gt_mask = batch['mask'].to(self.device)

        point_coords, point_labels, bbox = self._sanitize_prompts(
            batch['point_coords'],
            batch['point_labels'],
            batch['bbox'],
            self.device,
        )

        image_embeddings = self.model.image_encoder(image)

        sparse_embeddings, dense_embeddings = self.model.prompt_encoder(
            points=(point_coords, point_labels),
            boxes=bbox,
            masks=None,
        )

        low_res_masks, _ = self.model.mask_decoder(
            image_embeddings=image_embeddings,
            image_pe=self.model.prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse_embeddings,
            dense_prompt_embeddings=dense_embeddings,
            multimask_output=False,
        )

        logits = F.interpolate(
            low_res_masks,
            size=gt_mask.shape[-2:],
            mode='bilinear',
            align_corners=False,
        )

        return logits, gt_mask

    # -------------------------
    # Train / Val / Test
    # -------------------------
    def train_epoch(self, train_loader) -> Tuple[float, float, float]:
        self.model.train()

        total_loss = 0.0
        total_dice_hard = 0.0
        total_dice_soft = 0.0

        pbar = tqdm(train_loader, desc=f"Epoch {self.current_epoch + 1}")
        for batch_idx, batch in enumerate(pbar):
            logits, gt_mask = self._forward_batch(batch) # [1,C,H,W], [1,1,H,W]

            loss = self.criterion(logits, gt_mask)

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            with torch.no_grad():
                dice_hard = self._dice_fg_hard_from_logits(logits, gt_mask)
                dice_soft = self._dice_fg_soft_from_logits(logits, gt_mask)

            total_loss += float(loss.item())
            total_dice_hard += float(dice_hard.item())
            total_dice_soft += float(dice_soft.item())

            pbar.set_postfix(ordered_dict={
                'loss': float(loss.item()),
                'dice_fg': float(dice_hard.item()),
                'dice_fg_soft': float(dice_soft.item()),
                'lr': self.optimizer.param_groups[0]['lr'],
            })

            if batch_idx % int(self.config['train']['log_interval']) == 0:
                step = self.current_epoch * len(train_loader) + batch_idx
                self.writer.add_scalar('train/loss', float(loss.item()), step)
                self.writer.add_scalar('train/dice_fg', float(dice_hard.item()), step)
                self.writer.add_scalar('train/dice_fg_soft', float(dice_soft.item()), step)

        n = max(1, len(train_loader))
        return total_loss / n, total_dice_hard / n, total_dice_soft / n

    @torch.no_grad()
    def validate(self, val_loader) -> Tuple[float, float, float]:
        self.model.eval()

        total_loss = 0.0
        total_dice_hard = 0.0
        total_dice_soft = 0.0

        pbar = tqdm(val_loader, desc='Validation')
        for batch in pbar:
            logits, gt_mask = self._forward_batch(batch)

            loss = self.criterion(logits, gt_mask)
            dice_hard = self._dice_fg_hard_from_logits(logits, gt_mask)
            dice_soft = self._dice_fg_soft_from_logits(logits, gt_mask)

            total_loss += float(loss.item())
            total_dice_hard += float(dice_hard.item())
            total_dice_soft += float(dice_soft.item())

            pbar.set_postfix({
                'val_loss': float(loss.item()),
                'val_dice_fg': float(dice_hard.item()),
                'val_dice_fg_soft': float(dice_soft.item()),
            })

        n = max(1, len(val_loader))
        return total_loss / n, total_dice_hard / n, total_dice_soft / n

    @torch.no_grad()
    def test(self, test_loader) -> Tuple[float, float, float]:
        self.model.eval()

        total_loss = 0.0
        total_dice_hard = 0.0
        total_dice_soft = 0.0
        results = []

        pbar = tqdm(test_loader, desc='Testing')
        for batch in pbar:
            logits, gt_mask = self._forward_batch(batch)

            loss = self.criterion(logits, gt_mask)
            dice_hard = self._dice_fg_hard_from_logits(logits, gt_mask)
            dice_soft = self._dice_fg_soft_from_logits(logits, gt_mask)

            total_loss += float(loss.item())
            total_dice_hard += float(dice_hard.item())
            total_dice_soft += float(dice_soft.item())

            pbar.set_postfix({
                'test_loss': float(loss.item()),
                'test_dice_fg': float(dice_hard.item()),
                'test_dice_fg_soft': float(dice_soft.item()),
            })

            # 可选保存逐样本分析
            try:
                image_id = int(batch['image_id'].item()) if torch.is_tensor(batch['image_id']) else int(batch['image_id'])
                ann_id = int(batch['annotation_id'].item()) if torch.is_tensor(batch['annotation_id']) else int(batch['annotation_id'])
            except Exception:
                image_id, ann_id = -1, -1

            results.append({
                'image_id': image_id,
                'annotation_id': ann_id,
                'loss': float(loss.item()),
                'dice_fg': float(dice_hard.item()),
                'dice_fg_soft': float(dice_soft.item()),
            })

        n = max(1, len(test_loader))
        avg_loss = total_loss / n
        avg_dice = total_dice_hard / n
        avg_dice_soft = total_dice_soft / n

        results_file = os.path.join(self.config['train']['checkpoint_dir'], 'test_results.json')
        with open(results_file, 'w', encoding='utf-8') as f:
            json.dump(
                {
                    'avg_loss': avg_loss,
                    'avg_dice_fg': avg_dice,
                    'avg_dice_fg_soft': avg_dice_soft,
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
        print(f'Average Dice(FG soft): {avg_dice_soft:.4f}')
        print(f'Results saved to {results_file}')

        return avg_loss, avg_dice, avg_dice_soft

    # -------------------------
    # Checkpoints
    # -------------------------
    def save_checkpoint(self, epoch: int, dice: float, loss: Optional[float] = None, is_best: bool = False) -> None:
        ckpt_path = os.path.join(self.config['train']['checkpoint_dir'], f'checkpoint_epoch_{epoch}.pth')
        payload = {
            'epoch': int(epoch),
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict() if getattr(self, 'optimizer', None) else None,
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler is not None else None,
            'dice_fg': float(dice),
            'loss': float(loss) if loss is not None else None,
            'config': self.config,
        }
        torch.save(payload, ckpt_path)

        if is_best:
            best_path = os.path.join(self.config['train']['checkpoint_dir'], 'best_model.pth')
            torch.save(payload, best_path)
            print(f'Saved best model with Dice(FG): {dice:.4f}')

    def load_checkpoint(self, checkpoint_path: str) -> None:
        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        # 旧格式：直接是 state_dict
        if isinstance(checkpoint, dict) and 'model_state_dict' not in checkpoint:
            self.model.load_state_dict(checkpoint, strict=False)
            print(f'Loaded legacy checkpoint weights from: {checkpoint_path}')
            return

        self.model.load_state_dict(checkpoint.get('model_state_dict', {}), strict=False)

        opt_state = checkpoint.get('optimizer_state_dict', None)
        if opt_state and getattr(self, 'optimizer', None):
            self.optimizer.load_state_dict(opt_state)

        sch_state = checkpoint.get('scheduler_state_dict', None)
        if sch_state and self.scheduler is not None:
            self.scheduler.load_state_dict(sch_state)

        self.current_epoch = int(checkpoint.get('epoch', 0))
        self.best_dice = float(checkpoint.get('dice_fg', self.best_dice) or self.best_dice)
        self.best_loss = float(checkpoint.get('loss', self.best_loss) or self.best_loss)
        print(f'Resumed from epoch={self.current_epoch}, best_dice_fg={self.best_dice:.4f}')

    # -------------------------
    # Main loop
    # -------------------------
    def train(self, train_loader, val_loader=None) -> None:
        num_epochs = int(self.config['train']['epochs'])

        for epoch in range(self.current_epoch, num_epochs):
            self.current_epoch = epoch

            print(f"\n{'=' * 50}")
            print(f"Epoch {epoch + 1}/{num_epochs}")
            print(f"{'=' * 50}")

            train_loss, train_dice, train_dice_soft = self.train_epoch(train_loader)

            val_loss, val_dice, val_dice_soft = 0.0, 0.0, 0.0
            if val_loader and (epoch + 1) % self.eval_interval == 0:
                val_loss, val_dice, val_dice_soft = self.validate(val_loader)

            if self.scheduler is not None:
                self.scheduler.step()

            self.writer.add_scalar('epoch/train_loss', train_loss, epoch)
            self.writer.add_scalar('epoch/train_dice_fg', train_dice, epoch)
            self.writer.add_scalar('epoch/train_dice_fg_soft', train_dice_soft, epoch)

            if val_loader and (epoch + 1) % self.eval_interval == 0:
                self.writer.add_scalar('epoch/val_loss', val_loss, epoch)
                self.writer.add_scalar('epoch/val_dice_fg', val_dice, epoch)
                self.writer.add_scalar('epoch/val_dice_fg_soft', val_dice_soft, epoch)

            print('\nEpoch Summary:')
            print(f'Train Loss: {train_loss:.4f}, Train Dice(FG): {train_dice:.4f}, Train Dice(FG soft): {train_dice_soft:.4f}')
            if val_loader and (epoch + 1) % self.eval_interval == 0:
                print(f'Val Loss: {val_loss:.4f}, Val Dice(FG): {val_dice:.4f}, Val Dice(FG soft): {val_dice_soft:.4f}')

            # 定期保存
            if (epoch + 1) % int(self.config['train']['save_interval']) == 0:
                save_dice = val_dice if val_loader and (epoch + 1) % self.eval_interval == 0 else train_dice
                save_loss = val_loss if val_loader and (epoch + 1) % self.eval_interval == 0 else train_loss
                self.save_checkpoint(epoch + 1, save_dice, loss=save_loss, is_best=False)

            # 保存 best：以 val_dice_fg 为主，val_loss 为辅
            if val_loader and (epoch + 1) % self.eval_interval == 0:
                dice_eps = 1e-4
                is_better_dice = val_dice > (self.best_dice + dice_eps)
                is_tie_dice = abs(val_dice - self.best_dice) <= dice_eps
                is_better_loss = val_loss < self.best_loss

                if is_better_dice or (is_tie_dice and is_better_loss):
                    self.best_dice = float(val_dice)
                    self.best_loss = float(val_loss)
                    self.save_checkpoint(epoch + 1, val_dice, loss=val_loss, is_best=True)

        self.writer.close()
        print('Training completed!')