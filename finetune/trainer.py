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
    def __init__(self, model: _SAMLikeModel, config: Dict[str, Any]):
        """初始化训练器。

        Args:
            model: SAM 模型（需包含 image_encoder / prompt_encoder / mask_decoder）
            config: 训练配置字典（从 yaml 读入后的 dict）
        """
        self.model: _SAMLikeModel = model #输入的sam模型
        self.config = config #加载所有配置

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)

        # 冻结/解冻
        self.freeze_parameters()

        # 损失
        self.criterion = self.total_loss

        # 目录
        os.makedirs(self.config['train']['checkpoint_dir'], exist_ok=True)
        os.makedirs(self.config['train']['log_dir'], exist_ok=True)

        # 状态
        self.current_epoch = 0
        self.best_loss = float('inf')
        self.best_dice = 0.0

        # 评估间隔
        self.eval_interval = int(self.config['train']['eval_interval'])

        # 动态 pos_weight 上限
        self.pos_weight_max = float(20)

        # 优化器/调度器
        self.setup_optimizer()

        # TensorBoard
        log_dir = os.path.join(self.config['train']['log_dir'],
            datetime.now().strftime('%Y%m%d_%H%M%S')) #创建一个以当前时间命名的日志目录
        self.writer = SummaryWriter(log_dir) # 创建 TensorBoard 记录器


# -------------------------
# Setup：冻结参数、优化器、调度器 
# -------------------------
    def freeze_parameters(self) -> None:
        """根据配置冻结参数"""
        freeze_config = self.config['model']['freeze']

        # 先冻结所有参数
        for _, param in self.model.named_parameters():
            param.requires_grad = False

        if freeze_config['image_encoder'] == False:
            for param in self.model.image_encoder.parameters():
                param.requires_grad = True
            print('Training image encoder')

        if freeze_config['prompt_encoder'] == False:
            for param in self.model.prompt_encoder.parameters():
                param.requires_grad = True
            print('Training prompt encoder')

        if freeze_config['mask_decoder'] == False:
            for param in self.model.mask_decoder.parameters():
                param.requires_grad = True
            print('Training mask decoder')

    def setup_optimizer(self) -> None:
        """设置优化器和学习率调度器。"""
        # 只优化 requires_grad=True 的参数，避免冻结参数的梯度计算和优化开销
        trainable_params = [p for p in self.model.parameters() if p.requires_grad]

        optimizer_config = self.config['optimizer'] # 从配置中读取优化器相关参数
        
        opt_type = optimizer_config['type'] # 优化器类型
        lr = float(optimizer_config['learning_rate']) # 学习率
        betas = tuple(optimizer_config['betas']) # AdamW 的 beta 参数
        weight_decay = float(optimizer_config['weight_decay']) # 权重衰减

        if opt_type == 'AdamW':
            self.optimizer = optim.AdamW(trainable_params, lr=lr, betas=betas, weight_decay=weight_decay)
        else:
            raise ValueError(f"Unsupported optimizer type: {opt_type}")


        scheduler_config = self.config['scheduler'] # 从配置中读取调度器相关参数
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
# Metrics & Loss ：
# -------------------------
    @staticmethod
    def Dice_loss(pred_logits: torch.Tensor, target: torch.Tensor, weight_fg = None, weight_bg = None, smooth: float = 1e-6, type: str = "soft") -> torch.Tensor:
        """计算 Dice Loss，支持 hard 和 soft 两种版本，由 type 参数控制，默认为 soft
        
        Args:
        pred_logits (torch.Tensor): 模型输出的 logits，形状为 [B, 1, H, W]。
        target (torch.Tensor): 目标 mask，形状为 [B, 1, H, W]。
        weight_fg (float): 前景 Dice 的权重，默认为 None。
        weight_bg (float): 背景 Dice 的权重，默认为 None。
        smooth (float): 平滑项，避免除零，默认为 1e-6。
        type (str): "hard" 或 "soft"，控制使用 hard 二值化还是 soft 概率计算 Dice Loss，默认为 "soft"。
        """

        # 处理预测输入
        pred = torch.sigmoid(pred_logits) # 将 logits 转换为概率
        # 根据 type 选择 hard 或 soft 版本
        pred_bin = None
        if type == "hard":
            # hard 版本：二值化预测，大于 0.5 的像素视为前景，<0.5 的视为背景
            pred_bin = (pred > 0.5).float() 
        else:
            # soft 版本：直接使用概率值，不进行二值化
            pred_bin = pred
        pred_flat = pred_bin.contiguous().view(-1) # 展平预测结果以计算指标

        # 处理目标输入
        target = target.float() # 将目标 mask 转换为 float，确保与预测概率的类型一致
        target_flat = target.contiguous().view(-1) # 展平目标结果以计算指标

        if target_flat.sum() == 0: 
            # 如果目标 mask 中没有前景像素，直接返回 Dice=1.0，表示完美匹配（因为预测也没有前景）
            print("预测和目标都没有前景像素，Dice=1.0")
            return torch.tensor(1.0, device=pred_logits.device)
        
        # 引入权重，计算前景和背景的 Dice Loss
        # w_sum = float(weight_fg + weight_bg) if (weight_fg + weight_bg) > 0 else 1.0 # 计算权重总和，避免除零
        
        # inter_fg = (pred_flat * target_flat).sum() # 前景交集
        # inter_bg = ((1 - pred_flat) * (1 - target_flat)).sum() # 背景交集
        # denom_fg = pred_flat.sum() + target_flat.sum() # 前景并集（使用概率值而不是二值化结果）
        # denom_bg = (1 - pred_flat).sum() + (1 - target_flat).sum() # 背景并集

        # dice_fg = (2.0 * inter_fg + smooth) / (denom_fg + smooth) # 前景 Dice 系数
        # dice_bg = (2.0 * inter_bg + smooth) / (denom_bg + smooth) # 背景 Dice 系数

        inter = (pred_flat * target_flat).sum() # 交集
        union = pred_flat.sum() + target_flat.sum() # 并集（使用概率值而不是二值化结果）

        score = (2.0 * inter + smooth) / (union + smooth) # 计算得到总的 Dice 系数

        loss = 1.0 - score # Dice Loss 定义为 1 - Dice 系数
        return loss

    # @staticmethod
    # def _dice_fg_soft_from_logits(logits: torch.Tensor, target: torch.Tensor, smooth: float = 1e-6) -> torch.Tensor:
    #     prob = torch.sigmoid(logits)
    #     tgt = target.float()

    #     pred_flat = prob.contiguous().view(-1)
    #     tgt_flat = tgt.contiguous().view(-1)

    #     if tgt_flat.sum() == 0:
    #         return torch.tensor(1.0, device=logits.device)

    #     inter = (pred_flat * tgt_flat).sum()
    #     denom = pred_flat.sum() + tgt_flat.sum()
    #     return (2.0 * inter + smooth) / (denom + smooth)

    @staticmethod
    def BCE_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """计算带动态 pos_weight 的二分类交叉熵损失，适用于前景/背景不平衡的情况。"""
        target_f = target.float() # 将目标 mask 转换为 float，确保与预测概率的类型一致

        with torch.no_grad(): # 在计算 pos_weight 时不需要梯度
            pos = target_f.sum() # 计算前景像素数量
            neg = target_f.numel() - pos # 计算背景像素数量
            pos_weight = (neg / (pos + 1e-6)).clamp(min=1.0, max=20.0) # 计算 pos_weight，并限制在 [1.0, 20.0] 范围内

        bce_loss = F.binary_cross_entropy_with_logits(logits, target_f, pos_weight=pos_weight)
        return bce_loss

    @staticmethod
    def focal_loss(logits: torch.Tensor, target: torch.Tensor, alpha: float = 0.8, gamma: float = 2.0) -> torch.Tensor:
        """计算 Focal Loss，适用于前景/背景不平衡的情况。

        Args:
            logits (torch.Tensor): 模型输出的 logits，形状为 [B, 1, H, W]。
            target (torch.Tensor): 目标 mask，形状为 [B, 1, H, W]。
            alpha (float): 前景类别的权重，默认为 0.8。
            gamma (float): Focal Loss 的调节参数，默认为 2.0。
        """
        target_f = target.float() # 将目标 mask 转换为 float，确保与预测概率的类型一致
        prob = torch.sigmoid(logits) # 将 logits 转换为概率

        pt = prob * target_f + (1 - prob) * (1 - target_f) # 计算 pt，根据目标类别选择概率值

        # 计算 focal_weight，根据目标类别选择权重
        focal_weight = alpha * target_f + (1 - alpha) * (1 - target_f) 
        
        # 计算 Focal Loss，添加小常数避免 log(0) 的情况 
        loss = -focal_weight * (1 - pt).pow(gamma) * torch.log(pt + 1e-8)
        loss = loss.mean() # 对所有像素求平均得到最终的 Focal Loss

        return loss

    @staticmethod
    def iou_loss(logits: torch.Tensor, target: torch.Tensor, smooth: float = 1e-6) -> torch.Tensor:
        """计算 IoU Loss，适用于前景/背景不平衡的情况。"""

        prob = torch.sigmoid(logits)
        prob_flat = prob.contiguous().view(-1)
        tgt_flat = target.contiguous().view(-1).float()

        inter = (prob_flat * tgt_flat).sum() # 计算交集
        union = prob_flat.sum() + tgt_flat.sum() - inter # 计算并集，使用概率值而不是二值化结果

        iou = (inter + smooth) / (union + smooth)
        iou_loss = 1.0 - iou

        return iou_loss


    def total_loss(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        dice_w, bce_w, focal_w, iou_w = 0.45, 0.30, 0.15, 0.10 # 各损失的权重，可以根据需要调整

        dl = self.Dice_loss(logits, target, type="soft")
        bl = self.BCE_loss(logits, target)
        fl = self.focal_loss(logits, target)
        il = self.iou_loss(logits, target)

        loss = dl * dice_w + bl * bce_w + fl * focal_w + il * iou_w
        return loss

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
        """对单个 batch 做一次前向，返回 (logits, gt_mask) 。"""

        image = batch['image'].to(self.device) # [B,3,H,W]
        gt_mask = batch['mask'].to(self.device) # [B,1,H,W]

        # 将提示输入转换为适合 SAM prompt_encoder 的格式，并移动到设备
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

        # 由于 SAM 的输出通常是 1/4 分辨率的 mask，我们需要将其插值回与 gt_mask 相同的分辨率，以便计算损失和指标
        # logits = F.interpolate(
        #     low_res_masks,
        #     size=gt_mask.shape[-2:],
        #     mode='bilinear',
        #     align_corners=False,
        # )
        logits = self.model.postprocess_masks( #type: ignore
            low_res_masks,
            input_size=(1024, 1024),
            original_size=tuple(batch['original_size'][0].numpy())
        )
        print("logits_min：", logits.min().item(), "logits_max：", logits.max().item())

        return logits, gt_mask

# -------------------------
# Train / Val / Test
# -------------------------
    def train_epoch(self, train_loader) -> Tuple[float, float]:
        self.model.train()

        total_loss = 0.0
        total_dice_hard = 0.0

        pbar = tqdm(train_loader, desc=f"Epoch {self.current_epoch + 1}")
        for batch_idx, batch in enumerate(pbar):
            logits, gt_mask = self._forward_batch(batch) # [1,C,H,W], [1,1,H,W]

            loss = self.criterion(logits, gt_mask)

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            with torch.no_grad():
                dice_loss_hard = self.Dice_loss(logits, gt_mask, type="hard")
                dice_score_hard = 1.0 - dice_loss_hard

            total_loss += float(loss.item())
            total_dice_hard += float(dice_score_hard.item())

            # 进度条显示当前 loss、dice_fg 和 lr
            pbar.set_postfix(ordered_dict={
                'loss': float(loss.item()),
                'dice_hard': float(dice_score_hard.item()),
                'lr': self.optimizer.param_groups[0]['lr'],
            })

            if batch_idx % int(self.config['train']['log_interval']) == 0:
                step = self.current_epoch * len(train_loader) + batch_idx
                # 记录训练损失和指标到 TensorBoard
                self.writer.add_scalar('train/loss', float(loss.item()), step)
                self.writer.add_scalar('train/dice_hard', float(dice_score_hard.item()), step)

        n = max(1, len(train_loader)) # 避免除零，确保至少为 1

        avg_loss = total_loss / n
        avg_dice_hard = total_dice_hard / n
        return avg_loss, avg_dice_hard

    @torch.no_grad()
    def validate(self, val_loader) -> Tuple[float, float]:
        self.model.eval()

        total_loss = 0.0
        total_dice_hard = 0.0

        pbar = tqdm(val_loader, desc='Validation')
        for batch in pbar:
            logits, gt_mask = self._forward_batch(batch)

            loss = self.criterion(logits, gt_mask)
            dice_hard = 1- self.Dice_loss(logits, gt_mask, type="hard")

            total_loss += float(loss.item())
            total_dice_hard += float(dice_hard.item())

            pbar.set_postfix({
                'val_loss': float(loss.item()),
                'val_dice_hard': float(dice_hard.item()),
            })

        n = max(1, len(val_loader))
        return total_loss / n, total_dice_hard / n

    @torch.no_grad()
    def test(self, test_loader) -> Tuple[float, float]:
        self.model.eval()

        total_loss = 0.0
        total_dice_hard = 0.0
        results = []

        pbar = tqdm(test_loader, desc='Testing')
        for batch in pbar:
            logits, gt_mask = self._forward_batch(batch)

            loss = self.criterion(logits, gt_mask)
            dice_hard = 1 - self.Dice_loss(logits, gt_mask, type="hard")

            total_loss += float(loss.item())
            total_dice_hard += float(dice_hard.item())

            pbar.set_postfix({
                'test_loss': float(loss.item()),
                'test_dice_hard': float(dice_hard.item()),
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
                'dice_hard': float(dice_hard.item()),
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

        return avg_loss, avg_dice

# -------------------------
# Checkpoints：保存和加载模型权重、优化器状态、调度器状态，以及训练状态（当前 epoch、最佳指标等），支持旧格式权重的兼容加载。
# -------------------------
    def save_checkpoint(self, epoch: int, dice: float, loss: Optional[float] = None, is_best: bool = False) -> None:
        ckpt_path = os.path.join(self.config['train']['checkpoint_dir'], f'checkpoint_epoch_{epoch}.pth')
        # 保存模型权重、优化器状态、调度器状态，以及当前 epoch 和指标等训练状态，方便后续恢复训练或分析
        payload = {
            'epoch': int(epoch),
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict() if getattr(self, 'optimizer', None) else None,
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler is not None else None,
            'dice_hard': float(dice),
            'loss': float(loss) if loss is not None else None,
            'config': self.config,
        }
        torch.save(payload, ckpt_path)

        if is_best:
            best_path = os.path.join(self.config['train']['checkpoint_dir'], 'best_model.pth')
            torch.save(payload, best_path)
            print(f'Saved best model with Dice(Hard): {dice:.4f}')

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
        self.best_dice = float(checkpoint['dice_fg']) or self.best_dice
        self.best_loss = float(checkpoint['loss']) or self.best_loss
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

            # 训练一个epoch，返回平均损失和硬 Dice 分数
            train_loss, train_dice_hard = self.train_epoch(train_loader)

            val_loss, val_dice = 0.0, 0.0 #初始化评价参数
            if val_loader and (epoch + 1) % self.eval_interval == 0:
                val_loss, val_dice = self.validate(val_loader)

            if self.scheduler is not None:
                self.scheduler.step()

            self.writer.add_scalar('epoch/train_loss', train_loss, epoch)
            self.writer.add_scalar('epoch/train_dice_hard', train_dice_hard, epoch)

            if val_loader and (epoch + 1) % self.eval_interval == 0:
                self.writer.add_scalar('epoch/val_loss', val_loss, epoch)
                self.writer.add_scalar('epoch/val_dice_hard', val_dice, epoch)

            print('\nEpoch Summary:')
            print(f'Train Loss: {train_loss:.4f}, Train Dice(Hard): {train_dice_hard:.4f}')
            if val_loader and (epoch + 1) % self.eval_interval == 0:
                print(f'Val Loss: {val_loss:.4f}, Val Dice(Hard): {val_dice:.4f}')

            # 定期保存
            if (epoch + 1) % int(self.config['train']['save_interval']) == 0:
                save_dice = val_dice if val_loader and (epoch + 1) % self.eval_interval == 0 else train_dice_hard
                save_loss = val_loss if val_loader and (epoch + 1) % self.eval_interval == 0 else train_loss
                self.save_checkpoint(epoch + 1, save_dice, loss=save_loss, is_best=False)

            # 保存 best：以 val_dice_hard 为主，val_loss 为辅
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