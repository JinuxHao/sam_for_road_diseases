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
import torch.nn.functional as F
from torch.utils.tensorboard.writer import SummaryWriter
from tqdm import tqdm

from ReifineHead import RefineHead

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
        self.model: _SAMLikeModel = model
        self.config = config

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)

        # 融合头（refine head 不在 SAM 原模型里，需要单独管理 & 进 optimizer/checkpoint）
        self.refine_head = RefineHead(img_emb_ch=256, mid_ch=64).to(self.device)

        # 边界损失参数（兼容旧 config：没配就用默认值）
        loss_cfg = self.config['loss'] if isinstance(self.config, dict) else {}
        self.edge_loss_weight = float(loss_cfg['edge_loss_weight'])  # 0.0 可关闭
        self.edge_boost = float(loss_cfg['edge_boost'])              # B1：边界加权 BCE
        self.sobel_l1_weight = float(loss_cfg['sobel_l1_weight'])    # B2：Sobel/L1 对齐

        # 动态 pos_weight 上限（用于 BCE）
        self.pos_weight_max = float(loss_cfg['pos_weight_max']) if 'pos_weight_max' in loss_cfg else 20.0

        # 冻结/解冻（只训练 mask_decoder + refine_head；image_encoder 按配置冻结）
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

        # 优化器/调度器（需要在 freeze/refine_head 创建后）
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
        - refine_head: 始终训练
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

        # refine head 一律训练
        for param in self.refine_head.parameters():
            param.requires_grad = True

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
        self.refine_head.train()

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
                save_loss = val_loss if val_loader and (epoch + 1) % self.eval_interval == 0 else train_loss
                self.save_checkpoint(epoch + 1, loss=save_loss, is_best=False)

            # 保存 best：以 val_loss 为主
            if val_loader and (epoch + 1) % self.eval_interval == 0 and val_loss < self.best_loss:
                self.best_loss = float(val_loss)
                self.save_checkpoint(epoch + 1, loss=val_loss, is_best=True)

        self.writer.close()
        print('Training completed！')


    # -------------------------
    # Metrics & Loss ：
    # -------------------------
    @staticmethod
    def Dice_loss(
        pred_logits: torch.Tensor,
        target: torch.Tensor,
        weight_fg=None,
        weight_bg=None,
        smooth: float = 1e-6,
        type: str = "soft",
    ) -> torch.Tensor:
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
        
        inter = (pred_flat * target_flat).sum() # 交集
        union = pred_flat.sum() + target_flat.sum() # 并集（使用概率值而不是二值化结果）

        score = (2.0 * inter + smooth) / (union + smooth) # 计算得到总的 Dice 系数

        loss = 1.0 - score # Dice Loss 定义为 1 - Dice 系数
        return loss


    @staticmethod
    def _sobel_kernels(device: torch.device, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        """返回 Sobel 卷积核，用于计算边界梯度。"""
        kx = torch.tensor(
            [[[-1, 0, 1],
              [-2, 0, 2],
              [-1, 0, 1]]],
            device=device,
            dtype=dtype,
        ).unsqueeze(0)  # [1,1,3,3]
        ky = torch.tensor(
            [[[-1, -2, -1],
              [ 0,  0,  0],
              [ 1,  2,  1]]],
            device=device,
            dtype=dtype,
        ).unsqueeze(0)
        return kx, ky

    @classmethod
    def _sobel_grad_mag(cls, x: torch.Tensor) -> torch.Tensor:
        """ 计算输入 x 的 Sobel 梯度幅值，适用于边界损失中的边界对齐项。
        Args:
        x: [B,1,H,W] -> grad magnitude [B,1,H,W]
        """
        kx, ky = cls._sobel_kernels(x.device, x.dtype)
        gx = F.conv2d(x, kx, padding=1)
        gy = F.conv2d(x, ky, padding=1)
        return torch.sqrt(gx * gx + gy * gy + 1e-12)

    def edge_loss(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """边界损失：B1(边界加权 BCE) + B2(Sobel/L1 边界对齐)。都在 1024x1024 上计算。"""

        tgt = target.float()

        # B1：根据 GT 的边界区域提高权重
        with torch.no_grad():
            # 形态学梯度：maxpool - minpool
            dil = F.max_pool2d(tgt, kernel_size=3, stride=1, padding=1) # 膨胀
            ero = -F.max_pool2d(-tgt, kernel_size=3, stride=1, padding=1) # 腐蚀
            edge = (dil - ero).clamp(0, 1)  # [B,1,H,W] # 边缘
            w = 1.0 + edge * float(self.edge_boost) # 边缘权重

        bce_pix = F.binary_cross_entropy_with_logits(logits, tgt, reduction='none')
        loss_b1 = (bce_pix * w).mean()

        # B2：Sobel/L1 对齐（预测概率 vs GT）
        prob = torch.sigmoid(logits)
        grad_p = self._sobel_grad_mag(prob)
        grad_t = self._sobel_grad_mag(tgt)
        loss_b2 = F.l1_loss(grad_p, grad_t)

        return loss_b1 + float(self.sobel_l1_weight) * loss_b2

    @staticmethod
    def focal_loss(logits: torch.Tensor, target: torch.Tensor, alpha: float = 0.8, gamma: float = 2.0) -> torch.Tensor:
        """计算 Focal Loss，适用于前景/背景不平衡的情况。"""
        target_f = target.float()
        prob = torch.sigmoid(logits)

        pt = prob * target_f + (1 - prob) * (1 - target_f)
        focal_weight = alpha * target_f + (1 - alpha) * (1 - target_f)
        loss = -focal_weight * (1 - pt).pow(gamma) * torch.log(pt + 1e-8)
        return loss.mean()

    @staticmethod
    def iou_loss(logits: torch.Tensor, target: torch.Tensor, smooth: float = 1e-6) -> torch.Tensor:
        """计算 IoU Loss"""
        prob = torch.sigmoid(logits) # 将 logits 转换为概率
        prob_flat = prob.contiguous().view(-1) # 展平预测结果以计算指标
        tgt_flat = target.contiguous().view(-1).float() # 展平目标结果以计算指标，并转换为 float

        inter = (prob_flat * tgt_flat).sum() # 交集
        union = prob_flat.sum() + tgt_flat.sum() - inter # 并集（使用概率值而不是二值化结果）

        iou = (inter + smooth) / (union + smooth)
        return 1.0 - iou

    def total_loss(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        iou_w, focal_w = 0.6, 0.4  # 各损失的权重，可以根据需要调整
        edge_w = self.edge_loss_weight

        # dl = self.Dice_loss(logits, target, type="soft")
        fl = self.focal_loss(logits, target)
        il = self.iou_loss(logits, target)

        base = fl * focal_w + il * iou_w
        edge = self.edge_loss(logits, target) * edge_w

        return base + edge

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
        """对单个 batch 做一次前向，返回 (refined_logits_1024, gt_mask_1024)。"""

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

        # refine head -> [B,1,1024,1024] logits
        refined_logits = self.refine_head(low_res_masks, image_embeddings)

        return refined_logits, gt_mask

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
            'refine_head_state_dict': self.refine_head.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict() if getattr(self, 'optimizer', None) else None,
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler is not None else None,
            'loss': float(loss) if loss is not None else None,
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

        # refine head（旧 ckpt 可能没有）
        if isinstance(checkpoint, dict) and checkpoint['refine_head_state_dict'] is not None:
            self.refine_head.load_state_dict(checkpoint['refine_head_state_dict'], strict=False)

        opt_state = checkpoint['optimizer_state_dict']
        if opt_state and getattr(self, 'optimizer', None):
            self.optimizer.load_state_dict(opt_state)

        sch_state = checkpoint['scheduler_state_dict']
        if sch_state and self.scheduler is not None:
            self.scheduler.load_state_dict(sch_state)

        self.current_epoch = int(checkpoint['epoch'])
        # 兼容历史字段
        if checkpoint['dice_hard'] is not None:
            self.best_dice = float(checkpoint['dice_hard'])
        elif checkpoint['dice_fg'] is not None:
            self.best_dice = float(checkpoint['dice_fg'])

        if checkpoint['loss'] is not None:
            self.best_loss = float(checkpoint['loss'])

        print(f'Resumed from epoch={self.current_epoch}, best_dice={self.best_dice:.4f}')


    # -------------------------
    # Train / Val / Test
    # -------------------------
    def train_epoch(self, train_loader) -> Tuple[float, float]:
        # self.model.train()
        # self.refine_head.train()

        total_loss = 0.0
        total_dice_hard = 0.0

        pbar = tqdm(train_loader, desc=f"Epoch {self.current_epoch + 1}")
        for batch_idx, batch in enumerate(pbar):
            logits, gt_mask = self._forward_batch(batch)  # [B,1,1024,1024]

            loss = self.criterion(logits, gt_mask)

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            with torch.no_grad():
                # 训练过程中计算 hard Dice 以监控指标（不参与反向传播）
                dice_loss_hard = self.Dice_loss(logits, gt_mask, type="hard")
                dice_score_hard = 1.0 - dice_loss_hard

            total_loss += float(loss.item())
            total_dice_hard += float(dice_score_hard.item())

            # 实时更新进度条显示当前 batch 的 loss、dice_hard 和 lr，方便监控训练过程
            pbar.set_postfix(ordered_dict={
                'loss': float(loss.item()),
                'dice_hard': float(dice_score_hard.item()),
                'lr': self.optimizer.param_groups[0]['lr'],
            })

            # 定期记录训练日志
            if batch_idx % int(self.config['train']['log_interval']) == 0:
                step = self.current_epoch * len(train_loader) + batch_idx
                self.writer.add_scalar('train/loss', float(loss.item()), step)
                self.writer.add_scalar('train/dice_hard', float(dice_score_hard.item()), step)

        n = max(1, len(train_loader)) # 计算有效的 batch 数
        avg_loss = total_loss / n
        avg_dice_hard = total_dice_hard / n
        return avg_loss, avg_dice_hard

    @torch.no_grad()
    def validate(self, val_loader) -> Tuple[float, float]:
        self.model.eval()
        self.refine_head.eval()

        total_loss = 0.0
        total_dice_hard = 0.0

        pbar = tqdm(val_loader, desc='Validation')
        for batch in pbar:
            logits, gt_mask = self._forward_batch(batch)

            loss = self.criterion(logits, gt_mask)
            dice_hard = 1 - self.Dice_loss(logits, gt_mask, type="hard")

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
        self.refine_head.eval()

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