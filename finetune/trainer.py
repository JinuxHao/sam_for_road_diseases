"""训练器类，用于微调SAM 模型"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import os
from datetime import datetime
from torch.utils.tensorboard.writer import SummaryWriter
import numpy as np
import json
import torch.nn.functional as F

# from data_Process.prompt_predictor import PromptPredictor
from segment_anything import SamPredictor # type: ignore

class SAMTrainer:
    def __init__(self, model, config_path):
        """
        初始化训练器
        
        Args:
            model: SAM 模型
            config_path: 配置文件路径
        """
        self.model = model
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device) 
        
        # 加载配置
        self.config = config_path        

        # 冻结部分参数
        self.freeze_parameters()
        
        
        # 设置损失函数
        self.criterion = self.total_loss

        # 创建输出目录
        os.makedirs(self.config['train']['checkpoint_dir'], exist_ok=True)
        os.makedirs(self.config['train']['log_dir'], exist_ok=True)
        
        # 设置 TensorBoard
        log_dir = os.path.join(self.config['train']['log_dir'], 
                              datetime.now().strftime('%Y%m%d_%H%M%S'))
        self.writer = SummaryWriter(log_dir)
        
        self.current_epoch = 0 
        self.best_loss = float('inf') # 初始化最佳损失为正无穷
        self.best_dice = 0.0 # 初始化最佳 Dice 分数为 0.0

        # 评估间隔
        self.eval_interval = self.config['train'].get('eval_interval', 1)
        
        # 初始化 PromptPredictor
        # self.prompt_predictor = PromptPredictor(self.model, SamPredictor(self.model))
        # embed_dim = self.model.prompt_encoder.embed_dim if hasattr(self.model.prompt_encoder, 'embed_dim') else 256
        # self.prompt_predictor = PromptPredictor(image_embed_dim=embed_dim, feature_dim=128).to(self.device)
        # self.max_prompts = 5  # 每张图最大点数，可调

        # 设置优化器
        self.setup_optimizer()


    def freeze_parameters(self):
        """根据配置冻结参数"""
        freeze_config = self.config['model']['freeze']

        # 先冻结所有骨干网络
        for name, param in self.model.named_parameters():
            param.requires_grad = False


        # 根据配置适当解冻
        if freeze_config['image_encoder'] == False:
            for param in self.model.image_encoder.parameters():
                param.requires_grad = True
            print("Training image encoder")

        if freeze_config['prompt_encoder'] == False:
            for param in self.model.prompt_encoder.parameters():
                param.requires_grad = True
            print("Training prompt encoder")

        if freeze_config['mask_decoder'] == False:
            for param in self.model.mask_decoder.parameters():
                param.requires_grad = True
            print("Training mask decoder")
    
    
    def setup_optimizer(self):
        """设置优化器和学习率调度器"""
        # 只训练需要梯度的参数
        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        # trainable_params += list(self.prompt_predictor.parameters())
        
        optimizer_config = self.config['optimizer']

        lr = float(optimizer_config.get('learning_rate', 1e-4))
        betas = tuple(optimizer_config.get('betas', [0.9, 0.999]))
        weight_decay = float(optimizer_config.get('weight_decay', 1e-4))

        if optimizer_config['type'] == 'AdamW': #使用 AdamW 优化器
            self.optimizer = optim.AdamW(
                params=trainable_params,
                lr=lr,
                betas=betas,
                weight_decay=weight_decay
            )
        else:
            self.optimizer = optim.Adam(
                params=trainable_params,
                lr=lr,
                betas=betas,
                weight_decay=weight_decay
            )
        
        # 学习率调度器
        scheduler_config = self.config.get('scheduler', {})
        if scheduler_config.get('type') == 'cosine':
            self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=self.config['train']['epochs'],
                eta_min=scheduler_config.get('min_lr', 1e-6),
                last_epoch=scheduler_config.get('last_epoch', -1),
            )
        else:
            step_size = scheduler_config.get('step_size', 10)
            gamma = scheduler_config.get('gamma', 0.1)
            self.scheduler = optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=step_size,
                gamma=gamma
            )
    

    def dice_score(self, pred, target, smooth=1e-4):
        """
        计算Dice分数，用于评估
        """
        pred = torch.sigmoid(pred)

        pred_flat = pred.view(-1)
        target_flat = target.view(-1)

        intersection = (pred_flat * target_flat).sum()
        union = pred_flat.sum() + target_flat.sum()
        dice = (2. * intersection + smooth) / (union + smooth)
        return dice

    def dice_score_fg(self, pred, target, smooth=1e-6):
        """纯前景 Dice 分数（用于显示/评估），pred 输入为 logits。

        说明：
        - 只对前景(1)的重叠进行度量，更符合分割任务直觉。
        - 当 target 全为背景时，返回 1.0（可视为“没有前景且也无误检”的理想情况）。
        """
        prob = torch.sigmoid(pred) # 将 logits 转换为概率
        pred_bin = (prob > 0.5).float() # 二值化预测
        target = target.float() # 确保 target 是 float 类型，便于计算交集和并集

        pred_flat = pred_bin.contiguous().view(-1) # 展平预测
        target_flat = target.contiguous().view(-1) # 展平目标

        # 如果没有任何前景像素，则把 Dice 视为 1（也可以改成 0，取决于你的评估习惯）
        if target_flat.sum() == 0:
            return torch.tensor(1.0, device=pred.device)

        inter = (pred_flat * target_flat).sum() # 交集
        denom = pred_flat.sum() + target_flat.sum() # 预测和目标的前景像素总数
        dice = (2.0 * inter + smooth) / (denom + smooth) # 计算 Dice 分数
        return dice

    def BCE_loss(self, pred, target):
        """二分类交叉熵损失（输入为 logits），带动态 pos_weight。

        动态 pos_weight = neg / (pos + eps)，对前景稀少的道路病害分割更稳。
        """
        target = target.float()
        with torch.no_grad():
            pos = target.sum() # 前景像素数量
            neg = target.numel() - pos # 背景像素数量
            # 避免除零与过大权重
            pos_weight = (neg / (pos + 1e-6)).clamp(min=1.0, max=50.0)
        return F.binary_cross_entropy_with_logits(pred, target, pos_weight=pos_weight)


    def focal_loss(self, pred, target, alpha=0.8, gamma=2.0, reduction='mean'):
        """
        Focal Loss（适用于极度不平衡分割，输入为logits）
        alpha: 正样本权重
        gamma: 难易样本调节因子
        """
        pred_prob = torch.sigmoid(pred)
        pt = pred_prob * target + (1 - pred_prob) * (1 - target)
        focal_weight = alpha * target + (1 - alpha) * (1 - target)
        loss = -focal_weight * (1 - pt) ** gamma * torch.log(pt + 1e-8)
        if reduction == 'mean':
            return loss.mean()
        elif reduction == 'sum':
            return loss.sum()
        else:
            return loss
    
    def iou_loss(self, pred, target, smooth=1e-6):
        """IoU损失（Jaccard Loss），适用于二值分割，输入为 logits。

        smooth 用一个小正数更适合小目标。
        """
        pred = torch.sigmoid(pred)
        pred_flat = pred.contiguous().view(-1)
        target_flat = target.contiguous().view(-1).float()
        intersection = (pred_flat * target_flat).sum()
        union = pred_flat.sum() + target_flat.sum() - intersection
        iou = (intersection + smooth) / (union + smooth)
        return 1.0 - iou
    
    def dice_loss(self, pred, target, weight_fg=0.95, weight_bg=0.05, smooth=1e-4):
        """加权 Dice 损失（前景/背景加权，输入为 logits）。

        说明：
        - 默认背景权重降低到 0.05，减少“背景很容易优化”导致 Dice(FG) 不升的问题。
        """
        pred_prob = torch.sigmoid(pred)

        pred_flat = pred_prob.contiguous().view(-1)
        target_flat = target.contiguous().view(-1).float()

        # 前景
        inter_fg = (pred_flat * target_flat).sum()
        denom_fg = pred_flat.sum() + target_flat.sum()
        dice_fg = (2.0 * inter_fg + smooth) / (denom_fg + smooth)

        # 背景
        pred_bg = 1.0 - pred_flat
        target_bg = 1.0 - target_flat
        inter_bg = (pred_bg * target_bg).sum()
        denom_bg = pred_bg.sum() + target_bg.sum()
        dice_bg = (2.0 * inter_bg + smooth) / (denom_bg + smooth)

        w_sum = float(weight_fg + weight_bg)
        if w_sum <= 0:
            weight_fg, weight_bg = 0.95, 0.05
            w_sum = 1.0

        dice = (weight_fg * dice_fg + weight_bg * dice_bg) / w_sum
        return 1.0 - dice

    def total_loss(self, pred, target):
        """组合损失：四种损失都参与，但更偏向提升 Dice(FG)。"""
        # 更偏向 Dice 的权重分配（四者都参与）
        dice_weight = 0.45
        bce_weight = 0.30
        focal_weight = 0.15
        iou_weight = 0.10

        dice_loss = self.dice_loss(pred, target)
        bce_loss = self.BCE_loss(pred, target)
        focal_loss = self.focal_loss(pred, target)
        iou_loss = self.iou_loss(pred, target)

        return (
            dice_weight * dice_loss
            + bce_weight * bce_loss
            + focal_weight * focal_loss
            + iou_weight * iou_loss
        )

    # def prepare_points(self, candidates, batch_size, device):
    #     """将PromptPredictor输出的点转换为SAM prompt_encoder需要的格式"""
    #     all_coords, all_labels = [], []
    #     for i in range(batch_size):
    #         coords, confs = candidates[i]
    #         if len(coords) == 0:
    #             coords = np.array([[32, 32]])  # 特征图中心点
    #         else:
    #             zipped = sorted(zip(coords, confs), key=lambda x: x[1], reverse=True)
    #             coords = np.array([x[0] for x in zipped[:self.max_prompts]])
    #         # 缩放到原图尺度（假设1024/64=16）
    #         coords = coords * 16 + 8
    #         coords_tensor = torch.tensor(coords, dtype=torch.float32, device=device)
    #         num_points = coords_tensor.shape[0]
    #         if num_points < self.max_prompts:
    #             pad = torch.zeros((self.max_prompts - num_points, 2), device=device)
    #             coords_tensor = torch.cat([coords_tensor, pad], dim=0)
    #             labels = torch.cat([
    #                 torch.ones(num_points, dtype=torch.long, device=device),
    #                 torch.full((self.max_prompts - num_points,), -1, dtype=torch.long, device=device)
    #             ], dim=0)
    #         else:
    #             labels = torch.ones(self.max_prompts, dtype=torch.long, device=device)
    #         all_coords.append(coords_tensor)
    #         all_labels.append(labels)
    #     return torch.stack(all_coords), torch.stack(all_labels)

    def train_epoch(self, train_loader):
        """训练一个 epoch"""
        self.model.train() # 切换到训练模式
        # self.prompt_predictor.train()
        
        # 记录总损失和总 Dice 分数，用于计算平均值
        total_loss = 0
        total_dice = 0
        
        pbar = tqdm(train_loader, desc=f"Epoch {self.current_epoch+1}") # 进度条
        for batch_idx, batch in enumerate(pbar):
            # 移动到设备
            image = batch['image'].to(self.device)
            batch_size = image.shape[0] # 获取当前批次大小

            gt_mask = batch['mask'].to(self.device)
            point_coords = batch['point_coords'].to(self.device)
            point_labels = batch['point_labels'].to(self.device)
            bbox = batch['bbox'].to(self.device)

            # --- 使用PromptPredictor生成点 ---
            image_embeddings = self.model.image_encoder(image)
            # confidence_map = self.prompt_predictor(image_embeddings)
            # prompt_candidates = self.prompt_predictor.get_prompt_candidates(confidence_map, confidence_threshold=0.8)
            # point_coords, point_labels = self._prepare_points(prompt_candidates, batch_size, self.device)

            # 稀疏提示
            sparse_embeddings, dense_embeddings = self.model.prompt_encoder(
                points=(point_coords, point_labels),
                boxes=bbox,
                masks=None
            )

            # 预测 mask（low_res_masks 为 logits）
            low_res_masks, iou_predictions = self.model.mask_decoder(
                image_embeddings=image_embeddings,
                image_pe=self.model.prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse_embeddings,
                dense_prompt_embeddings=dense_embeddings,
                multimask_output=False
            )

            # 将 low_res_masks 插值到 gt_mask 尺寸，确保损失函数输入确实是 logits
            logits = F.interpolate(
                low_res_masks,
                size=gt_mask.shape[-2:],
                mode='bilinear',
                align_corners=False
            )

            # 计算损失（criterion 内部按 logits 设计：dice/bce/focal/iou）
            seg_loss = self.criterion(logits, gt_mask)

            # 计算 PromptPredictor 的损失（与 GT mask 的 MSE）
            # gt_mask_small = F.interpolate(gt_mask, size=(64, 64), mode='bilinear', align_corners=False)
            # prompt_loss = F.mse_loss(confidence_map, gt_mask_small)
            # loss = seg_loss + 0.1 * prompt_loss
            loss = seg_loss
            
            # 反向传播
            self.optimizer.zero_grad() # 清空梯度
            loss.backward()
            self.optimizer.step()
            
            # 计算指标：显示“纯前景Dice”
            with torch.no_grad():
                dice = self.dice_score_fg(logits, gt_mask)

            total_loss += loss.item()
            total_dice += dice.item()
            
            # 更新进度条
            pbar.set_postfix({
                'loss': loss.item(),
                'dice': dice.item(),
                'lr': self.optimizer.param_groups[0]['lr']
            })
            
            # 记录到 TensorBoard
            if batch_idx % self.config['train']['log_interval'] == 0:
                step = self.current_epoch * len(train_loader) + batch_idx
                self.writer.add_scalar('train/loss', loss.item(), step)
                self.writer.add_scalar('train/dice_fg', dice.item(), step)
        
        avg_loss = total_loss / len(train_loader)
        avg_dice = total_dice / len(train_loader)
        
        return avg_loss, avg_dice
            
    
    def validate(self, val_loader):
        """验证"""
        self.model.eval() # 使用评估模式
        # self.prompt_predictor.eval() 
        total_loss = 0
        total_dice = 0
        
        with torch.no_grad():
            pbar = tqdm(val_loader, desc="Validation")
            for batch in pbar:
                image = batch['image'].to(self.device)
                gt_mask = batch['mask'].to(self.device)

                image_embeddings = self.model.image_encoder(image)

                bbox = batch['bbox'].to(self.device)
                point_coords = batch['point_coords'].to(self.device)
                point_labels = batch['point_labels'].to(self.device)
                
                sparse_embeddings, dense_embeddings = self.model.prompt_encoder(
                    points=(point_coords, point_labels),
                    boxes=bbox,
                    masks=None
                )
                
                low_res_masks, iou_predictions = self.model.mask_decoder(
                    image_embeddings=image_embeddings,
                    image_pe=self.model.prompt_encoder.get_dense_pe(),
                    sparse_prompt_embeddings=sparse_embeddings,
                    dense_prompt_embeddings=dense_embeddings,
                    multimask_output=False
                )

                logits = F.interpolate(
                    low_res_masks,
                    size=gt_mask.shape[-2:],
                    mode='bilinear',
                    align_corners=False
                )
                
                loss = self.criterion(logits, gt_mask)
                dice = self.dice_score_fg(logits, gt_mask)
                
                total_loss += loss.item()
                total_dice += dice.item()
                
                pbar.set_postfix({
                    'val_loss': loss.item(),
                    'val_dice_fg': dice.item()
                })
        
        avg_loss = total_loss / len(val_loader)
        avg_dice = total_dice / len(val_loader)
        
        return avg_loss, avg_dice

    def save_checkpoint(self, epoch, dice, is_best=False):
        """保存检查点"""
        checkpoint_path = os.path.join(
            self.config['train']['checkpoint_dir'],
            f'checkpoint_epoch_{epoch}.pth'
        )
        
        torch.save(self.model.state_dict(), checkpoint_path)
        
        if is_best:
            best_path = os.path.join(
                self.config['train']['checkpoint_dir'],
                'best_model.pth'
            )
            torch.save(self.model.state_dict(), best_path)
            print(f"Saved best model with Dice(FG): {dice:.4f}")

    def load_checkpoint(self, checkpoint_path):
        """加载检查点
        
        Args:
            checkpoint_path: 检查点路径
        """
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
                
        if checkpoint['scheduler_state_dict'] and self.scheduler:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
                
        self.current_epoch = checkpoint['epoch']
        self.best_loss = checkpoint['loss']

                

    def train(self, train_loader, val_loader=None):
        """主训练循环"""
        num_epochs = self.config['train']['epochs']
        
        for epoch in range(self.current_epoch, num_epochs):
            self.current_epoch = epoch
            
            print(f"\n{'='*50}") # 打印分割线
            print(f"Epoch {epoch+1}/{num_epochs}")
            print(f"{'='*50}") 
            
            # 进行一次训练 epoch
            train_loss, train_dice = self.train_epoch(train_loader)
            
            # 验证（根据间隔）
            val_loss, val_dice = 0, 0 # 防止除零错误
            if val_loader and (epoch + 1) % self.eval_interval == 0:
                val_loss, val_dice = self.validate(val_loader)
            
            # 更新学习率
            if self.scheduler:
                if self.scheduler.eta_min is not None: #type: ignore
                    self.scheduler.eta_min = float(self.scheduler.eta_min) #type: ignore
                self.scheduler.step()
            
            # 记录到TensorBoard
            self.writer.add_scalar('epoch/train_loss', train_loss, epoch)
            self.writer.add_scalar('epoch/train_dice', train_dice, epoch)
            if val_loader and (epoch + 1) % self.eval_interval == 0:
                self.writer.add_scalar('epoch/val_loss', val_loss, epoch)
                self.writer.add_scalar('epoch/val_dice', val_dice, epoch)
            
            # 打印统计信息
            print(f"\nEpoch {epoch+1} Summary:")
            print(f"Train Loss: {train_loss:.4f}, Train Dice: {train_dice:.4f}")
            if val_loader and (epoch + 1) % self.eval_interval == 0:
                print(f"Val Loss: {val_loss:.4f}, Val Dice: {val_dice:.4f}")
            
            # 保存检查点
            if (epoch + 1) % self.config['train']['save_interval'] == 0:
                save_dice = val_dice if val_loader and (epoch + 1) % self.eval_interval == 0 else train_dice
                self.save_checkpoint(epoch + 1, save_dice)

            # 保存最佳模型（仅在验证时）：以 val_dice_fg 为主，val_loss 为辅
            if val_loader and (epoch + 1) % self.eval_interval == 0:
                dice_eps = 1e-4
                is_better_dice = val_dice > (self.best_dice + dice_eps)
                is_tie_dice = abs(val_dice - self.best_dice) <= dice_eps
                is_better_loss = val_loss < self.best_loss

                if is_better_dice or (is_tie_dice and is_better_loss):
                    self.best_dice = float(val_dice)
                    self.best_loss = float(val_loss)
                    self.save_checkpoint(epoch + 1, val_dice, is_best=True)

        self.writer.close()
        print("Training completed!")

    def test(self, test_loader):
        """在测试集上评估"""
        self.model.eval()
        # self.prompt_predictor.eval()
        total_loss = 0
        total_dice = 0
        results = []
        
        with torch.no_grad():
            pbar = tqdm(test_loader, desc="Testing")
            for batch in pbar:
                #与validate类似的计算
                image = batch['image'].to(self.device)
                gt_mask = batch['mask'].to(self.device)

                image_embeddings = self.model.image_encoder(image)
                # confidence_map = self.prompt_predictor(image_embeddings)
                # prompt_candidates = self.prompt_predictor.get_prompt_candidates(confidence_map, confidence_threshold=0.3)
                # point_coords, point_labels = self.prepare_points(prompt_candidates, image.shape[0], self.device)
                point_coords = batch['point_coords'].to(self.device)
                point_labels = batch['point_labels'].to(self.device)

                bbox = batch['bbox'].to(self.device)

                sparse_embeddings, dense_embeddings = self.model.prompt_encoder(
                    points=(point_coords, point_labels),
                    boxes=bbox,
                    masks=None
                )
                
                low_res_masks, iou_predictions = self.model.mask_decoder(
                    image_embeddings=image_embeddings,
                    image_pe=self.model.prompt_encoder.get_dense_pe(),
                    sparse_prompt_embeddings=sparse_embeddings,
                    dense_prompt_embeddings=dense_embeddings,
                    multimask_output=False
                )

                logits = F.interpolate(
                    low_res_masks,
                    size=gt_mask.shape[-2:],
                    mode='bilinear',
                    align_corners=False
                )
                
                loss = self.criterion(logits, gt_mask)
                dice = self.dice_score_fg(logits, gt_mask)
                
                total_loss += loss.item()
                total_dice += dice.item()
                
                pbar.set_postfix({
                    'test_loss': loss.item(),
                    'test_dice_fg': dice.item()
                })

                # 保存结果用于分析
                results.append({
                    'image_id': batch['image_id'].item(),
                    'annotation_id': batch['annotation_id'].item(),
                    'loss': loss.item(),
                    'dice_fg': dice.item()
                })

        avg_loss = total_loss / len(test_loader)
        avg_dice = total_dice / len(test_loader)

        # 保存测试结果
        test_results = {
            'avg_loss': avg_loss,
            'avg_dice_fg': avg_dice,
            'results': results,
            'config': self.config
        }

        results_file = os.path.join(
            self.config['train']['checkpoint_dir'],
            'test_results.json'
        )
        with open(results_file, 'w') as f:
            json.dump(test_results, f, indent=2)

        print(f"\nTest Results:")
        print(f"Average Loss: {avg_loss:.4f}")
        print(f"Average Dice(FG): {avg_dice:.4f}")
        print(f"Results saved to {results_file}")

        return avg_loss, avg_dice