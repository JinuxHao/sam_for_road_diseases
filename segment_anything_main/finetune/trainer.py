"""训练器类，用于微调SAM模型"""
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


class SAMTrainer:
    def __init__(self, model, config_path):
        """
        初始化训练器
        
        Args:
            model: SAM模型
            config_path: 配置文件路径
        """
        self.model = model
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device) 
        
        # 加载配置
        self.config = config_path

        # 冻结部分参数
        self.freeze_parameters()
        
        # 设置优化器
        self.setup_optimizer()
        
        # 设置损失函数
        self.criterion = self.total_loss

        # 创建输出目录
        os.makedirs(self.config['train']['checkpoint_dir'], exist_ok=True)
        os.makedirs(self.config['train']['log_dir'], exist_ok=True)
        
        # 设置TensorBoard
        log_dir = os.path.join(self.config['train']['log_dir'], 
                              datetime.now().strftime('%Y%m%d_%H%M%S'))
        self.writer = SummaryWriter(log_dir)
        
        self.current_epoch = 0 
        self.best_loss = float('inf')
        self.best_dice = 0.0

        # 评估间隔
        self.eval_interval = self.config['train'].get('eval_interval', 1)
    

    def freeze_parameters(self):
        """根据配置冻结参数"""
        freeze_config = self.config['model']['freeze']

        # 冻结骨干网络
        for name, param in self.model.image_encoder.named_parameters():
            param.requires_grad = False


        # 根据配置适当解冻
        if freeze_config.get('image_encoder', True):
            for param in self.model.image_encoder.parameters():
                param.requires_grad = True
            print("Training image encoder")

        if freeze_config.get('prompt_encoder', True):
            for param in self.model.prompt_encoder.parameters():
                param.requires_grad = True
            print("Training prompt encoder")

        if freeze_config.get('mask_decoder', True):
            for param in self.model.mask_decoder.parameters():
                param.requires_grad = True
            print("Training mask decoder")
    
    
    def setup_optimizer(self):
        """设置优化器和学习率调度器"""
        # 只训练需要梯度的参数
        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        
        optimizer_config = self.config['optimizer']

        lr = float(optimizer_config.get('learning_rate', 1e-4))
        betas = tuple(optimizer_config.get('betas', [0.9, 0.999]))
        weight_decay = float(optimizer_config.get('weight_decay', 1e-4))

        if optimizer_config['type'] == 'AdamW': #使用AdamW优化器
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
                eta_min=scheduler_config.get('min_lr', 1e-6)
            )
        else:
            step_size = scheduler_config.get('step_size', 10)
            gamma = scheduler_config.get('gamma', 0.1)
            self.scheduler = optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=step_size,
                gamma=gamma
            )
    

    def dice_score(self, pred, target, weight_fg=0.8, weight_bg=0.2, smooth=1e-4):
        """
        计算Dice分数，用于评估
        """
        pred = torch.sigmoid(pred) # 将预测值转换为概率

        pred_flat = pred.view(-1)
        target_flat = target.view(-1) #将二值掩码展平为一维

        fg_mask = target_flat == 1
        bg_mask = target_flat == 0 #前景为1，背景为0

        intersection_fg = (pred_flat[fg_mask] * target_flat[fg_mask]).sum() #前景交集
        union_fg = pred_flat[fg_mask].sum() + target_flat[fg_mask].sum() #前景并集
        dice_fg = (2. * intersection_fg + smooth) / (union_fg + smooth) #前景Dice分数

        intersection_bg = (pred_flat[bg_mask] * target_flat[bg_mask]).sum()
        union_bg = pred_flat[bg_mask].sum() + target_flat[bg_mask].sum()
        dice_bg = (2. * intersection_bg + smooth) / (union_bg + smooth) #背景Dice分数

        dice = weight_fg * dice_fg + weight_bg * dice_bg
        return dice

    def dice_loss(self, pred, target, smooth=1e-4):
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

    def BCE_loss(self, pred, target):
        """
        二分类交叉熵损失（输入为logits）
        """
        return F.binary_cross_entropy_with_logits(pred, target)


    def focal_loss(self, pred, target, alpha=0.25, gamma=2.0, reduction='mean'):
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
    
    def iou_loss(self, pred, target, smooth=1e-4):
        """
        IoU损失（Jaccard Loss），适用于二值分割，输入为logits
        """
        pred = torch.sigmoid(pred)
        pred_flat = pred.view(-1)
        target_flat = target.view(-1)
        intersection = (pred_flat * target_flat).sum()
        union = pred_flat.sum() + target_flat.sum() - intersection
        iou = (intersection + smooth) / (union + smooth)
        return 1 - iou
    
    def total_loss(self, pred, target):
        dice_weight = 0.25
        bce_weight = 0.25
        focal_weight = 0.25
        iou_weight = 0.25

        dice_loss = self.dice_loss(pred, target)
        bce_loss = self.BCE_loss(pred, target)
        focal_loss = self.focal_loss(pred, target)
        iou_loss = self.iou_loss(pred, target)

        total_loss = (dice_weight * dice_loss +
                      bce_weight * bce_loss +
                      focal_weight * focal_loss +
                      iou_weight * iou_loss)
        
        return total_loss

    def train_epoch(self, train_loader):
        """训练一个epoch"""
        self.model.train() # 切换到训练模式
        
        # 记录总损失和总Dice分数，用于计算平均值
        total_loss = 0
        total_dice = 0
        
        pbar = tqdm(train_loader, desc=f"Epoch {self.current_epoch}") # 进度条
        for batch_idx, batch in enumerate(pbar):
            # 移动到设备
            image = batch['image'].to(self.device)
            batch_size = image.shape[0] # 获取当前批次大小

            gt_mask = batch['mask'].to(self.device)
            point_coords = batch['point_coords'].to(self.device)
            point_labels = batch['point_labels'].to(self.device)
            bbox = batch['bbox'].to(self.device)

            # 查看输入数据的形状
            # print("图片尺寸：", image.shape)# 应是[batch_size, 3, 1024, 1024]
            # print("掩码尺寸：", gt_mask.shape)# 应是[batch_size, 1, 1024, 1024]（二值掩码）
            # print("掩码均值:", gt_mask.mean())   # 若均值≈0，说明病害区域占比极低

            # 前向传播
            image_embeddings = self.model.image_encoder(image)
            
            # 稀疏提示
            sparse_embeddings, dense_embeddings = self.model.prompt_encoder(
                points=(point_coords, point_labels),
                boxes=bbox,
                masks=None
            )

            # print("image_embeddings:", image_embeddings.shape)
            # print("sparse_embeddings:", sparse_embeddings.shape)
            # print("dense_embeddings:", dense_embeddings.shape)
            

            # 预测mask
            low_res_masks, iou_predictions = self.model.mask_decoder(
                image_embeddings=image_embeddings,
                image_pe=self.model.prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse_embeddings,
                dense_prompt_embeddings=dense_embeddings,
                multimask_output=False
            )
            
            # 上采样到原始大小
            masks = self.model.postprocess_masks(
                low_res_masks,
                input_size=(1024, 1024),
                original_size=tuple(batch['original_size'][0].numpy())
            )
            
            # 计算损失
            loss = self.criterion(masks, gt_mask)
            
            # 反向传播
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            # 计算Dice系数
            with torch.no_grad():
                pred_mask = (masks > 0).float()
                dice = self.dice_score(pred_mask, gt_mask)
            
            total_loss += loss.item()
            total_dice += dice.item()
            
            # 更新进度条
            pbar.set_postfix({
                'loss': loss.item(),
                'dice': dice.item(),
                'lr': self.optimizer.param_groups[0]['lr']
            })
            
            # 记录到TensorBoard
            if batch_idx % self.config['train']['log_interval'] == 0:
                step = self.current_epoch * len(train_loader) + batch_idx
                self.writer.add_scalar('train/loss', loss.item(), step)
                self.writer.add_scalar('train/dice', dice.item(), step)
                self.writer.add_scalar('train/lr', self.optimizer.param_groups[0]['lr'], step)
        
        avg_loss = total_loss / len(train_loader)
        avg_dice = total_dice / len(train_loader)
        
        return avg_loss, avg_dice
    
    def validate(self, val_loader):
        """验证"""
        self.model.eval()
        total_loss = 0
        total_dice = 0
        
        with torch.no_grad():
            pbar = tqdm(val_loader, desc="Validation")
            for batch in pbar:
                image = batch['image'].to(self.device)
                gt_mask = batch['mask'].to(self.device)
                point_coords = batch['point_coords'].to(self.device)
                point_labels = batch['point_labels'].to(self.device)
                bbox = batch['bbox'].to(self.device)
                
                # 前向传播
                image_embeddings = self.model.image_encoder(image)
                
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
                
                masks = self.model.postprocess_masks(
                    low_res_masks,
                    input_size=(1024, 1024),
                    original_size=tuple(batch['original_size'][0].numpy())
                )
                
                loss = self.criterion(masks, gt_mask)
                pred_mask = (masks > 0).float()
                dice = self.dice_score(pred_mask, gt_mask)
                
                total_loss += loss.item()
                total_dice += dice.item()
                
                pbar.set_postfix({
                    'val_loss': loss.item(),
                    'val_dice': dice.item()
                })
        
        avg_loss = total_loss / len(val_loader)
        avg_dice = total_dice / len(val_loader)
        
        return avg_loss, avg_dice
    
    def save_checkpoint(self, epoch, loss, is_best=False):
        """保存检查点"""
        # checkpoint = {
        #     'epoch': epoch,
        #     'model_state_dict': self.model.state_dict(),
        #     'optimizer_state_dict': self.optimizer.state_dict(),
        #     'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
        #     'loss': loss,
        #     'config': self.config
        # }
        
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
            print(f"Saved best model with loss: {loss:.4f}")
    
    def load_checkpoint(self, checkpoint_path):
        """加载检查点"""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        if checkpoint['scheduler_state_dict'] and self.scheduler:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        self.current_epoch = checkpoint['epoch']
        self.best_loss = checkpoint['loss']
        
        print(f"Loaded checkpoint from epoch {checkpoint['epoch']}")
    

    def train(self, train_loader, val_loader=None):
        """主训练循环"""
        num_epochs = self.config['train']['epochs']
        
        for epoch in range(self.current_epoch, num_epochs):
            self.current_epoch = epoch
            
            print(f"\n{'='*50}") # 打印分割线
            print(f"Epoch {epoch+1}/{num_epochs}")
            print(f"{'='*50}") 
            
            # 训练
            train_loss, train_dice = self.train_epoch(train_loader)
            
            # 验证（根据间隔）
            val_loss, val_dice = 0, 0 # 防止除零错误
            if val_loader and (epoch + 1) % self.eval_interval == 0:
                val_loss, val_dice = self.validate(val_loader)
            
            # 更新学习率
            if self.scheduler:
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
                save_loss = val_loss if val_loader and (epoch + 1) % self.eval_interval == 0 else train_loss
                self.save_checkpoint(epoch + 1, save_loss)
            
            # 保存最佳模型（仅在验证时）
            if val_loader and (epoch + 1) % self.eval_interval == 0:
                if val_loss < self.best_loss and val_dice > self.best_dice:
                    self.best_loss = val_loss
                    self.best_dice = val_dice
                    self.save_checkpoint(epoch + 1, val_loss, is_best=True)
        
        self.writer.close()
        print("Training completed!")

    def test(self, test_loader):
        """在测试集上评估"""
        self.model.eval()
        total_loss = 0
        total_dice = 0
        results = []
        
        with torch.no_grad():
            pbar = tqdm(test_loader, desc="Testing")
            for batch in pbar:
                #与validate类似的计算
                image = batch['image'].to(self.device)
                gt_mask = batch['mask'].to(self.device)
                point_coords = batch['point_coords'].to(self.device)
                point_labels = batch['point_labels'].to(self.device)
                bbox = batch['bbox'].to(self.device)
                
                image_embeddings = self.model.image_encoder(image)
                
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
                
                masks = self.model.postprocess_masks(
                    low_res_masks,
                    input_size=(1024, 1024),
                    original_size=tuple(batch['original_size'][0].numpy())
                )
                
                loss = self.criterion(masks, gt_mask)
                pred_mask = (masks > 0).float()
                dice = self.dice_score(pred_mask, gt_mask)
                
                total_loss += loss.item()
                total_dice += dice.item()
                
                pbar.set_postfix({
                    'test_loss': loss.item(),
                    'test_dice': dice.item()
                })

                # 保存结果用于分析
                results.append({
                    'image_id': batch['image_id'].item(),
                    'annotation_id': batch['annotation_id'].item(),
                    'loss': loss.item(),
                    'dice': dice.item()
                })
        
        avg_loss = total_loss / len(test_loader)
        avg_dice = total_dice / len(test_loader)
        
        # 保存测试结果
        test_results = {
            'avg_loss': avg_loss,
            'avg_dice': avg_dice,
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
        print(f"Average Dice: {avg_dice:.4f}")
        print(f"Results saved to {results_file}")
        
        return avg_loss, avg_dice