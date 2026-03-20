"""针对于AoP的训练器类"""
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

from PromptFilter import PromptFilter
from finetune.dataset import SAMDataset

class AoPTrainer:
    def __init__(self, model, config_path):
        """
        初始化训练器
        
        Args:
            model: SAM 模型
            config_path: 配置文件路径
        """
        # 加载配置
        self.config = config_path    

        self.model = model
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        # self.model.to(self.device) 
        

        # 设置优化器
        self.optimizer = self.setup_optimizer(self.config['optimizer'])

    def setup_optimizer(self,config): 
        """设置优化器和学习率调度器"""
        # 从config中获取参数
        weight_decay = float(config.get['weight_decay'])
        lr = float(config['learning_rate'])
        betas = tuple(config['betas'])


        optimizer = optim.AdamW(
            params= self.model.parameters(),
            lr=lr,
            betas=betas,
            weight_decay=weight_decay
        )

        return optimizer


    def train(self, train_loader, val_loader):
        """
        训练模型
        
        Args:
            train_loader: 训练数据加载器
            val_loader: 验证数据加载器
        """
        # 1. 初始化组件
        model = PromptFilter().to(self.device) # 分割模型
        criterion = nn.CrossEntropyLoss()  # 任务损失
        optimizer = self.optimizer
        Epochs = self.config['train']['epochs']
        
        # 2. 训练循环
        for epoch in range(Epochs):
            model.train() # 进入训练模式
            train_loss = 0.0
            
            for batch in train_loader:
                # 处理批次数据（因collate_fn，batch是列表）
                images = torch.stack([item["image"] for item in batch]).to(self.device)
                masks = torch.stack([item["mask"] for item in batch]).to(self.device)
                
                # 前向传播
                outputs = model(images)
                loss = criterion(outputs, masks.long())
                
                # 反向传播
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
            
            # 验证阶段
            model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for batch in val_loader:
                    images = torch.stack([item["image"] for item in batch]).to(Config.DEVICE)
                    masks = torch.stack([item["mask"] for item in batch]).to(Config.DEVICE)
                    outputs = model(images)
                    loss = criterion(outputs, masks.long())
                    val_loss += loss.item()
            
            # 打印日志
            print(f"Epoch [{epoch+1}/{Config.EPOCHS}], "
                f"Train Loss: {train_loss/len(train_loader):.4f}, "
                f"Val Loss: {val_loss/len(val_loader):.4f}")
        
        # 保存模型
        torch.save(model.state_dict(), "coco_model.pth")
        print("训练完成，模型已保存为 coco_model.pth")
