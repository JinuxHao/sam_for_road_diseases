"""Prompt Predictor 模块，用于生成 Prompt Confidence Map (PCM)
基于 AoP-SAM 论文实现，通过卷积网络处理图像特征生成提示置信度图
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class PromptPredictor(nn.Module):
    """Prompt Predictor - 生成 Prompt Confidence Map
    
    该模块接收 SAM 的图像编码器和原始图像输入作为输入，
    通过卷积网络处理后生成 Prompt Confidence Map，
    标识出潜在的 prompt 候选位置。
    
    Attributes:
        image_embed_dim: 图像嵌入维度
        feature_dim: 中间特征维度
        conv_layers: 卷积层序列
        confidence_head: 置信度预测头
    """
    
    def __init__(self, image_embed_dim=256, feature_dim=128):
        """初始化 Prompt Predictor
        
        Args:
            image_embed_dim: SAM 图像编码器的嵌入维度，默认为 256
            feature_dim: 中间特征维度，默认为 128
        """
        super(PromptPredictor, self).__init__()
        
        # 卷积编码器 - 处理图像特征
        self.conv_encoder = nn.Sequential(
            # 第一层卷积：保持分辨率
            nn.Conv2d(image_embed_dim, feature_dim, kernel_size=3, padding=1),
            nn.BatchNorm2d(feature_dim),
            nn.ReLU(inplace=True),
            
            # 第二层卷积：保持分辨率
            nn.Conv2d(feature_dim, feature_dim, kernel_size=3, padding=1),
            nn.BatchNorm2d(feature_dim),
            nn.ReLU(inplace=True),
            
            # 第三层卷积：下采样
            nn.Conv2d(feature_dim, feature_dim, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(feature_dim),
            nn.ReLU(inplace=True),
            
            # 第四层卷积：保持分辨率
            nn.Conv2d(feature_dim, feature_dim, kernel_size=3, padding=1),
            nn.BatchNorm2d(feature_dim),
            nn.ReLU(inplace=True),
        )
        
        # 解码器 - 上采样回原分辨率
        self.conv_decoder = nn.Sequential(
            # 上采样卷积
            nn.ConvTranspose2d(feature_dim, feature_dim, kernel_size=2, stride=2),
            nn.BatchNorm2d(feature_dim),
            nn.ReLU(inplace=True),
            
            # 输出卷积 - 生成单通道置信度图
            nn.Conv2d(feature_dim, 1, kernel_size=1),
        )
        
        # 初始化权重
        self._initialize_weights()
    
    def _initialize_weights(self):
        """初始化网络权重"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.ConvTranspose2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, image_embeddings):
        """前向传播生成 Prompt Confidence Map
        
        Args:
            image_embeddings: SAM 图像编码器输出的特征图 [B, C, H, W]
            
        Returns:
            confidence_map: Prompt Confidence Map [B, 1, H, W]，值域 [0, 1]
        """
        # 通过卷积编码器
        features = self.conv_encoder(image_embeddings)
        
        # 通过解码器上采样
        confidence_map = self.conv_decoder(features)
        
        # Sigmoid 激活到 [0, 1] 范围
        confidence_map = torch.sigmoid(confidence_map)
        
        return confidence_map
    
    def get_prompt_candidates(self, confidence_map, 
                             smoothing_factor=2, 
                             confidence_threshold=0.2,
                             prompt_spacing=2):
        """从置信度图中提取 prompt 候选点
        
        Args:
            confidence_map: Prompt Confidence Map [B, 1, H, W]
            smoothing_factor: 平滑因子，用于高斯滤波
            confidence_threshold: 置信度阈值，低于此值的点被过滤
            prompt_spacing: prompt 间距因子，控制点的密度
            
        Returns:
            prompt_coords: 候选点坐标列表 [(x, y), ...]
            prompt_confidences: 对应点的置信度分数
        """
        batch_size = confidence_map.shape[0]
        all_prompts = []
        
        for b in range(batch_size):
            cm = confidence_map[b, 0].cpu().numpy()
            
            # 应用高斯平滑
            if smoothing_factor > 0:
                from scipy.ndimage import gaussian_filter
                cm = gaussian_filter(cm, sigma=smoothing_factor)
            
            # 阈值过滤
            mask = cm > confidence_threshold
            
            # 非极大值抑制（简化版：使用池化）
            cm_tensor = torch.from_numpy(cm).unsqueeze(0).unsqueeze(0)
            pooled = F.max_pool2d(cm_tensor, kernel_size=prompt_spacing*2+1, stride=1, padding=prompt_spacing)
            nms_mask = (cm_tensor == pooled).squeeze().numpy()
            
            # 结合阈值和非极大值抑制
            final_mask = mask & nms_mask
            
            # 提取坐标
            coords = np.argwhere(final_mask > 0)
            
            # 转换为 (x, y) 格式
            prompts_b = [(coord[1], coord[0]) for coord in coords]  # (x, y)
            confidences_b = [cm[coord[0], coord[1]] for coord in coords]
            
            all_prompts.append((prompts_b, confidences_b))
        
        return all_prompts


def build_prompt_predictor(model_type='vit_b', pretrained=None):
    """构建 Prompt Predictor
    
    Args:
        model_type: SAM 模型类型 ('vit_b', 'vit_l', 'vit_h')
        pretrained: 预训练权重路径
        
    Returns:
        predictor: PromptPredictor 实例
    """
    
    image_embed_dim = 256
    
    predictor = PromptPredictor(image_embed_dim=image_embed_dim)
    
    if pretrained is not None:
        checkpoint = torch.load(pretrained, map_location='cpu')
        predictor.load_state_dict(checkpoint)
        print(f"Loaded pretrained prompt predictor from {pretrained}")
    
    return predictor


if __name__ == "__main__":
    # 测试代码
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 创建模拟输入
    batch_size = 2
    embed_dim = 768  # vit_b
    h, w = 64, 64  # SAM ViT-B 的输出特征图尺寸
    
    image_embeddings = torch.randn(batch_size, embed_dim, h, w).to(device)
    
    # 创建 predictor
    predictor = PromptPredictor(image_embed_dim=embed_dim).to(device)
    
    # 前向传播
    confidence_map = predictor(image_embeddings)
    
    print(f"Input shape: {image_embeddings.shape}")
    print(f"Output shape: {confidence_map.shape}")
    print(f"Confidence map range: [{confidence_map.min():.4f}, {confidence_map.max():.4f}]")
    
    # 测试候选点提取
    import numpy as np
    from scipy.ndimage import gaussian_filter
    
    candidates = predictor.get_prompt_candidates(
        confidence_map,
        smoothing_factor=2,
        confidence_threshold=0.2,
        prompt_spacing=2
    )
    
    for i, (coords, confs) in enumerate(candidates):
        print(f"Batch {i}: {len(coords)} prompt candidates")
        if len(coords) > 0:
            print(f"  Top 3: {list(zip(coords[:3], confs[:3]))}")
