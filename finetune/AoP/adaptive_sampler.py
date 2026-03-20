"""Adaptive Sampler and Filter (ASF) 模块
基于 AoP-SAM 论文实现，用于在推理时自适应采样和过滤 prompt 候选点
"""
import torch
import torch.nn.functional as F
import numpy as np


class AdaptiveSamplerAndFilter:
    """自适应采样和过滤器 (ASF)
    
    该模块在推理时使用，通过以下步骤工作：
    1. 从 Prompt Confidence Map 中粗采样候选点
    2. 使用第一轮生成的 mask 作为参考
    3. 计算 Prompt Elimination Map
    4. 过滤掉可能导致冗余 mask 的 prompt
    5. 仅保留必要的 prompt 进行最终预测
    
    Attributes:
        smoothing_factor: 平滑因子
        confidence_threshold: 置信度阈值
        prompt_spacing: prompt 间距因子
        elimination_threshold: 消除阈值
    """
    
    def __init__(self, 
                 smoothing_factor=2,
                 confidence_threshold=0.2,
                 prompt_spacing=2,
                 elimination_threshold=0.5):
        """初始化 ASF
        
        Args:
            smoothing_factor: 高斯平滑因子，默认为 2
            confidence_threshold: 置信度阈值，默认为 0.2
            prompt_spacing: prompt 间距因子，默认为 2
            elimination_threshold: 消除阈值，默认为 0.5
        """
        self.smoothing_factor = smoothing_factor
        self.confidence_threshold = confidence_threshold
        self.prompt_spacing = prompt_spacing
        self.elimination_threshold = elimination_threshold
    
    def compute_prompt_elimination_map(self, image_features, reference_masks):
        """计算 Prompt Elimination Map
        
        基于已生成的参考 mask，计算每个位置是否应该被消除
        通过计算图像特征与 mask 特征的余弦相似度实现
        
        Args:
            image_features: 图像特征图 [B, C, H, W]，来自 SAM 的 image encoder
            reference_masks: 参考 mask [B, N, H, W]，N 是已生成的 mask 数量
            
        Returns:
            elimination_map: Prompt Elimination Map [B, H, W]，值越高表示越应该被消除
        """
        batch_size, channels, height, width = image_features.shape
        
        # L2 归一化图像特征
        image_features_norm = F.normalize(image_features, p=2, dim=1)  # [B, C, H, W]
        
        all_elimination_maps = []
        
        for b in range(batch_size):
            num_masks = reference_masks.shape[1]
            
            if num_masks == 0:
                # 如果没有参考 mask，返回零映射
                all_elimination_maps.append(torch.zeros(height, width, device=image_features.device))
                continue
            
            # 存储每个 mask 的消除图
            elimination_maps = []
            
            for n in range(num_masks):
                # 获取第 n 个 mask
                mask_ref = reference_masks[b, n:n+1]  # [1, H, W]
                
                # 下采样 mask 到特征图尺寸
                mask_resized = F.interpolate(
                    mask_ref.unsqueeze(1).float(),  # [1, 1, H, W]
                    size=(height, width),
                    mode='bilinear',
                    align_corners=False
                ).squeeze(1)  # [1, H, W]
                
                # 二值化
                mask_resized = (mask_resized > 0.5).float()
                
                # 提取 mask 区域的特征
                mask_feature = image_features_norm[b] * mask_resized  # [C, H, W]
                
                # 全局平均池化得到 mask 的全局特征嵌入
                mask_embedding = mask_feature.view(channels, -1).mean(dim=1)  # [C]
                mask_embedding = F.normalize(mask_embedding.unsqueeze(0), p=2, dim=1)  # [1, C]
                
                # 计算图像特征与 mask 嵌入的余弦相似度
                # 将图像特征展平为 [C, H*W]
                image_flat = image_features_norm[b].view(channels, -1)  # [C, H*W]
                
                # 计算余弦相似度
                similarity = torch.matmul(mask_embedding, image_flat)  # [1, H*W]
                similarity = similarity.view(1, height, width)  # [1, H, W]
                
                elimination_maps.append(similarity.squeeze(0))
            
            # 对所有 mask 的消除图取平均
            elimination_map = torch.stack(elimination_maps).mean(dim=0)  # [H, W]
            all_elimination_maps.append(elimination_map)
        
        # 堆叠所有 batch 的消除图
        elimination_map_stack = torch.stack(all_elimination_maps, dim=0)  # [B, H, W]
        
        return elimination_map_stack
    
    def filter_prompts(self, prompt_candidates, prompt_confidences, 
                      elimination_map, reference_masks=None):
        """过滤 prompt 候选点
        
        基于 Prompt Elimination Map 过滤掉可能导致冗余 mask 的 prompt
        
        Args:
            prompt_candidates: prompt 候选点坐标列表 [(x, y), ...]
            prompt_confidences: 对应点的置信度分数列表
            elimination_map: Prompt Elimination Map [H, W]
            reference_masks: 参考 mask（可选）[N, H, W]
            
        Returns:
            filtered_prompts: 过滤后的 prompt 坐标列表
            filtered_confidences: 过滤后的置信度分数列表
        """
        if len(prompt_candidates) == 0:
            return [], []
        
        filtered_coords = []
        filtered_confs = []
        
        height, width = elimination_map.shape
        
        for coord, conf in zip(prompt_candidates, prompt_confidences):
            x, y = int(coord[0]), int(coord[1])
            
            # 确保坐标在有效范围内
            if x >= width or y >= height or x < 0 or y < 0:
                continue
            
            # 获取该位置的消除分数
            elim_score = elimination_map[y, x].item()
            
            # 如果消除分数低于阈值，保留该 prompt
            if elim_score < self.elimination_threshold:
                filtered_coords.append(coord)
                filtered_confs.append(conf)
        
        return filtered_coords, filtered_confs
    
    def sample_and_filter_iterative(self, confidence_map, image_features,
                                   max_iterations=3, min_prompts=1):
        """迭代式采样和过滤 prompt
        
        这是一个粗到细的选择过程：
        1. 从置信度图中采样初始 prompt 集合
        2. 使用这些 prompt 生成 mask
        3. 基于生成的 mask 计算 elimination map
        4. 过滤掉冗余 prompt
        5. 重复步骤 2-4 直到收敛或达到最大迭代次数
        
        Args:
            confidence_map: Prompt Confidence Map [1, 1, H, W]
            image_features: 图像特征图 [1, C, H, W]
            max_iterations: 最大迭代次数，默认为 3
            min_prompts: 最小保留 prompt 数量，默认为 1
            
        Returns:
            final_prompts: 最终保留的 prompt 坐标列表
            iteration_data: 每次迭代的数据记录
        """
        iteration_data = []
        remaining_prompts = None
        remaining_confs = None
        
        for iteration in range(max_iterations):
            # 第一次迭代：从置信度图中采样
            if iteration == 0:
                from scipy.ndimage import gaussian_filter
                
                cm = confidence_map[0, 0].cpu().numpy()
                
                # 应用高斯平滑
                if self.smoothing_factor > 0:
                    cm = gaussian_filter(cm, sigma=self.smoothing_factor)
                
                # 阈值过滤
                mask = cm > self.confidence_threshold
                
                # 非极大值抑制
                cm_tensor = torch.from_numpy(cm).unsqueeze(0).unsqueeze(0)
                pooled = F.max_pool2d(
                    cm_tensor, 
                    kernel_size=self.prompt_spacing*2+1, 
                    stride=1, 
                    padding=self.prompt_spacing
                )
                nms_mask = (cm_tensor == pooled).squeeze().numpy()
                
                # 结合阈值和非极大值抑制
                final_mask = mask & nms_mask
                
                # 提取坐标
                coords = np.argwhere(final_mask > 0)
                prompts = [(coord[1], coord[0]) for coord in coords]  # (x, y)
                confs = [cm[coord[0], coord[1]] for coord in coords]
                
                # 按置信度排序
                sorted_indices = np.argsort(confs)[::-1]
                prompts = [prompts[i] for i in sorted_indices]
                confs = [confs[i] for i in sorted_indices]
                
                remaining_prompts = prompts
                remaining_confs = confs
            
            # 记录当前迭代信息
            iteration_data.append({
                'iteration': iteration,
                'num_prompts': len(remaining_prompts) if remaining_prompts else 0,
                'prompts': remaining_prompts.copy() if remaining_prompts else [],
                'confidences': remaining_confs.copy() if remaining_confs else []
            })
            
            # 如果没有 prompt 了或者只剩一个，停止迭代
            if not remaining_prompts or len(remaining_prompts) <= min_prompts:
                break
            
            # 注意：在实际使用中，这里需要调用 SAM 模型生成 mask
            # 然后基于 mask 计算 elimination map 并过滤 prompt
            # 由于这里是通用模块，具体的 mask 生成逻辑由调用方实现
            # 因此我们只进行一次采样，后续过滤由外部控制
            
            break  # 简化版本：只进行一次采样
        
        return remaining_prompts if remaining_prompts else [], iteration_data
    
    def __call__(self, confidence_map, image_features, reference_masks=None):
        """使 ASF 可调用
        
        Args:
            confidence_map: Prompt Confidence Map [B, 1, H, W]
            image_features: 图像特征图 [B, C, H, W]
            reference_masks: 参考 mask [B, N, H, W]（可选）
            
        Returns:
            elimination_map: Prompt Elimination Map [B, H, W]
        """
        if reference_masks is not None:
            return self.compute_prompt_elimination_map(image_features, reference_masks)
        else:
            # 如果没有参考 mask，返回零映射
            return torch.zeros(
                confidence_map.shape[0],
                confidence_map.shape[2],
                confidence_map.shape[3],
                device=confidence_map.device
            )


if __name__ == "__main__":
    # 测试代码
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 创建模拟数据
    batch_size = 1
    channels = 768
    height, width = 64, 64
    num_masks = 2
    
    image_features = torch.randn(batch_size, channels, height, width).to(device)
    reference_masks = torch.rand(batch_size, num_masks, height, width).to(device)
    confidence_map = torch.rand(batch_size, 1, height, width).to(device)
    
    # 创建 ASF 实例
    asf = AdaptiveSamplerAndFilter(
        smoothing_factor=2,
        confidence_threshold=0.2,
        prompt_spacing=2,
        elimination_threshold=0.5
    )
    
    # 测试 elimination map 计算
    elimination_map = asf.compute_prompt_elimination_map(image_features, reference_masks)
    print(f"Elimination map shape: {elimination_map.shape}")
    print(f"Elimination map range: [{elimination_map.min():.4f}, {elimination_map.max():.4f}]")
    
    # 测试 prompt 过滤
    mock_prompts = [(10, 10), (20, 20), (30, 30)]
    mock_confs = [0.8, 0.6, 0.4]
    
    filtered_prompts, filtered_confs = asf.filter_prompts(
        mock_prompts, mock_confs, elimination_map[0]
    )
    
    print(f"\nOriginal prompts: {len(mock_prompts)}")
    print(f"Filtered prompts: {len(filtered_prompts)}")
    
    # 测试迭代采样
    final_prompts, iter_data = asf.sample_and_filter_iterative(
        confidence_map, image_features, max_iterations=3
    )
    
    print(f"\nFinal prompts after iterative sampling: {len(final_prompts)}")
    for data in iter_data:
        print(f"Iteration {data['iteration']}: {data['num_prompts']} prompts")
