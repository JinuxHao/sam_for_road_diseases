import cv2
import numpy as np
import torch
from typing import Dict, List, Tuple, Union


class PromptPredictor:
    """
    PromptPredictor类：从多实例掩码中生成高质量的点提示和多粒度框提示，适配SAM的输入格式和特征机制。
    核心功能：
    1. 从多实例掩码中拆分出单实例掩码，并提取有效轮廓。
    2. 纯掩码+图像特征驱动的候选点采样，确保点的多样性和代表性。
    3. 基于SAM image_embedding特征显著性筛选高质量点，提升提示效果。
    4. 生成多粒度边界框（单实例框 + 多实例聚合框），增强框提示的覆盖能力。
    5. 输出适配SAM输入格式的点坐标、标签和边界框列表，支持后续训练或推理使用。
    """
    def __init__(self, sam_model, SamPredictor):
        # 初始化
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.model = sam_model.to(self.device)
        self.sam_predictor = SamPredictor

    # -------------------------- 2. 核心工具函数 --------------------------
    def preprocess_mask(self, mask_path: str) -> np.ndarray:
        """加载掩码并二值化（白=前景255，黑=背景0）"""
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise ValueError(f"Failed to load mask image from {mask_path}")
        mask = mask.astype(np.uint8)
        
        _, binary_mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
        return binary_mask

    def split_mask_to_instances(self, mask: np.ndarray, min_area_threshold: int = 100  # 过滤小噪声轮廓
                                ) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """将多目标掩码拆分为多个单实例掩码，返回（单实例掩码列表，实例轮廓列表）"""
        
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        instance_masks = []
        valid_contours = []
        
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < min_area_threshold:  # 过滤小噪声
                continue
            # 为当前实例创建独立掩码
            instance_mask = np.zeros_like(mask)
            cv2.drawContours(instance_mask, [cnt], -1, 255, -1)
            instance_masks.append(instance_mask)
            valid_contours.append(cnt)
        
        return instance_masks, valid_contours

    def sample_candidate_points(
        self,
        instance_masks: List[np.ndarray],
        full_mask: np.ndarray,
        image_shape: Tuple[int, int],
        fg_sample_num: int = 100,  # 前景总采样数（所有实例共享）
        bg_sample_num: int = 50,   # 背景总采样数
        bg_margin: int = 20        # 背景点远离前景的最小距离
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        掩码+图像特征驱动的候选点采样
        返回：(所有候选点坐标, 候选点标签) → 标签1=前景，0=背景
        """
        # -------------------------- 1. 前景点采样（所有实例的前景区域） --------------------------
        all_fg_coords = []
        for inst_mask in instance_masks:
            # 获取当前实例的所有前景像素坐标 (y, x)
            fg_coords = np.argwhere(inst_mask == 255)
            if len(fg_coords) > 0:
                all_fg_coords.append(fg_coords[:, [1, 0]])  # 转换为 (x, y) 适配SAM格式
            
        # 将所有实例的前景坐标合并为一个大数组
        all_fg_coords = np.vstack(all_fg_coords) if all_fg_coords else np.array([])
        
        # 随机采样指定数量的前景点（不足则取全部）
        fg_sample = []
        if len(all_fg_coords) > 0:
            sample_idx = np.random.choice(len(all_fg_coords), min(fg_sample_num, len(all_fg_coords)), replace=False)
            fg_sample = all_fg_coords[sample_idx]
        fg_labels = np.ones(len(fg_sample), dtype=int)  # 前景标签=1
        
        # -------------------------- 2. 背景点采样（远离所有前景） --------------------------
        # 生成前景的距离变换图（值越大，离前景越远）
        dist_transform = cv2.distanceTransform(255 - full_mask, cv2.DIST_L2, 5)
        # 筛选：背景区域 + 距离前景≥bg_margin
        bg_coords = np.argwhere((dist_transform >= bg_margin) & (full_mask == 0))
        bg_sample = []
        if len(bg_coords) > 0:
            bg_coords = bg_coords[:, [1, 0]]  # (y, x) → (x, y)
            sample_idx = np.random.choice(len(bg_coords), min(bg_sample_num, len(bg_coords)), replace=False)
            bg_sample = bg_coords[sample_idx]
        bg_labels = np.zeros(len(bg_sample), dtype=int)  # 背景标签=0
        
        # -------------------------- 3. 合并前景/背景候选点 --------------------------
        all_candidate_points = np.vstack([fg_sample, bg_sample]) if len(fg_sample) + len(bg_sample) > 0 else np.array([])
        all_candidate_labels = np.hstack([fg_labels, bg_labels]) if len(fg_sample) + len(bg_sample) > 0 else np.array([])
        
        return all_candidate_points, all_candidate_labels

    def get_feature_saliency_score(
        self,
        sam_predictor, 
        points: np.ndarray
    ) -> np.ndarray:
        """计算候选点的Image Embedding特征显著性分数（L2范数）"""
        image_embedding = sam_predictor.features  # SAM image_encoder输出的图像嵌入 (1, 256, 64, 64)
        embed_h, embed_w = image_embedding.shape[-2:]
        input_size = sam_predictor.input_size  # SAM输入尺寸 (1024, 1024)

        # 原始图像坐标 → Image Embedding坐标（64x64）
        scale_w = embed_w / input_size[0]
        scale_h = embed_h / input_size[1]
        
        points_embed = points.copy()
        points_embed[:, 0] = points_embed[:, 0] * scale_w
        points_embed[:, 1] = points_embed[:, 1] * scale_h
        points_embed = np.round(points_embed).astype(int)
        # 确保坐标在有效范围内
        points_embed[:, 0] = np.clip(points_embed[:, 0], 0, embed_w - 1)
        points_embed[:, 1] = np.clip(points_embed[:, 1], 0, embed_h - 1)
        
        # 计算每个点的特征L2范数（显著性分数）
        scores = []
        for (x, y) in points_embed:
            feat = image_embedding[0, :, y, x].cpu().numpy()
            scores.append(np.linalg.norm(feat))
        return np.array(scores)


    def filter_high_quality_points(
        self,
        sam_predictor,
        candidate_points: np.ndarray,
        candidate_labels: np.ndarray,
        top_k_fg: int = 5,  # 筛选的高质量前景点数量
        top_k_bg: int = 2   # 筛选的高质量背景点数量
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        基于image_embedding特征显著性筛选高质量点（核心逻辑）
        原理：特征L2范数越高，语义响应越强，点越具代表性
        """
        if len(candidate_points) == 0:
            return np.array([]), np.array([])
        
        # 计算所有候选点的特征显著性分数
        saliency_scores = self.get_feature_saliency_score(sam_predictor, candidate_points)

        # 分离前景/背景点，分别筛选top-k
        fg_mask = candidate_labels == 1
        bg_mask = candidate_labels == 0
        
        # 筛选高质量前景点（分数最高的top_k_fg个）
        high_quality_fg = []
        if fg_mask.sum() > 0:
            fg_scores = saliency_scores[fg_mask]
            fg_points = candidate_points[fg_mask]
            top_fg_idx = np.argsort(fg_scores)[-min(top_k_fg, len(fg_scores)):]
            high_quality_fg = fg_points[top_fg_idx]
        
        # 筛选高质量背景点（分数最高的top_k_bg个）
        high_quality_bg = []
        if bg_mask.sum() > 0:
            bg_scores = saliency_scores[bg_mask]
            bg_points = candidate_points[bg_mask]
            top_bg_idx = np.argsort(bg_scores)[-min(top_k_bg, len(bg_scores)):]
            high_quality_bg = bg_points[top_bg_idx]
        
        # 合并高质量点
        high_quality_points = np.vstack([high_quality_fg, high_quality_bg]) if len(high_quality_fg) + len(high_quality_bg) > 0 else np.array([])
        high_quality_labels = np.hstack([
            np.ones(len(high_quality_fg), dtype=int),
            np.zeros(len(high_quality_bg), dtype=int)
        ]) if len(high_quality_fg) + len(high_quality_bg) > 0 else np.array([])
        
        return high_quality_points, high_quality_labels


    def generate_multi_granularity_bboxes(
        self,
        contours: List[np.ndarray],
        image_shape: Tuple[int, int],
        num_single_bboxes: int = 3,   # 单实例框数量（选面积最大的N个实例）
        num_aggregate_bboxes: int = 2 # 多实例聚合框数量（覆盖多个实例）
    ) -> List[np.ndarray]:
        """
        生成多粒度边界框（支持单实例框 + 多实例聚合框）
        返回：所有边界框列表（XYXY格式）
        """
        all_bboxes = []
        h, w = image_shape[:2]
        
        # -------------------------- 1. 单实例框（选面积最大的num_single_bboxes个实例） --------------------------
        # 按实例面积排序（降序）
        contour_areas = [cv2.contourArea(cnt) for cnt in contours]
        sorted_idx = np.argsort(contour_areas)[::-1]  # 面积从大到小
        top_contours = [contours[i] for i in sorted_idx[:num_single_bboxes]]
        
        for cnt in top_contours:
            x, y, box_w, box_h = cv2.boundingRect(cnt)
            single_bbox = np.array([x, y, x + box_w, y + box_h])
            all_bboxes.append(single_bbox)
        
        # -------------------------- 2. 多实例聚合框（覆盖多个实例） --------------------------
        if len(contours) >= 2 and num_aggregate_bboxes > 0:
            # 计算所有实例的外接矩形（全局聚合框）
            all_points = np.vstack([cnt.reshape(-1, 2) for cnt in contours])
            x_min, y_min = all_points.min(axis=0)
            x_max, y_max = all_points.max(axis=0)
            global_bbox = np.array([x_min, y_min, x_max, y_max])
            all_bboxes.append(global_bbox)
            
            # 生成局部聚合框（比如前2个大实例的聚合框）
            if len(sorted_idx) >= 2 and num_aggregate_bboxes > 1:
                top2_contours = [contours[sorted_idx[0]], contours[sorted_idx[1]]]
                top2_points = np.vstack([cnt.reshape(-1, 2) for cnt in top2_contours])
                x_min2, y_min2 = top2_points.min(axis=0)
                x_max2, y_max2 = top2_points.max(axis=0)
                local_bbox = np.array([x_min2, y_min2, x_max2, y_max2])
                all_bboxes.append(local_bbox)
        
        # 确保所有框在图像范围内
        all_bboxes = [np.clip(bbox, 0, max(w, h)) for bbox in all_bboxes]
        return all_bboxes

    # -------------------------- 3. 主函数：生成点+框提示 --------------------------
    def generate_high_quality_prompts(
        self,
        image_path: str,
        mask_path: str,
        fg_sample_num: int = 100,
        bg_sample_num: int = 50,
        top_k_fg: int = 5,
        top_k_bg: int = 2,
        num_single_bboxes: int = 3,
        num_aggregate_bboxes: int = 2,
        min_area_threshold: int = 100
    ) -> Dict[str, Union[np.ndarray, List[np.ndarray]]]:
        """
        生成高质量提示：纯特征筛选的前景/背景点 + 多粒度边界框
        返回：{"points": 点坐标(N×2), "labels": 点标签(N), "bboxes": 边界框列表}
        """
        # 1. 加载数据
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError("无法加载图像")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) # 将BGR格式转换为RGB格式

        full_mask = self.preprocess_mask(mask_path)
        image_shape = image.shape
        
        # 2. 实例分割（拆分多实例掩码）
        instance_masks, contours = self.split_mask_to_instances(full_mask, min_area_threshold)
        if len(instance_masks) == 0:
            raise ValueError("掩码中未检测到有效前景实例（已过滤小噪声）")
        
        # 3. 生成Image Embedding（SAM image_encoder的核心输出）
        self.sam_predictor.set_image(image)
        
        # 4. 采样候选点（纯掩码驱动，无质心/框角点）
        candidate_points, candidate_labels = self.sample_candidate_points(
            instance_masks, full_mask, image_shape, fg_sample_num, bg_sample_num
        )
        
        # 5. 基于Image Embedding筛选高质量点
        high_quality_points, high_quality_labels = self.filter_high_quality_points(
            self.sam_predictor, candidate_points, candidate_labels, top_k_fg, top_k_bg
        )
        
        # 6. 生成多粒度边界框（单实例+多实例聚合）
        all_bboxes = self.generate_multi_granularity_bboxes(
            contours, image_shape, num_single_bboxes, num_aggregate_bboxes
        )
        
        # 7. 整理结果
        prompts = {
            "points": high_quality_points,
            "labels": high_quality_labels,
            "bboxes": all_bboxes,
            "instance_masks": instance_masks  # 保留实例掩码用于验证
        }
        
        # 重置predictor缓存（批量处理必备）
        self.sam_predictor.reset_image()
        return prompts

    # -------------------------- 4. 可视化函数：验证提示效果 --------------------------
    def visualize_prompts(
        self,
        image_path: str,
        mask_path: str,
        prompts: Dict[str, Union[np.ndarray, List[np.ndarray]]]
    ):
        """可视化点提示、框提示及SAM分割效果"""
        import matplotlib.pyplot as plt
        from matplotlib.patches import Rectangle

        image = cv2.imread(image_path)
        if image is None:
            raise ValueError("无法加载图像")
        
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # 创建子图：原始图 + 掩码 + 提示可视化 + SAM预测结果
        fig, axes = plt.subplots(1, 4, figsize=(20, 5))
        
        # 子图1：原始图像
        axes[0].imshow(image)
        axes[0].set_title("Original Image")
        axes[0].axis("off")
        
        # 子图2：原始掩码
        mask = self.preprocess_mask(mask_path)
        axes[1].imshow(mask, cmap="gray")
        axes[1].set_title("Multi-Instance Mask")
        axes[1].axis("off")
        
        # 子图3：点+框提示可视化
        axes[2].imshow(image)
        # 绘制点提示（红=前景，蓝=背景）
        points = prompts["points"]
        labels = prompts["labels"]
        if len(points) > 0:
            fg_points = points[labels == 1]
            bg_points = points[labels == 0]
            axes[2].scatter(fg_points[:, 0], fg_points[:, 1], color="red", s=50, label="Foreground")
            axes[2].scatter(bg_points[:, 0], bg_points[:, 1], color="blue", s=50, label="Background")
        # 绘制边界框（黄色）
        bboxes = prompts["bboxes"]
        for bbox in bboxes:
            x1, y1, x2, y2 = bbox
            rect = Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, color="yellow", linewidth=2)
            axes[2].add_patch(rect)
        axes[2].set_title("Points + BBoxes Prompts")
        axes[2].legend(loc="upper right")
        axes[2].axis("off")
        
        # 子图4：SAM预测结果（融合点+框提示）
        axes[3].imshow(image)
        # 重新加载图像并预测
        self.sam_predictor.set_image(image)
        masks, iou_scores, _ = self.sam_predictor.predict(
            point_coords=points if len(points) > 0 else None,
            point_labels=labels if len(labels) > 0 else None,
            box=bboxes[0] if len(bboxes) > 0 else None,  # 选第一个框作为主要框提示
            multimask_output=False
        )
        axes[3].imshow(masks[0], alpha=0.5, cmap="jet")
        axes[3].set_title(f"SAM Prediction (IoU: {iou_scores[0]:.2f})")
        axes[3].axis("off")
        
        plt.tight_layout()
        # plt.savefig("prompts_result.png", dpi=150, bbox_inches="tight")
        plt.show()

        self.sam_predictor.reset_image()  # 重置SAM预测器

# -------------------------- 5. 测试示例 --------------------------
if __name__ == "__main__":
    import os
    import sys
    sys.path.append('segment_anything')  # 添加sam文件夹到路径
    from segment_anything import sam_model_registry, SamPredictor # type: ignore
    # 替换为你的多实例图像/掩码路径
    IMAGE_PATH = "D:/Download/CodeSpace/SAM_Road_diseases/source/essence_data/AEL/images/AEL_0001.jpg"
    MASK_PATH = "D:/Download/CodeSpace/SAM_Road_diseases/source/essence_data/AEL/masks/AEL_0001.png"

    CHECKPOINTS_PATH = "D:/Download/CodeSpace/GitFiles/sam_for_road_diseases/finetune/runs/sam_b1/checkpoints/best_model2.pth"

    sam_model = sam_model_registry["vit_b"](checkpoint=CHECKPOINTS_PATH)  
    sam_predictor = SamPredictor(sam_model)

    prompt_predictor = PromptPredictor(sam_model, sam_predictor)

    # 生成高质量提示（点+框）
    prompts = prompt_predictor.generate_high_quality_prompts(
        image_path=IMAGE_PATH,
        mask_path=MASK_PATH,
        fg_sample_num=100,    # 前景候选点采样数
        bg_sample_num=50,     # 背景候选点采样数
        top_k_fg=5,           # 筛选5个高质量前景点
        top_k_bg=2,           # 筛选2个高质量背景点
        num_single_bboxes=3,  # 生成3个单实例框
        num_aggregate_bboxes=2,# 生成2个多实例聚合框
        min_area_threshold=200 # 过滤小噪声实例
    )
    
    # 打印结果
    print("="*50)
    print(f"生成的高质量点提示：")
    print(f"  前景点坐标（label=1）：{prompts['points'][prompts['labels'] == 1]}")
    print(f"  背景点坐标（label=0）：{prompts['points'][prompts['labels'] == 0]}")
    print("\n生成的多粒度边界框（XYXY）：")
    for i, bbox in enumerate(prompts["bboxes"]):
        print(f"  框{i+1}：{bbox}")
    print("="*50)
    
    # 可视化结果
    prompt_predictor.visualize_prompts(IMAGE_PATH, MASK_PATH, prompts)