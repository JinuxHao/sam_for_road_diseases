"""推理代码（支持 AoP-SAM 的自动 prompt 生成）"""
import torch
import cv2
import numpy as np
from segment_anything_main.segment_anything import sam_model_registry, SamPredictor
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from .prompt_predictor import PromptPredictor, build_prompt_predictor
from .adaptive_sampler import AdaptiveSamplerAndFilter


class SAMInference:
    def __init__(self, checkpoint_path, model_type='vit_b'):
        """初始化推理器
        
        Args:
            checkpoint_path: SAM 模型检查点路径
            model_type: SAM 模型类型 ('vit_b', 'vit_l', 'vit_h')
        """
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.sam = sam_model_registry[model_type](checkpoint=checkpoint_path)
        self.sam.to(self.device)
        self.predictor = SamPredictor(self.sam)
        
        # AoP-SAM 组件
        self.prompt_predictor = None
        self.asf = None
        self.use_aop_sam = False
    
    def load_checkpoint(self, checkpoint_path):
        """加载微调后的检查点
        
        Args:
            checkpoint_path: 检查点路径
        """
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.sam.load_state_dict(checkpoint['model_state_dict'])
        print(f"Loaded checkpoint from {checkpoint_path}")
    
    def load_aop_sam(self, prompt_predictor_path=None, 
                    smoothing_factor=2, confidence_threshold=0.2, 
                    prompt_spacing=2, elimination_threshold=0.5):
        """加载 AoP-SAM 的 Prompt Predictor 和 ASF
        
        Args:
            prompt_predictor_path: Prompt Predictor 权重路径
            smoothing_factor: ASF 平滑因子
            confidence_threshold: ASF 置信度阈值
            prompt_spacing: ASF prompt 间距因子
            elimination_threshold: ASF 消除阈值
        """
        model_type = 'vit_b'  # 根据实际情况调整
        self.prompt_predictor = build_prompt_predictor(model_type=model_type)
        self.prompt_predictor.to(self.device)
        
        if prompt_predictor_path is not None:
            checkpoint = torch.load(prompt_predictor_path, map_location=self.device)
            if 'prompt_predictor_state_dict' in checkpoint:
                self.prompt_predictor.load_state_dict(checkpoint['prompt_predictor_state_dict'])
                print(f"Loaded prompt predictor from {prompt_predictor_path}")
            else:
                self.prompt_predictor.load_state_dict(checkpoint)
                print(f"Loaded prompt predictor weights")
        
        # 初始化 ASF
        self.asf = AdaptiveSamplerAndFilter(
            smoothing_factor=smoothing_factor,
            confidence_threshold=confidence_threshold,
            prompt_spacing=prompt_spacing,
            elimination_threshold=elimination_threshold
        )
        
        self.use_aop_sam = True
        print("AoP-SAM mode enabled with automatic prompt generation")
    
    def predict(self, image, input_point=None, input_label=None, input_box=None):
        """
        预测掩码
        
        Args:
            image: 输入图像 (H, W, 3)
            input_point: 点提示 [[x, y], ...]
            input_label: 点标签 [1/0, ...] 1表示前景，0表示背景
            input_box: 框提示 [x, y, w, h] 或 [[x1, y1, x2, y2]]
        """
        # 设置图像
        self.predictor.set_image(image)
        
        # 准备输入
        if input_box is not None:
            if len(input_box) == 4:
                # [x, y, w, h] -> [x1, y1, x2, y2]
                input_box = np.array([
                    input_box[0],
                    input_box[1],
                    input_box[0] + input_box[2],
                    input_box[1] + input_box[3]
                ])
        
        # 预测
        masks, scores, logits = self.predictor.predict(
            point_coords=input_point,
            point_labels=input_label,
            box=input_box,
            multimask_output=True
        )
        
        return masks, scores, logits
    
    def predict_auto(self, image, num_prompts=5, use_asf=True):
        """
        自动预测掩码（AoP-SAM 模式）
        
        Args:
            image: 输入图像 (H, W, 3)
            num_prompts: 最多生成的 prompt 数量
            use_asf: 是否使用 ASF 进行 prompt 过滤
            
        Returns:
            all_masks: 所有预测的掩码
            all_scores: 所有置信度分数
            prompt_info: prompt 信息列表
        """
        if not self.use_aop_sam or self.prompt_predictor is None:
            raise RuntimeError("AoP-SAM mode not enabled. Call load_aop_sam() first.")
        
        # 预处理图像
        self.predictor.set_image(image)
        
        # 获取图像特征
        with torch.no_grad():
            image_tensor = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0).float().to(self.device) / 255.0
            image_tensor = torch.nn.functional.interpolate(
                image_tensor, size=(1024, 1024), mode='bilinear', align_corners=False
            )
            
            # 归一化
            mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(self.device)
            std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(self.device)
            image_tensor = (image_tensor - mean) / std
            
            # 提取图像特征
            image_embeddings = self.sam.image_encoder(image_tensor)
            
            # 使用 Prompt Predictor 生成 confidence map
            confidence_map = self.prompt_predictor(image_embeddings)
        
        # 使用 ASF 进行采样和过滤
        if use_asf and self.asf is not None:
            prompt_candidates, iteration_data = self.asf.sample_and_filter_iterative(
                confidence_map, image_embeddings, max_iterations=1
            )
        else:
            # 简化版本：直接从 confidence map 中提取 top-k 个点
            confidence_flat = confidence_map.view(-1)
            topk_values, topk_indices = torch.topk(confidence_flat, min(num_prompts, len(confidence_flat)))
            
            h, w = confidence_map.shape[2], confidence_map.shape[3]
            prompt_candidates = []
            for idx in topk_indices:
                y = idx // w
                x = idx % w
                prompt_candidates.append((x.item(), y.item()))
        
        # 限制 prompt 数量
        if len(prompt_candidates) > num_prompts:
            prompt_candidates = prompt_candidates[:num_prompts]
        
        # 使用这些 prompt 进行预测
        all_masks = []
        all_scores = []
        prompt_info = []
        
        # 获取特征图尺寸
        h, w = confidence_map.shape[2], confidence_map.shape[3]
        
        for i, (x, y) in enumerate(prompt_candidates):
            # 转换坐标到原始图像尺寸
            original_h, original_w = image.shape[:2]
            scale_x = original_w / w
            scale_y = original_h / h
            
            orig_x = int(x * scale_x)
            orig_y = int(y * scale_y)
            
            # 预测
            masks, scores, _ = self.predict(
                image,
                input_point=np.array([[orig_x, orig_y]]),
                input_label=np.array([1])
            )
            
            # 保存最佳结果
            best_idx = np.argmax(scores)
            all_masks.append(masks[best_idx])
            all_scores.append(scores[best_idx])
            prompt_info.append({
                'x': orig_x,
                'y': orig_y,
                'confidence': confidence_map[0, 0, y, x].item()
            })
        
        return np.array(all_masks), np.array(all_scores), prompt_info
    
    def visualize(self, image, masks, scores, input_point=None, input_label=None, input_box=None):
        """可视化结果"""
        fig, axes = plt.subplots(1, 4, figsize=(20, 5))
        
        # 原始图像
        axes[0].imshow(image)
        axes[0].set_title("Original Image")
        axes[0].axis('off')
        
        # 显示提示
        axes[1].imshow(image)
        if input_point is not None:
            for point, label in zip(input_point, input_label): # type: ignore
                color = 'green' if label == 1 else 'red'
                marker = 'o' if label == 1 else 'x'
                axes[1].scatter(point[0], point[1], color=color, 
                               marker=marker, s=100, edgecolors='white', linewidth=2)
        
        if input_box is not None:
            if len(input_box) == 4:
                x1, y1, x2, y2 = input_box
                rect = Rectangle((x1, y1), x2-x1, y2-y1, 
                                   linewidth=2, edgecolor='blue', facecolor='none')
                axes[1].add_patch(rect)
        
        axes[1].set_title("Prompts")
        axes[1].axis('off')
        
        # 显示最佳掩码
        best_idx = np.argmax(scores)
        axes[2].imshow(image)
        axes[2].imshow(masks[best_idx], alpha=0.5, cmap='jet')
        axes[2].set_title(f"Best Mask (Score: {scores[best_idx]:.3f})")
        axes[2].axis('off')
        
        # 显示所有掩码
        for i, (mask, score) in enumerate(zip(masks, scores)):
            axes[3].imshow(mask, cmap='gray', alpha=0.3)
        axes[3].set_title("All Masks")
        axes[3].axis('off')
        
        plt.tight_layout()
        return fig
    
    def visualize_auto(self, image, masks, scores, prompt_info):
        """可视化自动预测结果
        
        Args:
            image: 原始图像
            masks: 掩码数组
            scores: 置信度分数
            prompt_info: prompt 信息列表
            
        Returns:
            fig: matplotlib 图形对象
        """
        num_results = min(len(masks), 4)
        fig, axes = plt.subplots(2, 2, figsize=(15, 15))
        
        # 原始图像
        axes[0, 0].imshow(image)
        axes[0, 0].set_title("Original Image")
        axes[0, 0].axis('off')
        
        # 显示所有 prompts
        axes[0, 1].imshow(image)
        viridis = plt.get_cmap('viridis')
        for i, info in enumerate(prompt_info):
            x, y = info['x'], info['y']
            conf = info['confidence']
            # 根据置信度着色
            color = viridis(conf)
            axes[0, 1].scatter(x, y, c=[color], s=150, 
                              edgecolors='white', linewidth=2, zorder=5)
            axes[0, 1].text(x+5, y-5, f'{conf:.2f}', fontsize=8, color='red')
        axes[0, 1].set_title(f"Auto Prompts ({len(prompt_info)} points)")
        axes[0, 1].axis('off')
        
        # 显示最佳掩码
        best_idx = np.argmax(scores)
        axes[1, 0].imshow(image)
        axes[1, 0].imshow(masks[best_idx], alpha=0.5, cmap='jet')
        axes[1, 0].set_title(f"Best Mask (Score: {scores[best_idx]:.3f})")
        axes[1, 0].axis('off')
        
        # 显示所有掩码
        num_results = min(len(masks), 4)
        for i in range(num_results):
            axes[1, 1].imshow(masks[i], alpha=0.4)
        axes[1, 1].set_title(f"All Masks ({len(masks)} total)")
        axes[1, 1].axis('off')

        plt.tight_layout()
        return fig


def main():
    # 示例使用
    """示例使用"""
    # 创建推理器
    inference = SAMInference(
        checkpoint_path="segment_anything_main/runs/sam_b1/checkpoints/best_model1.pth",
        model_type="vit_b"
    )
    
    # 加载图像
    image = cv2.imread("test_image.jpg")
    if image is None:
        raise FileNotFoundError("Image file 'test_image.jpg' not found.")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # 方式 1：手动 prompt
    # input_point = np.array([[500, 300], [600, 400]])
    # input_label = np.array([1, 0])  # 第一个点是前景，第二个点是背景
    
    # masks, scores, _ = inference.predict(
    #     image=image,
    #     input_point=input_point,
    #     input_label=input_label
    # )
    
    # fig = inference.visualize(image, masks, scores, input_point, input_label)
    # plt.show()
    
    # 方式 2：自动 prompt（需要先加载 Prompt Predictor）
    prompt_predictor_path="outputs/checkpoints/best_prompt_predictor.pth"
    inference.load_aop_sam(prompt_predictor_path)
    masks_auto, scores_auto, prompt_info = inference.predict_auto(image, num_prompts=5)
    fig_auto = inference.visualize_auto(image, masks_auto, scores_auto, prompt_info)
    plt.show()


if __name__ == "__main__":
    main()