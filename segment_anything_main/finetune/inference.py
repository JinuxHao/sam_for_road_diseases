"""推理代码"""
import torch
import cv2
import numpy as np
from ..segment_anything_main.segment_anything import sam_model_registry, SamPredictor
import matplotlib.pyplot as plt
from matplotlib.pyplot import Rectangle


class SAMInference:
    def __init__(self, checkpoint_path, model_type='vit_b'):
        """初始化推理器"""
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.sam = sam_model_registry[model_type](checkpoint=checkpoint_path)
        self.sam.to(self.device)
        self.predictor = SamPredictor(self.sam)
    
    def load_checkpoint(self, checkpoint_path):
        """加载微调后的检查点"""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.sam.load_state_dict(checkpoint['model_state_dict'])
        print(f"Loaded checkpoint from {checkpoint_path}")
    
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


def main():
    # 示例使用
    inference = SAMInference(
        checkpoint_path="outputs/checkpoints/best_model.pth",
        model_type="vit_b"
    )
    
    # 加载图像
    image = cv2.imread("test_image.jpg")
    if image is None:
        raise FileNotFoundError("Image file 'test_image.jpg' not found or could not be loaded.")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # 设置提示（可以手动点击或使用检测器）
    input_point = np.array([[500, 300], [600, 400]])
    input_label = np.array([1, 0])  # 第一个点是前景，第二个点是背景
    
    # 预测
    masks, scores, _ = inference.predict(
        image=image,
        input_point=input_point,
        input_label=input_label
    )
    
    # 可视化
    fig = inference.visualize(image, masks, scores, input_point, input_label)
    plt.show()


if __name__ == "__main__":
    main()