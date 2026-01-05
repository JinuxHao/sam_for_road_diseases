"""数据增强工具"""
import albumentations as A
from albumentations.pytorch import ToTensorV2
from matplotlib.pyplot import Rectangle
import numpy as np


def get_train_transform(image_size=1024):
    """获取训练数据增强"""
    return A.Compose([
        A.Resize(image_size, image_size),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.RandomBrightnessContrast(p=0.2),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ], keypoint_params=A.KeypointParams(format='xy', remove_invisible=False),
       bbox_params=A.BboxParams(format='coco', label_fields=[]))


def get_val_transform(image_size=1024):
    """获取验证数据增强"""
    return A.Compose([
        A.Resize(image_size, image_size),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ], keypoint_params=A.KeypointParams(format='xy', remove_invisible=False),
       bbox_params=A.BboxParams(format='coco', label_fields=[]))


def visualize_batch(image, mask, points=None, bbox=None):
    """可视化批次数据"""
    import matplotlib.pyplot as plt
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # 原始图像
    axes[0].imshow(image.permute(1, 2, 0).cpu().numpy())
    axes[0].set_title("Image")
    axes[0].axis('off')
    
    # 掩码
    axes[1].imshow(mask.squeeze().cpu().numpy(), cmap='gray')
    axes[1].set_title("Mask")
    axes[1].axis('off')
    
    # 图像+掩码+提示
    axes[2].imshow(image.permute(1, 2, 0).cpu().numpy())
    axes[2].imshow(mask.squeeze().cpu().numpy(), alpha=0.5, cmap='Reds')
    
    if points is not None:
        points = points.squeeze().cpu().numpy()
        pos_points = points[points[:, 2] == 1]
        neg_points = points[points[:, 2] == 0]
        
        if len(pos_points) > 0:
            axes[2].scatter(pos_points[:, 0], pos_points[:, 1], 
                          c='green', s=50, marker='o', label='Positive')
        if len(neg_points) > 0:
            axes[2].scatter(neg_points[:, 0], neg_points[:, 1], 
                          c='red', s=50, marker='x', label='Negative')
    
    if bbox is not None:
        bbox = bbox.squeeze().cpu().numpy()
        x, y, w, h = bbox
        rect = Rectangle((x, y), w, h, linewidth=2, 
                           edgecolor='blue', facecolor='none')
        axes[2].add_patch(rect)
    
    axes[2].set_title("Image + Mask + Prompts")
    axes[2].axis('off')
    axes[2].legend()
    
    plt.tight_layout()
    return fig