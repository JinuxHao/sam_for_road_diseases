"""SAM数据集类，支持COCO格式的标注，包含数据增强和提示生成逻辑"""
import json
import os
import numpy as np
import torch
from torch.utils.data import Dataset
import cv2
from pycocotools import mask as mask_utils
import random
import albumentations as A
from albumentations.pytorch import ToTensorV2 #albu中的ToTensorV2，用于将图片和mask转化为tensor


class SAMDataset(Dataset):
    def __init__(self, annotation_file, image_dir, split='train', image_size=1024):
        """
        初始化SAM数据集
        
        Args:
            annotation_file: COCO格式的标注文件路径
            image_dir: 图像目录
            split: 数据集分割类型 ('train', 'val', 'test')
            image_size: 图像大小
        """
        self.annotation_file = annotation_file
        self.image_dir = image_dir
        self.split = split
        self.image_size = image_size
        
        # 加载标注
        self.load_annotations()
        
        # 设置数据增强
        self.transform = self.get_transforms()
        
        print(f"Loaded {split} set: {len(self.image_ids)} images, {len(self.annotations)} annotations")
    
    def load_annotations(self):
        """加载COCO格式的标注"""
        with open(self.annotation_file, 'r') as f:
            coco_data = json.load(f)
        
        # 创建映射
        self.image_id_to_info = {img['id']: img for img in coco_data['images']}
        self.image_id_to_anns = {}
        
        for ann in coco_data['annotations']:
            img_id = ann['image_id']
            if img_id not in self.image_id_to_anns:
                self.image_id_to_anns[img_id] = []
            self.image_id_to_anns[img_id].append(ann)
        
        # 所有图像ID
        self.image_ids = list(self.image_id_to_anns.keys())
        self.annotations = coco_data['annotations']
        
        # 保存类别信息（如果需要）
        self.categories = coco_data.get('categories', [])
    
    def get_transforms(self):
        """根据分割类型获取数据增强"""
        # 基础变换
        if self.split == 'train':
            transforms = [
                A.Resize(self.image_size, self.image_size),
                A.HorizontalFlip(p=0.5),#水平翻转
                A.VerticalFlip(p=0.5),#垂直翻转
                A.RandomRotate90(p=0.5),#随机旋转90度
                A.RandomBrightnessContrast(
                    p=0.2,#随机亮度对比度调整
                    brightness_limit=0.1,#随机亮度调整范围
                    contrast_limit=0.1#随机对比度调整范围
                ),
                A.Normalize(
                    mean=(0.485, 0.456, 0.406),
                    std=(0.229, 0.224, 0.225)
                ),
                ToTensorV2() #转换为tensor
            ]
        else:  # val 和 test
            transforms = [
                A.Resize(self.image_size, self.image_size),
                A.Normalize(
                    mean=(0.485, 0.456, 0.406),
                    std=(0.229, 0.224, 0.225)
                ),
                ToTensorV2()
            ]
        
        # 注意：这里不使用 label_fields，因为我们的 bbox 没有额外的标签
        bbox_params = A.BboxParams(
            format='coco',  # x, y, width, height
            min_area=1,     # 最小区域
            min_visibility=0.1  # 最小可见性
        )
        
        keypoint_params = A.KeypointParams(
            format='xy',
            remove_invisible=False
        )
        
        return A.Compose(
            transforms=transforms,
            bbox_params=bbox_params,
            keypoint_params=keypoint_params
        )
    
    def __len__(self):
        return len(self.image_ids)
    
    def __getitem__(self, idx):
        image_id = self.image_ids[idx]
        image_info = self.image_id_to_info[image_id]
        annotations = self.image_id_to_anns[image_id]
        
        # 随机选择一个标注（训练时）或使用第一个标注（验证/测试时）
        if self.split == 'train':
            ann = random.choice(annotations)
        else:
            ann = annotations[0]  # 验证/测试时使用第一个标注
        
        return self.load_item(image_info, ann)
    
    def load_item(self, image_info, ann):
        """加载单个数据项"""
        # 加载图像
        image_path = os.path.join(self.image_dir, self.split, image_info['file_name'])
        
        image = cv2.imread(image_path)
        if image is None:
            raise FileNotFoundError(f"Cannot load image: {image_path}")
        
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) #转换为RGB格式
        original_size = image.shape[:2]  # (height, width)
        
        # 加载掩码
        mask = self.decode_mask(ann, original_size)
        
        # 准备提示点
        point_coords, point_labels = self.get_point_prompts(ann, mask)
        # 只选择一个正样本点进行提示
        point_coord = []
        point_label = []
        if len(point_coords) > 1:
            # 找到正样本点
            pos_indices = np.where(point_labels == 1)[0]
            if len(pos_indices) > 0:
                chosen_index = np.random.choice(pos_indices)
                point_coord = point_coords[chosen_index:chosen_index+1]
                point_label = point_labels[chosen_index:chosen_index+1]
            else:
                point_coord = point_coords[:1]
                point_label = point_labels[:1]
        
        # 准备bbox提示
        bbox = self.get_bbox_prompt(ann)
        
        # 应用变换
        transformed = self.transform(
            image=image,
            mask=mask,
            keypoints=point_coord,
            bboxes=[bbox]
        )
        
        
        # 使用变换调整
        transformed_point = np.array(transformed['keypoints'], dtype=np.float32)
        transformed_bbox = np.array(transformed['bboxes'][0], dtype=np.float32)
        transformed_image = transformed['image']
        transformed_mask = transformed['mask'].unsqueeze(0).float()
        
        # 转换为SAM期望的格式（tensor）
        # image_tensor = transformed['image']
        # mask_tensor = torch.from_numpy(transformed['mask']).unsqueeze(0).float()
        # point_coords_tensor = torch.from_numpy(transformed_points).unsqueeze(0)  # [1, N, 2]
        # point_labels_tensor = torch.from_numpy(point_labels).unsqueeze(0)  # [1, N]
        # bbox_tensor = torch.from_numpy(transformed_bbox).unsqueeze(0)  # [1, 4]
        
        return {
            'image': transformed_image,
            'mask': transformed_mask,
            'point_coords': transformed_point,
            'point_labels': point_label,
            'bbox': transformed_bbox,
            'original_size': torch.tensor(original_size),
            'image_id': torch.tensor(image_info['id']),
            'annotation_id': torch.tensor(ann['id']),
            'image_path': image_path
        }
    
    def decode_mask(self, ann, image_size):
        """解码掩码（支持RLE和多边形）"""
        segmentation = ann['segmentation']
        
        if isinstance(segmentation, dict) and 'counts' in segmentation:
            # RLE编码
            rle = segmentation
            mask = mask_utils.decode(rle)  # type: ignore
        elif isinstance(segmentation, list) and len(segmentation) > 0:
            # 多边形
            mask = np.zeros((image_size[0], image_size[1]), dtype=np.uint8)
            for poly in segmentation:
                # 多边形格式为 [x1, y1, x2, y2, ...]
                poly_array = np.array(poly).reshape(-1, 2)
                cv2.fillPoly(mask, [poly_array.astype(np.int32)], 1)
        else:
            # 从bbox创建简单掩码
            mask = np.zeros((image_size[0], image_size[1]), dtype=np.uint8)
            bbox = ann['bbox']
            x, y, w, h = map(int, bbox)
            mask[y:y+h, x:x+w] = 1
        
        return mask.astype(np.uint8)
    
    def get_point_prompts(self, ann, mask, num_points=10):
        """获取点提示"""
        if 'point_coords' in ann and 'point_labels' in ann:
            # 使用标注中的点
            point_coords = np.array(ann['point_coords'], dtype=np.float32)
            point_labels = np.array(ann['point_labels'], dtype=np.float32)
            
            # 确保至少有一个点
            if len(point_coords) > 0:
                return point_coords, point_labels
        
        # 从mask中采样点
        return self.sample_points_from_mask(mask, num_points)
    
    def get_bbox_prompt(self, ann):
        """获取bbox提示"""
        if 'bbox_prompt' in ann:
            return np.array(ann['bbox_prompt'], dtype=np.float32)
        else:
            return np.array(ann['bbox'], dtype=np.float32)
    
    def sample_points_from_mask(self, mask, num_points=10):
        """从mask中采样正负点"""
        # 找到mask中的前景和背景点
        foreground = np.argwhere(mask > 0)
        background = np.argwhere(mask == 0)
        
        if len(foreground) == 0:
            # 如果没有前景点，使用中心点
            h, w = mask.shape
            foreground = np.array([[h//2, w//2]])
        
        if len(background) == 0:
            h, w = mask.shape
            background = np.array([[0, 0], [h-1, w-1]])
        
        # 采样正负点
        num_pos = min(max(1, num_points // 2), len(foreground))
        num_neg = min(max(1, num_points // 2), len(background))
        
        pos_indices = np.random.choice(len(foreground), num_pos, replace=False)
        neg_indices = np.random.choice(len(background), num_neg, replace=False)
        
        pos_points = foreground[pos_indices].astype(np.float32)
        neg_points = background[neg_indices].astype(np.float32)
        
        points = np.vstack([pos_points, neg_points])
        labels = np.concatenate([
            np.ones(num_pos, dtype=np.float32),
            np.zeros(num_neg, dtype=np.float32)
        ])
        
        # 随机打乱
        indices = np.random.permutation(len(points))
        return points[indices], labels[indices]