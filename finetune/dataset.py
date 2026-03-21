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
from albumentations.pytorch import ToTensorV2


# NOTE:
# - 本数据集返回的结构（给 trainer 使用）:
#   image: float32 Tensor, shape [3, H, W]，已按 SAM 预处理做 normalize
#   mask:  float32 Tensor, shape [1, H, W]，取值 0/1
#   point_coords: np.ndarray(float32), shape [K, 2]，keypoint坐标格式为 (x, y)
#   point_labels: np.ndarray(float32), shape [K]，K个点的标签(1=正点,0=负点)
#   bbox:  np.ndarray(float32), shape [4]，COCO格式 (x, y, w, h)
#   original_size: torch.Tensor, shape [2]，原图 (H, W)


class SAMDataset(Dataset):
    def __init__(self, annotation_file, image_dir, split='train', image_size=1024, sam_model=None):
        """初始化SAM数据集

        Args:
            annotation_file: COCO格式的标注文件路径
            image_dir: 图像目录
            split: 数据集分割类型 ('train', 'val', 'test')
            image_size: 训练/验证时统一resize的尺寸（H=W=image_size）
            sam_model: （可选）SAM模型实例；如传入将读取 model.pixel_mean/std 作为归一化参数
        """
        self.annotation_file = annotation_file
        self.image_dir = image_dir
        self.split = split
        self.image_size = image_size

        # SAM 推荐的 normalize 参数：优先从模型读取，否则用官方默认值
        # SAM 默认：pixel_mean=[123.675,116.28,103.53], pixel_std=[58.395,57.12,57.375]（RGB, 0-255域）
        if sam_model is not None and hasattr(sam_model, 'pixel_mean') and hasattr(sam_model, 'pixel_std'):
            pm = sam_model.pixel_mean
            ps = sam_model.pixel_std
            if isinstance(pm, torch.Tensor):
                pm = pm.detach().cpu().view(-1).tolist()
            if isinstance(ps, torch.Tensor):
                ps = ps.detach().cpu().view(-1).tolist()
            self.pixel_mean = tuple(float(x) for x in pm)
            self.pixel_std = tuple(float(x) for x in ps)
        else:
            self.pixel_mean = (123.675, 116.28, 103.53)
            self.pixel_std = (58.395, 57.12, 57.375)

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
        """根据分割类型获取数据增强

        关键约定：
        - keypoints 使用 Albumentations 的 KeypointParams(format='xy')，即 (x, y)
        - bbox 使用 COCO 格式 (x, y, w, h)
        - 图像 normalize 使用 SAM 的 pixel_mean/std（0-255域），与 SAM 官方 preprocess 对齐
        """
        if self.split == 'train':
            transforms = [
                A.Resize(self.image_size, self.image_size),

                # 几何增强（会同步作用于 image/mask/keypoints/bboxes）
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.RandomRotate90(p=0.5),

                # 颜色增强（只作用于 image）
                A.RandomBrightnessContrast(
                    p=0.2,
                    brightness_limit=0.1,
                    contrast_limit=0.1,
                ),

                # ✅ SAM 风格 normalize：在 0-255 域做 (x-mean)/std
                A.Normalize(
                    mean=self.pixel_mean,
                    std=self.pixel_std,
                    max_pixel_value=255.0,
                ),
                ToTensorV2(),
            ]
        else:
            transforms = [
                A.Resize(self.image_size, self.image_size),
                A.Normalize(
                    mean=self.pixel_mean,
                    std=self.pixel_std,
                    max_pixel_value=255.0,
                ),
                ToTensorV2(),
            ]

        # bbox 可能因为可见性被过滤；为了保证读取 bboxes[0] 不会空，min_visibility 设为 0.0
        bbox_params = A.BboxParams(
            format='coco',
            min_area=1,
            min_visibility=0.0,
        )

        keypoint_params = A.KeypointParams(
            format='xy',
            remove_invisible=False,
        )

        return A.Compose(
            transforms=transforms,
            bbox_params=bbox_params,
            keypoint_params=keypoint_params,
        )

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, idx):
        image_id = self.image_ids[idx]
        image_info = self.image_id_to_info[image_id]
        annotations = self.image_id_to_anns[image_id]

        # 训练随机挑一个实例，验证/测试固定用第一个（保证可复现）
        if self.split == 'train':
            ann = random.choice(annotations)
        else:
            ann = annotations[0]

        return self.load_item(image_info, ann)

    def load_item(self, image_info, ann):
        """加载单个数据项"""
        image_path = os.path.join(self.image_dir, self.split, image_info['file_name'])

        image = cv2.imread(image_path)
        if image is None:
            raise FileNotFoundError(f"Cannot load image: {image_path}")

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        original_size = image.shape[:2]  # (H, W)

        # mask: np.uint8, shape [H, W], value 0/1
        mask = self.decode_mask(ann, original_size)

        # point_coords: np.float32, shape [N,2], 坐标格式 MUST be (x,y)
        # point_labels: np.float32, shape [N], 1/0
        point_coords, point_labels = self.get_point_prompts(ann, mask)

        # ✅ 只选择一个点进行提示：优先取正点(标签=1)。
        # 修复原来的逻辑错误：len(point_coords) == 1 时也应该能选出点。
        point_coord = []  # Albumentations 需要 list[tuple(x,y)] 或 list[list]
        point_label = []
        if len(point_coords) >= 1:
            pos_indices = np.where(point_labels == 1)[0]
            if len(pos_indices) > 0:
                chosen_index = int(np.random.choice(pos_indices))
            else:
                chosen_index = 0

            # Albumentations keypoints 传入: list of (x,y)
            chosen_xy = point_coords[chosen_index].tolist()
            point_coord = [chosen_xy]
            point_label = [float(point_labels[chosen_index])]

        # bbox: np.float32, shape [4], COCO (x,y,w,h)
        bbox = self.get_bbox_prompt(ann)

        # 应用变换：会同步变换 image/mask/keypoints/bboxes
        transformed = self.transform(
            image=image,
            mask=mask,
            keypoints=point_coord,
            bboxes=[bbox],
        )

        # transformed['image']: torch.FloatTensor [3,H,W]
        # transformed['mask']: torch.Tensor [H,W]
        transformed_image = transformed['image']
        transformed_mask = transformed['mask'].unsqueeze(0).float()  # [1,H,W]

        # keypoints: list[(x,y)] -> np.ndarray [K,2]
        transformed_point = np.array(transformed.get('keypoints', []), dtype=np.float32)

        # bbox: list[(x,y,w,h)]，兜底保证不空
        bboxes_out = transformed.get('bboxes', [])
        if len(bboxes_out) == 0:
            transformed_bbox = np.array(bbox, dtype=np.float32)
        else:
            transformed_bbox = np.array(bboxes_out[0], dtype=np.float32)

        return {
            'image': transformed_image,
            'mask': transformed_mask,

            # 这里保持为 numpy，trainer 会 torch.tensor(...).to(device)
            'point_coords': transformed_point,
            'point_labels': np.array(point_label, dtype=np.float32),
            'bbox': transformed_bbox,

            'original_size': torch.tensor(original_size),
            'image_id': torch.tensor(image_info['id']),
            'annotation_id': torch.tensor(ann['id']),
            'image_path': image_path,
        }

    def decode_mask(self, ann, image_size):
        """解码掩码（支持RLE和多边形）"""
        segmentation = ann['segmentation']

        if isinstance(segmentation, dict) and 'counts' in segmentation:
            rle = segmentation
            mask = mask_utils.decode(rle)  # type: ignore
        elif isinstance(segmentation, list) and len(segmentation) > 0:
            mask = np.zeros((image_size[0], image_size[1]), dtype=np.uint8)
            for poly in segmentation:
                poly_array = np.array(poly).reshape(-1, 2)
                cv2.fillPoly(mask, [poly_array.astype(np.int32)], 1)
        else:
            mask = np.zeros((image_size[0], image_size[1]), dtype=np.uint8)
            bbox = ann['bbox']
            x, y, w, h = map(int, bbox)
            mask[y:y+h, x:x+w] = 1

        return mask.astype(np.uint8)

    def get_point_prompts(self, ann, mask, num_points=10):
        """获取点提示

        返回：
            point_coords: np.ndarray float32, shape [N,2], format (x,y)
            point_labels: np.ndarray float32, shape [N]
        """
        if 'point_coords' in ann and 'point_labels' in ann:
            point_coords = np.array(ann['point_coords'], dtype=np.float32)
            point_labels = np.array(ann['point_labels'], dtype=np.float32)
            if len(point_coords) > 0:
                return point_coords, point_labels

        return self.sample_points_from_mask(mask, num_points)

    def get_bbox_prompt(self, ann):
        """获取bbox提示

        返回：np.ndarray float32, shape [4], COCO (x,y,w,h)
        """
        if 'bbox_prompt' in ann:
            return np.array(ann['bbox_prompt'], dtype=np.float32)
        return np.array(ann['bbox'], dtype=np.float32)

    def sample_points_from_mask(self, mask, num_points=10):
        """从mask中采样正负点

        注意：np.argwhere 返回的是 (y, x)。
        Albumentations KeypointParams(format='xy') 需要 (x, y)。

        返回：
            points_xy: np.ndarray float32, shape [N,2], (x,y)
            labels:    np.ndarray float32, shape [N]
        """
        foreground_yx = np.argwhere(mask > 0)  # (y, x)
        background_yx = np.argwhere(mask == 0)

        if len(foreground_yx) == 0:
            h, w = mask.shape
            foreground_yx = np.array([[h // 2, w // 2]])

        if len(background_yx) == 0:
            h, w = mask.shape
            background_yx = np.array([[0, 0], [h - 1, w - 1]])

        num_pos = min(max(1, num_points // 2), len(foreground_yx))
        num_neg = min(max(1, num_points // 2), len(background_yx))

        pos_indices = np.random.choice(len(foreground_yx), num_pos, replace=False)
        neg_indices = np.random.choice(len(background_yx), num_neg, replace=False)

        pos_points_yx = foreground_yx[pos_indices].astype(np.float32)
        neg_points_yx = background_yx[neg_indices].astype(np.float32)

        points_yx = np.vstack([pos_points_yx, neg_points_yx])
        labels = np.concatenate([
            np.ones(num_pos, dtype=np.float32),
            np.zeros(num_neg, dtype=np.float32),
        ])

        # ✅ (y,x) -> (x,y)
        points_xy = points_yx[:, ::-1]

        indices = np.random.permutation(len(points_xy))
        return points_xy[indices], labels[indices]