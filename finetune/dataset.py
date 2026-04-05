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
#   point_labels: np.ndarray(int64), shape [K]，K个点的标签(1=正点,0=负点,-1=忽略)
#   bbox:  np.ndarray(float32), shape [4]，XYXY 格式 (x0, y0, x1, y1)，坐标在 resize 后图像空间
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
        self.annotation_file = annotation_file # COCO格式的标注文件路径
        self.image_dir = image_dir # 图像目录
        self.split = split # 数据集分割类型
        self.image_size = image_size # 训练/验证时统一resize的尺寸（H=W=image_size）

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

        # Albumentations Normalize 通常按 max_pixel_value 做尺度处理。
        # 为了与 SAM preprocess 等价（(img-mean255)/std255, img 是 0-255 域），
        # 这里使用 mean/std 的 0-1 域版本，并保留 max_pixel_value=255.0。
        self.pixel_mean_01 = tuple(float(x) / 255.0 for x in self.pixel_mean)
        self.pixel_std_01 = tuple(float(x) / 255.0 for x in self.pixel_std)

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
        - bbox 在增强阶段使用 COCO 格式 (x, y, w, h)
        - 返回给训练器时将 bbox 转成 SAM 需要的 XYXY
        - 图像 normalize 使用 SAM 的 pixel_mean/std（0-255域），与 SAM 官方 preprocess 对齐
        """
        if self.split == 'train':
            # 对于训练集，使用多样的数据增强来提升模型的泛化能力
            transforms = [
                A.Resize(self.image_size, self.image_size),
                A.HorizontalFlip(p=0.5), # 训练时随机水平翻转
                A.VerticalFlip(p=0.5), # 训练时随机垂直翻转
                A.RandomRotate90(p=0.5), # 训练时随机旋转90度
                A.RandomBrightnessContrast(
                    p=0.2,
                    brightness_limit=0.1,
                    contrast_limit=0.1,
                ), # 训练时随机调整亮度和对比度
                A.Normalize(
                    mean=self.pixel_mean_01,
                    std=self.pixel_std_01,
                    max_pixel_value=255.0,
                ), # 训练时归一化，验证/测试也必须 Normalize，保证与训练分布一致
                ToTensorV2(), # 训练时转换为 Tensor，验证/测试也必须转换为 Tensor，保证与训练分布一致
            ]
        else: # val/test
            #  val/test 也必须 Normalize，保证与训练分布一致
            transforms = [
                A.Resize(self.image_size, self.image_size),
                A.Normalize(
                    mean=self.pixel_mean_01,
                    std=self.pixel_std_01,
                    max_pixel_value=255.0,
                ),
                ToTensorV2(),
            ]

        # Albumentations 的 bbox_params 和 keypoint_params 定义
        bbox_params = A.BboxParams(
            format='coco',
            min_area=1,
            min_visibility=0.0,
            label_fields=[],
        )

        keypoint_params = A.KeypointParams(
            format='xy',
            remove_invisible=False,
        )

        # 返回数据增强组合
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

        mask = self.decode_mask(ann, original_size)

        point_coords, point_labels = self.get_point_prompts(ann, mask)

        #  只选择一个点进行提示：优先取正点(标签=1)。
        point_coord = []
        point_label = []
        if len(point_coords) >= 1:
            pos_indices = np.where(point_labels == 1)[0]
            if len(pos_indices) > 0:
                if self.split == 'train':
                    chosen_index = int(np.random.choice(pos_indices))
                else:
                    chosen_index = int(pos_indices[0])
            else:
                chosen_index = 0
            chosen_xy = point_coords[chosen_index].tolist()
            point_coord = [chosen_xy]
            point_label = [int(point_labels[chosen_index])]

        #  空提示时提供占位点，label=-1（SAM 语义：ignore）
        if len(point_coord) == 0:
            h, w = mask.shape
            point_coord = [[float(w / 2.0), float(h / 2.0)]]
            point_label = [-1]

        bbox = self.get_bbox_prompt(ann)  # COCO (x,y,w,h)

        transformed = self.transform(
            image=image,
            mask=mask,
            keypoints=point_coord,
            bboxes=[bbox],
        )

        transformed_image = transformed['image']
        transformed_mask = transformed['mask'].unsqueeze(0).float()  # [1,H,W]

        transformed_point = np.array(transformed.get('keypoints', []), dtype=np.float32).reshape(-1, 2)
        if transformed_point.shape[0] == 0:
            transformed_point = np.array([[float(self.image_size / 2.0), float(self.image_size / 2.0)]], dtype=np.float32)
            point_label = [-1]

        bboxes_out = transformed.get('bboxes', [])
        if len(bboxes_out) == 0:
            # 极少数情况下 bbox 可能被 Albumentations 判为无效并丢弃，此时从变换后的 mask 反推 bbox。
            mask_np = transformed_mask.squeeze(0).detach().cpu().numpy()
            ys, xs = np.where(mask_np > 0)
            if len(xs) == 0 or len(ys) == 0:
                bbox_xyxy = np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float32)
            else:
                x0, x1 = float(xs.min()), float(xs.max())
                y0, y1 = float(ys.min()), float(ys.max())
                bbox_xyxy = np.array([x0, y0, x1, y1], dtype=np.float32)
        else:
            bbox_coco = np.array(bboxes_out[0], dtype=np.float32).reshape(-1)
            if bbox_coco.size != 4:
                bbox_xyxy = np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float32)
            else:
                # COCO (x,y,w,h) -> XYXY (x0,y0,x1,y1) for SAM
                x, y, w, h = bbox_coco.tolist()
                bbox_xyxy = np.array([x, y, x + w, y + h], dtype=np.float32)

        # clamp 到有效范围，避免出现负坐标/越界
        bbox_xyxy[0] = np.clip(bbox_xyxy[0], 0.0, float(self.image_size - 1))
        bbox_xyxy[1] = np.clip(bbox_xyxy[1], 0.0, float(self.image_size - 1))
        bbox_xyxy[2] = np.clip(bbox_xyxy[2], 0.0, float(self.image_size - 1))
        bbox_xyxy[3] = np.clip(bbox_xyxy[3], 0.0, float(self.image_size - 1))
        if bbox_xyxy[2] < bbox_xyxy[0]:
            bbox_xyxy[0], bbox_xyxy[2] = bbox_xyxy[2], bbox_xyxy[0]
        if bbox_xyxy[3] < bbox_xyxy[1]:
            bbox_xyxy[1], bbox_xyxy[3] = bbox_xyxy[3], bbox_xyxy[1]

        return {
            'image': transformed_image,
            'mask': transformed_mask,
            'point_coords': transformed_point,
            #  labels 必须是 int64，且与 point_coords 数量对齐
            'point_labels': np.asarray(point_label, dtype=np.int64),
            'bbox': bbox_xyxy,
            #  兼容 test/推理代码常用命名：boxes = XYXY
            'boxes': bbox_xyxy,
            #  original_size 显式 int64
            'original_size': torch.tensor(original_size, dtype=torch.int64),
            'image_id': torch.tensor(image_info['id'], dtype=torch.int64),
            'annotation_id': torch.tensor(ann['id'], dtype=torch.int64),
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

    def get_bbox_prompt(self, ann):
        """获取bbox提示

        返回：np.ndarray float32, shape [4], COCO (x,y,w,h)

        说明：
        - 这里返回 COCO 格式是为了配合 Albumentations 在增强阶段对 bbox 的同步变换。
        - Dataset 最终返回给 Trainer/Test 的字段 `bbox`/`boxes` 是 XYXY (x0,y0,x1,y1)。
        """
        if 'bbox_prompt' in ann:
            bbox = np.array(ann['bbox_prompt'], dtype=np.float32)
        else:
            bbox = np.array(ann['bbox'], dtype=np.float32)

        #  确保 shape=[4]
        bbox = bbox.reshape(-1).astype(np.float32)
        if bbox.size != 4:
            bbox = np.array([0, 0, 1, 1], dtype=np.float32)
        return bbox

    def get_point_prompts(self, ann, mask, num_points=10):
        """获取点提示

        返回：
            point_coords: np.ndarray float32, shape [N,2], format (x,y)
            point_labels: np.ndarray float32, shape [N]
        """
        if 'point_coords' in ann and 'point_labels' in ann:
            point_coords = np.array(ann['point_coords'], dtype=np.float32)
            point_labels = np.array(ann['point_labels'])

            #  统一 labels 为 int64，并保证与 coords 长度对齐
            point_labels = point_labels.reshape(-1).astype(np.int64)
            point_coords = point_coords.reshape(-1, 2).astype(np.float32)
            k = min(len(point_coords), len(point_labels))
            if k > 0:
                return point_coords[:k], point_labels[:k]

        return self.sample_points_from_mask(mask, num_points)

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
            np.ones(num_pos, dtype=np.int64),
            np.zeros(num_neg, dtype=np.int64),
        ])

        #  (y,x) -> (x,y)
        points_xy = points_yx[:, ::-1]

        indices = np.random.permutation(len(points_xy))
        return points_xy[indices], labels[indices]
    

if __name__ == "__main__":
    #  简单测试数据集类，查看bbox和点提示是否正确加载和增强
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    dataset = SAMDataset(
        annotation_file="D:/Download/CodeSpace/SAM_Road_diseases/dataset_with_prompt/annotations/test.json",
        image_dir="D:/Download/CodeSpace/SAM_Road_diseases/dataset_with_prompt/images",
        split='test',
        image_size=1024,
    )

    sample = dataset[0]
    image = sample['image'].permute(1, 2, 0).cpu().numpy() # [H,W,3]
    mask = sample['mask'].squeeze(0).cpu().numpy() # [H,W]

    point_coords = np.asarray(sample['point_coords'], dtype=np.float32).reshape(-1, 2)
    point_labels = np.asarray(sample['point_labels'], dtype=np.int64).reshape(-1)
    bbox = np.asarray(sample['bbox'], dtype=np.float32).reshape(-1)

    # 可视化一个样本
    plt.figure(figsize=(10, 10))

    plt.imshow(image)
    plt.imshow(mask, alpha=0.5)

    # 可视化点提示
    if point_coords.shape[0] > 0:
        plt.scatter(point_coords[:, 0], point_coords[:, 1], c=point_labels, cmap='jet', alpha=0.5)

    # 可视化 bbox
    plt.imshow(image)
    if bbox.size == 4:
        x0, y0, x1, y1 = bbox.tolist()
        plt.gca().add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, color='red', linewidth=2))
    
    plt.show()
