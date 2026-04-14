"""Dataset for SAM fine-tuning with multi-point prompts."""

import json
import os
import random
from typing import Tuple

import albumentations as A
import cv2
import numpy as np
import torch
from albumentations.pytorch import ToTensorV2
from pycocotools import mask as mask_utils
from torch.utils.data import Dataset


class SAMDataset(Dataset):
    def __init__(
        self,
        annotation_file,
        image_dir,
        split="train",
        image_size=1024,
        sam_model=None,
        num_prompt_points=10, # 每个样本的提示点数量（正负点总和）；
                             #训练时会随机选择，验证/测试时会优先使用注释中的点并补齐到指定数量
    ):
        self.annotation_file = annotation_file
        self.image_dir = image_dir
        self.split = split
        self.image_size = image_size
        self.num_prompt_points = int(max(1, num_prompt_points))

        if sam_model is not None and hasattr(sam_model, "pixel_mean") and hasattr(sam_model, "pixel_std"):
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

        self.pixel_mean_01 = tuple(float(x) / 255.0 for x in self.pixel_mean)
        self.pixel_std_01 = tuple(float(x) / 255.0 for x in self.pixel_std)

        self.load_annotations()
        self.transform = self.get_transforms()

        print(
            f"Loaded {split} set: {len(self.image_ids)} images, "
            f"{len(self.annotations)} annotations, "
            f"{self.num_prompt_points} prompt points/sample"
        )

    def load_annotations(self):
        with open(self.annotation_file, "r", encoding="utf-8") as f:
            coco_data = json.load(f)

        self.image_id_to_info = {img["id"]: img for img in coco_data["images"]}
        self.image_id_to_anns = {}

        for ann in coco_data["annotations"]:
            img_id = ann["image_id"]
            self.image_id_to_anns.setdefault(img_id, []).append(ann)

        self.image_ids = list(self.image_id_to_anns.keys())
        self.annotations = coco_data["annotations"]
        self.categories = coco_data.get("categories", [])

    def get_transforms(self):
        if self.split == "train":
            transforms = [
                A.Resize(self.image_size, self.image_size),
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.RandomRotate90(p=0.5),
                A.RandomBrightnessContrast(
                    p=0.2,
                    brightness_limit=0.1,
                    contrast_limit=0.1,
                ),
                A.Normalize(
                    mean=self.pixel_mean_01,
                    std=self.pixel_std_01,
                    max_pixel_value=255.0,
                ),
                ToTensorV2(),
            ]
        else:
            transforms = [
                A.Resize(self.image_size, self.image_size),
                A.Normalize(
                    mean=self.pixel_mean_01,
                    std=self.pixel_std_01,
                    max_pixel_value=255.0,
                ),
                ToTensorV2(),
            ]

        bbox_params = A.BboxParams(
            format="coco",
            min_area=1,
            min_visibility=0.0,
            label_fields=[],
        )

        keypoint_params = A.KeypointParams(
            format="xy",
            remove_invisible=False,
            label_fields=["keypoint_labels"],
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

        ann = random.choice(annotations) if self.split == "train" else annotations[0]
        return self.load_item(image_info, ann)

    def load_item(self, image_info, ann):
        image_path = os.path.join(self.image_dir, self.split, image_info["file_name"])
        image = cv2.imread(image_path)
        if image is None:
            raise FileNotFoundError(f"Cannot load image: {image_path}")

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        original_size = image.shape[:2]

        mask = self.decode_mask(ann, original_size)
        point_coords, point_labels = self.get_point_prompts(ann, mask)
        point_coords, point_labels = self.select_prompt_points(
            point_coords,
            point_labels,
            target_size=self.num_prompt_points,
        )

        bbox = self.get_bbox_prompt(ann)

        transformed = self.transform(
            image=image,
            mask=mask,
            keypoints=point_coords.tolist(),
            keypoint_labels=point_labels.tolist(),
            bboxes=[bbox.tolist()],
        )

        transformed_image = transformed["image"]
        transformed_mask = transformed["mask"].unsqueeze(0).float()

        transformed_points = np.asarray(transformed.get("keypoints", []), dtype=np.float32).reshape(-1, 2)
        transformed_labels = np.asarray(transformed.get("keypoint_labels", []), dtype=np.int64).reshape(-1)
        transformed_points, transformed_labels = self.pad_prompt_points(
            transformed_points,
            transformed_labels,
            target_size=self.num_prompt_points,
            image_hw=(self.image_size, self.image_size),
        )

        bboxes_out = transformed.get("bboxes", [])
        if len(bboxes_out) == 0:
            mask_np = transformed_mask.squeeze(0).detach().cpu().numpy()
            ys, xs = np.where(mask_np > 0)
            if len(xs) == 0 or len(ys) == 0:
                bbox_xyxy = np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float32)
            else:
                x0, x1 = float(xs.min()), float(xs.max())
                y0, y1 = float(ys.min()), float(ys.max())
                bbox_xyxy = np.array([x0, y0, x1, y1], dtype=np.float32)
        else:
            bbox_coco = np.asarray(bboxes_out[0], dtype=np.float32).reshape(-1)
            if bbox_coco.size != 4:
                bbox_xyxy = np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float32)
            else:
                x, y, w, h = bbox_coco.tolist()
                bbox_xyxy = np.array([x, y, x + w, y + h], dtype=np.float32)

        bbox_xyxy[0] = np.clip(bbox_xyxy[0], 0.0, float(self.image_size - 1))
        bbox_xyxy[1] = np.clip(bbox_xyxy[1], 0.0, float(self.image_size - 1))
        bbox_xyxy[2] = np.clip(bbox_xyxy[2], 0.0, float(self.image_size - 1))
        bbox_xyxy[3] = np.clip(bbox_xyxy[3], 0.0, float(self.image_size - 1))
        if bbox_xyxy[2] < bbox_xyxy[0]:
            bbox_xyxy[0], bbox_xyxy[2] = bbox_xyxy[2], bbox_xyxy[0]
        if bbox_xyxy[3] < bbox_xyxy[1]:
            bbox_xyxy[1], bbox_xyxy[3] = bbox_xyxy[3], bbox_xyxy[1]

        return {
            "image": transformed_image,
            "mask": transformed_mask,
            "point_coords": transformed_points.astype(np.float32),
            "point_labels": transformed_labels.astype(np.int64),
            "bbox": bbox_xyxy.astype(np.float32),
            "boxes": bbox_xyxy.astype(np.float32),
            "original_size": torch.tensor(original_size, dtype=torch.int64),
            "image_id": torch.tensor(image_info["id"], dtype=torch.int64),
            "annotation_id": torch.tensor(ann["id"], dtype=torch.int64),
            "image_path": image_path,
        }

    def decode_mask(self, ann, image_size):
        segmentation = ann["segmentation"]

        if isinstance(segmentation, dict) and "counts" in segmentation:
            mask = mask_utils.decode(segmentation)  # type: ignore
        elif isinstance(segmentation, list) and len(segmentation) > 0:
            mask = np.zeros((image_size[0], image_size[1]), dtype=np.uint8)
            for poly in segmentation:
                poly_array = np.array(poly).reshape(-1, 2)
                cv2.fillPoly(mask, [poly_array.astype(np.int32)], 1)
        else:
            mask = np.zeros((image_size[0], image_size[1]), dtype=np.uint8)
            x, y, w, h = map(int, ann["bbox"])
            mask[y : y + h, x : x + w] = 1

        return mask.astype(np.uint8)

    def get_bbox_prompt(self, ann):
        if "bbox_prompt" in ann:
            bbox = np.asarray(ann["bbox_prompt"], dtype=np.float32)
        else:
            bbox = np.asarray(ann["bbox"], dtype=np.float32)

        bbox = bbox.reshape(-1).astype(np.float32)
        if bbox.size != 4:
            bbox = np.array([0, 0, 1, 1], dtype=np.float32)
        return bbox

    def get_point_prompts(self, ann, mask, num_points=10):
        if "point_coords" in ann and "point_labels" in ann:
            point_coords = np.asarray(ann["point_coords"], dtype=np.float32).reshape(-1, 2)
            point_labels = np.asarray(ann["point_labels"], dtype=np.int64).reshape(-1)
            k = min(len(point_coords), len(point_labels))
            if k > 0:
                return point_coords[:k], point_labels[:k]

        return self.sample_points_from_mask(mask, num_points)

    def select_prompt_points(self, point_coords, point_labels, target_size):
        point_coords = np.asarray(point_coords, dtype=np.float32).reshape(-1, 2)
        point_labels = np.asarray(point_labels, dtype=np.int64).reshape(-1)
        k = min(len(point_coords), len(point_labels))
        point_coords = point_coords[:k]
        point_labels = point_labels[:k]

        if k == 0:
            return self.pad_prompt_points(
                np.empty((0, 2), dtype=np.float32),
                np.empty((0,), dtype=np.int64),
                target_size=target_size,
                image_hw=(self.image_size, self.image_size),
            )

        if k <= target_size:
            return self.pad_prompt_points(
                point_coords,
                point_labels,
                target_size=target_size,
                image_hw=(self.image_size, self.image_size),
            )

        pos_idx = np.where(point_labels == 1)[0].tolist()
        neg_idx = np.where(point_labels == 0)[0].tolist()
        ign_idx = np.where(point_labels == -1)[0].tolist()

        if self.split == "train":
            random.shuffle(pos_idx)
            random.shuffle(neg_idx)
            random.shuffle(ign_idx)

        chosen = []
        target_neg = min(len(neg_idx), target_size // 3) if len(pos_idx) > 0 else min(len(neg_idx), target_size)
        target_pos = min(len(pos_idx), target_size - target_neg)

        chosen.extend(pos_idx[:target_pos])
        chosen.extend(neg_idx[:target_neg])

        remaining = pos_idx[target_pos:] + neg_idx[target_neg:] + ign_idx
        for idx in remaining:
            if len(chosen) >= target_size:
                break
            chosen.append(idx)

        if len(chosen) < target_size:
            all_indices = list(range(k))
            if self.split == "train":
                random.shuffle(all_indices)
            for idx in all_indices:
                if len(chosen) >= target_size:
                    break
                if idx not in chosen:
                    chosen.append(idx)

        chosen = chosen[:target_size]
        return point_coords[chosen], point_labels[chosen]

    @staticmethod
    def pad_prompt_points(point_coords, point_labels, target_size, image_hw: Tuple[int, int]):
        point_coords = np.asarray(point_coords, dtype=np.float32).reshape(-1, 2)
        point_labels = np.asarray(point_labels, dtype=np.int64).reshape(-1)
        k = min(len(point_coords), len(point_labels))
        point_coords = point_coords[:k]
        point_labels = point_labels[:k]

        h, w = image_hw
        center = np.array([[float(w / 2.0), float(h / 2.0)]], dtype=np.float32)

        if k == 0:
            point_coords = center.copy()
            point_labels = np.array([-1], dtype=np.int64)
            k = 1

        if k < target_size:
            pad_count = target_size - k
            pad_coords = np.repeat(center, pad_count, axis=0)
            pad_labels = np.full((pad_count,), -1, dtype=np.int64)
            point_coords = np.vstack([point_coords, pad_coords])
            point_labels = np.concatenate([point_labels, pad_labels])
        elif k > target_size:
            point_coords = point_coords[:target_size]
            point_labels = point_labels[:target_size]

        return point_coords.astype(np.float32), point_labels.astype(np.int64)

    def sample_points_from_mask(self, mask, num_points=10):
        foreground_yx = np.argwhere(mask > 0)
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
        labels = np.concatenate(
            [
                np.ones(num_pos, dtype=np.int64),
                np.zeros(num_neg, dtype=np.int64),
            ]
        )

        points_xy = points_yx[:, ::-1]
        indices = np.random.permutation(len(points_xy))
        return points_xy[indices], labels[indices]

# def vis_sample(sample):
#     """可视化SAMDataset中的一个样本，显示图像、掩码、提示点和边界框。"""

#     image = sample["image"].permute(1, 2, 0).detach().cpu().numpy().astype(np.float32)
#     mean01 = np.asarray(dataset.pixel_mean_01, dtype=np.float32).reshape(1, 1, 3)
#     std01 = np.asarray(dataset.pixel_std_01, dtype=np.float32).reshape(1, 1, 3)
#     image = np.clip(image * std01 + mean01, 0.0, 1.0)

#     mask = sample["mask"].squeeze(0).detach().cpu().numpy().astype(np.float32)
#     point_coords = np.asarray(sample["point_coords"], dtype=np.float32).reshape(-1, 2)
#     point_labels = np.asarray(sample["point_labels"], dtype=np.int64).reshape(-1)
#     bbox = np.asarray(sample["bbox"], dtype=np.float32).reshape(-1)

#     fig, ax = plt.subplots(figsize=(10, 10))
#     ax.imshow(image)

#     # 仅在前景区域叠置 GT 掩膜
#     mask_overlay = np.ma.masked_where(mask <= 0.5, mask)
#     ax.imshow(mask_overlay, cmap="Greens", alpha=0.45, interpolation="nearest")

#     pos = point_labels == 1
#     neg = point_labels == 0
#     ign = point_labels < 0

#     if np.any(pos):
#         ax.scatter(
#             point_coords[pos, 0],
#             point_coords[pos, 1],
#             s=70,
#             c="lime",
#             marker="o",
#             edgecolors="black",
#             linewidths=0.8,
#             label="Positive points",
#         )
#     if np.any(neg):
#         ax.scatter(
#             point_coords[neg, 0],
#             point_coords[neg, 1],
#             s=70,
#             c="red",
#             marker="x",
#             linewidths=1.6,
#             label="Negative points",
#         )
#     if np.any(ign):
#         ax.scatter(
#             point_coords[ign, 0],
#             point_coords[ign, 1],
#             s=40,
#             c="yellow",
#             marker=".",
#             alpha=0.6,
#             label="Ignored points",
#         )

#     if bbox.size == 4:
#         x0, y0, x1, y1 = bbox.tolist()
#         ax.add_patch(
#             Rectangle(
#                 (x0, y0),
#                 max(1.0, x1 - x0),
#                 max(1.0, y1 - y0),
#                 fill=False,
#                 edgecolor="cyan",
#                 linewidth=2,
#                 label="BBox prompt",
#             )
#         )

#     image_id = sample["image_id"].item() if torch.is_tensor(sample["image_id"]) else sample["image_id"]
#     ann_id = sample["annotation_id"].item() if torch.is_tensor(sample["annotation_id"]) else sample["annotation_id"]
#     ax.set_title(f"Sample visualization | image_id={image_id}, ann_id={ann_id}")
#     ax.axis("off")
#     ax.legend(loc="upper right")
#     plt.tight_layout()
#     plt.show()

if __name__ == "__main__":
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    dataset = SAMDataset(
        annotation_file="D:/Download/CodeSpace/SAM_Road_diseases/dataset_with_prompt/annotations/test.json",
        image_dir="D:/Download/CodeSpace/SAM_Road_diseases/dataset_with_prompt/images",
        split="test",
        image_size=1024,
        num_prompt_points=7,
    )

    sample = dataset[0]
    # vis_sample(sample)