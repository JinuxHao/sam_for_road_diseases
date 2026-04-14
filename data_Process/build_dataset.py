"""Build a prompt-augmented COCO-style dataset for SAM fine-tuning."""
import json
import os
import shutil
import sys
from typing import Any, Dict, List, Optional, Sequence
import numpy as np
import tqdm
from PIL import Image

from prompt_predictor import PromptPredictor

sys.path.append("segment_anything")
from segment_anything import SamPredictor, sam_model_registry  # type: ignore


def to_python_list(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, list):
        return [to_python_list(v) for v in value]
    if isinstance(value, tuple):
        return [to_python_list(v) for v in value]
    if isinstance(value, dict):
        return {k: to_python_list(v) for k, v in value.items()}
    return value


def build_coco_annotation(
    annotation_id: int,
    image_id: int,
    category_id: int,
    mask_array: np.ndarray,
    prompts: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    from pycocotools import mask as mask_utils

    binary_mask = (mask_array > 0).astype(np.uint8)
    segmentation = mask_utils.encode(np.asfortranarray(binary_mask))

    if isinstance(segmentation, dict) and isinstance(segmentation["counts"], bytes):
        segmentation["counts"] = segmentation["counts"].decode("utf-8")
    elif isinstance(segmentation, list):
        for seg in segmentation:
            if isinstance(seg.get("counts"), bytes):
                seg["counts"] = seg["counts"].decode("utf-8")

    area = int(mask_utils.area(segmentation))
    coco_bbox = [int(v) for v in mask_utils.toBbox(segmentation).tolist()]

    point_coords: List[List[float]] = []
    point_labels: List[int] = []
    bbox_prompt = coco_bbox

    if prompts is None:
        pos_points = np.argwhere(binary_mask > 0)
        neg_points = np.argwhere(binary_mask == 0)

        if len(pos_points) == 0:
            print(f"Image ID {image_id} has no positive pixels. Skip annotation.")
            return None

        num_pairs = min(len(pos_points), 5)
        for _ in range(num_pairs):
            pos_point = pos_points[np.random.choice(len(pos_points))]
            point_coords.append([float(pos_point[1]), float(pos_point[0])])
            point_labels.append(1)

            if len(neg_points) > 0:
                neg_point = neg_points[np.random.choice(len(neg_points))]
                point_coords.append([float(neg_point[1]), float(neg_point[0])])
                point_labels.append(0)
    else:
        # prompts 已经在 prompt_predictor 里通过 mask + image embeddings 生成，
        # 这里直接写入 annotation，供后续 Dataset/Trainer 读取。
        point_coords = to_python_list(prompts.get("points", []))
        point_labels = [int(v) for v in to_python_list(prompts.get("labels", []))]
        bbox_prompt_raw = to_python_list(prompts.get("bbox_prompt", coco_bbox))
        bbox_prompt = [int(v) for v in bbox_prompt_raw] if len(bbox_prompt_raw) == 4 else coco_bbox

    annotation = {
        "id": int(annotation_id),
        "image_id": int(image_id),
        "category_id": int(category_id),
        "segmentation": segmentation,
        "area": area,
        "bbox": coco_bbox,
        "bbox_prompt": bbox_prompt,
        "iscrowd": 0,
        "point_coords": point_coords,
        "point_labels": point_labels,
    }
    return annotation


def resolve_mask_path(image_path: str, mask_dir: str) -> str:
    image_stem = os.path.splitext(os.path.basename(image_path))[0]
    return os.path.join(mask_dir, f"{image_stem}.png")


def split_files(all_files: Sequence[Any], train_ratio: float = 0.8, val_ratio: float = 0.1):
    total_count = len(all_files)
    train_count = int(total_count * train_ratio)
    val_count = int(total_count * val_ratio)

    train_files = list(all_files[:train_count])
    val_files = list(all_files[train_count : train_count + val_count])
    test_files = list(all_files[train_count + val_count :])
    return {
        "train": train_files,
        "val": val_files,
        "test": test_files,
    }


if __name__ == "__main__":
    dataset_path = "D:/Download/CodeSpace/SAM_Road_diseases/dataset_with_prompt"
    input_data_path = "D:/Download/CodeSpace/SAM_Road_diseases/source/essence_data"

    checkpoint_path = "finetune/vit_model/sam_vit_b_01ec64.pth"
    sam_model = sam_model_registry["vit_b"](checkpoint=checkpoint_path)
    prompt_predictor = PromptPredictor(sam_model, SamPredictor(sam_model))

    all_pairs = []
    for subdir in os.listdir(input_data_path):
        subdir_path = os.path.join(input_data_path, subdir)
        if not os.path.isdir(subdir_path):
            continue

        image_dir = os.path.join(subdir_path, "images")
        mask_dir = os.path.join(subdir_path, "masks")
        if not os.path.isdir(image_dir) or not os.path.isdir(mask_dir):
            continue

        for image_name in os.listdir(image_dir):
            if not image_name.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")):
                continue

            image_path = os.path.join(image_dir, image_name)
            mask_path = resolve_mask_path(image_path, mask_dir)
            if not os.path.exists(mask_path):
                print(f"Mask file not found, skip: {mask_path}")
                continue

            all_pairs.append((image_path, mask_path))

    np.random.seed(110) # 固定随机种子，确保每次运行得到相同的训练/验证/测试划分
    np.random.shuffle(all_pairs)
    split_to_pairs = split_files(all_pairs)

    os.makedirs(os.path.join(dataset_path, "images"), exist_ok=True)
    os.makedirs(os.path.join(dataset_path, "masks"), exist_ok=True)
    os.makedirs(os.path.join(dataset_path, "annotations"), exist_ok=True)

    output_img_path = os.path.join(dataset_path, "images")
    output_mask_path = os.path.join(dataset_path, "masks")
    output_annotation_path = os.path.join(dataset_path, "annotations")

    for split_name, split_pairs in split_to_pairs.items():
        os.makedirs(os.path.join(output_img_path, split_name), exist_ok=True)
        os.makedirs(os.path.join(output_mask_path, split_name), exist_ok=True)

        tmp_img_path = os.path.join(output_img_path, split_name)
        tmp_mask_path = os.path.join(output_mask_path, split_name)

        coco_annotation: Dict[str, Any] = {
            "images": [],
            "annotations": [],
            "categories": [{"id": 1, "name": "road_disease"}],
        }

        for idx, (image_path, mask_path) in enumerate(
            tqdm.tqdm(split_pairs, desc=f"Building {split_name} COCO annotation"),
            start=1,
        ):
            image = Image.open(image_path)
            mask_array = np.array(Image.open(mask_path))
            try:
                prompts = prompt_predictor.generate_high_quality_prompts(
                    image_path, mask_path,
                    fg_sample_num=100,
                    bg_sample_num=50,
                    top_k_fg=6,
                    top_k_bg=6, 
                    num_single_bboxes=3, # 每个实例生成的单一边界框数量
                    num_aggregate_bboxes=2, # 每个实例生成的聚合边界框数量
                    min_area_threshold=200, # 实例最小面积阈值，单位为像素
                )
            except Exception as exc:
                print(f"Failed to generate prompts for {image_path}: {exc}")
                continue

            annotation_info = build_coco_annotation(
                annotation_id=idx,
                image_id=idx,
                category_id=1,
                mask_array=mask_array,
                prompts=prompts,
            )

            if annotation_info is None:
                continue

            image_info = {
                "id": idx,
                "file_name": os.path.basename(image_path),
                "width": image.width,
                "height": image.height,
            }
            coco_annotation["images"].append(image_info)
            coco_annotation["annotations"].append(annotation_info)
            shutil.copy(image_path, tmp_img_path)
            shutil.copy(mask_path, tmp_mask_path)

        output_path = os.path.join(output_annotation_path, f"{split_name}.json")
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(coco_annotation, f, ensure_ascii=False, indent=2)
