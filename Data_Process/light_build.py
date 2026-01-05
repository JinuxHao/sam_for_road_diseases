"""构造一个小数据集用于快速测试和调试数据处理流水线"""
import os
import shutil
import random
import json

src_root = "D:\\Download\\CodeSpace\\SAM_Road_diseases\\road_disease_dataset"  # 原始数据集路径
dst_root = "D:\\Download\\CodeSpace\\SAM_Road_diseases\\light_dataset"  # 轻量级数据集路径

# 创建目标目录
for sub in ["images", "masks"]:
    for split in ["train", "val", "test"]:
        os.makedirs(os.path.join(dst_root, sub, split), exist_ok=True)

# 每个划分中随机复制前5个样本
selected_names = []
for split in ["train", "val", "test"]:
    src_img_dir = os.path.join(src_root, "images", split)
    src_mask_dir = os.path.join(src_root, "masks", split)
    dst_img_dir = os.path.join(dst_root, "images", split)
    dst_mask_dir = os.path.join(dst_root, "masks", split)
    os.makedirs(dst_img_dir, exist_ok=True)
    os.makedirs(dst_mask_dir, exist_ok=True)

    src_ann_dir = os.path.join(src_root, "annotations")
    dst_ann_dir = os.path.join(dst_root, "annotations")
    os.makedirs(dst_ann_dir, exist_ok=True)

    all_names = os.listdir(src_img_dir)
    random.shuffle(all_names)
    selected_names = all_names[:10]  # 选择前10个样本

    # 从原始annotation文件中筛选对应的条目
    src_ann_path = os.path.join(src_ann_dir, f"{split}.json")
    with open(src_ann_path, 'r') as f:
        src_ann_data = json.load(f)
    dst_ann_path = os.path.join(dst_ann_dir, f"{split}.json")

    # 创建新的annotation文件
    dst_ann_data = {
        "images": [],
        "annotations": [],
        "categories": []
    }

    # 按照selected_names筛选images和annotations
    selected_img_ids = set()
    for img_info in src_ann_data["images"]:
        if img_info["file_name"] in selected_names:
            dst_ann_data["images"].append(img_info)
            selected_img_ids.add(img_info["id"])

    for ann_info in src_ann_data["annotations"]:
        if ann_info["image_id"] in selected_img_ids:
            dst_ann_data["annotations"].append(ann_info)
    dst_ann_data["categories"] = src_ann_data["categories"]

    # 保存新的annotation文件
    with open(dst_ann_path, 'w') as f:
        json.dump(dst_ann_data, f)

    for name in selected_names:
        shutil.copy(os.path.join(src_img_dir, name), os.path.join(dst_img_dir, name))
        mask_name = name.replace('.jpg', '.png').replace('.jpeg', '.png')  # 统一掩码为png格式
        shutil.copy(os.path.join(src_mask_dir, mask_name), os.path.join(dst_mask_dir, mask_name))


print("轻量级数据集构建完成！")