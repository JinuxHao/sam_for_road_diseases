"""
选择部分简单明显的数据进行训练
"""
import os
import re
import tqdm
import numpy as np
from PIL import Image

# 选择数据集来源
dir_list = ["D:/Download/CodeSpace/SAM_Road_diseases/source/AEL",
            "D:/Download/CodeSpace/SAM_Road_diseases/source/CFD",
            "D:/Download/CodeSpace/SAM_Road_diseases/source/CT200",
            "D:/Download/CodeSpace/SAM_Road_diseases/source/GAPS384",
            "D:/Download/CodeSpace/SAM_Road_diseases/source/crack500"
]

# 输出目录
output_dir = "D:/Download/CodeSpace/SAM_Road_diseases/light_dataset"
os.makedirs(output_dir, exist_ok=True)

output_img_dir = os.path.join(output_dir, "images")
output_mask_dir = os.path.join(output_dir, "masks")
output_ann_dir = os.path.join(output_dir, "annotations")

os.makedirs(output_img_dir, exist_ok=True)
os.makedirs(output_mask_dir, exist_ok=True)
os.makedirs(output_ann_dir, exist_ok=True)


def build_coco_annotation(image_id, category_id, mask_array):
    """构建COCO格式的annotation"""
    from pycocotools import mask as maskUtils
    binary_mask = (mask_array > 0).astype(np.uint8)
    rle = maskUtils.encode(np.asfortranarray(binary_mask)) # 生成RLE格式的分割信息

    # 根据RLE计算边界框
    bbox = maskUtils.toBbox(rle).tolist() # [x, y, width, height]
    # 根据mask信息随机找正、负样本点各一个
    point_pos = np.argwhere(binary_mask == 1)
    point_neg = np.argwhere(binary_mask == 0)

    if len(point_pos) > 0:
        point_pos = point_pos[np.random.choice(len(point_pos))]
    if len(point_neg) > 0:
        point_neg = point_neg[np.random.choice(len(point_neg))]

    # 构建annotation字典
    annotation = {
        "id": image_id,
        "image_id": image_id,
        "category_id": category_id,
        "segmentation": rle,
        "area": int(np.sum(mask_array)),
        "iscrowd": 0
    }
    
    return annotation

for dir_path in dir_list:
    # 获取上一级目录名称作为类别标签
    category = os.path.basename(dir_path)

    # 处理每个目录下的图像和掩码文件（"images"文件夹下）
    image_dir = os.path.join(dir_path, "images")
    for image_name in tqdm.tqdm(os.listdir(image_dir), desc=f"Processing {category}"):
        if not image_name.lower().endswith(('.jpg', '.jpeg', '.png')):
            continue  # 跳过非图像文件

        # 构建图像和掩码的路径
        image_path = os.path.join(image_dir, image_name)
        mask_path = os.path.join(dir_path, "masks", image_name)
        mask_path = re.sub(r'\.(jpg|jpeg|png)$', '.png', mask_path, flags=re.IGNORECASE)  # 掩码是PNG格式

        # 读取图像和掩码
        image = Image.open(image_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")

        # 将掩码转换为numpy数组并检查是否包含目标区域
        mask_array = np.array(mask)
        if np.sum(mask_array) == 0:
            continue  # 跳过没有目标区域的图像

        # 保存图像和掩码到输出目录
        output_image_path = os.path.join(output_img_dir, f"{category}_{image_name}")
        output_mask_path = os.path.join(output_mask_dir, f"{category}_{image_name.replace('.jpg', '.png').replace('.jpeg', '.png')}")
        image.save(output_image_path)
        mask.save(output_mask_path)

        # 生成COCO格式的annotation
        annotation = build_coco_annotation(image_id=category + "_" + image_name, category_id=1, mask_array=mask_array)
        annotation_path = os.path.join(output_ann_dir, f"{category}_annotations.json")
