"""
组织文件格式，将数据集整理为SAM要求的COCO风格目录结构。
已有数据集整理为images和masks两个文件夹，图像和掩膜文件命名一致。
图像调整为1024x1024大小，掩膜调整为8位深度的单通道图像，前景为255，背景为0。
"""
import os
import shutil
import random
import json
import numpy as np
from PIL import Image
from pycocotools import mask as maskUtils
import tqdm

# 配置路径
src_img_dir = "D:\\Download\\CodeSpace\\SAM_Road_diseases\\organized_data\\organized_images"
src_mask_dir = "D:\\Download\\CodeSpace\\SAM_Road_diseases\\organized_data\\organized_masks"
dst_root = "D:\\Download\\CodeSpace\\SAM_Road_diseases\\road_disease_dataset" # 目标根目录
splits = {"train": 0.8, "val": 0.1, "test": 0.1}  # 训练验证测试比例

# 创建目标目录
for sub in ["images", "masks", "annotations"]:
    for split in splits:
        os.makedirs(os.path.join(dst_root, sub, split), exist_ok=True)
os.makedirs(os.path.join(dst_root, "annotations"), exist_ok=True)


# 收集所有样本
all_names = []
for f in os.listdir(src_img_dir):
    # 将后缀改为png，与掩膜文件名一致
    f = f.replace('.jpg', '.png').replace('.jpeg', '.png')
    if os.path.exists(os.path.join(src_mask_dir, f)):
        # 添加原始图像文件名（不带扩展名）到列表中
        file_name = os.path.splitext(f)[0] # 去掉扩展名
        all_names.append(file_name)

random.shuffle(all_names) # 打乱顺序
n_total = len(all_names) # 样本总数
n_train = int(n_total * splits["train"])
n_val = int(n_total * splits["val"])

# 训练集文件名列表
train_names = all_names[:n_train] 
val_names = all_names[n_train:n_train + n_val] 
test_names = all_names[n_train + n_val:]

split_map = {"train": train_names, "val": val_names, "test": test_names} # 划分映射

# 游程编码
def binary_mask_to_rle(binary_mask): 
    pixels = binary_mask.flatten(order='F')
    pixels = np.concatenate([[0], pixels, [0]])
    runs = np.where(pixels[1:] != pixels[:-1])[0] + 1
    runs[1::2] -= runs[::2]
    return [int(x) for x in runs]

# 处理每个划分
for split, names in split_map.items():
    images = []
    annotations = []
    ann_id = 1
    for idx, img_name in tqdm.tqdm(enumerate(names), desc=f"处理{split}集"):
        img_name = img_name + ".jpg" # 原始图像文件名
        img_path = os.path.join(src_img_dir, img_name)
        mask_path = os.path.join(src_mask_dir, img_name)
        mask_path = mask_path.replace('.jpg', '.png').replace('.jpeg', '.png') # 掩膜文件名（统一为png格式）
        # 拷贝图片和掩码
        dst_img_path = os.path.join(dst_root, "images", split, img_name) 
        dst_mask_path = os.path.join(dst_root, "masks", split, img_name.replace('.jpg', '.png').replace('.jpeg', '.png')) # 统一掩码为png格式
        # shutil.copy(img_path, dst_img_path)
        # shutil.copy(mask_path, dst_mask_path)

        img = Image.open(img_path).convert("RGB") # 确保图像为RGB格式
        # resize图像为1024x1024
        img = img.resize((1024, 1024),Image.Resampling.BILINEAR)
        # 保存到目标路径
        img.save(dst_img_path)
        
        width, height = img.size
        # 记录图像信息
        images.append({
            "id": idx + 1,
            "file_name": img_name,
            "width": width,
            "height": height
        })

        mask = Image.open(mask_path).convert("L") # 读取掩膜为单通道
        mask = mask.resize((1024, 1024),Image.Resampling.NEAREST) # resize掩膜，使用最近邻插值保持标签不变
        # 保存到目标路径
        mask.save(dst_mask_path)

        mask_np = np.array(mask)
        mask_bin = (mask_np == 255).astype(np.uint8)
        rle = maskUtils.encode(np.asfortranarray(mask_bin))
        if isinstance(rle['counts'], bytes):
            rle['counts'] = rle['counts'].decode('ascii')  # COCO要求字符串
        pos = np.where(mask_bin) 
        if pos[0].size == 0: # 为空掩膜则跳过
            continue
        xmin, xmax = int(np.min(pos[1])), int(np.max(pos[1]))
        ymin, ymax = int(np.min(pos[0])), int(np.max(pos[0]))
        bbox = [xmin, ymin, xmax - xmin + 1, ymax - ymin + 1]
        
        # 生成点提示（正样本点：随机一个前景点，负样本点：随机背景点）
        if pos[0].size > 0:
            rand_idx = np.random.randint(0, pos[0].size)
            y_center = int(pos[0][rand_idx])
            x_center = int(pos[1][rand_idx])
            point_coords = [[x_center, y_center]]
            point_labels = [1]
            # 负样本点（随机选一个背景点）
            bg_indices = np.where(mask_bin == 0)
            if bg_indices[0].size > 0:
                rand_idx = np.random.randint(0, bg_indices[0].size)
                y_bg = int(bg_indices[0][rand_idx])
                x_bg = int(bg_indices[1][rand_idx])
                point_coords.append([x_bg, y_bg])
                point_labels.append(0)
        else:
            point_coords = []
            point_labels = []

        # 生成框提示（掩码的外接矩形）
        bbox_prompt = bbox  # [xmin, ymin, w, h]

        annotations.append({
            "id": ann_id,
            "image_id": idx + 1,
            "category_id": 1,
            "segmentation": rle,
            "area": int(np.sum(mask_bin)),
            "bbox": bbox,
            "iscrowd": 0,
            "point_coords": point_coords,
            "point_labels": point_labels,
            "bbox_prompt": bbox_prompt
        })
        ann_id += 1

    categories = [{"id": 1, "name": "object"}]
    coco_dict = {
        "images": images,
        "annotations": annotations,
        "categories": categories
    }

    with open(os.path.join(dst_root, "annotations", f"{split}.json"), "w") as f:
        json.dump(coco_dict, f, indent=2)
    print(f"{split} set: {len(images)} images, annotation saved.")

print("All splits finished.")