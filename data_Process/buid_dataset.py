"""构造coco格式的数据集，包含图像、掩膜和annotation文件"""
import os
import sys
import json
import numpy as np
from PIL import Image
import tqdm
import shutil

from prompt_predictor import PromptPredictor # 引入PromptPredictor类，负责生成适合SAM的提示
sys.path.append("segment_anything") # 将segment_anything目录添加到系统路径中，以便导入SamPredictor
from segment_anything import SamPredictor, sam_model_registry # type: ignore 

def build_coco_annotation(image_id, category_id, mask_array, prompts=None):
    """根据掩膜数组构建COCO格式的annotation字典，包含分割信息、边界框、点提示等"""
    from pycocotools import mask as maskUtils

    # 计算分割信息
    segmentation = maskUtils.encode(np.asfortranarray(mask_array))

    # segmentation 是 dict，里面的 'counts' 是 bytes，需要转为 str
    if isinstance(segmentation, dict) and isinstance(segmentation['counts'], bytes):
        segmentation['counts'] = segmentation['counts'].decode('utf-8')
    # 如果是 list（多实例），也要处理
    elif isinstance(segmentation, list):
        for seg in segmentation:
            if isinstance(seg['counts'], bytes):
                seg['counts'] = seg['counts'].decode('utf-8')

    area = int(maskUtils.area(segmentation))

    annotation = None
    # 提示信息
    point_coords = []
    point_labels = []
    bboxes = []

    if prompts is None: #通过原方法生成提示
        bbox = maskUtils.toBbox(segmentation)
        # 将bbox转换为整数，并确保格式为 [x, y, width, height]
        bbox = [int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])]

        bboxes = bbox

        pos_points = np.argwhere(mask_array == 255)
        neg_points = np.argwhere(mask_array == 0)

        # 随机选择几个正样本点和几个负样本点
        if len(pos_points) > 0: # 如果存在正样本点
            pos_num = len(pos_points)

            for n in range(0,min(pos_num,5)):
                pos_point = pos_points[np.random.choice(len(pos_points))]
                point_coords.append([int(pos_point[1]), int(pos_point[0])])  # 注意坐标顺序为 (x, y)
                point_labels.append(1)  # 正样本点标签为1
        
                neg_point = neg_points[np.random.choice(len(neg_points))]
                point_coords.append([int(neg_point[1]), int(neg_point[0])])
                point_labels.append(0)  # 负样本点标签为0
        else: 
            print(f"图像ID {image_id} 没有正样本点，跳过该图像的annotation构建")
            return None


        # 打开图片检查一下正、负样本点是否位置正确
        # mask = Image.fromarray(mask_array)
        # # 在图片上标记正、负样本点
        # import matplotlib.pyplot as plt
        # plt.imshow(mask, cmap='gray')
        # for coord, label in zip(point_coords, point_labels):
        #     plt.scatter(coord[0], coord[1], c='r' if label == 1 else 'b', s=10)

    else: #利用PromptPredictor的提示，整合到annotation中
        point_coords = prompts['points']
        point_labels = prompts['labels']

        bboxes = prompts['bboxes']

        if not bboxes:
            print(f"图像ID {image_id} 的提示框为空，跳过该图像的annotation构建")
            return None

    annotation = {
    "id": image_id,
    "image_id": image_id,
    "category_id": category_id,
    "segmentation": segmentation,
    "area": area,
    "bbox": bboxes,
    "iscrowd": 0,
    "point_coords": point_coords,
    "point_labels": point_labels  # 正样本点标签为1，负样本点标签为0
    }

    return annotation


if __name__ == "__main__":
    # 输出数据集路径
    dataset_path = "D:/Download/CodeSpace/SAM_Road_diseases/dataset_with_prompt"

    # 输入数据路径
    input_data_path = "D:/Download/CodeSpace/SAM_Road_diseases/source/essence_data"

    # 实例化PromptPredictor对象
    # 先实例化模型
    CHECKPOINT_PATH = "finetune/vit_model/sam_vit_b_01ec64.pth"
    sam_model = sam_model_registry["vit_b"](checkpoint=CHECKPOINT_PATH)

    prompt_predictor = PromptPredictor(sam_model, SamPredictor(sam_model))

    # 遍历输入数据目录
    all_files = [] # 用于存储所有图像的路径
    for subdir in os.listdir(input_data_path):
        subdir_path = os.path.join(input_data_path, subdir)
        if os.path.isdir(subdir_path):
            # 构建图像和掩膜的路径
            image_dir = os.path.join(subdir_path, "images")
            mask_dir = os.path.join(subdir_path, "masks")

            # 处理每个图像文件
            for image_name in os.listdir(image_dir):
                if not image_name.lower().endswith(('.jpg', '.jpeg', '.png')):
                    continue  # 跳过非图像文件
                
                image_path = os.path.join(image_dir, image_name)

                mask_name = os.path.splitext(image_name)[0] + ".png"  # 掩膜文件名与图像文件名一致但扩展名为png
                mask_path = os.path.join(mask_dir, mask_name)

                if not os.path.exists(mask_path):
                    print(f"掩膜文件 {mask_path} 不存在，跳过 {image_name}")
                    continue  # 跳过没有对应掩膜的图像

                all_files.append(image_path) # 将图像路径添加到列表中，mask路径可以通过image_path推导得到
    
    # 设置随机种子并打乱文件列表
    np.random.seed(110)
    np.random.shuffle(all_files)

    # 设置训练、验证、测试集的划分比例
    total_count = len(all_files)
    train_count = int(total_count * 0.8)
    val_count = int(total_count * 0.1)
    test_count = total_count - train_count - val_count

    # 在输出数据集目录下创建子目录
    os.makedirs(os.path.join(dataset_path, "images"), exist_ok=True)
    os.makedirs(os.path.join(dataset_path, "masks"), exist_ok=True)
    os.makedirs(os.path.join(dataset_path, "annotations"), exist_ok=True)
    output_img_path = os.path.join(dataset_path, "images")
    output_mask_path = os.path.join(dataset_path, "masks")
    output_annotation_path = os.path.join(dataset_path, "annotations")

    for type_name, count in zip(["train", "val", "test"], [train_count, val_count, test_count]):
        # 在images和masks目录下创建对应的子目录
        os.makedirs(os.path.join(output_img_path, type_name), exist_ok=True)
        os.makedirs(os.path.join(output_mask_path, type_name), exist_ok=True)
        tmp_img_path = os.path.join(output_img_path, type_name)
        tmp_mask_path = os.path.join(output_mask_path, type_name)

        # 构建COCO格式的annotation文件
        coco_annotation = {
            "images": [],
            "annotations": []
        }

        for idx in tqdm.tqdm(range(count), desc=f"构建{type_name}集COCO annotation"):
            image_id = idx + 1  # 从1开始的图像ID
            category_id = 1  # 假设只有一个类别，类别ID为1

            image_path = all_files[idx]

            # 构建图像信息
            image_info = {
                "id": image_id,
                "file_name": os.path.basename(image_path),
                "width": Image.open(image_path).width,
                "height": Image.open(image_path).height
            }
            coco_annotation["images"].append(image_info)

            mask_path = image_path.replace("images", "masks").replace('.jpg', '.png')
            mask_array = np.array(Image.open(mask_path))

            # 使用PromptPredictor生成适合SAM的提示（点坐标和标签、框提示）
            prompts = prompt_predictor.generate_high_quality_prompts(image_path,mask_path)

            # 构建annotation信息
            annotation_info = build_coco_annotation(image_id, category_id, mask_array, prompts)
            
            
            # 将图像和掩膜复制到对应的子目录
            if annotation_info is not None:
                coco_annotation["annotations"].append(annotation_info)
                shutil.copy(image_path, tmp_img_path)
                shutil.copy(mask_path, tmp_mask_path)

        # 保存COCO格式的annotation文件
        output_path = os.path.join(output_annotation_path, "{}.json".format(type_name))
        with open(output_path, "w") as f:
            json.dump(coco_annotation, f) 

