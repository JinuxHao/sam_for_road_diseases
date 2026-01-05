"""
处理数据，以适应SAM模型的输入要求。
数据集包括AEL、CFD、CT200、GAPS384、rdd2022等。
"""
import os
import re
import tqdm
import numpy as np
from PIL import Image

# 整理图像文件
def organize_image_files(input_dirs, output_dir):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir) # 创建输出目录

    for input_dir in input_dirs: 
        # 遍历input_dir下的文件夹，找到包含"img"的文件夹
        root, dirs, _ = os.walk(input_dir).__next__()
        for dir_name in dirs:
            if "img" in dir_name:
                input_dir = os.path.join(root, dir_name)
                break
        # 获取所有图片文件
        all_files = []
        for root, _, files in os.walk(input_dir):
            for file in files:
                if file.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff')):
                    all_files.append((root, file))
        for root, file in tqdm.tqdm(all_files, desc=f"处理图像: {input_dir}"):
            img_path = os.path.join(root, file) # 构建图像文件路径
            img = Image.open(img_path).convert('RGB') # 确保图像为RGB格式
            img = img.resize((1024, 1024), Image.Resampling.BILINEAR) # 调整图像大小
            # 重命名图像文件，以避免命名冲突，以来源目录名去掉"_img"作为前缀
            new_file_name = f"{os.path.basename(input_dir).replace('_img', '')}_{file}"

            # #格式统一为JPG
            # img = img.convert("RGB") if not new_file_name.lower().endswith('.jpg') else img
            # new_file_name = os.path.splitext(new_file_name)[0] + '.jpg'
            img.save(os.path.join(output_dir, new_file_name)) # 保存图像到输出目录

# 整理掩膜文件
def organize_mask_files(input_dirs, output_dir):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir) # 创建输出目录

    for input_dir in input_dirs:
        # 遍历input_dir下的文件夹，找到包含"gt"的文件夹
        root, dirs, _ = os.walk(input_dir).__next__()
        for dir_name in dirs:
            if "gt" in dir_name:
                input_dir = os.path.join(root, dir_name)
                break
        # 获取所有掩膜文件
        all_files = []
        for root, _, files in os.walk(input_dir): # 遍历目录
            for file in files:
                if file.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff')):
                    all_files.append((root, file))
        for root, file in tqdm.tqdm(all_files, desc=f"处理掩膜: {input_dir}"):
            mask_path = os.path.join(root, file) # 构建掩膜文件路径
            mask = Image.open(mask_path)
            # 将位深度转换为1位
            if mask.mode != '1':
                mask = mask.convert('1')

            # 处理掩膜中0表示前景，255表示背景的情况，对其进行反转
            # 如果图像中1占据大部分，则进行反转
            mask_array = np.array(mask)
            # # 首先二值化
            # mask_array = np.where(mask_array > 128, 1, 0).astype(np.uint8)
            if np.sum(mask_array == 1) > np.sum(mask_array == 0):
                mask_array = np.where(mask_array == 0, 255, 0).astype(np.uint8)
            mask = Image.fromarray(mask_array)

            mask = mask.resize((1024, 1024), Image.Resampling.NEAREST) # 调整掩膜大小
            # 重命名掩膜文件，以避免命名冲突，以来源目录名去掉"_gt"作为前缀
            new_file_name = f"{os.path.basename(input_dir).replace('_gt', '')}_{file}"

            # 将掩膜统一处理为8位
            mask = mask.convert('L')

            # 保存为jpg格式
            new_file_name = os.path.splitext(new_file_name)[0] + '.jpg'
            mask = mask.convert('RGB')

            mask.save(os.path.join(output_dir, new_file_name)) # 保存掩膜到输出目录

# 单独处理rdd2022数据集

#统一ale图像和掩膜的命名
def unify_ale(ale_dir):
    img_dir = os.path.join(ale_dir, "ale_img")
    gt_dir = os.path.join(ale_dir, "ale_gt")
    for file in os.listdir(img_dir):
        if file.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff')):
            base_name,suffix = os.path.splitext(file)
            new_name = base_name.replace('Im_GT_','') #去掉前缀Im_GT_
            # 判断base_name是否以“C18aor”形式结尾
            if re.search(r'\w\d+\wor$', base_name):
                # 去除末尾的or
                new_name = re.sub(r'or$', '', new_name)
            new_name = new_name + suffix
            os.rename(os.path.join(img_dir, file), os.path.join(img_dir, new_name))

    for file in os.listdir(gt_dir):
        if file.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff')):
            base_name, suffix = os.path.splitext(file)
            new_name = base_name.replace('GT_','') #去掉前缀GT_
            new_name = new_name + suffix
            os.rename(os.path.join(gt_dir, file), os.path.join(gt_dir, new_name))

# 统一CT200图像和掩膜的命名
def unify_ct200(ct200_dir):
    img_dir = os.path.join(ct200_dir, "CT200_img")
    for file in os.listdir(img_dir):
        if file.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff')):
            base_name, suffix = os.path.splitext(file)
            new_name = base_name.replace('gray_','') #去掉gray_
            new_name = new_name + suffix
            os.rename(os.path.join(img_dir, file), os.path.join(img_dir, new_name))


if __name__ == "__main__":
    # ale数据集单独处理
    # unify_ale("D:\\Download\\CodeSpace\\SAM_Road_diseases\\AEL")

    # ct200数据集单独处理
    unify_ct200("D:\\Download\\CodeSpace\\SAM_Road_diseases\\CT200")

    # 定义输入目录和输出目录
    input_directories = [
        "D:\\Download\\CodeSpace\\SAM_Road_diseases\\AEL",
        "D:\\Download\\CodeSpace\\SAM_Road_diseases\\CFD",
        "D:\\Download\\CodeSpace\\SAM_Road_diseases\\CT200",
        "D:\\Download\\CodeSpace\\SAM_Road_diseases\\GAPS384",
    ]
    output_directory_img = "D:\\Download\\CodeSpace\\SAM_Road_diseases\\organized_data\\organized_images"
    output_directory_mask = "D:\\Download\\CodeSpace\\SAM_Road_diseases\\organized_data\\organized_masks"
    # organize_image_files(input_directories, output_directory_img)
    organize_mask_files(input_directories, output_directory_mask)