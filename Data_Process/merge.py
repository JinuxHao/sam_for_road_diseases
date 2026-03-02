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
def organize_image_files(input_path, output_dir):
    input_directories = [
    "D:\\Download\\CodeSpace\\SAM_Road_diseases\\source\\AEL",
    "D:\\Download\\CodeSpace\\SAM_Road_diseases\\source\\CFD",
    "D:\\Download\\CodeSpace\\SAM_Road_diseases\\source\\CT200",
    "D:\\Download\\CodeSpace\\SAM_Road_diseases\\source\\GAPS384",
    ]

    if not os.path.exists(output_dir):
        os.makedirs(output_dir) # 创建输出目录

    for input_dir in os.listdir(input_path): 
        input_dir = os.path.join(input_path, input_dir)
        if input_dir in input_directories:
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
                img = img.resize((640,640), Image.Resampling.BILINEAR) # 调整图像大小
                # 重命名图像文件，以避免命名冲突，以来源目录名去掉"_img"作为前缀
                new_file_name = f"{os.path.basename(input_dir).replace('_img', '')}_{file}"

                # #格式统一为JPG
                # img = img.convert("RGB") if not new_file_name.lower().endswith('.jpg') else img
                # new_file_name = os.path.splitext(new_file_name)[0] + '.jpg'
                img.save(os.path.join(output_dir, new_file_name)) # 保存图像到输出目录
        else:
            # 访问其下的images文件夹
            input_dir = os.path.join(input_path, input_dir)
            img_dir = os.path.join(input_dir, "images")
            if os.path.exists(img_dir):
                for root, _, files in os.walk(img_dir):
                    for file in files:
                        if file.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff')):
                            img_path = os.path.join(root, file) # 构建图像文件路径
                            img = Image.open(img_path).convert('RGB') # 确保图像为RGB格式
                            img = img.resize((640, 640), Image.Resampling.BILINEAR) # 调整图像大小
                            file_name = os.path.basename(file)
                            # 格式统一为JPG
                            img = img.convert("RGB") if not file_name.lower().endswith('.jpg') else img
                            new_file_name = os.path.splitext(file_name)[0] + '.jpg'
                            img.save(os.path.join(output_dir, new_file_name)) # 保存图像到输出目录

# 整理掩膜文件
def organize_mask_files(input_path, output_dir):
    input_directories = [
    "D:\\Download\\CodeSpace\\SAM_Road_diseases\\source\\AEL",
    "D:\\Download\\CodeSpace\\SAM_Road_diseases\\source\\CFD",
    "D:\\Download\\CodeSpace\\SAM_Road_diseases\\source\\CT200",
    "D:\\Download\\CodeSpace\\SAM_Road_diseases\\source\\GAPS384",
    ]


    if not os.path.exists(output_dir):
        os.makedirs(output_dir) # 创建输出目录

    for input_dir in os.listdir(input_path):
        input_dir = os.path.join(input_path, input_dir)
        if input_dir in input_directories:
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
        else:
            # 访问其下的masks文件夹
            input_dir = os.path.join(input_path, input_dir)
            mask_dir = os.path.join(input_dir, "masks")
            if os.path.exists(mask_dir):
                for file in tqdm.tqdm(os.listdir(mask_dir), desc=f"处理掩膜: {mask_dir}"):
                    if file.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff')):
                        # 判断掩膜中纯绿色、红色、黄色的前景，将其直接都转换为白色，背景转换为黑色
                        mask_path = os.path.join(mask_dir, file) # 构建掩膜文件路径
                        mask = Image.open(mask_path)
                        mask_array = np.array(mask)
                        # 遍历掩膜中所有像素点，将绿色、红色、黄色的前景转换为白色，背景转换为黑色
                        for i in range(mask_array.shape[0]):
                            for j in range(mask_array.shape[1]):
                                pixel = mask_array[i, j]
                                if pixel.any() :
                                    mask_array[i, j] = [255, 255, 255] # 前景转换为白色
                                else:
                                    mask_array[i, j] = [0, 0, 0] # 背景转换为黑色
                        mask = Image.fromarray(mask_array)
                        # 调整掩膜大小
                        mask = mask.resize((640, 640), Image.Resampling.NEAREST)
                        # 将掩膜统一处理为8位
                        mask = mask.convert('L')
                        # 保存为jpg格式
                        base_name, suffix = os.path.splitext(file)
                        new_name = base_name + suffix
                        os.rename(os.path.join(mask_dir, file), os.path.join(mask_dir, new_name + suffix))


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

def unify_potholes(potholes_dir):
    # 遍历potholes_dir下的文件夹
    for root, dirs, files in os.walk(potholes_dir):
        # 再遍历每个文件夹
        for dir_name in dirs:
            dir_path = os.path.join(root, dir_name)
            # 遍历文件夹下的子文件夹
            for sub_dir in os.listdir(dir_path):
                sub_dir_path = os.path.join(dir_path, sub_dir)
                for dir in os.listdir(sub_dir_path):
                    file_path = os.path.join(sub_dir_path, dir)
                    for file in os.listdir(file_path):
                        if file.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff')):
                            base_name, suffix = os.path.splitext(file)
                            # 重命名文件名
                            # 检查是否已经有前缀
                            prefix = sub_dir[:3] + "_" + "img" if dir == "images" else sub_dir[:3] + "_" + "gt"
                            if not base_name.startswith(prefix):
                                new_name = prefix + "_" + base_name + suffix
                                new_name = dir_name + "_" + new_name # 添加文件夹名作为前缀
                                os.rename(os.path.join(file_path, file), os.path.join(file_path, new_name))
                            else:
                                # 仅保留一次前缀（如果前缀重复出现）
                                if base_name.count(prefix) >= 1:
                                    new_name = base_name.replace(prefix, '', 1) + suffix
                                    new_name = new_name[1:] if new_name.startswith('_') else new_name # 去掉开头的下划线
                                    new_name = dir_name + "_" + new_name # 添加文件夹名作为前缀
                                    os.rename(os.path.join(file_path, file), os.path.join(file_path, new_name))
                    


if __name__ == "__main__":
    # ale数据集单独处理
    # unify_ale("D:\\Download\\CodeSpace\\SAM_Road_diseases\\AEL")

    # ct200数据集单独处理
    # unify_ct200("D:\\Download\\CodeSpace\\SAM_Road_diseases\\CT200")

    # potholes数据集单独处理
    # unify_potholes("D:\\Download\\CodeSpace\\SAM_Road_diseases\\source\\Pothole-Mix")

    # 定义输入目录和输出目录
    input_directories = [
        "D:\\Download\\CodeSpace\\SAM_Road_diseases\\source\\AEL",
        "D:\\Download\\CodeSpace\\SAM_Road_diseases\\source\\CFD",
        "D:\\Download\\CodeSpace\\SAM_Road_diseases\\source\\CT200",
        "D:\\Download\\CodeSpace\\SAM_Road_diseases\\source\\GAPS384",
    ]
    output_directory_img = "D:\\Download\\CodeSpace\\SAM_Road_diseases\\organized_data\\organized_images"
    output_directory_mask = "D:\\Download\\CodeSpace\\SAM_Road_diseases\\organized_data\\organized_masks"

    input_path = "D:\\Download\\CodeSpace\\SAM_Road_diseases\\source"
    # organize_image_files(input_path, output_directory_img)
    organize_mask_files(input_path, output_directory_mask)