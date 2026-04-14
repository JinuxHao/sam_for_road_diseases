"""
整理多源的图像文件
"""
import os
import shutil
import tqdm

def organize_pothole_mix(input_path, output_img_dir, output_gt_dir):
    # 遍历input_path下的所有文件夹
    for folder in os.listdir(input_path):
        # 遍历“images”和“masks”文件夹
        img_folder = os.path.join(input_path, folder, "images")
        gt_folder = os.path.join(input_path, folder, "masks")
        if os.path.exists(img_folder) and os.path.exists(gt_folder):
            # 遍历“images”文件夹中的所有图像文件
            for img_file in tqdm.tqdm(os.listdir(img_folder), desc=f"处理图像: {img_folder}"):
                if img_file.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff')):
                    img_path = os.path.join(img_folder, img_file)
                    gt_path = os.path.join(gt_folder, img_file).replace('.jpg', '.png') # 构建对应的掩膜文件路径，假设掩膜文件与图像文件同名但扩展名为.png  
                    if os.path.exists(gt_path): #确保掩膜文件存在
                        # 将图像和掩膜文件复制到输出目录
                        shutil.copy(img_path, os.path.join(output_img_dir, img_file))
                        shutil.copy(gt_path, os.path.join(output_gt_dir, img_file))

                        # 对复制后的图像和掩膜文件进行重命名，添加文件夹名称前三个字母作为前缀
                        prefix = folder[:3]  # 获取文件夹名称的前三个字母
                        new_img_name = f"{prefix}_{img_file}"
                        new_gt_name = f"{prefix}_{img_file}"
                        new_img_name = new_img_name.replace('.png', '.jpg')  # 确保图像文件的扩展名为.jpg
                        new_gt_name = new_gt_name.replace('.jpg', '.png')  # 确保掩膜文件的扩展名为.png

                        os.rename(os.path.join(output_img_dir, img_file), os.path.join(output_img_dir, new_img_name))
                        os.rename(os.path.join(output_gt_dir, img_file), os.path.join(output_gt_dir, new_gt_name))
                    else:
                        print(f"警告: 找不到对应的掩膜文件 {gt_path}，跳过 {img_path}")

def organize_t575(input_path, output_img_dir, output_gt_dir):
    file_num = 0
    # 遍历input_path下的所有文件夹
    for folder in tqdm.tqdm(os.listdir(input_path), desc=f"处理文件夹: {input_path}"):
        # 在folder文件夹中下匹配image和mask
        img_file = None
        gt_file = None
        for file in os.listdir(os.path.join(input_path, folder)):
            # 文件名中包含“CRACK”的为图像文件，包含“RAW”的为掩膜文件
            if "CRACK" in file:
                gt_file = file
            elif "RAW" in file:
                img_file = file
        if img_file and gt_file:
            # 将图像和掩膜文件复制到输出目录
            shutil.copy(os.path.join(input_path, folder, img_file), os.path.join(output_img_dir, img_file))
            shutil.copy(os.path.join(input_path, folder, gt_file), os.path.join(output_gt_dir, gt_file))

            # 对复制后的图像和掩膜文件进行重命名，将“crack”,“raw”替换为file_num
            new_img_name = img_file.replace("RAW", f"{file_num:04d}")
            new_gt_name = gt_file.replace("CRACK", f"{file_num:04d}")
            # 确保掩膜文件的扩展名为.png，影像文件的扩展名为.jpg
            new_img_name = new_img_name.replace('.png', '.jpg')
            new_gt_name = new_gt_name.replace('.jpg', '.png')

            os.rename(os.path.join(output_img_dir, img_file), os.path.join(output_img_dir, new_img_name))
            os.rename(os.path.join(output_gt_dir, gt_file), os.path.join(output_gt_dir, new_gt_name))

            file_num += 1

