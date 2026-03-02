"""
整理多源的图像文件
"""
import os
import shutil
import tqdm
from PIL import Image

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

def process_masks(gt_path):
    # 将掩膜文件中的纯绿色、红色、黄色的前景转换为白色，背景转换为黑色
    # 读取gt_path下的所有掩膜文件
    for mask_file in tqdm.tqdm(os.listdir(gt_path), desc=f"处理掩膜文件: {gt_path}"):
        if mask_file.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff')):
            mask_path = os.path.join(gt_path, mask_file)
            mask_image = Image.open(mask_path).convert("RGB")
            # 将纯绿色、红色、黄色的前景转换为白色，背景转换为黑色
            mask_data = mask_image.load()
            if mask_data is None: continue
            width, height = mask_image.size
            for i in range(width):
                for j in range(height):
                    r, g, b = mask_data[i, j]
                    if r == 255 or g == 255 or b == 255:  # 纯绿色、红色、黄色的前景
                        mask_data[i, j] = (255, 255, 255)
                    else:  # 其他颜色（背景）
                        mask_data[i, j] = (0, 0, 0)
            # 保存处理后的掩膜文件
            mask_image.save(mask_path)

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

def change_suffix(dir_path, new_suffix):
    # 将dir_path下的所有文件的扩展名改为new_suffix
    for file in tqdm.tqdm(os.listdir(dir_path), desc=f"修改文件扩展名: {dir_path}"):
        if file.lower().endswith(new_suffix):
            continue
        old_file_path = os.path.join(dir_path, file)
        new_file_name = os.path.splitext(file)[0] + new_suffix
        new_file_path = os.path.join(dir_path, new_file_name)
        os.rename(old_file_path, new_file_path)



if __name__ == "__main__":
    # 配置输入输出路径
    output_img_dir = "D:\\Download\\CodeSpace\\SAM_Road_diseases\\organized_data\\organized_images"
    output_gt_dir = "D:\\Download\\CodeSpace\\SAM_Road_diseases\\organized_data\\organized_masks"

    # 处理pothole-mix数据集
    input_po_mix_path = "D:\\Download\\CodeSpace\\SAM_Road_diseases\\source\\pothole-mix"
    # organize_pothole_mix(input_po_mix_path, output_img_dir, output_gt_dir)

    # 处理t575数据集
    input_t575_path = "D:\\Download\\CodeSpace\\SAM_Road_diseases\\source\\t575data"
    # organize_t575(input_t575_path, output_img_dir, output_gt_dir)

    # 处理掩膜文件
    # process_masks(output_gt_dir)

    # 修改文件扩展名
    change_suffix(output_img_dir, ".jpg")
    change_suffix(output_gt_dir, ".png")