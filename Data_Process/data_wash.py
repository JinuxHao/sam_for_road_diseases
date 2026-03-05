"""数据清洗与整理脚本，用于将原始数据集中的图像和掩膜文件按照指定的命名规则进行整理和重命名。"""
import os
import tqdm
from PIL import Image
import numpy as np

# 统一文件命名、格式，去除特殊字符，并添加前缀
def unify_file(subdir,img_dir,mask_dir):
    """统一文件命名、格式，去除特殊字符，并添加前缀"""
    count = 0 # 计数器，用于生成新的文件名
    prefix = subdir + "_" # 前缀
    # 遍历图像文件夹中的所有图像文件
    for img_file in tqdm.tqdm(os.listdir(img_dir), desc=f"处理 {subdir}命名"):
        if img_file.lower().endswith(('.jpg', '.jpeg', '.png')):
            # 根据旧的文件名构建掩膜文件的路径，假设掩膜文件与图像文件同名但扩展名为png
            mask_file = os.path.splitext(img_file)[0] + ".png" # 掩膜文件名
            mask_path = os.path.join(mask_dir, mask_file)

            if os.path.exists(mask_path):
                # 构建新的文件名，去除特殊字符并添加前缀
                new_name = prefix + "{:04d}".format(count) # 生成新的文件名

                new_img_name = new_name + ".jpg" # 生成新的图像文件名
                new_mask_name = new_name + ".png" # 生成新的掩膜文件名

                img_path = os.path.join(img_dir, img_file)
                mask_path = os.path.join(mask_dir, mask_file)

                new_img_path = os.path.join(img_dir, new_img_name)
                new_mask_path = os.path.join(mask_dir, new_mask_name)
                # 重命名文件
                os.rename(img_path, new_img_path)
                os.rename(mask_path, new_mask_path)

                count += 1

# 处理掩膜文件，检查其是否为前景为白色，背景为黑色的单通道图像，如果不是则进行转换
def process_mask(subdir,mask_dir):
    """处理掩膜文件，检查其是否为前景为白色，背景为黑色的单通道图像，如果不是则进行转换"""
    from PIL import Image
    # 遍历掩膜文件夹中的所有掩膜文件
    for mask_file in tqdm.tqdm(os.listdir(mask_dir), desc=f"处理 {mask_dir}"):
        mask_path = os.path.join(mask_dir, mask_file)
        # 打开掩膜图像
        mask = Image.open(mask_path).convert("L") # 转换为单通道灰度图

        # 检查前景是否为白色，背景是否为黑色
        # 如果白色占比较大，说明背景可能是白色，前景是黑色，需要反转
        mask_array = np.array(mask)
        if np.sum(mask_array == 255) > np.sum(mask_array == 0):
            print("{} 掩膜前景为黑色，正在反转...".format(subdir))
            mask_array = 255 - mask_array # 反转掩膜
            mask = Image.fromarray(mask_array) # 转换回图像
        
        # 检查前景是否为255的白色值，如果不是则进行二值化处理
        max_value = np.max(mask_array)
        if max_value != 255:
            print("{} 掩膜前景值不为255，正在二值化...".format(subdir))
            mask_array = (mask_array > 0).astype(np.uint8) * 255 # 二值化处理
            mask = Image.fromarray(mask_array) # 转换回图像

        mask.save(mask_path) # 保存覆盖原文件

# 统一图像尺寸
def unify_size(subdir,img_dir,mask_dir,size=(1024, 1024)):
    """统一图像尺寸"""
    # 遍历图像文件夹中的所有图像文件
    for img_file in tqdm.tqdm(os.listdir(img_dir), desc=f"处理 {subdir}图像尺寸"):
        if img_file.lower().endswith(('.jpg', '.jpeg', '.png')):
            # 根据旧的文件名构建掩膜文件的路径，假设掩膜文件与图像文件同名但扩展名为png
            mask_file = os.path.splitext(img_file)[0] + ".png" # 掩膜文件名
            mask_path = os.path.join(mask_dir, mask_file)

            if os.path.exists(mask_path):
                img_path = os.path.join(img_dir, img_file)
                # 打开图像和掩膜
                img = Image.open(img_path)
                mask = Image.open(mask_path)

                # 调整图像和掩膜的尺寸
                img = img.resize(size, Image.Resampling.BILINEAR) # 使用双线性插值调整图像尺寸
                mask = mask.resize(size, Image.Resampling.NEAREST) # 使用最近邻插值调整掩膜尺寸，保持掩膜的离散标签不变

                # 保存调整后的图像和掩膜
                img.save(img_path)
                mask.save(mask_path)

if __name__ == "__main__":
    # 数据路径
    dir_path = "D:/Download/CodeSpace/SAM_Road_diseases/source/essence_data"

    # 遍历每个子目录，只处理子目录中有images和masks文件夹的目录
    for subdir in os.listdir(dir_path):
        subdir_path = os.path.join(dir_path, subdir)
        if os.path.isdir(subdir_path):
            img_dir = os.path.join(subdir_path, "images")
            mask_dir = os.path.join(subdir_path, "masks")
            if os.path.exists(img_dir) and os.path.exists(mask_dir):
                # unify_file(subdir, img_dir, mask_dir) # 统一文件命名
                # process_mask(subdir,mask_dir) # 处理掩膜文件
                unify_size(subdir, img_dir, mask_dir) # 统一图像尺寸

