import os
import cv2
import numpy as np
import tqdm
import random

def mask_unify(mask_dir):
    """对文件夹下的mask文件进行检查，确保是前景为255，背景为0的二值图像"""
    binary_flag = True
    need_diverse = False
    # 随机读取一张mask，检查前景和背景的像素值分布，如果前景像素值较少，则将mask取反
    sample_path = os.path.join(mask_dir, random.choice(os.listdir(mask_dir)))
    sample_mask = cv2.imread(sample_path, cv2.IMREAD_GRAYSCALE)
    if sample_mask is not None:
        unique_values = np.unique(sample_mask)
        if len(unique_values) == 2 and 0 in unique_values and 255 in unique_values:
            pass
        else:
            binary_flag = False
            print(f"Mask is not binary, will convert to binary: {mask_dir}")
        
        if np.sum(sample_mask == 255) > np.sum(sample_mask == 0):
            need_diverse = True
            print(f"Foreground pixels are more than background pixels, will invert mask: {mask_dir}")

    if binary_flag is True and need_diverse is False:
        print(f"Mask is already binary and foreground pixels are more than background pixels, skip: {mask_dir}")
        return

    if binary_flag is False:
        print(f"Converting mask to binary: {mask_dir}")

        for filename in tqdm.tqdm(os.listdir(mask_dir), desc=f"Converting masks in {mask_dir}"):
            if filename.endswith(".png"):
                mask_path = os.path.join(mask_dir, filename)
                mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
                if mask is not None:
                    _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
                    cv2.imwrite(mask_path, mask)
                else:
                    print(f"Failed to read mask: {mask_path}, skip.")
    if need_diverse is True:
        print(f"Inverting mask: {mask_dir}")
        for filename in tqdm.tqdm(os.listdir(mask_dir), desc=f"Inverting masks in {mask_dir}"):
            if filename.endswith(".png"):
                mask_path = os.path.join(mask_dir, filename)
                mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
                if mask is not None:
                    mask = cv2.bitwise_not(mask)
                    cv2.imwrite(mask_path, mask)
                else:
                    print(f"Failed to read mask: {mask_path}, skip.")


def finename_unify(dataset_dir,output_path):
    """对每个子文件夹下的图像和mask进行检查，重新命名为统一的格式："子文件夹名"_0001.jpg, "子文件夹名"_0001.png"""
    img_dir = os.path.join(dataset_dir, "img")
    mask_dir = os.path.join(dataset_dir, "gt")
    if not os.path.isdir(img_dir) or not os.path.isdir(mask_dir):
        print(f"Image or mask directory not found, skip: {dataset_dir}")
        return
    
    for idx, filename in tqdm.tqdm(enumerate(os.listdir(img_dir)), desc=f"Renaming images in {img_dir}"):
        if filename.lower().endswith((".jpg", ".jpeg")):
            image_path = os.path.join(img_dir, filename)
            mask_path = os.path.join(mask_dir, filename).replace(".jpg", ".png")
            if os.path.exists(mask_path):
                new_image_name = f"{os.path.basename(dataset_dir)}_{idx+1:04d}.jpg"
                new_mask_name = f"{os.path.basename(dataset_dir)}_{idx+1:04d}.png"
                # 将图像和mask复制到输出目录，并重命名
                new_image_path = os.path.join(output_path, "images", new_image_name)
                new_mask_path = os.path.join(output_path, "masks", new_mask_name)

                image = cv2.imread(image_path, cv2.IMREAD_COLOR)
                mask_img = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
                if image is not None:
                    cv2.imwrite(new_image_path, image)
                else:
                    print(f"Failed to read image: {image_path}, skip.")
                if mask_img is not None:
                    cv2.imwrite(new_mask_path, mask_img)
                else:
                    print(f"Failed to read mask: {mask_path}, skip.")

            else:
                print(f"Mask file not found for image: {image_path}, skip.")


if __name__ == "__main__":
    Source_path = "D:/Download/CodeSpace/SAM_Road_diseases/source"
    output_path = "D:/Download/CodeSpace/SAM_Road_diseases/organized_data"

    # 创建输出目录
    os.makedirs(os.path.join(output_path, "images"), exist_ok=True)
    os.makedirs(os.path.join(output_path, "masks"), exist_ok=True)

    for subdir in os.listdir(Source_path): # 遍历source目录下的每个子文件夹,AEL,CFD等
        subdir_path = os.path.join(Source_path, subdir)
        if not os.path.isdir(subdir_path):
            continue

        # 对每个子文件夹下的mask进行检查，确保是前景为255，背景为0的二值图像
        mask_dir = os.path.join(subdir_path, "gt")
        if os.path.isdir(mask_dir):
            mask_unify(mask_dir)
        else:
            print(f"Mask directory not found, skip: {mask_dir}")
            continue

        # 对每个子文件夹下的图像和mask进行检查，重新命名为统一的格式："子文件夹名"_0001.jpg, "子文件夹名"_0001.png
        finename_unify(subdir_path, output_path)
                
