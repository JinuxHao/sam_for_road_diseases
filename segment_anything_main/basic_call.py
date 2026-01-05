import cv2
import matplotlib.pyplot as plt
import numpy as np
from segment_anything import sam_model_registry, SamPredictor
 
# 展示分割掩膜
def show_mask(mask, ax, random_color=False):
    if random_color:
        color = np.concatenate([np.random.random(3), np.array([0.6])], axis=0) # 随机颜色
    else:
        color = np.array([30 / 255, 144 / 255, 255 / 255, 0.6]) # 固定颜色：蓝色
    h, w = mask.shape[-2:] 
    mask_image = mask.reshape(h, w, 1) * color.reshape(1, 1, -1) # 广播机制应用颜色
    ax.imshow(mask_image) # 显示掩码图像
 
# 展示提取目标点
def show_points(coords, labels, ax, marker_size=375):
    pos_points = coords[labels == 1]
    neg_points = coords[labels == 0]
    ax.scatter(pos_points[:, 0], pos_points[:, 1], color='green', marker='*', s=marker_size, edgecolor='white',
               linewidth=1.25)
    ax.scatter(neg_points[:, 0], neg_points[:, 1], color='red', marker='*', s=marker_size, edgecolor='white',
               linewidth=1.25)

# 模型参数配置
sam_checkpoint = "D:\\Download\\CodeSpace\\GitFiles\\mySAM\\segment-anything-main\\vit_model\\sam_vit_h_4b8939.pth" # 模型权重路径
device = "cpu"  # 使用 CPU 进行推理
model_type = "default" # 模型类型，可选 "default", "vit_l", "vit_b"，分别对应不同大小的模型

# 模型实例化
sam = sam_model_registry[model_type](checkpoint=sam_checkpoint) 
sam.to(device=device) # 将模型加载到指定设备上，CPU或GPU
predictor = SamPredictor(sam) # 创建预测器对象

# 读取图像
image = cv2.imread(r"D:\Download\\CodeSpace\\GitFiles\\mySAM\segment-anything-main\\notebooks\\images\\test1.jpg")
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) # type: ignore # opencv读取图片是BGR形式，需要转换为 RGB 格式

# 打开图片，点选目标位置，记录坐标和标签
# 鼠标点击获取点坐标
plt.figure(figsize=(10, 10))
plt.imshow(image)
plt.title("请用鼠标点击目标点后关闭窗口")
# 定义输入点和标签
input_point = np.array(plt.ginput(1, timeout=0))  # 获取1个点
input_label = np.array([1])  # 1表示正样本点
plt.close()

predictor.set_image(image) # 设置输入图像

# 展示结果
plt.figure(figsize=(10,10))
plt.imshow(image)
# 调用预测方法
masks, scores, logits = predictor.predict(
    point_coords=input_point,
    point_labels=input_label,
    multimask_output=False,
)
show_mask(masks[0], plt.gca(), random_color=False)
show_points(input_point, input_label, plt.gca())
plt.axis('off') # 关闭坐标轴显示
plt.show()