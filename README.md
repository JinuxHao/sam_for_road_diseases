# 使用SAM模型微调后用于道路灾害提取

本项目展示了如何使用SAM（Segment Anything Model）模型进行微调，以实现道路灾害的自动提取。通过对预训练的SAM模型进行微调，我们能够提高其在特定任务上的表现，从而更准确地识别和提取道路上的各种灾害信息。

## 项目结构

```segment_anything_main/
├── main_train.py           # 主训练脚本
├── finetune/
│   ├── dataset.py          # 数据集定义与处理
│   ├── trainer.py          # 训练器类
│   ├── inference.py        # 推理与可视化
│   ├── utils.py            # 数据增强与可视化工具
│   └── config/
│       └── train_config.yaml # 训练配置文件
├── segment_anything/
│   ├── modeling/           # SAM模型结构
│   ├── utils/              # SAM工具函数
│   └── ...                 # 其他SAM相关代码
├── vit_model/              # 预训练权重
│   └── sam_vit_b_01ec64.pth
│   └── sam_vit_h_4b8939.pth
└── runs/                   # 训练日志与模型保存
    └── sam_b1/
        ├── checkpoints/
        └── logs/
```

## 环境依赖

- Python >= 3.10
- PyTorch >= 1.10
- albumentations
- opencv-python
- pycocotools
- matplotlib
- tqdm
- tensorboard

## 数据准备

1. 编辑 train_config.yaml，配置数据路径、模型类型、训练参数等。
2. 运行主训练脚本 main_train.py，开始训练。

- 支持断点续训、验证、测试等功能，具体参数可通过命令行指定。

## 推理与可视化

使用inference.py脚本进行推理，可视化结果。

```python
from segment_anything_main.finetune.inference import SAMInference

inference = SAMInference(checkpoint_path="runs/sam_b1/checkpoints/best_model.pth", model_type="vit_b")
image = cv2.imread("test_image.jpg")
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
input_point = np.array([[500, 300], [600, 400]])
input_label = np.array([1, 0])
masks, scores, _ = inference.predict(image=image, input_point=input_point, input_label=input_label)
fig = inference.visualize(image, masks, scores, input_point, input_label)
```

## 数据格式说明

- **COCO标注**：每个 annotation 包含 segmentation（RLE或多边形）、bbox、image_id、category_id 等。
- **提示点**：自动采样 mask 前景/背景点，或可自定义。
- **bbox**：可作为辅助提示。

## 结果评估

- 训练过程自动保存模型与日志，支持 TensorBoard 可视化。
- 支持 Dice Loss 评估分割效果。
