# SAM-Road-Diseases: 道路灾害分割与微调框架

本项目基于 Meta 的 **Segment Anything Model (SAM)**，针对道路灾害（如裂缝、坑洼等）识别任务进行了深度定制和微调。项目包含完整的训练流水线、预处理脚本以及基于 PyQt6 的可视化交互检测工具。

---

## 🚀 核心功能

**关键位置微调**：支持对 SAM 的 `Mask Decoder` 和 `Prompt Encoder` 进行微调（选择性冻结 `Image Encoder` 以节省显存）。

**多损失函数融合**：集成了 **Dice Loss**、**BCE Loss**、**Focal Loss** 和 **IoU Loss**，专为解决道路灾害中小目标及类别不平衡问题设计。

**交互式 GUI 工具**：内置基于 PyQt6 的检测界面，支持通过点击或框选（Prompts）实时提取灾害区域。

**灵活配置**：通过 `YAML` 配置文件管理数据路径、模型超参数及训练策略。

**自动化评估**：训练过程中自动计算 Dice 系数、IoU 等指标，并支持 TensorBoard 实时可视化。

---

## 📁 项目结构

```text
sam_for_road_diseases
├── Data_Process/           # 数据处理（合并、格式转换、轻量化构建）
├── segment_anything/       # SAM 核心模型代码
├── finetune/
│   ├── config/             # 训练配置文件 (train_config.yaml)
│   ├── dataset.py          # COCO 格式数据集适配器
│   ├── trainer.py          # 训练逻辑（支持多损失函数、优化器配置）
│   ├── main_train.py       # 训练启动脚本
│   ├── inference.py        # 推理接口
│   ├── vit_model/          # 存放 SAM 预训练权重 (vit_b, vit_h 等)
│   └── runs/               # 训练日志与模型检查点 (Checkpoints)
├── PyQt_UI/
│   └── main_menu.py        # 交互式 GUI 检测入口
└── requirements.txt        # 依赖列表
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
- albumentations

## 数据准备

1. 编辑 train_config.yaml，配置数据路径、模型类型、训练参数等。
2. 运行主训练脚本 main_train.py，开始训练。

- 支持断点续训、验证、测试等功能。

## 数据格式说明

- **COCO标注**：每个 annotation 包含 segmentation（RLE或多边形）、bbox、image_id、category_id 等。
- **提示点**：自动采样 mask 前景/背景点(prompt predictor)，或可自定义。
- **bbox**：作为辅助提示。

## 结果评估

- 训练过程自动保存模型与日志，支持 TensorBoard 可视化。
- 支持 Dice Loss 评估分割效果。
