# SAM-Road-Defect

基于 Segment Anything Model (SAM) 的道路灾害分割与微调项目，支持裂缝等细长目标场景。
项目包含数据整理、提示生成、微调训练、评估可视化和 PyQt6 交互式推理界面。

## 功能概览

- SAM 微调：支持按配置冻结或解冻 image encoder / prompt encoder / mask decoder。
- 提示驱动训练：训练样本可携带 point prompts 与 bbox prompts。
- 多指标评估：IoU、Dice、Precision、Recall、Specificity、Accuracy、clRecall。
- 可视化分析：支持误差图、分布图、跨模型对比。
- GUI 推理：支持框提示和点提示交互分割。

## 项目结构

以下结构与当前仓库一致（节选）：

```text
sam_for_road_diseases/
├── README.md
├── requirements.txt
├── work_log.md
├── data_Process/
│   ├── build_dataset.py
│   ├── data_wash.py
│   └── prompt_predictor.py
├── finetune/
│   ├── Dataset.py
│   ├── main_train.py
│   ├── trainer.py
│   ├── utils.py
│   ├── components/
│   ├── config/
│   │   ├── train_config.yaml
│   │   └── eval_config.yaml
│   ├── eval/
│   │   ├── test.py
│   │   ├── vis_samples.py
│   │   └── shared_utils.py
│   ├── runs/
│   └── vit_model/
├── PyQt_UI/
│   ├── main_menu.py
│   └── assets/
└── segment_anything/
```

## 环境要求

- Python >= 3.10（建议）
- PyTorch >= 1.9.0
- torchvision >= 0.10.0
- 其余依赖见 requirements.txt

安装依赖：

```bash
pip install -r requirements.txt
```

若需 GUI：

```bash
pip install PyQt6
```

## 数据准备流程

项目推荐流程分三步：

1. 清洗与重命名原始数据
2. 构建带 prompts 的 COCO 数据
3. 配置训练并启动微调

### 1) 数据清洗与统一命名

脚本：data_Process/data_wash.py

职责：

- 将 mask 统一为二值图（前景 255，背景 0）
- 按子数据集前缀重命名并汇总到统一目录

默认脚本内使用固定路径，需要先按你的本地路径修改：

- Source_path
- output_path

运行：

```bash
python data_Process/data_wash.py
```

### 2) 构建 COCO + Prompt 标注

脚本：data_Process/build_dataset.py

输入：organized_data/images 与 organized_data/masks

输出（dataset_with_prompt）：

- images/train|val|test
- masks/train|val|test
- annotations/train.json、val.json、test.json

默认脚本内路径同样为硬编码，需先修改：

- dataset_path
- input_data_path
- checkpoint_path

运行：

```bash
python data_Process/build_dataset.py
```

## 标注格式说明

训练使用 COCO 风格 annotation，除标准字段外还支持以下提示字段：

- point_coords: 点坐标列表，格式 [[x, y], ...]
- point_labels: 点标签列表，1 为前景点，0 为背景点
- bbox_prompt: 提示框，COCO 格式 [x, y, w, h]

注：Dataset 会将 bbox 转成训练所需 XYXY，并做边界与空框保护。

## 训练

入口脚本：finetune/main_train.py

配置文件：finetune/config/train_config.yaml

训练前至少检查这些字段：

- data.image_dir
- data.annotations.train / val / test
- model.checkpoint
- model.model_type
- model.use_hq_decoder
- train.checkpoint_dir
- train.log_dir

启动训练：

```bash
python finetune/main_train.py
```

训练过程中会：

- 定期保存 checkpoint
- 保存 best_model.pth
- 写入 TensorBoard 日志

查看日志：

```bash
tensorboard --logdir finetune/runs
```

## 评估与可视化

### 快速评估

脚本：finetune/eval/test.py

该脚本默认会遍历指定目录下的 pth 并评估。注意：当前脚本内数据路径和输出路径也是硬编码，建议先改成你的本地路径后再执行。

```bash
python finetune/eval/test.py
```

### 样本可视化与模型对比

脚本：finetune/eval/vis_samples.py

用于按样本导出对比图、误差图和聚合统计，可用于论文图表或实验报告。

## PyQt 交互式推理

入口脚本：PyQt_UI/main_menu.py

默认模型权重位置：finetune/runs/best_model.pth

启动：

```bash
python PyQt_UI/main_menu.py
```

支持：

- 框提示分割
- 点提示分割
- 掩码叠加显示
- 图像缩放与平移

## 与 SAM 预处理一致性（重要）

本项目在数据集中使用与 SAM 对齐的归一化统计量（pixel_mean / pixel_std）。
如果你修改 Dataset 或推理预处理流程，请确保与 SAM preprocess 保持一致，否则 GUI 预测结果与离线评估可能出现明显偏差。

## 常见问题

1. 报错找不到标注文件

- 检查 train_config.yaml / eval_config.yaml 中 annotations 路径是否存在。

1. 权重加载失败

- 检查 model_type 与 checkpoint 是否匹配。
- 若 checkpoint 不含 HQ decoder，确保 use_hq_decoder 配置正确。

1. Windows 路径问题

- YAML 中建议统一使用双反斜杠或正斜杠。

## 后续建议

- 将 data_Process 和 eval 脚本中的硬编码路径改为 argparse 参数，便于多机复现。
- 在 README 中补充最小可运行示例数据路径模板（可选）。
