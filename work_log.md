# 工作日志记录

## 截至3.22

1. SAM微调部分：prompt_encoder 和 mask_decoder
2. 训练内容：

- 优化器选择AdamW

- 学习率调度器：cosine和 ReduceLROnPlateau 都有尝试，综合比较cosine效果较好

- 损失函数：加权配置Dice（0.35）、BCE（0.4）、Focal（0.15）、IoU（0.1）
BCE 提供像素级稳定监督、
Dice 强化区域级重叠监督、
Focal 关注难样本/不平衡、
IoU 作为指标对齐的辅助项、

- 尝试引入prompt_predictor（参考AoP开源项目），但效果不好。具体实现理念为：在训练过程中添加（点提示坐标、点提示标签）时，不使用随机采样到的前景、背景点，使用一个三层卷积神经网络，对sam模型预测出的image_embedding做卷积，与真实的mask作比较生成置信图，之后依据置信度和冗余程度选择提示点。

RK：过程中遇到一些问题与疑惑：

1) Prompt_predictor自己的网络是否要提前训练，同时考虑到与SAM模型微调的目的不同，目前不确定应该以什么指标作为参考。
2) Prompt_predictor 每次会以SAM模型image_encoder生成的image_embedding做输入，但使用的是原生的初始权重，会不会导致效果不好。
3) 训练过程中，发现训练集的loss下降速度总是快于验证集，询问AI后解释可能是在数据增强时，对训练集的数据做了不合适的增强，导致学到了不属于数据本身的特征，也有可能是产生了过拟合。

下一步思考：
考虑仿照AoP的思路，考虑实现高质量的prompt生成，采用图像处理、机器学习的手段，先在原始图像上分析出有划分意义的前景、背景点；同时考虑生成多个边界框，代替原来一幅影像只有一个边界框的情况，让bbox更加准确。

## 3.24

1. 回退查看3.13的代码，发现loss计算函数在不设置前景权重时效果可能更好，设置前景权重很大时，模型倾向于更多的预测前景，反而会导致分割效果下降。
2. 比对发现，同时微调image_encoder时，显存占用增大，batch_size需要由8->2，训练时间变长，但训练效果会更好。
3. 使用dataset_with_prompt，在同等条件下（都训练image_encoder和其他两部分）效果更好。
4. 在trainer中，对于low_res_masks的处理，有sam_model.postprocess_masks和F.interpolate两种对齐方法，目前看来3.13使用前者，效果较好；但从代码解释和分析来看后者更合理。

## 4.4

1. 在3.13版本基础上，将`masks = self.model.postprocess_masks()`替换为`masks = F.interpolate(masks, size=low_res_masks.shape[2:], mode='bilinear', align_corners=False)`，符合正常训练逻辑，且仍可有效训练。
2. 搜索参考文献，发现了一个骨架感知的Centerline Dice（clDice）损失函数，适用于道路病害分割任务，考虑后续替代传统Dice损失函数。

## 4.9

1. 尝试了几个不同的损失函数组合，目前没有比sota更好的，记录参数如下：
    0.25·dice_loss +0.25· bce_loss +0.25 · focal_loss +0.25 · cldice_loss
