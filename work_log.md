# 工作日志记录

## 3.24

1. 回退查看3.13的代码，发现loss计算函数在不设置前景权重时效果可能更好，设置前景权重很大时，模型倾向于更多的预测前景，反而会导致分割效果下降。
2. 比对发现，同时微调image_encoder时，显存占用增大，batch_size需要由8->2，训练时间变长，但训练效果会更好。
3. 使用dataset_with_prompt，在同等条件下（都训练image_encoder和其他两部分）效果更好。
4. 在trainer中，对于low_res_masks的处理，有sam_model.postprocess_masks和F.interpolate两种对齐方法，目前看来3.13使用前者，效果较好；但从代码解释和分析来看后者更合理。
