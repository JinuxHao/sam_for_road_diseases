"""clDice损失函数实现。"""
import torch
import torch.nn.functional as F

def soft_skeletonize(x, iterations = 9):
    """
    可微分的软骨架化函数。
    Args:
        x: 输入张量，形状为 (B, 1, H, W)，值域为 [0, 1]
        iterations: 迭代次数，控制骨架化的程度
    Returns:
        软骨架张量，形状与输入相同
    """
    min_pool_x = torch.nn.functional.max_pool2d(x * -1, (3, 3), 1, 1) * -1# 3x3的最大池化，步长为1，填充为1，得到局部最小值
    contour = torch.relu(
        torch.nn.functional.max_pool2d(min_pool_x, (3, 3), 1, 1) - min_pool_x) # 计算轮廓
    x = torch.relu(x - contour) # 从输入中减去轮廓，得到骨架

    for _ in range(iterations): # 迭代多次以细化骨架
        min_pool_x = torch.nn.functional.max_pool2d(
            x * -1, (3, 3), 1, 1) * -1
        contour = torch.relu(torch.nn.functional.max_pool2d(
            min_pool_x, (3, 3), 1, 1) - min_pool_x)
        x = torch.relu(x - contour)

    return x

def clDice_loss(pred, target, smooth=1e-7, reduction: str = "mean"):
    """
    clDice损失函数。
    Args:
        pred: 模型预测的logits，形状为 (B, 1, H, W)，值域为实数
        target: 真实标签，形状为 (B, 1, H, W)，值域为 {0, 1}
        smooth: 平滑项，防止除零错误
    Returns:
        clDice损失值。
        - reduction='mean': 标量张量（默认，保持训练侧行为不变）
        - reduction='none': shape=(B,) 的张量，每个样本一个损失
    """
    pred = torch.sigmoid(pred)  # 将logits转换为概率

    # 确保输入为float32
    pred = pred.float()
    target = target.float()
    
    # 计算软骨架
    skel_pred = soft_skeletonize(pred)
    skel_target = soft_skeletonize(target)
    
    # tp_skeleton: 预测骨架在真实掩码内的覆盖度
    tprec_num = torch.sum(skel_pred * target, dim=(1, 2, 3))
    tprec_den = torch.sum(skel_pred, dim=(1, 2, 3)) + smooth
    tprec = (tprec_num + smooth) / tprec_den # tp_skeleton的分子是预测骨架和真实掩码的交集，分母是预测骨架的总和，得到拓扑精确度

    # tp_mask: 真实骨架在预测掩码内的覆盖度
    trec_num = torch.sum(skel_target * pred, dim=(1, 2, 3))
    trec_den = torch.sum(skel_target, dim=(1, 2, 3)) + smooth
    trec = (trec_num + smooth) / trec_den
    
    # clDice是两个Dice的调和平均
    cl_dice = (2 * tprec * trec) / (tprec + trec + smooth)

    # 返回损失（1 - clDice）
    if reduction == "mean":
        return 1 - cl_dice.mean()
    if reduction == "none":
        return 1 - cl_dice
    raise ValueError(f"Unsupported reduction: {reduction}")


def skeleton_recall_precision(pred, target, smooth=1e-7):
    """
    计算骨架召回率和精确率。
    Args:
        pred: 模型预测的二值掩码
        target: 真实标签，二值掩码
        smooth: 平滑项，防止除零错误
    Returns:
        骨架召回率，shape=(B,) 的张量，每个样本一个召回率
        骨架精确率，shape=(B,) 的张量，每个样本一个精确率
    """
    # 确保输入为二值掩码（0或1）
    pred = (pred > 0.5).float()
    target = (target > 0.5).float()

    
    # 计算软骨架
    skel_pred = soft_skeletonize(pred)
    skel_target = soft_skeletonize(target)
    
    # tp_mask: 真实骨架在预测掩码内的覆盖度
    trec_num = torch.sum(skel_target * pred, dim=(1, 2, 3))
    trec_den = torch.sum(skel_target, dim=(1, 2, 3)) + smooth
    trec = (trec_num + smooth) / trec_den
    
    # tp_skeleton: 预测骨架在真实掩码内的覆盖度
    tprec_num = torch.sum(skel_pred * target, dim=(1, 2, 3))
    tprec_den = torch.sum(skel_pred, dim=(1, 2, 3)) + smooth
    tprec = (tprec_num + smooth) / tprec_den

    return trec, tprec