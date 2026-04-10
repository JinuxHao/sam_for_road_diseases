"""clDice损失函数实现。"""
import torch
import torch.nn.functional as F

def soft_skeletonize(x, iterations=3):
    """
    可微分的软骨架化函数。
    Args:
        x: 输入张量，形状为 (B, 1, H, W)，值域为 [0, 1]
        iterations: 迭代次数，控制骨架化的程度
    Returns:
        软骨架张量，形状与输入相同
    """
    min_pool_x = torch.nn.functional.max_pool2d(
        x * -1, (3, 3), 1, 1) * -1
    contour = torch.relu(torch.nn.functional.max_pool2d(
        min_pool_x, (3, 3), 1, 1) - min_pool_x)
    x = torch.relu(x - contour)

    for _ in range(iterations):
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
    tp_skeleton = torch.sum(skel_pred * target, dim=(1, 2, 3))
    denominator_skeleton = torch.sum(skel_pred, dim=(1, 2, 3)) + torch.sum(target, dim=(1, 2, 3))
    dice_skeleton = (2 * tp_skeleton + smooth) / (denominator_skeleton + smooth)
    
    # tp_mask: 真实骨架在预测掩码内的覆盖度
    tp_mask = torch.sum(skel_target * pred, dim=(1, 2, 3))
    denominator_mask = torch.sum(skel_target, dim=(1, 2, 3)) + torch.sum(pred, dim=(1, 2, 3))
    dice_mask = (2 * tp_mask + smooth) / (denominator_mask + smooth)
    
    # clDice是两个Dice的调和平均
    cl_dice = (2 * dice_skeleton * dice_mask) / (dice_skeleton + dice_mask + smooth)

    # 返回损失（1 - clDice）
    if reduction == "mean":
        return 1 - cl_dice.mean()
    if reduction == "none":
        return 1 - cl_dice
    raise ValueError(f"Unsupported reduction: {reduction}")
