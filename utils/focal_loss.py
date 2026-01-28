"""
Focal Loss 损失函数
用于处理类别不平衡问题
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """
    Focal Loss for Binary Classification

    论文参考: Lin et al. "Focal Loss for Dense Object Detection"
    公式: FL(p_t) = -α_t * (1 - p_t)^γ * log(p_t)

    其中:
    - p_t 是模型预测的概率
    - α_t 是平衡因子，用于平衡正负样本
    - γ 是聚焦参数，用于降低易分类样本的权重
    """

    def __init__(self, alpha=0.25, gamma=2.0, reduction='mean'):
        """
        初始化Focal Loss

        Args:
            alpha: 平衡因子 (default: 0.25)
            gamma: 聚焦参数 (default: 2.0)
            reduction: 'none' | 'mean' | 'sum'
        """
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        """
        计算Focal Loss

        Args:
            inputs: 模型输出 logits，形状 (N,) 或 (N, 1)
            targets: 真实标签，形状 (N,)，值为 0 或 1

        Returns:
            loss: Focal Loss
        """
        # 确保inputs是1D或2D
        if inputs.dim() == 2:
            inputs = inputs.squeeze(1)

        # 确保targets是1D
        if targets.dim() == 2:
            targets = targets.squeeze(1)

        # 将targets转换为float
        targets = targets.float()

        # 使用sigmoid获取概率
        p = torch.sigmoid(inputs)

        # 计算BCE loss（不使用reduction）
        bce_loss = F.binary_cross_entropy_with_logits(
            inputs, targets, reduction='none'
        )

        # 计算 p_t
        p_t = p * targets + (1 - p) * (1 - targets)

        # 计算 alpha_t
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)

        # 计算 focal weight
        focal_weight = alpha_t * ((1 - p_t) ** self.gamma)

        # 计算 focal loss
        focal_loss = focal_weight * bce_loss

        # 应用reduction
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


class BCEWithLogitsLoss(nn.Module):
    """
    Binary Cross Entropy with Logits Loss (用于对比实验)
    """

    def __init__(self, reduction='mean'):
        super(BCEWithLogitsLoss, self).__init__()
        self.reduction = reduction

    def forward(self, inputs, targets):
        """
        计算BCE Loss

        Args:
            inputs: 模型输出 logits，形状 (N,) 或 (N, 1)
            targets: 真实标签，形状 (N,)

        Returns:
            loss: BCE Loss
        """
        if inputs.dim() == 2:
            inputs = inputs.squeeze(1)

        if targets.dim() == 2:
            targets = targets.squeeze(1)

        targets = targets.float()

        return F.binary_cross_entropy_with_logits(
            inputs, targets, reduction=self.reduction
        )


def get_loss_function(loss_type='focal', **kwargs):
    """
    获取损失函数

    Args:
        loss_type: 'focal' 或 'bce'
        **kwargs: 损失函数参数

    Returns:
        loss_fn: 损失函数实例
    """
    if loss_type == 'focal':
        alpha = kwargs.get('alpha', 0.25)
        gamma = kwargs.get('gamma', 2.0)
        return FocalLoss(alpha=alpha, gamma=gamma)
    elif loss_type == 'bce':
        return BCEWithLogitsLoss()
    else:
        raise ValueError(f"Unsupported loss type: {loss_type}")


if __name__ == '__main__':
    # 测试Focal Loss
    print("="*50)
    print("测试 Focal Loss")
    print("="*50)

    # 创建模拟数据
    batch_size = 8
    inputs = torch.randn(batch_size, 1)  # 模型输出 logits
    targets = torch.randint(0, 2, (batch_size,))  # 二分类标签

    print(f"Inputs shape: {inputs.shape}")
    print(f"Targets shape: {targets.shape}")
    print(f"Targets: {targets}")

    # Focal Loss
    focal_loss = FocalLoss(alpha=0.25, gamma=2.0)
    loss_focal = focal_loss(inputs, targets)
    print(f"\nFocal Loss: {loss_focal.item():.4f}")

    # BCE Loss (对比)
    bce_loss = BCEWithLogitsLoss()
    loss_bce = bce_loss(inputs, targets)
    print(f"BCE Loss: {loss_bce.item():.4f}")

    # 测试易分类样本
    print("\n" + "="*50)
    print("测试易分类样本 (Focal Loss应该降低其权重)")
    print("="*50)

    # 创建易分类的样本
    easy_inputs = torch.tensor([[5.0], [-5.0], [5.0], [-5.0]])  # 高置信度
    easy_targets = torch.tensor([1, 0, 1, 0])  # 对应的正确标签

    loss_focal_easy = focal_loss(easy_inputs, easy_targets)
    loss_bce_easy = bce_loss(easy_inputs, easy_targets)

    print(f"Focal Loss (易分类): {loss_focal_easy.item():.4f}")
    print(f"BCE Loss (易分类): {loss_bce_easy.item():.4f}")

    # 测试难分类样本
    print("\n" + "="*50)
    print("测试难分类样本 (Focal Loss应该增加其权重)")
    print("="*50)

    # 创建难分类的样本
    hard_inputs = torch.tensor([[0.1], [-0.1], [0.2], [-0.2]])  # 低置信度
    hard_targets = torch.tensor([1, 0, 1, 0])

    loss_focal_hard = focal_loss(hard_inputs, hard_targets)
    loss_bce_hard = bce_loss(hard_inputs, hard_targets)

    print(f"Focal Loss (难分类): {loss_focal_hard.item():.4f}")
    print(f"BCE Loss (难分类): {loss_bce_hard.item():.4f}")

    print("\n" + "="*50)
    print("测试完成!")
    print("="*50)
