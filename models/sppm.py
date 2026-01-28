"""
SPPM 模块 (Soft Pool + Pyramid Pooling Module)
多尺度特征融合模块
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SoftPool2d(nn.Module):
    """
    Soft Pool 2D

    使用softmax加权来保留更多特征信息，而不是简单的最大池化
    论文参考: Stergiou et al. "Refining activation downsampling with SoftPool"

    公式: soft_pool(a) = Σ(e^(a_i) * a_i) / Σ(e^(a_i))
    """

    def __init__(self, kernel_size, stride=None, padding=0):
        """
        初始化Soft Pool层

        Args:
            kernel_size: 池化核大小
            stride: 步长（默认等于kernel_size）
            padding: 填充
        """
        super(SoftPool2d, self).__init__()
        self.kernel_size = kernel_size
        self.stride = stride if stride is not None else kernel_size
        self.padding = padding

    def forward(self, x):
        """
        前向传播

        Args:
            x: 输入特征图 (N, C, H, W)

        Returns:
            输出特征图 (N, C, H', W')
        """
        # 使用unfold提取池化窗口
        # x: (N, C, H, W)
        x_unfold = F.unfold(
            x,
            kernel_size=self.kernel_size,
            stride=self.stride,
            padding=self.padding
        )  # (N, C*k*k, L), L是输出位置数量

        # 重塑为 (N, C, k*k, L)
        N, _, L = x_unfold.shape
        C = x.size(1)
        k_squared = self.kernel_size * self.kernel_size
        x_unfold = x_unfold.view(N, C, k_squared, L)

        # 计算softmax权重: exp(a_i) / sum(exp(a_j))
        exp_x = torch.exp(x_unfold)
        weights = exp_x / (torch.sum(exp_x, dim=2, keepdim=True) + 1e-8)

        # 加权求和: sum(weight_i * a_i)
        x_pool = torch.sum(weights * x_unfold, dim=2)  # (N, C, L)

        # 计算输出尺寸
        H_out = (x.size(2) + 2 * self.padding - self.kernel_size) // self.stride + 1
        W_out = (x.size(3) + 2 * self.padding - self.kernel_size) // self.stride + 1

        # 重塑为 (N, C, H_out, W_out)
        x_pool = x_pool.view(N, C, H_out, W_out)

        return x_pool


class SPPMModule(nn.Module):
    """
    SPPM模块 (Soft Pool + Pyramid Pooling Module)

    结合Soft Pooling和金字塔池化，进行多尺度特征提取和融合
    """

    def __init__(self, in_channels, pool_sizes=[1, 3, 5, 7], use_soft_pool=True):
        """
        初始化SPPM模块

        Args:
            in_channels: 输入通道数
            pool_sizes: 多尺度池化核大小列表
            use_soft_pool: 是否使用Soft Pool（否则使用Max Pool）
        """
        super(SPPMModule, self).__init__()
        self.in_channels = in_channels
        self.pool_sizes = pool_sizes
        self.use_soft_pool = use_soft_pool

        # 为每个尺度创建池化层和1x1卷积
        self.pools = nn.ModuleList()
        self.convs = nn.ModuleList()

        for pool_size in pool_sizes:
            # 池化层
            if use_soft_pool:
                pool = SoftPool2d(kernel_size=pool_size, stride=pool_size)
            else:
                pool = nn.AdaptiveMaxPool2d(output_size=pool_size)

            self.pools.append(pool)

            # 1x1卷积，降低通道数
            conv = nn.Conv2d(in_channels, in_channels // len(pool_sizes), kernel_size=1)
            self.convs.append(conv)

    def forward(self, x):
        """
        前向传播

        Args:
            x: 输入特征图 (N, C, H, W)

        Returns:
            融合后的特征图 (N, C, H, W)
        """
        N, C, H, W = x.shape
        features = []

        for pool, conv in zip(self.pools, self.convs):
            # 池化
            if self.use_soft_pool:
                # SoftPool已经处理了尺寸
                pooled = pool(x)
            else:
                # AdaptiveMaxPool输出固定尺寸
                pooled = pool(x)

            # 1x1卷积降维
            pooled = conv(pooled)

            # 上采样到原始尺寸
            upsampled = F.interpolate(
                pooled,
                size=(H, W),
                mode='bilinear',
                align_corners=True
            )

            features.append(upsampled)

        # 在通道维度拼接
        out = torch.cat(features, dim=1)  # (N, C, H, W)

        return out


class PPMModule(nn.Module):
    """
    PPM模块 (Pyramid Pooling Module) - 用于对比实验

    使用标准的Max Pooling
    """

    def __init__(self, in_channels, pool_sizes=[1, 3, 5, 7]):
        """
        初始化PPM模块

        Args:
            in_channels: 输入通道数
            pool_sizes: 多尺度池化核大小列表
        """
        super(PPMModule, self).__init__()
        self.in_channels = in_channels
        self.pool_sizes = pool_sizes

        self.pools = nn.ModuleList()
        self.convs = nn.ModuleList()

        for pool_size in pool_sizes:
            pool = nn.AdaptiveMaxPool2d(output_size=pool_size)
            self.pools.append(pool)

            conv = nn.Conv2d(in_channels, in_channels // len(pool_sizes), kernel_size=1)
            self.convs.append(conv)

    def forward(self, x):
        """
        前向传播

        Args:
            x: 输入特征图 (N, C, H, W)

        Returns:
            融合后的特征图 (N, C, H, W)
        """
        N, C, H, W = x.shape
        features = []

        for pool, conv in zip(self.pools, self.convs):
            pooled = pool(x)
            pooled = conv(pooled)
            upsampled = F.interpolate(
                pooled,
                size=(H, W),
                mode='bilinear',
                align_corners=True
            )
            features.append(upsampled)

        out = torch.cat(features, dim=1)
        return out


if __name__ == '__main__':
    # 测试SPPM模块
    print("="*50)
    print("测试 SPPM 模块")
    print("="*50)

    # 创建模拟输入
    batch_size = 2
    channels = 256
    height, width = 9, 9

    x = torch.randn(batch_size, channels, height, width)
    print(f"输入形状: {x.shape}")

    # 测试Soft Pool
    print("\n--- 测试 Soft Pool ---")
    soft_pool = SoftPool2d(kernel_size=3, stride=1, padding=1)
    out_soft = soft_pool(x)
    print(f"Soft Pool输出形状: {out_soft.shape}")

    # 测试SPPM模块
    print("\n--- 测试 SPPM 模块 ---")
    sppm = SPPMModule(in_channels=channels, pool_sizes=[1, 3, 5, 7], use_soft_pool=True)
    out_sppm = sppm(x)
    print(f"SPPM输出形状: {out_sppm.shape}")
    print(f"输出通道数应该等于输入通道数: {out_sppm.size(1) == channels}")

    # 测试PPM模块（对比）
    print("\n--- 测试 PPM 模块 ---")
    ppm = PPMModule(in_channels=channels, pool_sizes=[1, 3, 5, 7])
    out_ppm = ppm(x)
    print(f"PPM输出形状: {out_ppm.shape}")

    print("\n" + "="*50)
    print("测试完成!")
    print("="*50)
