"""
ResNeXt50 模型
带有group convolution的ResNet变体
"""

import torch
import torch.nn as nn


class BottleneckX(nn.Module):
    """
    ResNeXt Bottleneck Block
    使用group convolution的瓶颈块
    """

    expansion = 4  # 输出通道是输入通道的4倍

    def __init__(self, in_channels, out_channels, stride=1, groups=32, width_per_group=4, downsample=None):
        """
        初始化Bottleneck块

        Args:
            in_channels: 输入通道数
            out_channels: 输出通道数（注意：最终输出是out_channels * expansion）
            stride: 步长
            groups: 分组数
            width_per_group: 每组宽度
            downsample: 下采样层（用于shortcut）
        """
        super(BottleneckX, self).__init__()

        # 计算中间通道数
        width = int(out_channels * (width_per_group / 64.)) * groups

        # 1x1 卷积降维
        self.conv1 = nn.Conv2d(in_channels, width, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(width)

        # 3x3 group卷积
        self.conv2 = nn.Conv2d(
            width, width,
            kernel_size=3,
            stride=stride,
            padding=1,
            groups=groups,
            bias=False
        )
        self.bn2 = nn.BatchNorm2d(width)

        # 1x1 卷积升维
        self.conv3 = nn.Conv2d(width, out_channels * self.expansion, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels * self.expansion)

        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample

    def forward(self, x):
        """前向传播"""
        identity = x

        # 1x1 降维
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        # 3x3 group卷积
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        # 1x1 升维
        out = self.conv3(out)
        out = self.bn3(out)

        # shortcut连接
        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out


class ResNeXt50(nn.Module):
    """
    ResNeXt50 骨干网络
    """

    def __init__(self, groups=32, width_per_group=4, num_classes=1):
        """
        初始化ResNeXt50

        Args:
            groups: 分组数（默认32）
            width_per_group: 每组宽度（默认4）
            num_classes: 类别数（二分类为1）
        """
        super(ResNeXt50, self).__init__()

        self.groups = groups
        self.width_per_group = width_per_group
        self.in_channels = 64

        # 改进的初始卷积：1个5x5 + 2个3x3 (论文中的改进)
        # 输出特征图大小: 9×9 (stride=2, padding=4 for 5x5)
        self.conv1 = nn.Conv2d(1, 64, kernel_size=5, stride=2, padding=2, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(64)

        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn3 = nn.BatchNorm2d(64)

        # ResNeXt blocks
        # 根据论文表2的结构: [3, 4, 6, 3]
        self.layer1 = self._make_layer(64, 3, stride=1)    # 输出: 9×9, 256通道
        self.layer2 = self._make_layer(128, 4, stride=2)   # 输出: 5×5, 512通道
        self.layer3 = self._make_layer(256, 6, stride=2)   # 输出: 3×3, 1024通道
        self.layer4 = self._make_layer(512, 3, stride=2)   # 输出: 2×2, 2048通道

        # 全局平均池化
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

        # 全连接层
        self.fc = nn.Linear(512 * BottleneckX.expansion, num_classes)

        # 初始化权重
        self._initialize_weights()

    def _make_layer(self, out_channels, blocks, stride=1):
        """
        创建ResNeXt层

        Args:
            out_channels: 输出通道数（注意是瓶颈块的基础通道数）
            blocks: 块的数量
            stride: 第一个块的步长

        Returns:
            nn.Sequential: ResNeXt层
        """
        downsample = None

        # 如果步长不为1或通道数改变，需要下采样
        if stride != 1 or self.in_channels != out_channels * BottleneckX.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(
                    self.in_channels,
                    out_channels * BottleneckX.expansion,
                    kernel_size=1,
                    stride=stride,
                    bias=False
                ),
                nn.BatchNorm2d(out_channels * BottleneckX.expansion)
            )

        layers = []

        # 第一个块（可能有下采样）
        layers.append(
            BottleneckX(
                self.in_channels,
                out_channels,
                stride,
                self.groups,
                self.width_per_group,
                downsample
            )
        )

        # 更新in_channels
        self.in_channels = out_channels * BottleneckX.expansion

        # 后续块
        for _ in range(1, blocks):
            layers.append(
                BottleneckX(
                    self.in_channels,
                    out_channels,
                    groups=self.groups,
                    width_per_group=self.width_per_group
                )
            )

        return nn.Sequential(*layers)

    def _initialize_weights(self):
        """初始化权重"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x, return_features=False):
        """
        前向传播

        Args:
            x: 输入图像 (N, 1, H, W)
            return_features: 是否返回中间特征（用于SPPM）

        Returns:
            out: 输出 (N, num_classes)
            或 (out, features) 如果return_features=True
        """
        # 初始卷积
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)

        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu(x)

        x = self.conv3(x)
        x = self.bn3(x)
        x = self.relu(x)

        # ResNeXt layers
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)

        # 在layer3之后提取特征（用于SPPM）
        if return_features:
            features = x

        x = self.layer4(x)

        # 全局平均池化
        x = self.avgpool(x)
        x = torch.flatten(x, 1)

        # 全连接层
        out = self.fc(x)

        if return_features:
            return out, features
        else:
            return out


if __name__ == '__main__':
    # 测试ResNeXt50
    print("="*50)
    print("测试 ResNeXt50 模型")
    print("="*50)

    # 创建模型
    model = ResNeXt50(groups=32, width_per_group=4, num_classes=1)

    # 统计参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"总参数量: {total_params:,}")
    print(f"可训练参数量: {trainable_params:,}")

    # 测试前向传播
    print("\n--- 测试前向传播 ---")

    # UNSW_NB15: 14x14 图像
    batch_size = 4
    x_unsw = torch.randn(batch_size, 1, 14, 14)
    print(f"输入 (UNSW_NB15): {x_unsw.shape}")

    out = model(x_unsw)
    print(f"输出: {out.shape}")
    print(f"输出值范围: [{out.min().item():.3f}, {out.max().item():.3f}]")

    # 测试带特征提取
    print("\n--- 测试特征提取 ---")
    out, features = model(x_unsw, return_features=True)
    print(f"特征形状 (用于SPPM): {features.shape}")

    # NSL_KDD: 11x11 图像
    print("\n--- 测试 NSL_KDD 数据 ---")
    x_nsl = torch.randn(batch_size, 1, 11, 11)
    print(f"输入 (NSL_KDD): {x_nsl.shape}")

    out = model(x_nsl)
    print(f"输出: {out.shape}")

    print("\n" + "="*50)
    print("测试完成!")
    print("="*50)
