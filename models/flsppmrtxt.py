"""
FLSPPMRXt 完整模型
整合ResNeXt50和SPPM模块
"""

import torch
import torch.nn as nn
from .sppm import SPPMModule, PPMModule
from .resnext import BottleneckX


class FLSPPMRXt(nn.Module):
    """
    FLSPPMRXt: Focal Loss + Soft Pool + Pyramid Pooling Module + ResNeXt50

    论文提出的完整入侵检测模型
    """

    def __init__(self, groups=32, width_per_group=4, num_classes=1,
                 use_sppm=True, pool_sizes=[1, 3, 5, 7]):
        """
        初始化FLSPPMRXt模型

        Args:
            groups: ResNeXt分组数（默认32）
            width_per_group: 每组宽度（默认4）
            num_classes: 类别数（二分类为1）
            use_sppm: 是否使用SPPM（否则使用PPM）
            pool_sizes: 多尺度池化核大小列表
        """
        super(FLSPPMRXt, self).__init__()

        self.groups = groups
        self.width_per_group = width_per_group
        self.use_sppm = use_sppm
        self.in_channels = 64

        # ===== 初始卷积层 =====
        # 改进的初始卷积：1个5x5 + 2个3x3
        self.conv1 = nn.Conv2d(1, 64, kernel_size=5, stride=2, padding=2, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(64)

        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn3 = nn.BatchNorm2d(64)

        # ===== SPPM/PPM模块 =====
        # 在初始卷积之后添加SPPM模块
        if use_sppm:
            self.feature_fusion = SPPMModule(
                in_channels=64,
                pool_sizes=pool_sizes,
                use_soft_pool=True
            )
        else:
            self.feature_fusion = PPMModule(
                in_channels=64,
                pool_sizes=pool_sizes
            )

        # ===== ResNeXt Blocks =====
        # Layer 1-4按照ResNeXt50结构 [3, 4, 6, 3]
        self.layer1 = self._make_layer(64, 3, stride=1)    # 输出: 256通道
        self.layer2 = self._make_layer(128, 4, stride=2)   # 输出: 512通道
        self.layer3 = self._make_layer(256, 6, stride=2)   # 输出: 1024通道
        self.layer4 = self._make_layer(512, 3, stride=2)   # 输出: 2048通道

        # ===== 分类头 =====
        # 全局平均池化
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

        # 全连接层 + Sigmoid激活
        self.fc = nn.Linear(512 * BottleneckX.expansion, num_classes)
        self.sigmoid = nn.Sigmoid()

        # 初始化权重
        self._initialize_weights()

    def _make_layer(self, out_channels, blocks, stride=1):
        """
        创建ResNeXt层

        Args:
            out_channels: 输出通道数
            blocks: 块的数量
            stride: 第一个块的步长

        Returns:
            nn.Sequential: ResNeXt层
        """
        downsample = None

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

        self.in_channels = out_channels * BottleneckX.expansion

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

    def forward(self, x):
        """
        前向传播

        Args:
            x: 输入图像 (N, 1, H, W)

        Returns:
            logits: 模型输出logits (训练时不经过sigmoid)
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

        # SPPM/PPM多尺度特征融合
        x = self.feature_fusion(x)

        # ResNeXt blocks
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        # 全局平均池化
        x = self.avgpool(x)
        x = torch.flatten(x, 1)

        # 全连接层（输出logits，不经过sigmoid）
        logits = self.fc(x)

        return logits

    def predict(self, x):
        """
        预测（经过sigmoid，用于推理）

        Args:
            x: 输入图像 (N, 1, H, W)

        Returns:
            probs: 预测概率 (N, 1)
            preds: 预测标签 (N,)
        """
        logits = self.forward(x)
        probs = self.sigmoid(logits)
        preds = (probs > 0.5).long().squeeze()
        return probs, preds


def get_model(model_type='flsppmrtxt', **kwargs):
    """
    获取模型

    Args:
        model_type: 模型类型
            'flsppmrtxt': 完整模型（SPPM）
            'flppmrxt': 使用PPM而非SPPM
            'resnext': 基础ResNeXt50（无SPPM/PPM）
        **kwargs: 其他参数

    Returns:
        model: 模型实例
    """
    groups = kwargs.get('groups', 32)
    width_per_group = kwargs.get('width_per_group', 4)
    num_classes = kwargs.get('num_classes', 1)
    pool_sizes = kwargs.get('pool_sizes', [1, 3, 5, 7])

    if model_type.lower() == 'flsppmrtxt':
        # 完整模型（SPPM）
        return FLSPPMRXt(
            groups=groups,
            width_per_group=width_per_group,
            num_classes=num_classes,
            use_sppm=True,
            pool_sizes=pool_sizes
        )
    elif model_type.lower() == 'flppmrxt':
        # 使用PPM（用于消融实验）
        return FLSPPMRXt(
            groups=groups,
            width_per_group=width_per_group,
            num_classes=num_classes,
            use_sppm=False,
            pool_sizes=pool_sizes
        )
    else:
        raise ValueError(f"Unsupported model type: {model_type}")


if __name__ == '__main__':
    # 测试FLSPPMRXt模型
    print("="*50)
    print("测试 FLSPPMRXt 模型")
    print("="*50)

    # 创建模型
    model = FLSPPMRXt(groups=32, width_per_group=4, num_classes=1, use_sppm=True)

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

    # 训练模式（输出logits）
    logits = model(x_unsw)
    print(f"Logits输出: {logits.shape}")
    print(f"Logits值范围: [{logits.min().item():.3f}, {logits.max().item():.3f}]")

    # 推理模式（输出概率和预测）
    model.eval()
    with torch.no_grad():
        probs, preds = model.predict(x_unsw)
    print(f"概率输出: {probs.shape}, 范围: [{probs.min().item():.3f}, {probs.max().item():.3f}]")
    print(f"预测标签: {preds}")

    # 测试不同模型配置
    print("\n--- 测试不同配置 ---")

    # 使用PPM（消融实验）
    model_ppm = get_model('flppmrxt')
    out_ppm = model_ppm(x_unsw)
    print(f"FLPPMRXt (PPM) 输出: {out_ppm.shape}")

    print("\n" + "="*50)
    print("测试完成!")
    print("="*50)
