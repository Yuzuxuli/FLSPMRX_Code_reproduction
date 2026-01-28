"""
快速开始示例
演示如何使用FLSPPMRXt模型
"""

import torch
import numpy as np
from models import FLSPPMRXt


def example_training_flow():
    """演示训练流程"""
    print("="*60)
    print("示例 1: 训练流程")
    print("="*60)

    # 1. 创建模型
    print("\n1. 创建模型...")
    model = FLSPPMRXt(
        groups=32,              # ResNeXt分组数
        width_per_group=4,      # 每组宽度
        num_classes=1,          # 二分类
        use_sppm=True,          # 使用SPPM模块
        pool_sizes=[1, 3, 5, 7] # 多尺度池化大小
    )
    print(f"   模型参数量: {sum(p.numel() for p in model.parameters()):,}")

    # 2. 准备数据（模拟）
    print("\n2. 准备训练数据...")
    batch_size = 4
    image_size = (14, 14)  # UNSW_NB15数据集
    images = torch.randn(batch_size, 1, *image_size)
    labels = torch.randint(0, 2, (batch_size,))
    print(f"   图像形状: {images.shape}")
    print(f"   标签: {labels}")

    # 3. 前向传播
    print("\n3. 前向传播...")
    model.train()
    logits = model(images)
    print(f"   Logits形状: {logits.shape}")
    print(f"   Logits值: {logits.squeeze()}")

    # 4. 计算损失
    print("\n4. 计算损失...")
    from utils.focal_loss import FocalLoss

    criterion = FocalLoss(alpha=0.25, gamma=2.0)
    loss = criterion(logits, labels)
    print(f"   Focal Loss: {loss.item():.4f}")

    # 5. 反向传播
    print("\n5. 反向传播...")
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    print(f"   ✓ 参数已更新")

    print("\n" + "="*60)


def example_inference():
    """演示推理流程"""
    print("\n" + "="*60)
    print("示例 2: 推理流程")
    print("="*60)

    # 1. 加载模型
    print("\n1. 创建模型...")
    model = FLSPPMRXt(num_classes=1)
    model.eval()

    # 2. 准备测试数据
    print("\n2. 准备测试数据...")
    batch_size = 8
    images = torch.randn(batch_size, 1, 14, 14)

    # 3. 推理
    print("\n3. 进行推理...")
    with torch.no_grad():
        probs, preds = model.predict(images)

    print(f"   预测概率: {probs.squeeze()}")
    print(f"   预测标签: {preds}")

    # 4. 统计
    print("\n4. 统计结果...")
    num_normal = (preds == 0).sum().item()
    num_attack = (preds == 1).sum().item()
    print(f"   正常流量: {num_normal}/{batch_size}")
    print(f"   攻击流量: {num_attack}/{batch_size}")

    print("\n" + "="*60)


def example_data_preprocessing():
    """演示数据预处理流程"""
    print("\n" + "="*60)
    print("示例 3: 数据预处理流程")
    print("="*60)

    # 1. 模拟原始数据
    print("\n1. 模拟原始数据...")
    import pandas as pd

    # 创建模拟数据
    data = {
        'proto': ['tcp', 'udp', 'tcp', 'icmp', 'tcp'],
        'service': ['http', 'dns', 'ftp', '-', 'http'],
        'state': ['FIN', 'INT', 'CON', 'REQ', 'FIN'],
        'dur': [0.5, 0.2, 1.3, 0.1, 0.8],
        'sbytes': [100, 50, 200, 30, 150],
        'dbytes': [500, 100, 300, 0, 400],
        'label': [0, 0, 1, 0, 1]  # 0=normal, 1=attack
    }
    df = pd.DataFrame(data)
    print(df)

    # 2. 数据预处理
    print("\n2. 数据预处理...")
    from utils.preprocessing import DataPreprocessor

    preprocessor = DataPreprocessor(
        character_features=['proto', 'service', 'state'],
        label_column='label'
    )

    X, y = preprocessor.fit_transform(df)
    print(f"   特征矩阵形状: {X.shape}")
    print(f"   标签形状: {y.shape}")
    print(f"   特征矩阵 (前3行):\n{X[:3]}")

    # 3. 数据转图像
    print("\n3. 数据转图像...")
    from utils.data_to_image import TabularToImage

    # 注意：实际使用时需要调整image_size使得height×width = 特征数
    # 这里只是演示，实际特征数不等于14×14
    print("   (实际使用时需要调整image_size以匹配特征数)")
    print(f"   当前特征数: {X.shape[1]}")
    print(f"   建议图像大小: 寻找两个因子使得相乘等于 {X.shape[1]}")

    print("\n" + "="*60)


def example_model_comparison():
    """演示不同模型配置"""
    print("\n" + "="*60)
    print("示例 4: 模型配置对比")
    print("="*60)

    configurations = [
        ("FLSPPMRXt (完整模型)", {'use_sppm': True}),
        ("FLPPMRXt (使用PPM)", {'use_sppm': False}),
    ]

    images = torch.randn(2, 1, 14, 14)

    for name, config in configurations:
        print(f"\n{name}:")
        model = FLSPPMRXt(**config)
        params = sum(p.numel() for p in model.parameters())
        print(f"   参数量: {params:,}")

        # 测试前向传播
        with torch.no_grad():
            out = model(images)
        print(f"   输出形状: {out.shape}")

    print("\n" + "="*60)


def main():
    """主函数"""
    print("\n" + "="*60)
    print("FLSPPMRXt 快速开始示例")
    print("="*60)

    # 运行各个示例
    example_training_flow()
    example_inference()
    example_data_preprocessing()
    example_model_comparison()

    print("\n" + "="*60)
    print("完整的训练流程:")
    print("="*60)
    print("""
    1. 准备数据集:
       - 下载UNSW_NB15或NSL_KDD数据集
       - 放置到data/目录下

    2. 配置路径:
       - 修改config.py中的数据集路径

    3. 训练模型:
       python train.py

    4. 测试模型:
       python test.py --checkpoint checkpoints/best_model.pth

    详细说明请参考README.md
    """)
    print("="*60)


if __name__ == '__main__':
    main()
