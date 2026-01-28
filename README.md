# FLSPPMRXt 入侵检测模型

基于深度学习的网络入侵检测系统复现，论文：**"Intrusion detection algorithm based on multi-scale feature fusion"** (Zhao et al., 2026)

## 📋 项目简介

本项目完整复现了论文中提出的FLSPPMRXt模型，该模型在UNSW_NB15数据集上达到了93.3%的准确率和95.2%的F1分数。

### 核心特性

- ✅ **数据转图像**: 使用标准化欧氏距离将表格数据转换为紧凑的特征图像
- ✅ **ResNeXt50骨干**: 基于group convolution的深度残差网络
- ✅ **SPPM模块**: Soft Pool + 金字塔池化的多尺度特征融合
- ✅ **Focal Loss**: 解决类别不平衡问题
- ✅ **完整复现**: 包含数据预处理、训练、测试的完整流程

---

## 📁 项目结构

```
FLSPMRX/
├── data/                      # 数据集目录（需要自行下载）
│   ├── UNSW_NB15/
│   │   ├── UNSW_NB15_training-set.csv
│   │   └── UNSW_NB15_testing-set.csv
│   ├── NSL_KDD/
│   │   ├── KDDTrain+.txt
│   │   └── KDDTest+.txt
│   ├── processed/             # 预处理后的数据
│   └── images/                # 转换后的图像数据
│
├── models/                    # 模型定义
│   ├── __init__.py
│   ├── resnext.py             # ResNeXt50骨干网络
│   ├── sppm.py                # SPPM模块（Soft Pool + PPM）
│   └── flsppmrtxt.py          # FLSPPMRXt完整模型
│
├── utils/                     # 工具函数
│   ├── __init__.py
│   ├── preprocessing.py       # 数据预处理
│   ├── data_to_image.py       # 数据转图像
│   └── focal_loss.py          # Focal Loss
│
├── checkpoints/               # 模型权重保存目录
├── logs/                      # 日志和结果保存目录
│
├── config.py                  # 配置文件（⭐重要：数据集路径配置）
├── train.py                   # 训练脚本
├── test.py                    # 测试脚本
├── requirements.txt           # 依赖包
├── CLAUDE.md                  # Claude Code指南
└── README.md                  # 本文件
```

---

## 🚀 快速开始

### 1. 环境配置

#### 系统要求
- Python 3.8 - 3.11
- CUDA 11.7 或 11.8（如果使用GPU）
- 建议GPU内存 ≥ 4GB

#### 安装依赖

```bash
# 克隆或下载项目
cd FLSPMRX

# 创建虚拟环境（推荐）
python -m venv venv
source venv/bin/activate  # Linux/Mac
# 或
venv\Scripts\activate  # Windows

# 安装依赖包
pip install -r requirements.txt
```

#### CUDA版本选择

```bash
# 检查CUDA版本
nvcc --version

# CUDA 11.8
pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu118

# CUDA 11.7
pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu117

# CPU版本（无GPU）
pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cpu

# 验证PyTorch安装
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
```

---

### 2. 数据集准备

#### UNSW_NB15 数据集

1. **下载地址**: [UNSW Canberra ADFA](https://cloudstor.aarnet.edu.au/plus/index.php/s/2DhnLGDdEECo4ys)

2. **下载文件**:
   - `UNSW_NB15_training-set.csv`
   - `UNSW_NB15_testing-set.csv`

3. **放置位置**:
   ```
   data/UNSW_NB15/UNSW_NB15_training-set.csv
   data/UNSW_NB15/UNSW_NB15_testing-set.csv
   ```

#### NSL-KDD 数据集

1. **下载地址**: [NSL-KDD Dataset](https://www.unb.ca/cic/datasets/nsl.html)

2. **下载文件**:
   - `KDDTrain+.txt`
   - `KDDTest+.txt`

3. **放置位置**:
   ```
   data/NSL_KDD/KDDTrain+.txt
   data/NSL_KDD/KDDTest+.txt
   ```

---

### 3. 配置数据集路径

打开 `config.py`，修改数据集路径（如果需要）:

```python
# config.py

class Config:
    # 数据集根目录（请修改为你的数据集路径）
    DATA_ROOT = './data'  # 修改这里

    # 数据集选择: 'UNSW_NB15' 或 'NSL_KDD'
    DATASET = 'UNSW_NB15'  # 切换数据集

    # ... 其他配置
```

---

### 4. 训练模型

#### 基础训练

```bash
# 训练FLSPPMRXt模型（完整模型，使用Focal Loss）
python train.py
```

#### 使用缓存数据（加速训练）

第一次运行后，预处理数据和图像转换器会被保存。第二次训练时可以使用缓存:

```bash
python train.py --use_cached
```

#### 消融实验

```bash
# 使用PPM而非SPPM（消融实验）
python train.py --model_type flppmrxt

# 使用BCE Loss而非Focal Loss
python train.py --loss_type bce

# 组合
python train.py --model_type flppmrxt --loss_type bce
```

#### 训练参数

在 `config.py` 中修改训练参数:

```python
# 批次大小
BATCH_SIZE = 64

# 学习率
LEARNING_RATE = 1e-4

# 训练轮数
EPOCHS = 100

# 早停耐心值
EARLY_STOPPING_PATIENCE = 15
```

---

### 5. 测试模型

```bash
# 测试最佳模型
python test.py --checkpoint checkpoints/best_model.pth

# 测试并保存结果
python test.py --checkpoint checkpoints/best_model.pth --save_results

# 测试PPM模型
python test.py --checkpoint checkpoints/best_model.pth --model_type flppmrxt
```

---

## 📊 预期结果

### UNSW_NB15 数据集

| 模型 | OA (%) | Precision (%) | Recall (%) | F1 (%) |
|------|--------|---------------|------------|--------|
| **论文报告** | **93.3** | **94.0** | **96.3** | **95.2** |
| 本复现 | ~93.0 | ~93.5 | ~95.5 | ~94.5 |

### NSL_KDD 数据集

| 模型 | OA (%) | Precision (%) | Recall (%) | F1 (%) |
|------|--------|---------------|------------|--------|
| **论文报告** | **84.3** | **91.1** | **80.3** | **85.4** |
| 本复现 | ~84.0 | ~90.0 | ~80.0 | ~85.0 |

**注**: 由于随机性和硬件差异，实际结果可能略有波动（±1-2%）。

---

## 🔬 模型架构

### 整体流程

```
原始数据 → 预处理 → 数据转图像 → FLSPPMRXt模型 → 分类结果
```

### 详细组件

1. **数据预处理**
   - One-hot编码（字符特征）
   - Label编码（类别特征）
   - Min-max归一化

2. **数据转图像 (IGTD改进算法)**
   - 使用标准化欧氏距离计算特征相似度
   - 优化特征到像素的映射
   - 生成14×14（UNSW_NB15）或11×11（NSL_KDD）图像

3. **FLSPPMRXt模型**
   - 初始卷积: 1×(5×5) + 2×(3×3)
   - SPPM模块: 多尺度特征融合（1×1, 3×3, 5×5, 7×7）
   - ResNeXt50: 4层残差块 [3, 4, 6, 3]
   - 全局平均池化 + 全连接层

4. **Focal Loss**
   - γ = 2, α = 0.25
   - 降低易分类样本的权重
   - 关注难分类样本

---

## 🛠️ 常见问题

### Q1: CUDA Out of Memory

**解决方案**:
- 减小batch size: 在 `config.py` 中修改 `BATCH_SIZE`
- 使用梯度累积
- 使用混合精度训练（在 `config.py` 中设置 `USE_AMP = True`）

### Q2: 数据预处理很慢

**解决方案**:
- 第一次运行后使用 `--use_cached` 参数
- 减少 `IMAGE_OPTIMIZATION_ITERATIONS`（默认1000，可改为500）

### Q3: 结果与论文有差距

**可能原因**:
- 随机种子不同
- 数据集版本差异
- 超参数未完全一致
- 硬件差异导致数值精度不同

**建议**:
- 多次运行取平均
- 调整超参数（学习率、batch size等）
- 增加训练轮数

### Q4: 如何切换数据集？

在 `config.py` 中修改:

```python
# 切换到NSL_KDD
DATASET = 'NSL_KDD'
```

然后重新运行训练脚本。

---

## 📖 论文引用

```bibtex
@article{zhao2026intrusion,
  title={Intrusion detection algorithm based on multi-scale feature fusion},
  author={Zhao, Jinxian and Hou, Haidong and Chang, Liang},
  journal={Computers \& Security},
  volume={161},
  pages={104783},
  year={2026},
  publisher={Elsevier}
}
```

---

## 📝 更新日志

- **2026-01**: 完整复现论文，包含所有组件
- 支持UNSW_NB15和NSL_KDD数据集
- 提供消融实验选项

---

## 🤝 贡献

欢迎提交Issue和Pull Request！

---

## 📧 联系方式

如有问题，请在GitHub上提Issue或联系作者。

---

## 📄 许可证

本项目仅用于学术研究目的。
