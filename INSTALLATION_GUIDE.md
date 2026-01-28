# 🚀 FLSPPMRXt 模型复现 - 完整安装指南

## ✅ 已完成的工作

我已经完整复现了论文中的FLSPPMRXt模型，所有代码已经编写完成并组织好。

---

## 📦 第一步：安装依赖

### 1.1 检查Python版本

```bash
python --version
# 需要 Python 3.8 或更高版本
```

### 1.2 创建虚拟环境（推荐）

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux/Mac
python -m venv venv
source venv/bin/activate
```

### 1.3 安装PyTorch（根据你的CUDA版本）

**先检查CUDA版本：**
```bash
nvcc --version
```

**然后选择对应的安装命令：**

```bash
# CUDA 11.8
pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu118

# CUDA 11.7
pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu117

# CPU版本（无GPU，训练会很慢）
pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cpu
```

### 1.4 安装其他依赖

```bash
pip install numpy==1.24.3 pandas==2.0.3 scikit-learn==1.3.0 scipy==1.11.1 tqdm==4.65.0 matplotlib==3.7.2
```

或者直接：
```bash
pip install -r requirements.txt
```

### 1.5 验证安装

```bash
python check_env.py
```

如果看到所有检查都显示 ✓，说明环境配置成功！

---

## 📁 第二步：准备数据集

### 2.1 下载UNSW_NB15数据集

**下载地址**: https://cloudstor.aarnet.edu.au/plus/index.php/s/2DhnLGDdEECo4ys

**需要下载的文件**:
- UNSW_NB15_training-set.csv
- UNSW_NB15_testing-set.csv

### 2.2 放置数据集

创建目录并放置文件：

```bash
# Windows
mkdir data\UNSW_NB15
# 将下载的csv文件复制到 data\UNSW_NB15\ 目录

# Linux/Mac
mkdir -p data/UNSW_NB15
# 将下载的csv文件复制到 data/UNSW_NB15/ 目录
```

**最终目录结构应该是：**
```
data/
└── UNSW_NB15/
    ├── UNSW_NB15_training-set.csv
    └── UNSW_NB15_testing-set.csv
```

### 2.3 （可选）准备NSL_KDD数据集

如果你想测试NSL_KDD数据集：

**下载地址**: https://www.unb.ca/cic/datasets/nsl.html

放置到 `data/NSL_KDD/` 目录，然后修改 `config.py` 中的 `DATASET = 'NSL_KDD'`

---

## 🎯 第三步：配置路径（如果需要）

打开 `config.py` 文件，检查或修改以下配置：

```python
# 数据集根目录（默认为 ./data，如果你放在其他地方，请修改）
DATA_ROOT = './data'

# 选择数据集
DATASET = 'UNSW_NB15'  # 或 'NSL_KDD'
```

其他默认配置一般不需要修改，除非你想调整超参数。

---

## 🏋️ 第四步：训练模型

### 4.1 第一次训练

```bash
python train.py
```

**训练过程说明**：
1. 加载和预处理数据（第一次会比较慢，约5-10分钟）
2. 将数据转换为图像（优化特征映射，约10-15分钟）
3. 开始训练模型（每个epoch约2-5分钟，取决于GPU）

**预处理和转换器会被保存**，第二次训练会快很多！

### 4.2 使用缓存加速（第二次训练）

```bash
python train.py --use_cached
```

这会跳过数据预处理和图像转换步骤，直接开始训练。

### 4.3 消融实验（可选）

测试不同的模型配置：

```bash
# 使用PPM而非SPPM
python train.py --model_type flppmrxt --use_cached

# 使用BCE Loss而非Focal Loss
python train.py --loss_type bce --use_cached

# 组合测试
python train.py --model_type flppmrxt --loss_type bce --use_cached
```

### 4.4 训练输出

训练过程中会显示：
- 每个epoch的训练损失和准确率
- 验证集上的各项指标（准确率、精确率、召回率、F1）
- 最佳模型会自动保存到 `checkpoints/best_model.pth`

---

## 📊 第五步：测试模型

### 5.1 测试最佳模型

```bash
python test.py --checkpoint checkpoints/best_model.pth
```

### 5.2 保存测试结果

```bash
python test.py --checkpoint checkpoints/best_model.pth --save_results
```

结果会保存到 `logs/test_results.json`

### 5.3 查看结果

测试脚本会显示：
- 测试集上的所有指标（OA, Precision, Recall, F1）
- 与论文结果的对比
- 混淆矩阵（TP, TN, FP, FN）

**期望结果（UNSW_NB15）**：
- Overall Accuracy: ~93%
- F1 Score: ~95%
- Recall: ~96%

---

## 🎓 快速示例

想先了解代码如何工作？运行示例脚本：

```bash
python quick_start.py
```

这会演示：
- 如何创建模型
- 如何进行训练
- 如何进行推理
- 数据预处理流程

---

## 📝 重要提示

### 训练时间估算

- **数据预处理**: 5-10分钟（第一次）
- **数据转图像**: 10-15分钟（第一次）
- **模型训练**: 2-5分钟/epoch × 100 epochs = 3-8小时

**使用GPU会快很多！CPU训练会非常慢。**

### 磁盘空间需求

- 原始数据集: ~500MB
- 预处理后的数据: ~200MB
- 图像数据: ~1GB
- 模型权重: ~100MB
- **总计**: 约2GB

### 内存需求

- GPU内存: 至少4GB
- 系统内存: 至少8GB

---

## 🔧 常见问题

### Q: CUDA out of memory

**解决**：在 `config.py` 中减小 `BATCH_SIZE`
```python
BATCH_SIZE = 32  # 或更小
```

### Q: 数据预处理很慢

**解决**：
1. 使用 `--use_cached` 参数（第二次训练）
2. 减少优化迭代次数：
```python
IMAGE_OPTIMIZATION_ITERATIONS = 500  # 默认1000
```

### Q: 找不到数据集

**检查**：
1. 数据集路径是否正确
2. 文件名是否完全匹配
3. 运行 `ls data/UNSW_NB15/` 查看文件

### Q: 准确率低于论文

**可能原因**：
- 随机种子不同
- 训练轮数不够
- 超参数需要调整

**尝试**：
- 多训练几次取最好结果
- 增加训练轮数
- 调整学习率

---

## 📚 文档索引

- **README.md**: 详细使用说明
- **PROJECT_SUMMARY.md**: 项目总结
- **CLAUDE.md**: 开发者指南
- **代码注释**: 每个模块都有详细注释

---

## ✨ 成功标志

如果你看到类似以下输出，说明训练成功：

```
Epoch 50/100
  Train Loss: 0.0234, Train Acc: 95.23%
  Val Loss: 0.0312
  Val Accuracy: 93.45%
  Val Precision: 94.12%
  Val Recall: 95.67%
  Val F1: 94.89%
  ✓ 保存最佳模型 (Acc: 93.45%, F1: 94.89%)
```

---

## 🎉 开始使用

现在你可以：

1. ✅ 安装依赖：`pip install -r requirements.txt`
2. ✅ 验证环境：`python check_env.py`
3. ✅ 准备数据集：下载并放置到 `data/` 目录
4. ✅ 开始训练：`python train.py`
5. ✅ 测试模型：`python test.py --checkpoint checkpoints/best_model.pth`

**祝你复现成功！** 🚀
