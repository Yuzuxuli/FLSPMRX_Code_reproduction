"""
配置文件 - FLSPPMRXt 入侵检测模型
包含所有超参数、路径配置和数据集信息
"""

import os

class Config:
    # ===== 数据集配置 =====
    # 数据集根目录（请修改为你的数据集路径）
    DATA_ROOT = './data'

    # UNSW_NB15 数据集路径
    UNSW_NB15_TRAIN = os.path.join(DATA_ROOT, 'UNSW_NB15', 'UNSW_NB15_training-set.csv')
    UNSW_NB15_TEST = os.path.join(DATA_ROOT, 'UNSW_NB15', 'UNSW_NB15_testing-set.csv')

    # NSL_KDD 数据集路径
    NSL_KDD_TRAIN = os.path.join(DATA_ROOT, 'NSL_KDD', 'KDDTrain+.txt')
    NSL_KDD_TEST = os.path.join(DATA_ROOT, 'NSL_KDD', 'KDDTest+.txt')

    # 数据集选择: 'UNSW_NB15' 或 'NSL_KDD'
    DATASET = 'UNSW_NB15'

    # ===== 数据集特征信息 =====
    # UNSW_NB15: 44个特征 (3个字符特征, 40个数值特征, 1个标签)
    UNSW_NB15_FEATURES = {
        'total': 44,
        'character_features': ['proto', 'service', 'state'],  # 字符特征列名
        'label_column': 'label',  # 标签列名
        'attack_column': 'attack_cat',  # 攻击类型列名（如果需要多分类）
        'image_size': (14, 14)  # 转换后的图像尺寸
    }

    # NSL_KDD: 42个特征 (3个字符特征, 36个数值特征, 1个标签)
    NSL_KDD_FEATURES = {
        'total': 42,
        'character_features': ['protocol_type', 'service', 'flag'],
        'label_column': 'label',
        'image_size': (11, 11)
    }

    # ===== 训练超参数 =====
    # 批次大小
    BATCH_SIZE = 64

    # 学习率
    LEARNING_RATE = 1e-4

    # 训练轮数
    EPOCHS = 100

    # 早停耐心值
    EARLY_STOPPING_PATIENCE = 15

    # 训练集/验证集划分比例
    TRAIN_VAL_SPLIT = 0.7

    # 随机种子
    RANDOM_SEED = 42

    # ===== Focal Loss 参数 =====
    FOCAL_LOSS_GAMMA = 2
    FOCAL_LOSS_ALPHA = 0.25

    # ===== ResNeXt 模型参数 =====
    # 分组数
    RESNEXT_GROUPS = 32

    # 每组宽度
    RESNEXT_WIDTH_PER_GROUP = 4

    # 初始卷积输出特征图大小
    INITIAL_FEATURE_MAP_SIZE = 9

    # ===== SPPM 模块参数 =====
    # 多尺度池化核大小
    SPPM_POOL_SIZES = [1, 3, 5, 7]

    # ===== 数据转图像参数 =====
    # 距离度量方式: 'euclidean', 'cosine', 'seuclidean'
    DISTANCE_METRIC = 'seuclidean'  # 标准化欧氏距离

    # 优化迭代次数
    IMAGE_OPTIMIZATION_ITERATIONS = 1000

    # ===== 设备配置 =====
    # 使用CUDA设备（如果可用）
    USE_CUDA = True

    # GPU设备ID
    GPU_ID = 0

    # 数据加载器工作进程数
    NUM_WORKERS = 4

    # ===== 保存路径 =====
    # 模型检查点保存目录
    CHECKPOINT_DIR = './checkpoints'

    # 日志保存目录
    LOG_DIR = './logs'

    # 预处理后的数据保存目录
    PROCESSED_DATA_DIR = './data/processed'

    # 转换后的图像数据保存目录
    IMAGE_DATA_DIR = './data/images'

    # 最佳模型保存路径
    BEST_MODEL_PATH = os.path.join(CHECKPOINT_DIR, 'best_model.pth')

    # ===== 评估指标 =====
    # 评估指标列表
    METRICS = ['accuracy', 'precision', 'recall', 'f1']

    # ===== 其他配置 =====
    # 是否使用混合精度训练
    USE_AMP = False

    # 梯度裁剪阈值
    GRAD_CLIP = 1.0

    # 权重衰减
    WEIGHT_DECAY = 1e-5

    # 学习率调度器类型: 'step', 'cosine', 'plateau'
    LR_SCHEDULER = 'plateau'

    # StepLR: 每N个epoch衰减一次
    LR_STEP_SIZE = 10
    LR_GAMMA = 0.5

    # ReduceLROnPlateau参数
    LR_PATIENCE = 5
    LR_FACTOR = 0.5
    LR_MIN_LR = 1e-7

    # 是否打印详细信息
    VERBOSE = True

    # 日志记录频率（每N个batch记录一次）
    LOG_INTERVAL = 50

    # 验证频率（每N个epoch验证一次）
    VAL_INTERVAL = 1

    @classmethod
    def get_dataset_config(cls):
        """根据选择的数据集返回对应配置"""
        if cls.DATASET == 'UNSW_NB15':
            return {
                'train_path': cls.UNSW_NB15_TRAIN,
                'test_path': cls.UNSW_NB15_TEST,
                'features': cls.UNSW_NB15_FEATURES
            }
        elif cls.DATASET == 'NSL_KDD':
            return {
                'train_path': cls.NSL_KDD_TRAIN,
                'test_path': cls.NSL_KDD_TEST,
                'features': cls.NSL_KDD_FEATURES
            }
        else:
            raise ValueError(f"Unsupported dataset: {cls.DATASET}")

    @classmethod
    def create_dirs(cls):
        """创建必要的目录"""
        os.makedirs(cls.CHECKPOINT_DIR, exist_ok=True)
        os.makedirs(cls.LOG_DIR, exist_ok=True)
        os.makedirs(cls.PROCESSED_DATA_DIR, exist_ok=True)
        os.makedirs(cls.IMAGE_DATA_DIR, exist_ok=True)
        print("✓ 已创建所有必要目录")


# 创建全局配置实例
config = Config()

if __name__ == '__main__':
    # 测试配置
    print("="*50)
    print("FLSPPMRXt 配置信息")
    print("="*50)
    print(f"数据集: {config.DATASET}")
    print(f"批次大小: {config.BATCH_SIZE}")
    print(f"学习率: {config.LEARNING_RATE}")
    print(f"训练轮数: {config.EPOCHS}")
    print(f"图像尺寸: {config.get_dataset_config()['features']['image_size']}")
    print(f"Focal Loss (γ={config.FOCAL_LOSS_GAMMA}, α={config.FOCAL_LOSS_ALPHA})")
    print("="*50)
