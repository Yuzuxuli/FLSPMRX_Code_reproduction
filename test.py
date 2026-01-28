"""
测试评估脚本 - FLSPPMRXt 模型
"""

import os
import argparse
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import json

from config import config
from models import get_model
from utils import DataPreprocessor, TabularToImage, load_unsw_nb15, load_nsl_kdd


class IntrusionDataset(Dataset):
    """入侵检测数据集"""

    def __init__(self, images, labels):
        self.images = torch.from_numpy(images).float()
        self.labels = torch.from_numpy(labels).long()

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.images[idx], self.labels[idx]


def compute_metrics(y_true, y_pred):
    """
    计算评估指标

    Args:
        y_true: 真实标签
        y_pred: 预测标签

    Returns:
        metrics: 指标字典
    """
    # True Positive, True Negative, False Positive, False Negative
    TP = np.sum((y_true == 1) & (y_pred == 1))
    TN = np.sum((y_true == 0) & (y_pred == 0))
    FP = np.sum((y_true == 0) & (y_pred == 1))
    FN = np.sum((y_true == 1) & (y_pred == 0))

    # 准确率 (Overall Accuracy)
    accuracy = 100.0 * (TP + TN) / (TP + TN + FP + FN + 1e-8)

    # 精确率 (Precision)
    precision = 100.0 * TP / (TP + FP + 1e-8)

    # 召回率 (Recall)
    recall = 100.0 * TP / (TP + FN + 1e-8)

    # F1分数
    f1 = 2 * precision * recall / (precision + recall + 1e-8)

    return {
        'OA': accuracy,         # Overall Accuracy
        'Precision': precision,
        'Recall': recall,
        'F1': f1,
        'TP': int(TP),
        'TN': int(TN),
        'FP': int(FP),
        'FN': int(FN)
    }


def evaluate_model(model, test_loader, device):
    """
    评估模型

    Args:
        model: 模型
        test_loader: 测试数据加载器
        device: 设备

    Returns:
        metrics: 评估指标
        all_preds: 所有预测
        all_labels: 所有标签
    """
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []

    print("开始评估...")
    with torch.no_grad():
        pbar = tqdm(test_loader, desc='Testing')
        for images, labels in pbar:
            images = images.to(device)
            labels = labels.to(device)

            # 前向传播
            outputs = model(images)

            # 预测
            probs = torch.sigmoid(outputs)
            preds = (probs > 0.5).long().squeeze()

            all_probs.append(probs.cpu().numpy())
            all_preds.append(preds.cpu().numpy())
            all_labels.append(labels.cpu().numpy())

    # 合并结果
    all_probs = np.concatenate(all_probs)
    all_preds = np.concatenate(all_preds)
    all_labels = np.concatenate(all_labels)

    # 计算指标
    metrics = compute_metrics(all_labels, all_preds)

    return metrics, all_preds, all_labels, all_probs


def print_metrics(metrics):
    """打印指标"""
    print("\n" + "="*50)
    print("评估结果")
    print("="*50)
    print(f"Overall Accuracy (OA): {metrics['OA']:.2f}%")
    print(f"Precision (P):         {metrics['Precision']:.2f}%")
    print(f"Recall (R):            {metrics['Recall']:.2f}%")
    print(f"F1 Score:              {metrics['F1']:.2f}%")
    print("-"*50)
    print(f"True Positive (TP):    {metrics['TP']}")
    print(f"True Negative (TN):    {metrics['TN']}")
    print(f"False Positive (FP):   {metrics['FP']}")
    print(f"False Negative (FN):   {metrics['FN']}")
    print("="*50)


def save_results(metrics, all_preds, all_labels, all_probs, save_path):
    """保存结果"""
    results = {
        'metrics': metrics,
        'predictions': all_preds.tolist() if isinstance(all_preds, np.ndarray) else all_preds,
        'labels': all_labels.tolist() if isinstance(all_labels, np.ndarray) else all_labels,
        'probabilities': all_probs.tolist() if isinstance(all_probs, np.ndarray) else all_probs
    }

    with open(save_path, 'w') as f:
        json.dump(results, f, indent=4)

    print(f"\n结果已保存至: {save_path}")


def main(args):
    """主函数"""
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() and config.USE_CUDA else 'cpu')
    print(f"使用设备: {device}")

    # ===== 1. 加载数据 =====
    print("\n" + "="*50)
    print("1. 加载测试数据")
    print("="*50)

    if config.DATASET == 'UNSW_NB15':
        _, test_df = load_unsw_nb15(config.UNSW_NB15_TRAIN, config.UNSW_NB15_TEST)
        features_config = config.UNSW_NB15_FEATURES
    else:
        _, test_df = load_nsl_kdd(config.NSL_KDD_TRAIN, config.NSL_KDD_TEST)
        features_config = config.NSL_KDD_FEATURES

    # ===== 2. 加载预处理器 =====
    print("\n" + "="*50)
    print("2. 加载预处理器")
    print("="*50)

    preprocessor_path = os.path.join(config.PROCESSED_DATA_DIR, 'preprocessor.pkl')
    if not os.path.exists(preprocessor_path):
        raise FileNotFoundError(f"预处理器文件不存在: {preprocessor_path}\n请先运行训练脚本!")

    preprocessor = DataPreprocessor.load(preprocessor_path)
    X_test, y_test = preprocessor.transform(test_df)

    # ===== 3. 加载数据转图像转换器 =====
    print("\n" + "="*50)
    print("3. 加载数据转图像转换器")
    print("="*50)

    converter_path = os.path.join(config.IMAGE_DATA_DIR, 'tabular_to_image.pkl')
    if not os.path.exists(converter_path):
        raise FileNotFoundError(f"转换器文件不存在: {converter_path}\n请先运行训练脚本!")

    converter = TabularToImage.load(converter_path)
    images_test = converter.transform(X_test)

    print(f"测试图像形状: {images_test.shape}")

    # ===== 4. 创建数据加载器 =====
    print("\n" + "="*50)
    print("4. 创建数据加载器")
    print("="*50)

    test_dataset = IntrusionDataset(images_test, y_test)
    test_loader = DataLoader(
        test_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        pin_memory=True if device.type == 'cuda' else False
    )

    print(f"测试集大小: {len(test_dataset)}")

    # ===== 5. 加载模型 =====
    print("\n" + "="*50)
    print("5. 加载模型")
    print("="*50)

    model = get_model(
        args.model_type,
        groups=config.RESNEXT_GROUPS,
        width_per_group=config.RESNEXT_WIDTH_PER_GROUP,
        num_classes=1,
        pool_sizes=config.SPPM_POOL_SIZES
    )
    model = model.to(device)

    # 加载权重
    if not os.path.exists(args.checkpoint):
        raise FileNotFoundError(f"模型权重文件不存在: {args.checkpoint}")

    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"已加载模型权重: {args.checkpoint}")

    if 'metrics' in checkpoint and checkpoint['metrics']:
        print(f"验证集最佳指标:")
        for key, value in checkpoint['metrics'].items():
            if isinstance(value, (int, float)):
                print(f"  {key}: {value}")

    # ===== 6. 评估 =====
    print("\n" + "="*50)
    print("6. 评估模型")
    print("="*50)

    metrics, all_preds, all_labels, all_probs = evaluate_model(model, test_loader, device)

    # 打印结果
    print_metrics(metrics)

    # ===== 7. 保存结果 =====
    if args.save_results:
        save_path = os.path.join(config.LOG_DIR, 'test_results.json')
        save_results(metrics, all_preds, all_labels, all_probs, save_path)

    # ===== 8. 对比论文结果 =====
    print("\n" + "="*50)
    print("与论文结果对比")
    print("="*50)

    if config.DATASET == 'UNSW_NB15':
        paper_results = {
            'OA': 93.3,
            'F1': 95.2,
            'Recall': 96.3,
            'Precision': 94.0
        }
    else:  # NSL_KDD
        paper_results = {
            'OA': 84.3,
            'F1': 85.4,
            'Recall': 80.3,
            'Precision': 91.1
        }

    print("论文报告结果:")
    for key, value in paper_results.items():
        print(f"  {key}: {value:.2f}%")

    print("\n本次实验结果:")
    print(f"  OA: {metrics['OA']:.2f}%")
    print(f"  F1: {metrics['F1']:.2f}%")
    print(f"  Recall: {metrics['Recall']:.2f}%")
    print(f"  Precision: {metrics['Precision']:.2f}%")

    print("\n差异:")
    print(f"  ΔOA: {metrics['OA'] - paper_results['OA']:+.2f}%")
    print(f"  ΔF1: {metrics['F1'] - paper_results['F1']:+.2f}%")
    print(f"  ΔRecall: {metrics['Recall'] - paper_results['Recall']:+.2f}%")
    print(f"  ΔPrecision: {metrics['Precision'] - paper_results['Precision']:+.2f}%")
    print("="*50)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='测试FLSPPMRXt模型')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='模型权重文件路径')
    parser.add_argument('--model_type', type=str, default='flsppmrtxt',
                        choices=['flsppmrtxt', 'flppmrxt'],
                        help='模型类型')
    parser.add_argument('--save_results', action='store_true',
                        help='保存测试结果')

    args = parser.parse_args()

    main(args)
