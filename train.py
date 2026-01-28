"""
训练脚本 - FLSPPMRXt 模型
"""

import os
import time
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau, StepLR
from tqdm import tqdm
import json

from config import config
from models import get_model
from utils import (
    DataPreprocessor, TabularToImage, FocalLoss,
    load_unsw_nb15, load_nsl_kdd, get_loss_function
)


class IntrusionDataset(Dataset):
    """入侵检测数据集"""

    def __init__(self, images, labels):
        """
        Args:
            images: 图像数组 (N, 1, H, W)
            labels: 标签数组 (N,)
        """
        self.images = torch.from_numpy(images).float()
        self.labels = torch.from_numpy(labels).long()

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.images[idx], self.labels[idx]


class Trainer:
    """训练器"""

    def __init__(self, model, train_loader, val_loader, criterion, optimizer,
                 scheduler, device, save_dir):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.save_dir = save_dir

        self.best_val_acc = 0.0
        self.best_val_f1 = 0.0
        self.train_losses = []
        self.val_losses = []
        self.val_metrics = []

    def train_epoch(self, epoch):
        """训练一个epoch"""
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch+1} [Train]')
        for batch_idx, (images, labels) in enumerate(pbar):
            images = images.to(self.device)
            labels = labels.to(self.device)

            # 前向传播
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)

            # 反向传播
            self.optimizer.zero_grad()
            loss.backward()

            # 梯度裁剪
            if config.GRAD_CLIP > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), config.GRAD_CLIP)

            self.optimizer.step()

            # 统计
            total_loss += loss.item()
            preds = (torch.sigmoid(outputs) > 0.5).long().squeeze()
            correct += (preds == labels).sum().item()
            total += labels.size(0)

            # 更新进度条
            if (batch_idx + 1) % config.LOG_INTERVAL == 0:
                pbar.set_postfix({
                    'loss': f'{loss.item():.4f}',
                    'acc': f'{100. * correct / total:.2f}%'
                })

        avg_loss = total_loss / len(self.train_loader)
        acc = 100. * correct / total

        return avg_loss, acc

    def validate(self, epoch):
        """验证"""
        self.model.eval()
        total_loss = 0.0
        all_preds = []
        all_labels = []

        with torch.no_grad():
            pbar = tqdm(self.val_loader, desc=f'Epoch {epoch+1} [Val]')
            for images, labels in pbar:
                images = images.to(self.device)
                labels = labels.to(self.device)

                # 前向传播
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)

                total_loss += loss.item()

                # 预测
                preds = (torch.sigmoid(outputs) > 0.5).long().squeeze()
                all_preds.append(preds.cpu().numpy())
                all_labels.append(labels.cpu().numpy())

        # 计算指标
        all_preds = np.concatenate(all_preds)
        all_labels = np.concatenate(all_labels)

        metrics = compute_metrics(all_labels, all_preds)
        avg_loss = total_loss / len(self.val_loader)

        return avg_loss, metrics

    def train(self, num_epochs):
        """完整训练流程"""
        print("="*50)
        print("开始训练")
        print("="*50)

        patience_counter = 0

        for epoch in range(num_epochs):
            # 训练
            train_loss, train_acc = self.train_epoch(epoch)
            self.train_losses.append(train_loss)

            # 验证
            if (epoch + 1) % config.VAL_INTERVAL == 0:
                val_loss, val_metrics = self.validate(epoch)
                self.val_losses.append(val_loss)
                self.val_metrics.append(val_metrics)

                # 打印结果
                print(f"\nEpoch {epoch+1}/{num_epochs}")
                print(f"  Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
                print(f"  Val Loss: {val_loss:.4f}")
                print(f"  Val Accuracy: {val_metrics['accuracy']:.2f}%")
                print(f"  Val Precision: {val_metrics['precision']:.2f}%")
                print(f"  Val Recall: {val_metrics['recall']:.2f}%")
                print(f"  Val F1: {val_metrics['f1']:.2f}%")

                # 学习率调度
                if isinstance(self.scheduler, ReduceLROnPlateau):
                    self.scheduler.step(val_loss)
                else:
                    self.scheduler.step()

                # 保存最佳模型
                if val_metrics['accuracy'] > self.best_val_acc:
                    self.best_val_acc = val_metrics['accuracy']
                    self.best_val_f1 = val_metrics['f1']
                    self.save_checkpoint('best_model.pth', epoch, val_metrics)
                    patience_counter = 0
                    print(f"  ✓ 保存最佳模型 (Acc: {self.best_val_acc:.2f}%, F1: {self.best_val_f1:.2f}%)")
                else:
                    patience_counter += 1

                # 早停
                if patience_counter >= config.EARLY_STOPPING_PATIENCE:
                    print(f"\n早停: 验证集性能在 {config.EARLY_STOPPING_PATIENCE} 个epoch内未提升")
                    break

            # 定期保存
            if (epoch + 1) % 10 == 0:
                self.save_checkpoint(f'checkpoint_epoch_{epoch+1}.pth', epoch)

        print("\n" + "="*50)
        print("训练完成!")
        print(f"最佳验证准确率: {self.best_val_acc:.2f}%")
        print(f"最佳验证F1分数: {self.best_val_f1:.2f}%")
        print("="*50)

        # 保存训练历史
        self.save_training_history()

    def save_checkpoint(self, filename, epoch, metrics=None):
        """保存检查点"""
        filepath = os.path.join(self.save_dir, filename)
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
            'best_val_acc': self.best_val_acc,
            'best_val_f1': self.best_val_f1,
            'metrics': metrics
        }
        torch.save(checkpoint, filepath)

    def save_training_history(self):
        """保存训练历史"""
        history = {
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'val_metrics': self.val_metrics,
            'best_val_acc': self.best_val_acc,
            'best_val_f1': self.best_val_f1
        }
        filepath = os.path.join(self.save_dir, 'training_history.json')
        with open(filepath, 'w') as f:
            json.dump(history, f, indent=4)
        print(f"训练历史已保存至: {filepath}")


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

    # 准确率
    accuracy = 100.0 * (TP + TN) / (TP + TN + FP + FN + 1e-8)

    # 精确率
    precision = 100.0 * TP / (TP + FP + 1e-8)

    # 召回率
    recall = 100.0 * TP / (TP + FN + 1e-8)

    # F1分数
    f1 = 2 * precision * recall / (precision + recall + 1e-8)

    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'TP': int(TP),
        'TN': int(TN),
        'FP': int(FP),
        'FN': int(FN)
    }


def main(args):
    """主函数"""
    # 设置随机种子
    torch.manual_seed(config.RANDOM_SEED)
    np.random.seed(config.RANDOM_SEED)

    # 创建目录
    config.create_dirs()

    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() and config.USE_CUDA else 'cpu')
    print(f"使用设备: {device}")

    # ===== 1. 加载数据 =====
    print("\n" + "="*50)
    print("1. 加载数据")
    print("="*50)

    if config.DATASET == 'UNSW_NB15':
        train_df, test_df = load_unsw_nb15(config.UNSW_NB15_TRAIN, config.UNSW_NB15_TEST)
        features_config = config.UNSW_NB15_FEATURES
    else:
        train_df, test_df = load_nsl_kdd(config.NSL_KDD_TRAIN, config.NSL_KDD_TEST)
        features_config = config.NSL_KDD_FEATURES

    # ===== 2. 数据预处理 =====
    print("\n" + "="*50)
    print("2. 数据预处理")
    print("="*50)

    preprocessor_path = os.path.join(config.PROCESSED_DATA_DIR, 'preprocessor.pkl')

    if args.use_cached and os.path.exists(preprocessor_path):
        preprocessor = DataPreprocessor.load(preprocessor_path)
        X_train, y_train = preprocessor.transform(train_df)
    else:
        preprocessor = DataPreprocessor(
            character_features=features_config['character_features'],
            label_column=features_config['label_column'],
            save_dir=config.PROCESSED_DATA_DIR
        )
        X_train, y_train = preprocessor.fit_transform(train_df)
        preprocessor.save()

    X_test, y_test = preprocessor.transform(test_df)

    # ===== 3. 数据转图像 =====
    print("\n" + "="*50)
    print("3. 数据转图像")
    print("="*50)

    converter_path = os.path.join(config.IMAGE_DATA_DIR, 'tabular_to_image.pkl')

    if args.use_cached and os.path.exists(converter_path):
        converter = TabularToImage.load(converter_path)
        images_train = converter.transform(X_train)
    else:
        converter = TabularToImage(
            image_size=features_config['image_size'],
            distance_metric=config.DISTANCE_METRIC,
            max_iter=config.IMAGE_OPTIMIZATION_ITERATIONS,
            save_dir=config.IMAGE_DATA_DIR
        )
        # 使用部分数据进行拟合（加速）
        X_train_sample = X_train[:10000] if len(X_train) > 10000 else X_train
        converter.fit(X_train_sample, verbose=True)
        converter.save()
        images_train = converter.transform(X_train)

    images_test = converter.transform(X_test)

    print(f"训练图像形状: {images_train.shape}")
    print(f"测试图像形状: {images_test.shape}")

    # ===== 4. 创建数据集和数据加载器 =====
    print("\n" + "="*50)
    print("4. 创建数据加载器")
    print("="*50)

    # 划分训练集和验证集
    train_dataset = IntrusionDataset(images_train, y_train)
    train_size = int(config.TRAIN_VAL_SPLIT * len(train_dataset))
    val_size = len(train_dataset) - train_size

    train_subset, val_subset = random_split(
        train_dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(config.RANDOM_SEED)
    )

    train_loader = DataLoader(
        train_subset,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        num_workers=config.NUM_WORKERS,
        pin_memory=True if device.type == 'cuda' else False
    )

    val_loader = DataLoader(
        val_subset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        pin_memory=True if device.type == 'cuda' else False
    )

    print(f"训练集大小: {len(train_subset)}")
    print(f"验证集大小: {len(val_subset)}")

    # ===== 5. 创建模型 =====
    print("\n" + "="*50)
    print("5. 创建模型")
    print("="*50)

    model = get_model(
        args.model_type,
        groups=config.RESNEXT_GROUPS,
        width_per_group=config.RESNEXT_WIDTH_PER_GROUP,
        num_classes=1,
        pool_sizes=config.SPPM_POOL_SIZES
    )
    model = model.to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"模型: {args.model_type}")
    print(f"参数量: {total_params:,}")

    # ===== 6. 创建优化器和损失函数 =====
    criterion = get_loss_function(
        args.loss_type,
        alpha=config.FOCAL_LOSS_ALPHA,
        gamma=config.FOCAL_LOSS_GAMMA
    )

    optimizer = Adam(
        model.parameters(),
        lr=config.LEARNING_RATE,
        weight_decay=config.WEIGHT_DECAY
    )

    if config.LR_SCHEDULER == 'plateau':
        scheduler = ReduceLROnPlateau(
            optimizer,
            mode='min',
            factor=config.LR_FACTOR,
            patience=config.LR_PATIENCE,
            min_lr=config.LR_MIN_LR,
            verbose=True
        )
    elif config.LR_SCHEDULER == 'step':
        scheduler = StepLR(
            optimizer,
            step_size=config.LR_STEP_SIZE,
            gamma=config.LR_GAMMA
        )
    else:
        scheduler = None

    # ===== 7. 训练 =====
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        save_dir=config.CHECKPOINT_DIR
    )

    trainer.train(config.EPOCHS)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='训练FLSPPMRXt模型')
    parser.add_argument('--model_type', type=str, default='flsppmrtxt',
                        choices=['flsppmrtxt', 'flppmrxt'],
                        help='模型类型')
    parser.add_argument('--loss_type', type=str, default='focal',
                        choices=['focal', 'bce'],
                        help='损失函数类型')
    parser.add_argument('--use_cached', action='store_true',
                        help='使用缓存的预处理数据和转换器')

    args = parser.parse_args()

    main(args)
