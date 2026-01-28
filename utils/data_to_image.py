"""
数据转图像模块 (Data-to-Image)
基于改进的IGTD算法，使用标准化欧氏距离将表格数据转换为图像
"""

import numpy as np
from scipy.spatial.distance import pdist, squareform
from scipy.stats import zscore
import pickle
import os
from tqdm import tqdm


class TabularToImage:
    """表格数据转图像转换器"""

    def __init__(self, image_size=(14, 14), distance_metric='seuclidean',
                 max_iter=1000, save_dir='./data/images'):
        """
        初始化转换器

        Args:
            image_size: 目标图像尺寸 (height, width)
            distance_metric: 距离度量方式 ('euclidean', 'cosine', 'seuclidean')
            max_iter: 优化迭代次数
            save_dir: 保存目录
        """
        self.image_size = image_size
        self.Mr, self.Mc = image_size
        self.M = self.Mr * self.Mc  # 总像素数（必须等于特征数）
        self.distance_metric = distance_metric
        self.max_iter = max_iter
        self.save_dir = save_dir

        # 特征到像素的映射
        self.feature_order = None
        # 像素距离排序矩阵
        self.pixel_rank_matrix = None

        os.makedirs(save_dir, exist_ok=True)

    def _compute_pixel_distances(self):
        """
        计算像素之间的距离并生成排序矩阵

        Returns:
            pixel_rank_matrix: M×M 像素距离排序矩阵
        """
        # 生成像素坐标网格
        coords = []
        for i in range(self.Mr):
            for j in range(self.Mc):
                coords.append([i, j])
        coords = np.array(coords)

        # 计算欧氏距离
        distances = squareform(pdist(coords, metric='euclidean'))

        # 转换为排序矩阵
        rank_matrix = np.argsort(np.argsort(distances, axis=1), axis=1)

        return rank_matrix

    def _compute_feature_distances(self, X):
        """
        计算特征之间的距离并生成排序矩阵

        Args:
            X: 特征矩阵 (N, M)

        Returns:
            feature_rank_matrix: M×M 特征距离排序矩阵
        """
        # 转置，使得每一行代表一个特征的所有样本
        X_T = X.T  # (M, N)

        if self.distance_metric == 'seuclidean':
            # 标准化欧氏距离：先标准化，再计算欧氏距离
            X_T_std = zscore(X_T, axis=1)
            distances = squareform(pdist(X_T_std, metric='euclidean'))

        elif self.distance_metric == 'euclidean':
            # 欧氏距离
            distances = squareform(pdist(X_T, metric='euclidean'))

        elif self.distance_metric == 'cosine':
            # 余弦距离
            distances = squareform(pdist(X_T, metric='cosine'))

        else:
            raise ValueError(f"Unsupported distance metric: {self.distance_metric}")

        # 转换为排序矩阵
        rank_matrix = np.argsort(np.argsort(distances, axis=1), axis=1)

        return rank_matrix

    def _compute_error(self, feature_rank_matrix, pixel_rank_matrix, feature_order):
        """
        计算特征排序与像素排序之间的误差

        Args:
            feature_rank_matrix: M×M 特征距离排序矩阵
            pixel_rank_matrix: M×M 像素距离排序矩阵
            feature_order: 特征到像素的映射

        Returns:
            error: 总误差
        """
        # 根据当前特征顺序重排特征排序矩阵
        reordered_feature_rank = feature_rank_matrix[feature_order][:, feature_order]

        # 计算误差（使用绝对差）
        diff_matrix = np.abs(reordered_feature_rank - pixel_rank_matrix)

        # 只计算上三角部分（对称矩阵）
        error = 0
        for i in range(self.M):
            for j in range(i):
                error += diff_matrix[i, j]

        return error

    def fit(self, X, verbose=True):
        """
        拟合转换器，优化特征到像素的映射

        Args:
            X: 特征矩阵 (N, M)
            verbose: 是否打印详细信息
        """
        N, M = X.shape

        if M != self.M:
            raise ValueError(
                f"特征数量 ({M}) 必须等于图像像素数 ({self.M}). "
                f"请调整 image_size 使得 height × width = {M}"
            )

        if verbose:
            print(f"开始拟合数据转图像转换器...")
            print(f"  特征数量: {M}")
            print(f"  图像尺寸: {self.Mr}×{self.Mc}")
            print(f"  距离度量: {self.distance_metric}")

        # 1. 计算像素距离排序矩阵
        if verbose:
            print("  计算像素距离排序矩阵...")
        self.pixel_rank_matrix = self._compute_pixel_distances()

        # 2. 计算特征距离排序矩阵
        if verbose:
            print("  计算特征距离排序矩阵...")
        feature_rank_matrix = self._compute_feature_distances(X)

        # 3. 优化特征顺序
        if verbose:
            print(f"  优化特征映射 (最大迭代次数: {self.max_iter})...")

        # 初始化特征顺序（默认按索引排列）
        self.feature_order = np.arange(M)

        # 记录每个特征最后被交换的迭代次数
        last_swap_iter = np.zeros(M, dtype=int)

        # 计算初始误差
        current_error = self._compute_error(
            feature_rank_matrix, self.pixel_rank_matrix, self.feature_order
        )

        if verbose:
            print(f"  初始误差: {current_error:.2f}")

        # 迭代优化
        pbar = tqdm(range(self.max_iter), disable=not verbose)
        for iteration in pbar:
            # 选择最久未交换的特征
            feature_i = np.argmin(last_swap_iter)

            best_swap = -1
            best_error = current_error

            # 尝试与所有其他特征交换
            for feature_j in range(M):
                if feature_i == feature_j:
                    continue

                # 交换
                self.feature_order[[feature_i, feature_j]] = \
                    self.feature_order[[feature_j, feature_i]]

                # 计算新误差
                new_error = self._compute_error(
                    feature_rank_matrix, self.pixel_rank_matrix, self.feature_order
                )

                # 如果误差降低，记录
                if new_error < best_error:
                    best_error = new_error
                    best_swap = feature_j

                # 交换回来
                self.feature_order[[feature_i, feature_j]] = \
                    self.feature_order[[feature_j, feature_i]]

            # 如果找到更好的交换
            if best_swap != -1:
                # 执行最佳交换
                self.feature_order[[feature_i, best_swap]] = \
                    self.feature_order[[best_swap, feature_i]]

                # 更新误差
                current_error = best_error

                # 更新最后交换迭代
                last_swap_iter[feature_i] = iteration
                last_swap_iter[best_swap] = iteration

            pbar.set_description(f"误差: {current_error:.2f}")

            # 如果误差不再下降，提前停止
            if iteration > 100 and current_error == best_error:
                if verbose:
                    print(f"\n  误差收敛，在第 {iteration} 次迭代时停止")
                break

        if verbose:
            print(f"  最终误差: {current_error:.2f}")
            print("拟合完成!")

    def transform(self, X):
        """
        将特征矩阵转换为图像

        Args:
            X: 特征矩阵 (N, M)

        Returns:
            images: 图像数组 (N, 1, Mr, Mc) - 单通道灰度图像
        """
        if self.feature_order is None:
            raise ValueError("请先调用 fit() 方法进行拟合")

        N, M = X.shape

        if M != self.M:
            raise ValueError(f"特征数量不匹配: 期望 {self.M}, 实际 {M}")

        # 根据优化后的特征顺序重排特征
        X_reordered = X[:, self.feature_order]

        # 将特征重塑为图像
        images = X_reordered.reshape(N, 1, self.Mr, self.Mc)

        return images.astype(np.float32)

    def fit_transform(self, X, verbose=True):
        """
        拟合并转换

        Args:
            X: 特征矩阵 (N, M)
            verbose: 是否打印详细信息

        Returns:
            images: 图像数组 (N, 1, Mr, Mc)
        """
        self.fit(X, verbose=verbose)
        return self.transform(X)

    def save(self, filename='tabular_to_image.pkl'):
        """保存转换器"""
        filepath = os.path.join(self.save_dir, filename)
        with open(filepath, 'wb') as f:
            pickle.dump(self, f)
        print(f"数据转图像转换器已保存至: {filepath}")

    @staticmethod
    def load(filepath):
        """加载转换器"""
        with open(filepath, 'rb') as f:
            converter = pickle.load(f)
        print(f"数据转图像转换器已加载: {filepath}")
        return converter


if __name__ == '__main__':
    # 测试代码
    from config import config
    from utils.preprocessing import DataPreprocessor, load_unsw_nb15, load_nsl_kdd

    config.create_dirs()

    # 加载数据
    if config.DATASET == 'UNSW_NB15':
        train_df, test_df = load_unsw_nb15(
            config.UNSW_NB15_TRAIN,
            config.UNSW_NB15_TEST
        )
        features_config = config.UNSW_NB15_FEATURES
    else:
        train_df, test_df = load_nsl_kdd(
            config.NSL_KDD_TRAIN,
            config.NSL_KDD_TEST
        )
        features_config = config.NSL_KDD_FEATURES

    # 预处理
    preprocessor = DataPreprocessor(
        character_features=features_config['character_features'],
        label_column=features_config['label_column'],
        save_dir=config.PROCESSED_DATA_DIR
    )

    X_train, y_train = preprocessor.fit_transform(train_df)
    X_test, y_test = preprocessor.transform(test_df)

    print(f"\n预处理后: X_train.shape = {X_train.shape}")

    # 数据转图像
    converter = TabularToImage(
        image_size=features_config['image_size'],
        distance_metric=config.DISTANCE_METRIC,
        max_iter=config.IMAGE_OPTIMIZATION_ITERATIONS,
        save_dir=config.IMAGE_DATA_DIR
    )

    # 使用训练集的一部分进行拟合（加速）
    X_train_sample = X_train[:10000] if len(X_train) > 10000 else X_train
    images_train = converter.fit_transform(X_train_sample)

    print(f"\n图像形状: {images_train.shape}")
    print(f"图像数值范围: [{images_train.min():.3f}, {images_train.max():.3f}]")

    # 转换测试集
    images_test = converter.transform(X_test)
    print(f"测试集图像形状: {images_test.shape}")

    # 保存转换器
    converter.save()
