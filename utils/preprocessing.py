"""
数据预处理模块
包含One-Hot编码、Label编码和归一化功能
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.model_selection import train_test_split
import pickle
import os


class DataPreprocessor:
    """数据预处理器"""

    def __init__(self, character_features, label_column, save_dir='./data/processed'):
        """
        初始化预处理器

        Args:
            character_features: 字符特征列名列表
            label_column: 标签列名
            save_dir: 预处理器保存目录
        """
        self.character_features = character_features
        self.label_column = label_column
        self.save_dir = save_dir

        # 编码器字典
        self.label_encoders = {}
        self.scaler = MinMaxScaler()

        # 特征名称
        self.feature_names = None
        self.numerical_features = None

        os.makedirs(save_dir, exist_ok=True)

    def fit(self, df):
        """
        拟合预处理器

        Args:
            df: pandas DataFrame
        """
        print("开始拟合预处理器...")

        # 1. 对字符特征进行Label编码
        for col in self.character_features:
            if col in df.columns:
                le = LabelEncoder()
                le.fit(df[col].astype(str))
                self.label_encoders[col] = le
                print(f"  - {col}: {len(le.classes_)} 个类别")

        # 2. 对标签列进行编码
        if self.label_column in df.columns:
            le = LabelEncoder()
            le.fit(df[self.label_column].astype(str))
            self.label_encoders[self.label_column] = le
            print(f"  - {self.label_column}: {len(le.classes_)} 个类别")

        # 3. 准备数值特征进行归一化
        # 排除字符特征和标签列
        exclude_cols = self.character_features + [self.label_column]
        self.numerical_features = [col for col in df.columns if col not in exclude_cols]

        # 先对字符特征进行编码，然后归一化所有特征
        df_temp = df.copy()
        for col in self.character_features:
            if col in df_temp.columns:
                df_temp[col] = self.label_encoders[col].transform(df_temp[col].astype(str))

        # 所有特征（编码后）用于归一化
        feature_cols = [col for col in df_temp.columns if col != self.label_column]
        self.feature_names = feature_cols

        # 拟合归一化器
        self.scaler.fit(df_temp[feature_cols])
        print(f"  - 特征数量: {len(feature_cols)}")
        print("预处理器拟合完成!")

    def transform(self, df, return_labels=True):
        """
        转换数据

        Args:
            df: pandas DataFrame
            return_labels: 是否返回标签

        Returns:
            X: 归一化后的特征矩阵
            y: 标签（如果return_labels=True）
        """
        df_temp = df.copy()

        # 1. Label编码字符特征
        for col in self.character_features:
            if col in df_temp.columns:
                df_temp[col] = self.label_encoders[col].transform(df_temp[col].astype(str))

        # 2. 提取特征
        X = df_temp[self.feature_names].values

        # 3. 归一化
        X = self.scaler.transform(X)

        if return_labels and self.label_column in df.columns:
            y = self.label_encoders[self.label_column].transform(
                df[self.label_column].astype(str)
            )
            return X, y
        else:
            return X

    def fit_transform(self, df, return_labels=True):
        """
        拟合并转换数据

        Args:
            df: pandas DataFrame
            return_labels: 是否返回标签

        Returns:
            X: 归一化后的特征矩阵
            y: 标签（如果return_labels=True）
        """
        self.fit(df)
        return self.transform(df, return_labels)

    def inverse_transform_labels(self, y):
        """
        将编码后的标签转换回原始标签

        Args:
            y: 编码后的标签

        Returns:
            原始标签
        """
        return self.label_encoders[self.label_column].inverse_transform(y)

    def save(self, filename='preprocessor.pkl'):
        """保存预处理器"""
        filepath = os.path.join(self.save_dir, filename)
        with open(filepath, 'wb') as f:
            pickle.dump(self, f)
        print(f"预处理器已保存至: {filepath}")

    @staticmethod
    def load(filepath):
        """加载预处理器"""
        with open(filepath, 'rb') as f:
            preprocessor = pickle.load(f)
        print(f"预处理器已加载: {filepath}")
        return preprocessor


def load_unsw_nb15(train_path, test_path):
    """
    加载UNSW_NB15数据集

    Args:
        train_path: 训练集路径
        test_path: 测试集路径

    Returns:
        train_df, test_df: pandas DataFrame
    """
    print(f"加载UNSW_NB15数据集...")
    print(f"  训练集: {train_path}")
    print(f"  测试集: {test_path}")

    # UNSW_NB15列名（根据官方文档）
    columns = [
        'srcip', 'sport', 'dstip', 'dsport', 'proto', 'state', 'dur', 'sbytes',
        'dbytes', 'sttl', 'dttl', 'sloss', 'dloss', 'service', 'sload', 'dload',
        'spkts', 'dpkts', 'swin', 'dwin', 'stcpb', 'dtcpb', 'smeansz', 'dmeansz',
        'trans_depth', 'res_bdy_len', 'sjit', 'djit', 'stime', 'ltime', 'sintpkt',
        'dintpkt', 'tcprtt', 'synack', 'ackdat', 'is_sm_ips_ports', 'ct_state_ttl',
        'ct_flw_http_mthd', 'is_ftp_login', 'ct_ftp_cmd', 'ct_srv_src', 'ct_srv_dst',
        'ct_dst_ltm', 'ct_src_ltm', 'ct_src_dport_ltm', 'ct_dst_sport_ltm',
        'ct_dst_src_ltm', 'attack_cat', 'label'
    ]

    try:
        train_df = pd.read_csv(train_path, names=columns, header=0)
        test_df = pd.read_csv(test_path, names=columns, header=0)
    except:
        # 如果有表头
        train_df = pd.read_csv(train_path)
        test_df = pd.read_csv(test_path)

    # 删除IP地址列（不用于训练）
    cols_to_drop = ['srcip', 'dstip', 'stime', 'ltime']
    for col in cols_to_drop:
        if col in train_df.columns:
            train_df = train_df.drop(columns=[col])
            test_df = test_df.drop(columns=[col])

    # 删除attack_cat列（只做二分类）
    if 'attack_cat' in train_df.columns:
        train_df = train_df.drop(columns=['attack_cat'])
        test_df = test_df.drop(columns=['attack_cat'])

    print(f"  训练集大小: {train_df.shape}")
    print(f"  测试集大小: {test_df.shape}")
    print(f"  训练集标签分布:\n{train_df['label'].value_counts()}")

    return train_df, test_df


def load_nsl_kdd(train_path, test_path):
    """
    加载NSL_KDD数据集

    Args:
        train_path: 训练集路径
        test_path: 测试集路径

    Returns:
        train_df, test_df: pandas DataFrame
    """
    print(f"加载NSL_KDD数据集...")
    print(f"  训练集: {train_path}")
    print(f"  测试集: {test_path}")

    # NSL_KDD列名
    columns = [
        'duration', 'protocol_type', 'service', 'flag', 'src_bytes', 'dst_bytes',
        'land', 'wrong_fragment', 'urgent', 'hot', 'num_failed_logins',
        'logged_in', 'num_compromised', 'root_shell', 'su_attempted', 'num_root',
        'num_file_creations', 'num_shells', 'num_access_files',
        'num_outbound_cmds', 'is_host_login', 'is_guest_login', 'count',
        'srv_count', 'serror_rate', 'srv_serror_rate', 'rerror_rate',
        'srv_rerror_rate', 'same_srv_rate', 'diff_srv_rate',
        'srv_diff_host_rate', 'dst_host_count', 'dst_host_srv_count',
        'dst_host_same_srv_rate', 'dst_host_diff_srv_rate',
        'dst_host_same_src_port_rate', 'dst_host_srv_diff_host_rate',
        'dst_host_serror_rate', 'dst_host_srv_serror_rate',
        'dst_host_rerror_rate', 'dst_host_srv_rerror_rate', 'label', 'difficulty'
    ]

    train_df = pd.read_csv(train_path, names=columns, header=None)
    test_df = pd.read_csv(test_path, names=columns, header=None)

    # 删除difficulty列
    if 'difficulty' in train_df.columns:
        train_df = train_df.drop(columns=['difficulty'])
        test_df = test_df.drop(columns=['difficulty'])

    # 将标签转换为二分类（normal vs attack）
    train_df['label'] = train_df['label'].apply(lambda x: 0 if x == 'normal' else 1)
    test_df['label'] = test_df['label'].apply(lambda x: 0 if x == 'normal' else 1)

    print(f"  训练集大小: {train_df.shape}")
    print(f"  测试集大小: {test_df.shape}")
    print(f"  训练集标签分布:\n{train_df['label'].value_counts()}")

    return train_df, test_df


if __name__ == '__main__':
    # 测试代码
    from config import config

    # 创建目录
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

    # 创建预处理器
    preprocessor = DataPreprocessor(
        character_features=features_config['character_features'],
        label_column=features_config['label_column'],
        save_dir=config.PROCESSED_DATA_DIR
    )

    # 拟合并转换训练集
    X_train, y_train = preprocessor.fit_transform(train_df)
    print(f"\n处理后的训练集: X_train shape = {X_train.shape}, y_train shape = {y_train.shape}")

    # 转换测试集
    X_test, y_test = preprocessor.transform(test_df)
    print(f"处理后的测试集: X_test shape = {X_test.shape}, y_test shape = {y_test.shape}")

    # 保存预处理器
    preprocessor.save()
