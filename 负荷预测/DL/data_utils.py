import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler

# ==================== 数据生成 ====================
def generate_electricity_data(n_days=365, seed=42):
    """生成模拟的负荷+气象数据（每小时）"""
    np.random.seed(seed)
    n_hours = n_days * 24
    dates = pd.date_range('2024-01-01', periods=n_hours, freq='h')
    hours_arr = np.arange(n_hours)
    t_day = hours_arr % 24
    t_week = hours_arr % 168

    # 基础负荷（不含温度影响）
    base_load = (
        100 +
        30 * np.sin(2 * np.pi * (t_day - 6) / 24) +          # 日周期
        15 * np.sin(4 * np.pi * (t_day - 6) / 24) +           # 日内双峰
        -10 * np.sin(2 * np.pi * t_week / 168) +              # 周周期
        5 * np.sin(2 * np.pi * hours_arr / (365 * 24)) +      # 年周期
        0.005 * hours_arr +                                   # 缓慢趋势
        np.random.normal(0, 3, n_hours)                       # 噪声
    )

    # 温度（含日周期和季节变化）
    temperature = (
        15 + 12 * np.sin(2 * np.pi * (hours_arr - 30 * 24) / (365 * 24)) +
        5 * np.sin(2 * np.pi * t_day / 24 - np.pi / 4) +
        np.random.normal(0, 1.5, n_hours)
    )

    # 湿度
    humidity = np.clip(
        60 + 15 * np.sin(2 * np.pi * t_day / 24) - 0.5 * temperature +
        np.random.normal(0, 5, n_hours),
        20, 100
    )

    # 风速
    wind_speed = np.clip(np.abs(3 + 2 * np.sin(2 * np.pi * t_day / 12) +
                                np.random.normal(0, 1.5, n_hours)), 0, 15)

    # 温度对负荷的影响（空调/取暖）
    temp_effect = 0.8 * np.maximum(0, temperature - 26) + 0.6 * np.maximum(0, 18 - temperature)

    # 最终负荷
    load = base_load + temp_effect

    df = pd.DataFrame({
        'load': load,
        'temperature': temperature,
        'humidity': humidity,
        'wind_speed': wind_speed
    }, index=dates)

    print(f"数据生成: {df.shape[0]} 条 ({df.index[0]} ~ {df.index[-1]})")
    return df


# ==================== 特征工程 ====================
def build_lstm_features(df):
    """
    为LSTM构建特征矩阵
    包含：原始气象特征 + 时间编码 + 历史负荷特征（滞后项）
    """
    features = pd.DataFrame(index=df.index)

    # 原始气象特征
    features['temperature'] = df['temperature']
    features['humidity'] = df['humidity']
    features['wind_speed'] = df['wind_speed']

    # 温度派生特征
    features['temp_sq'] = df['temperature'] ** 2
    features['HDD'] = np.maximum(0, 18 - df['temperature'])   # 采暖度日
    features['CDD'] = np.maximum(0, df['temperature'] - 26)   # 制冷度日

    # 时间编码（周期性）
    features['hour_sin'] = np.sin(2 * np.pi * df.index.hour / 24)
    features['hour_cos'] = np.cos(2 * np.pi * df.index.hour / 24)
    features['dow_sin'] = np.sin(2 * np.pi * df.index.dayofweek / 7)
    features['dow_cos'] = np.cos(2 * np.pi * df.index.dayofweek / 7)
    features['month_sin'] = np.sin(2 * np.pi * df.index.month / 12)
    features['month_cos'] = np.cos(2 * np.pi * df.index.month / 12)
    features['is_workday'] = (df.index.dayofweek < 5).astype(float)

    # 历史负荷特征（少量滞后，LSTM本身会处理时序，但提供额外信息）
    features['load_lag_1'] = df['load'].shift(1)
    features['load_lag_24'] = df['load'].shift(24)
    features['load_diff_1'] = df['load'].diff(1)

    # 去除NaN（由shift/diff引起）
    features = features.dropna()

    print(f"特征数量: {features.shape[1]}")
    print(f"特征列表: {list(features.columns)}")
    return features


# ==================== 滑动窗口数据集 ====================
class TimeSeriesDataset(Dataset):
    def __init__(self, X, Y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.Y = torch.tensor(Y, dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.Y[idx]


def create_sliding_window_data(features, target, look_back=24, forecast_horizon=24):
    """
    features: 2D array (n_samples, n_features)
    target: 1D array (n_samples,)
    返回: X (n_windows, look_back, n_features), Y (n_windows, forecast_horizon)
    """
    X, Y = [], []
    for i in range(len(features) - look_back - forecast_horizon + 1):
        X.append(features[i:i+look_back])
        Y.append(target[i+look_back:i+look_back+forecast_horizon])
    return np.array(X), np.array(Y)


def prepare_lstm_data(df, look_back=24, forecast_horizon=24,
                      train_ratio=0.7, val_ratio=0.15, batch_size=64):
    """
    完整的数据准备流水线：
        - 构建特征
        - 时序划分（不随机打乱）
        - 标准化（仅训练集fit）
        - 滑动窗口
        - 生成DataLoader
    返回:
        train_loader, val_loader, test_loader, feature_scaler, target_scaler, input_dim
    """
    # 构建特征矩阵和目标
    features_df = build_lstm_features(df)
    target_series = df['load'].loc[features_df.index]

    # 转为numpy
    features = features_df.values
    target = target_series.values

    n = len(features)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))

    # 标准化（只在训练集上fit）
    feature_scaler = StandardScaler()
    target_scaler = StandardScaler()

    feature_scaler.fit(features[:train_end])
    target_scaler.fit(target[:train_end].reshape(-1, 1))

    features_scaled = feature_scaler.transform(features)
    target_scaled = target_scaler.transform(target.reshape(-1, 1)).flatten()

    # 滑动窗口
    X, Y = create_sliding_window_data(features_scaled, target_scaled,
                                      look_back, forecast_horizon)

    # 根据原始时序分割窗口数据（注意窗口索引与原始索引的偏移）
    # 窗口i对应原始数据 [i, i+look_back+forecast_horizon)
    # 训练集窗口应满足 i+look_back+forecast_horizon-1 < train_end
    # 即 i < train_end - look_back - forecast_horizon + 1
    train_window_end = train_end - look_back - forecast_horizon + 1
    val_window_end = val_end - look_back - forecast_horizon + 1

    X_train, Y_train = X[:train_window_end], Y[:train_window_end]
    X_val, Y_val = X[train_window_end:val_window_end], Y[train_window_end:val_window_end]
    X_test, Y_test = X[val_window_end:], Y[val_window_end:]

    print(f"\n数据准备完成:")
    print(f"  训练集: X={X_train.shape}, Y={Y_train.shape}")
    print(f"  验证集: X={X_val.shape}, Y={Y_val.shape}")
    print(f"  测试集: X={X_test.shape}, Y={Y_test.shape}")
    print(f"  look_back={look_back}, forecast_horizon={forecast_horizon}, batch_size={batch_size}")

    # 创建DataLoader
    train_dataset = TimeSeriesDataset(X_train, Y_train)
    val_dataset = TimeSeriesDataset(X_val, Y_val)
    test_dataset = TimeSeriesDataset(X_test, Y_test)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    input_dim = X_train.shape[2]   # 特征数量
    return (train_loader, val_loader, test_loader,
            feature_scaler, target_scaler, input_dim)