# 安装必要的库
# pip install pandas numpy matplotlib statsmodels scikit-learn

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller, acf, pacf
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.stats.diagnostic import acorr_ljungbox
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

def generate_load_data(n_days=60):
    """生成模拟电力负荷数据（包含日周期、周周期、趋势和噪声）"""
    np.random.seed(42)
    hours = n_days * 24
    t = np.arange(hours)

    # 基础负荷（100kW基线）
    base = 100

    # 日周期（白天高、夜间低）
    daily_cycle = 30 * np.sin(2 * np.pi * (t % 24 - 6) / 24) + \
                  15 * np.sin(4 * np.pi * (t % 24 - 6) / 24)

    # 周周期（工作日高、周末低）
    weekly_cycle = -10 * np.sin(2 * np.pi * (t % 168) / 168)

    # 趋势（略微上升）
    trend = 0.01 * t

    # 噪声
    noise = np.random.normal(0, 5, hours)

    # 负荷 = 基础 + 日周期 + 周周期 + 趋势 + 噪声
    load = base + daily_cycle + weekly_cycle + trend + noise
    load = np.maximum(load, 30)  # 负荷不为负

    # 创建时间索引
    dates = pd.date_range(start='2025-03-01', periods=hours, freq='h')

    df = pd.DataFrame({'datetime': dates, 'load': load})
    df.set_index('datetime', inplace=True)

    return df

# 生成数据
df = generate_load_data(n_days=60)
print(f"数据范围: {df.index[0]} ~ {df.index[-1]}")
print(f"数据量: {len(df)} 条")
print(f"负荷范围: {df['load'].min():.1f} ~ {df['load'].max():.1f} kW")
print(df.head(24))

def plot_load_overview(df):
    """负荷数据概览可视化"""
    fig, axes = plt.subplots(3, 1, figsize=(14, 10))

    # 1. 全时段负荷曲线
    axes[0].plot(df.index, df['load'], linewidth=0.5, color='#2c3e50')
    axes[0].set_title('负荷曲线（全时段）', fontsize=14)
    axes[0].set_ylabel('负荷 (kW)')
    axes[0].grid(True, alpha=0.3)

    # 2. 某一周的负荷曲线（展示周周期）
    week_start = df.index[0] + pd.Timedelta(days=7)
    week_end = week_start + pd.Timedelta(days=7)
    week_data = df[week_start:week_end]
    axes[1].plot(week_data.index, week_data['load'], linewidth=1, color='#2980b9')
    axes[1].set_title('一周负荷曲线（展示周周期）', fontsize=14)
    axes[1].set_ylabel('负荷 (kW)')
    axes[1].grid(True, alpha=0.3)

    # 3. 某一天的负荷曲线（展示日周期）
    day_start = df.index[0] + pd.Timedelta(days=14)
    day_end = day_start + pd.Timedelta(days=1)
    day_data = df[day_start:day_end]
    axes[2].plot(day_data.index.hour, day_data['load'],
                 marker='o', linewidth=2, color='#e74c3c')
    axes[2].set_title('典型日负荷曲线（展示日周期）', fontsize=14)
    axes[2].set_xlabel('小时')
    axes[2].set_ylabel('负荷 (kW)')
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('load_overview.png', dpi=150, bbox_inches='tight')
    plt.show()

plot_load_overview(df)

def plot_periodicity_analysis(df):
    """周期性分析"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # 日内平均负荷分布
    hourly_avg = df.groupby(df.index.hour)['load'].mean()
    axes[0].bar(hourly_avg.index, hourly_avg.values, color='#3498db', alpha=0.8)
    axes[0].set_title('日内平均负荷分布', fontsize=14)
    axes[0].set_xlabel('小时')
    axes[0].set_ylabel('平均负荷 (kW)')
    axes[0].grid(True, alpha=0.3, axis='y')

    # 周内平均负荷分布
    daily_avg = df.groupby(df.index.dayofweek)['load'].mean()
    day_names = ['周一', '周二', '周三', '周四', '周五', '周六', '周日']
    axes[1].bar(range(7), daily_avg.values, color='#e67e22', alpha=0.8)
    axes[1].set_xticks(range(7))
    axes[1].set_xticklabels(day_names)
    axes[1].set_title('周内平均负荷分布', fontsize=14)
    axes[1].set_ylabel('平均负荷 (kW)')
    axes[1].grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig('periodicity.png', dpi=150, bbox_inches='tight')
    plt.show()

plot_periodicity_analysis(df)

def adf_test(series, name="负荷序列"):
    """ADF平稳性检验"""
    result = adfuller(series.dropna(), autolag='AIC')

    print(f"{'='*50}")
    print(f"ADF检验 - {name}")
    print(f"{'='*50}")
    print(f"ADF统计量:   {result[0]:.4f}")
    print(f"p值:         {result[1]:.4f}")
    print(f"滞后阶数:     {result[2]}")
    print(f"观测值数量:   {result[3]}")
    print(f"临界值:")
    for key, value in result[4].items():
        print(f"  {key}: {value:.4f}")

    if result[1] < 0.05:
        print(f"\n结论: p值={result[1]:.4f} < 0.05 → 序列平稳 ✓")
        return True
    else:
        print(f"\n结论: p值={result[1]:.4f} ≥ 0.05 → 序列非平稳，需要差分 ✗")
        return False

# 1. 原始序列检验
is_stationary = adf_test(df['load'], "原始负荷序列")

# 2. 一阶差分检验
df['load_diff1'] = df['load'].diff(1)
is_stationary_diff1 = adf_test(df['load_diff1'], "一阶差分")

# 3. 如果一阶差分还不平稳，做二阶差分
if not is_stationary_diff1:
    df['load_diff2'] = df['load'].diff(1).diff(1)
    is_stationary_diff2 = adf_test(df['load_diff2'], "二阶差分")

def determine_pq(series, max_lag=40):
    """通过ACF和PACF图确定p和q"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # ACF图 → 确定q（MA阶数）
    plot_acf(series.dropna(), lags=max_lag, ax=axes[0],
             color='#2c3e50', alpha=0.05)
    axes[0].set_title('ACF（自相关函数图）→ 确定q', fontsize=13)
    axes[0].set_xlabel('滞后阶数')
    axes[0].set_ylabel('自相关系数')

    # PACF图 → 确定p（AR阶数）
    plot_pacf(series.dropna(), lags=max_lag, ax=axes[1],
              color='#e74c3c', alpha=0.05, method='ywm')
    axes[1].set_title('PACF（偏自相关函数图）→ 确定p', fontsize=13)
    axes[1].set_xlabel('滞后阶数')
    axes[1].set_ylabel('偏自相关系数')

    plt.tight_layout()
    plt.savefig('acf_pacf.png', dpi=150, bbox_inches='tight')
    plt.show()

    print("""
    读图规则：
    ┌─────────────────────────────────────────────┐
    │ ACF图：                                      │
    │   · q阶后"截尾"（突然落入置信区间）→ MA(q)   │
    │   · q阶后"拖尾"（逐渐衰减）→ 需要更多分析    │
    │                                               │
    │ PACF图：                                      │
    │   · p阶后"截尾" → AR(p)                       │
    │   · p阶后"拖尾" → MA模型                      │
    │                                               │
    │ 两者都拖尾 → ARIMA(p, d, q), p,q>0           │
    └─────────────────────────────────────────────┘
    """)

# 对原始序列和差分序列分别画ACF/PACF
determine_pq(df['load'], max_lag=48)

def auto_select_params(series, p_range=range(0,5),
                       d_range=range(0,3), q_range=range(0,5)):
    """用AIC/BIC自动搜索最优(p,d,q)"""
    best_aic = np.inf
    best_bic = np.inf
    best_params_aic = None
    best_params_bic = None
    results = []

    for p in p_range:
        for d in d_range:
            for q in q_range:
                try:
                    model = ARIMA(series, order=(p, d, q))
                    fitted = model.fit()

                    aic = fitted.aic
                    bic = fitted.bic
                    results.append((p, d, q, aic, bic))

                    if aic < best_aic:
                        best_aic = aic
                        best_params_aic = (p, d, q)

                    if bic < best_bic:
                        best_bic = bic
                        best_params_bic = (p, d, q)

                except:
                    continue

    # 按AIC排序展示Top 10
    results_df = pd.DataFrame(results, columns=['p', 'd', 'q', 'AIC', 'BIC'])
    results_df = results_df.sort_values('AIC').head(10)

    print("Top 10 参数组合（按AIC排序）：")
    print(results_df.to_string(index=False))
    print(f"\n最优参数（AIC）: ARIMA{best_params_aic}, AIC={best_aic:.2f}")
    print(f"最优参数（BIC）: ARIMA{best_params_bic}, BIC={best_bic:.2f}")

    return best_params_aic, best_params_bic

# 自动搜索（注意：这个循环可能需要几分钟）
# 先用较小范围测试
best_aic_params, best_bic_params = auto_select_params(
    df['load'],
    p_range=range(0, 4),
    d_range=[1],      # 已确认一阶差分即可平稳
    q_range=range(0, 4)
)

def train_evaluate_arima(df, order, test_hours=168):
    """
    训练和评估ARIMA模型
    test_hours: 测试集长度（默认168小时=1周）
    """
    # ===== 数据划分（时间顺序） =====
    train = df['load'].iloc[:-test_hours]
    test = df['load'].iloc[-test_hours:]

    print(f"训练集: {train.index[0]} ~ {train.index[-1]} ({len(train)}条)")
    print(f"测试集: {test.index[0]} ~ {test.index[-1]} ({len(test)}条)")
    print(f"模型: ARIMA{order}")

    # ===== 模型训练 =====
    model = ARIMA(train, order=order)
    fitted = model.fit()

    # 打印模型摘要（关键信息）
    print(f"\n模型AIC: {fitted.aic:.2f}")
    print(f"模型BIC: {fitted.bic:.2f}")

    # ===== 残差检验 =====
    residuals = fitted.resid

    # Ljung-Box检验（残差是否为白噪声）
    lb_result = acorr_ljungbox(residuals, lags=[10, 20], return_df=True)
    print(f"\nLjung-Box检验（残差白噪声检验）:")
    print(lb_result)
    print("p值 > 0.05 → 残差为白噪声 → 模型充分提取了信息 ✓")

    # ===== 预测 =====
    forecast_result = fitted.get_forecast(steps=test_hours)
    forecast_mean = forecast_result.predicted_mean
    forecast_ci = forecast_result.conf_int(alpha=0.05)  # 95%置信区间

    # ===== 评价指标 =====
    y_true = test.values
    y_pred = forecast_mean.values

    mae = np.mean(np.abs(y_true - y_pred))
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    r2 = 1 - np.sum((y_true - y_pred)**2) / np.sum((y_true - np.mean(y_true))**2)

    print(f"\n{'='*40}")
    print(f"预测评价结果")
    print(f"{'='*40}")
    print(f"MAE:  {mae:.2f} kW")
    print(f"RMSE: {rmse:.2f} kW")
    print(f"MAPE: {mape:.2f}%")
    print(f"R²:   {r2:.4f}")

    return train, test, forecast_mean, forecast_ci, {'MAE': mae, 'RMSE': rmse, 'MAPE': mape, 'R2': r2}

# 执行训练和评估
train, test, forecast, ci, metrics = train_evaluate_arima(
    df, order=best_aic_params, test_hours=168
)

def plot_forecast_results(train, test, forecast, ci, metrics, order):
    """绘制预测结果可视化"""
    fig, axes = plt.subplots(3, 1, figsize=(16, 14))

    # ========== 图1：全局视图 ==========
    axes[0].plot(train.index[-168:], train.values[-168:],
                 label='训练数据（最后1周）', color='#2c3e50', linewidth=1)
    axes[0].plot(test.index, test.values,
                 label='实际值', color='#27ae60', linewidth=2)
    axes[0].plot(test.index, forecast.values,
                 label='ARIMA预测', color='#e74c3c', linewidth=2, linestyle='--')
    axes[0].fill_between(ci.index, ci.iloc[:, 0], ci.iloc[:, 1],
                         alpha=0.2, color='#e74c3c', label='95%置信区间')
    axes[0].set_title(f'ARIMA{order} 负荷预测结果', fontsize=14)
    axes[0].set_ylabel('负荷 (kW)')
    axes[0].legend(loc='upper left', fontsize=10)
    axes[0].grid(True, alpha=0.3)

    # ========== 图2：预测误差 ==========
    errors = test.values - forecast.values
    axes[1].bar(range(len(errors)), errors, color=['#27ae60' if e >= 0 else '#e74c3c' for e in errors],
                alpha=0.7, width=1.0)
    axes[1].axhline(y=0, color='black', linewidth=0.5)
    axes[1].axhline(y=mae, color='red', linestyle='--', alpha=0.5, label=f'MAE={metrics["MAE"]:.2f}')
    axes[1].axhline(y=-mae, color='red', linestyle='--', alpha=0.5)
    axes[1].set_title('预测误差分布', fontsize=14)
    axes[1].set_ylabel('误差 (kW)')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3, axis='y')

    # ========== 图3：相对误差分布 ==========
    relative_errors = np.abs(errors / test.values) * 100
    axes[2].hist(relative_errors, bins=30, color='#3498db', alpha=0.8, edgecolor='white')
    axes[2].axvline(x=metrics['MAPE'], color='red', linestyle='--',
                    label=f'MAPE={metrics["MAPE"]:.2f}%')
    axes[2].set_title('相对误差（MAPE）分布', fontsize=14)
    axes[2].set_xlabel('相对误差 (%)')
    axes[2].set_ylabel('频次')
    axes[2].legend()
    axes[2].grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig('arima_forecast.png', dpi=150, bbox_inches='tight')
    plt.show()

plot_forecast_results(train, test, forecast, ci, metrics, order=best_aic_params)
