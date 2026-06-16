import warnings
warnings.filterwarnings('ignore')

import matplotlib.pyplot as plt
import pandas as pd

# 导入自定义模块
from EMS.负荷预测.ARIMA.data_generation import generate_load_data, plot_load_overview, plot_periodicity_analysis
from EMS.负荷预测.ARIMA.stationarity import adf_test
from EMS.负荷预测.ARIMA.model_selection import determine_pq, auto_select_params
from EMS.负荷预测.ARIMA.model_training import train_evaluate_arima, plot_forecast_results

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

# -------------------- 1. 生成数据 --------------------
df = generate_load_data(n_days=60)
print(f"数据范围: {df.index[0]} ~ {df.index[-1]}")
print(f"数据量: {len(df)} 条")
print(f"负荷范围: {df['load'].min():.1f} ~ {df['load'].max():.1f} kW")
print(df.head(24))

# -------------------- 2. 数据概览可视化 --------------------
plot_load_overview(df)
plot_periodicity_analysis(df)

# -------------------- 3. 平稳性检验 --------------------
print("\n--- 平稳性检验 ---")
is_stationary = adf_test(df['load'], "原始负荷序列")
df['load_diff1'] = df['load'].diff(1)
is_stationary_diff1 = adf_test(df['load_diff1'], "一阶差分")

# 若一阶差分仍不平稳（示例中实际已是平稳，但保留逻辑）
if not is_stationary_diff1:
    df['load_diff2'] = df['load'].diff(1).diff(1)
    is_stationary_diff2 = adf_test(df['load_diff2'], "二阶差分")

# -------------------- 4. 通过ACF/PACF图初定p,q --------------------
print("\n--- ACF/PACF定阶（建议对差分后的平稳序列使用）---")
determine_pq(df['load_diff1'].dropna(), max_lag=48)   # 使用一阶差分后的序列

# -------------------- 5. 自动搜索最优参数 --------------------
print("\n--- 自动搜索最优(p,d,q)（AIC/BIC）---")
# 注意：d已经确定为一阶差分（d=1），缩小搜索范围以节约时间
best_aic_params, best_bic_params = auto_select_params(
    df['load'],
    p_range=range(0, 4),
    d_range=[1],        # 一阶差分即可平稳
    q_range=range(0, 4)
)

# -------------------- 6. 使用最优参数训练并评估 --------------------
print("\n--- 使用AIC最优参数训练模型 ---")
train, test, forecast, ci, metrics = train_evaluate_arima(
    df, order=best_aic_params, test_hours=168
)

# -------------------- 7. 预测结果可视化 --------------------
plot_forecast_results(train, test, forecast, ci, metrics, order=best_aic_params)

print("\n程序执行完毕。")