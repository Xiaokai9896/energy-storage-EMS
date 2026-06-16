import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.stats.diagnostic import acorr_ljungbox


def train_evaluate_arima(df, order, test_hours=168):
    """
    训练和评估ARIMA模型
    参数:
        df: 包含'load'列的DataFrame，时间索引
        order: (p,d,q) 元组
        test_hours: 测试集长度（小时）
    返回:
        train, test, forecast_mean, forecast_ci, metrics_dict
    """
    train = df['load'].iloc[:-test_hours]
    test = df['load'].iloc[-test_hours:]

    print(f"训练集: {train.index[0]} ~ {train.index[-1]} ({len(train)}条)")
    print(f"测试集: {test.index[0]} ~ {test.index[-1]} ({len(test)}条)")
    print(f"模型: ARIMA{order}")

    model = ARIMA(train, order=order)
    fitted = model.fit()

    print(f"\n模型AIC: {fitted.aic:.2f}")
    print(f"模型BIC: {fitted.bic:.2f}")

    # 残差检验
    residuals = fitted.resid
    lb_result = acorr_ljungbox(residuals, lags=[10, 20], return_df=True)
    print(f"\nLjung-Box检验（残差白噪声检验）:")
    print(lb_result)
    print("p值 > 0.05 → 残差为白噪声 → 模型充分提取了信息 ✓")

    # 预测
    forecast_result = fitted.get_forecast(steps=test_hours)
    forecast_mean = forecast_result.predicted_mean
    forecast_ci = forecast_result.conf_int(alpha=0.05)

    # 评价指标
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

    metrics = {'MAE': mae, 'RMSE': rmse, 'MAPE': mape, 'R2': r2}
    return train, test, forecast_mean, forecast_ci, metrics


def plot_forecast_results(train, test, forecast, ci, metrics, order):
    """绘制预测结果可视化：全局视图、误差分布、相对误差分布"""
    fig, axes = plt.subplots(3, 1, figsize=(16, 14))

    # 图1：预测对比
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

    # 图2：预测误差
    errors = test.values - forecast.values
    axes[1].bar(range(len(errors)), errors,
                color=['#27ae60' if e >= 0 else '#e74c3c' for e in errors],
                alpha=0.7, width=1.0)
    axes[1].axhline(y=0, color='black', linewidth=0.5)
    axes[1].axhline(y=metrics['MAE'], color='red', linestyle='--',
                    alpha=0.5, label=f'MAE={metrics["MAE"]:.2f}')
    axes[1].axhline(y=-metrics['MAE'], color='red', linestyle='--', alpha=0.5)
    axes[1].set_title('预测误差分布', fontsize=14)
    axes[1].set_ylabel('误差 (kW)')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3, axis='y')

    # 图3：相对误差分布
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