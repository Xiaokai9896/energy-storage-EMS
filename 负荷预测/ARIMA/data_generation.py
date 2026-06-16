import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


def generate_load_data(n_days=60):
    """
    生成模拟电力负荷数据（包含日周期、周周期、趋势和噪声）
    """
    np.random.seed(42)
    hours = n_days * 24
    t = np.arange(hours)

    base = 100
    daily_cycle = 30 * np.sin(2 * np.pi * (t % 24 - 6) / 24) + \
                  15 * np.sin(4 * np.pi * (t % 24 - 6) / 24)
    weekly_cycle = -10 * np.sin(2 * np.pi * (t % 168) / 168)
    trend = 0.01 * t
    noise = np.random.normal(0, 5, hours)

    load = base + daily_cycle + weekly_cycle + trend + noise
    load = np.maximum(load, 30)

    dates = pd.date_range(start='2025-03-01', periods=hours, freq='h')
    df = pd.DataFrame({'datetime': dates, 'load': load})
    df.set_index('datetime', inplace=True)
    return df


def plot_load_overview(df):
    """负荷数据概览可视化：全时段、一周、典型日"""
    fig, axes = plt.subplots(3, 1, figsize=(14, 10))

    # 全时段
    axes[0].plot(df.index, df['load'], linewidth=0.5, color='#2c3e50')
    axes[0].set_title('负荷曲线（全时段）', fontsize=14)
    axes[0].set_ylabel('负荷 (kW)')
    axes[0].grid(True, alpha=0.3)

    # 某一周
    week_start = df.index[0] + pd.Timedelta(days=7)
    week_end = week_start + pd.Timedelta(days=7)
    week_data = df[week_start:week_end]
    axes[1].plot(week_data.index, week_data['load'], linewidth=1, color='#2980b9')
    axes[1].set_title('一周负荷曲线（展示周周期）', fontsize=14)
    axes[1].set_ylabel('负荷 (kW)')
    axes[1].grid(True, alpha=0.3)

    # 某一天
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


def plot_periodicity_analysis(df):
    """周期性分析：日内平均负荷、周内平均负荷"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    hourly_avg = df.groupby(df.index.hour)['load'].mean()
    axes[0].bar(hourly_avg.index, hourly_avg.values, color='#3498db', alpha=0.8)
    axes[0].set_title('日内平均负荷分布', fontsize=14)
    axes[0].set_xlabel('小时')
    axes[0].set_ylabel('平均负荷 (kW)')
    axes[0].grid(True, alpha=0.3, axis='y')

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