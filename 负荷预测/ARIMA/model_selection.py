import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.arima.model import ARIMA


def determine_pq(series, max_lag=40):
    """
    通过ACF和PACF图确定ARIMA的p和q
    注意：应对平稳序列（如差分后）使用
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    plot_acf(series.dropna(), lags=max_lag, ax=axes[0],
             color='#2c3e50', alpha=0.05)
    axes[0].set_title('ACF（自相关函数图）→ 确定q', fontsize=13)
    axes[0].set_xlabel('滞后阶数')
    axes[0].set_ylabel('自相关系数')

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


def auto_select_params(series, p_range=range(0, 5),
                       d_range=range(0, 3), q_range=range(0, 5)):
    """
    使用AIC/BIC自动搜索最优(p,d,q)参数组合
    返回: (best_params_aic, best_params_bic)
    """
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

    results_df = pd.DataFrame(results, columns=['p', 'd', 'q', 'AIC', 'BIC'])
    results_df = results_df.sort_values('AIC').head(10)

    print("Top 10 参数组合（按AIC排序）：")
    print(results_df.to_string(index=False))
    print(f"\n最优参数（AIC）: ARIMA{best_params_aic}, AIC={best_aic:.2f}")
    print(f"最优参数（BIC）: ARIMA{best_params_bic}, BIC={best_bic:.2f}")

    return best_params_aic, best_params_bic