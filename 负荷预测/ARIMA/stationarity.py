from statsmodels.tsa.stattools import adfuller


def adf_test(series, name="负荷序列"):
    """
    ADF平稳性检验
    返回: 是否平稳 (bool)
    """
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
