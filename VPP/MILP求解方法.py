"""
VPP聚合调度MILP模型
资源：1个光伏 + 1个储能 + 1个可中断负荷 + 电网交互
目标：24小时用电成本最小化
"""
import pulp
import numpy as np

# ============ 参数定义 ============
T = 24  # 调度周期：24小时
dt = 1  # 时间步长：1小时

# 电价（元/kWh）——分时电价 
price = [
    0.32, 0.32, 0.32, 0.32, 0.32, 0.32,  # 0-5: 谷
    0.65, 0.65,                            # 6-7: 平
    0.95, 0.95, 0.95,                      # 8-10: 峰
    1.20, 1.20,                            # 11-12: 尖峰
    0.65, 0.65,                            # 13-14: 平
    0.65, 0.65, 0.65,                      # 15-17: 平
    0.95, 0.95,                            # 18-19: 峰
    1.20, 1.20,                            # 20-21: 尖峰
    0.65, 0.32                             # 22: 平, 23: 谷
]

# 光伏出力预测（kW）——典型日曲线
P_PV_max = [
    0, 0, 0, 0, 0, 5,
    15, 25, 35, 40, 42, 40,
    38, 35, 30, 25, 15, 8,
    3, 0, 0, 0, 0, 0
]

# 负荷预测（kW）
P_load = [
    30, 25, 22, 20, 20, 22,
    35, 50, 65, 75, 80, 82,
    78, 75, 70, 68, 65, 70,
    80, 85, 80, 70, 55, 35
]

# 储能参数
E_battery = 100    # 储能容量（kWh）
SOC_min = 0.1      # SOC下限（10%）
SOC_max = 0.9      # SOC上限（90%）
P_ch_max = 50      # 最大充电功率（kW）
P_dis_max = 50     # 最大放电功率（kW）
eta_ch = 0.95      # 充电效率
eta_dis = 0.95     # 放电效率
SOC_init = 0.5     # 初始SOC

# 可中断负荷参数
P_IL_nom = 20      # 额定功率（kW）
C_IL = 3.0         # 中断补偿（元/kW）

# ============ 建立模型 ============
model = pulp.LpProblem("VPP_Scheduling", pulp.LpMinimize)

# ============ 决策变量 ============
# 电网购电功率
P_grid = [pulp.LpVariable(f"P_grid_{t}", lowBound=0) for t in range(T)]

# 储能充放电功率
P_ch = [pulp.LpVariable(f"P_ch_{t}", lowBound=0, upBound=P_ch_max) for t in range(T)]
P_dis = [pulp.LpVariable(f"P_dis_{t}", lowBound=0, upBound=P_dis_max) for t in range(T)]

# 储能SOC
SOC = [pulp.LpVariable(f"SOC_{t}", lowBound=SOC_min, upBound=SOC_max) for t in range(T)]

# 可中断负荷（1=正常供电，0=中断）
u_IL = [pulp.LpVariable(f"u_IL_{t}", cat='Binary') for t in range(T)]

# 光伏自用功率
P_PV_self = [pulp.LpVariable(f"P_PV_self_{t}", lowBound=0, upBound=P_PV_max[t]) for t in range(T)]

# ============ 目标函数 ============
# 最小化：购电成本 - 光伏自用节省 + 中断补偿
model += pulp.lpSum([
    price[t] * P_grid[t]
    - price[t] * P_PV_self[t]       # 光伏自用=少从电网买，等效收益
    + C_IL * P_IL_nom * (1 - u_IL[t])  # 中断补偿成本
    for t in range(T)
])

# ============ 约束条件 ============

for t in range(T):
    # 1. 功率平衡
    model += (
        P_grid[t] + P_PV_self[t] + P_dis[t]
        == P_load[t] - P_IL_nom * u_IL[t] + P_ch[t],
        f"PowerBalance_{t}"
    )

    # 2. 光伏出力不超过预测值
    model += (
        P_PV_self[t] <= P_PV_max[t],
        f"PVLimit_{t}"
    )

    # 3. 储能SOC动态
    if t == 0:
        model += (
            SOC[t] == SOC_init + (P_ch[t] * eta_ch - P_dis[t] / eta_dis) * dt / E_battery,
            f"SOCDynamic_{t}"
        )
    else:
        model += (
            SOC[t] == SOC[t-1] + (P_ch[t] * eta_ch - P_dis[t] / eta_dis) * dt / E_battery,
            f"SOCDynamic_{t}"
        )

# 4. 储能一天结束时SOC恢复到初始值（可选）
model += (SOC[T-1] >= SOC_init, "SOC_Restore")

# ============ 求解 ============
model.solve(pulp.PULP_CBC_CMD(msg=0))

# ============ 输出结果 ============
print(f"最优用电成本：{pulp.value(model.objective):.2f} 元")
print(f"{'时段':>4} {'电价':>6} {'光伏(kW)':>10} {'负荷(kW)':>10} "
      f"{'储能充':>8} {'储能放':>8} {'SOC':>6} {'电网购':>8} {'可中断':>8}")
print("-" * 80)
for t in range(T):
    print(f"{t:>4} {price[t]:>6.2f} {P_PV_max[t]:>10.1f} {P_load[t]:>10.1f} "
          f"{pulp.value(P_ch[t]):>8.1f} {pulp.value(P_dis[t]):>8.1f} "
          f"{pulp.value(SOC[t]):>6.3f} {pulp.value(P_grid[t]):>8.1f} "
          f"{u_IL[t].varValue:>8.0f}")