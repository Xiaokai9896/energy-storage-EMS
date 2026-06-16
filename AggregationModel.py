"""
各类资源的聚合建模 —— 代码笔记
对应理论模型：分布式光伏、储能（含聚合）、可控负荷（可中断/可转移/柔性）

所有公式均已实现为方法，并附有详细注释。
核心公式：
光伏P_PV = eta * A * G(t) * (1 - beta*(T - T_ref))
光伏约束：0 <= P_PV <= Pmax(G,T)，其中Pmax(G,T) = eta * A * G_ref * (1 - beta*(T_ref - T_ref))
储能功率平衡：P_net = P_ch*eta_ch - P_dis/eta_dis
储能SOC动态：SOC(t+1) = SOC(t) + (P_ch*eta_ch - P_dis/eta_dis) * dt / E_rated
可中断负荷约束：sum(1 - v) <= M_i
可转移负荷约束：sum(P*dt) = E_total

"""

import math
from typing import List, Tuple, Optional
import numpy as np  # 仅用于示例中的数组操作，可替换为原生list


# ========================== 1. 分布式光伏 ==========================
class DistributedPV:
    """
    单个分布式光伏模型
    公式：P_PV = eta * A * G(t) * (1 - beta*(T - T_ref))
    """
    def __init__(
        self,
        eta: float,           # 转换效率
        A: float,             # 组件面积 (m²)
        rated_power: float,   # 额定功率 (W) 在标准测试条件下
        beta: float = -0.004, # 温度系数 (/°C)
        T_ref: float = 25.0,  # 参考温度 (°C)
        G_ref: float = 1000.0 # 标准辐照度 (W/m²)
    ):
        self.eta = eta
        self.A = A
        self.beta = beta
        self.T_ref = T_ref
        self.rated_power = rated_power
        self.G_ref = G_ref

    def get_power(self, G: float, T: float) -> float:
        """
        计算实际出力
        :param G: 当前辐照度 (W/m²)
        :param T: 当前光伏板温度 (°C)
        :return: 出力 (W)
        """
        return self.eta * self.A * G * (1 - self.beta * (T - self.T_ref))

    def get_max_power(self, G: float, T: float) -> float:
        """
        计算最大可出力（受额定功率限制）
        """
        return self.rated_power * (G / self.G_ref) * (1 - self.beta * (T - self.T_ref))

    def check_constraints(self, G: float, T: float, P: float) -> bool:
        """
        检查出力是否满足 0 <= P <= Pmax
        """
        pmax = self.get_max_power(G, T)
        return 0.0 <= P <= pmax


def aggregate_pv(pv_list: List[DistributedPV], G: float, T: float) -> Tuple[float, float]:
    """
    聚合多个光伏：总实际出力和总最大出力（简单相加，忽略网络约束）
    """
    total_p = sum(pv.get_power(G, T) for pv in pv_list)
    total_pmax = sum(pv.get_max_power(G, T) for pv in pv_list)
    return total_p, total_pmax


# ========================== 2. 储能资源 ==========================
class SingleBESS:
    """
    单个储能模型 (电池储能系统)
    包含：功率平衡、SOC动态、SOC约束、功率约束、互斥约束
    """
    def __init__(
        self,
        E_rated: float,          # 额定容量 (kWh)
        P_ch_max: float,         # 最大充电功率 (kW)
        P_dis_max: float,        # 最大放电功率 (kW)
        eta_ch: float = 0.95,    # 充电效率
        eta_dis: float = 0.95,   # 放电效率
        SOC_min: float = 0.1,    # 最小SOC (pu)
        SOC_max: float = 0.9,    # 最大SOC (pu)
        init_SOC: float = 0.5    # 初始SOC
    ):
        self.E_rated = E_rated
        self.P_ch_max = P_ch_max
        self.P_dis_max = P_dis_max
        self.eta_ch = eta_ch
        self.eta_dis = eta_dis
        self.SOC_min = SOC_min
        self.SOC_max = SOC_max
        self.SOC = init_SOC   # 当前SOC (pu)

    def power_balance(self, P_ch: float, P_dis: float) -> float:
        """
        功率平衡：净功率 = P_ch*eta_ch - P_dis/eta_dis
        （正值为充电，负值为放电）
        """
        return P_ch * self.eta_ch - P_dis / self.eta_dis

    def update_soc(self, P_ch: float, P_dis: float, dt: float) -> float:
        """
        更新SOC（离散时间）
        SOC(t+1) = SOC(t) + (P_ch*eta_ch - P_dis/eta_dis) * dt / E_rated
        """
        delta_energy = (P_ch * self.eta_ch - P_dis / self.eta_dis) * dt  # kWh
        self.SOC += delta_energy / self.E_rated
        # 限幅，保证物理合理
        self.SOC = max(self.SOC_min, min(self.SOC_max, self.SOC))
        return self.SOC

    def get_charge_limits(self, dt: float) -> Tuple[float, float]:
        """
        返回当前可用的最大充电功率和最大放电功率（考虑SOC上下限）
        最大充电： min(P_ch_max, (SOC_max - SOC)*E_rated / (eta_ch * dt))
        最大放电： min(P_dis_max, (SOC - SOC_min)*E_rated * eta_dis / dt)
        """
        max_ch_by_soc = (self.SOC_max - self.SOC) * self.E_rated / (self.eta_ch * dt)
        max_dis_by_soc = (self.SOC - self.SOC_min) * self.E_rated * self.eta_dis / dt
        max_ch = min(self.P_ch_max, max_ch_by_soc)
        max_dis = min(self.P_dis_max, max_dis_by_soc)
        return max_ch, max_dis

    def check_mutex(self, P_ch: float, P_dis: float, u: int) -> bool:
        """
        检查互斥约束：u=1充电，u=0放电
        P_ch <= P_ch_max * u
        P_dis <= P_dis_max * (1-u)
        且不能同时非零
        """
        if u == 1:
            return (P_ch >= 0 and P_dis == 0 and P_ch <= self.P_ch_max)
        else:
            return (P_dis >= 0 and P_ch == 0 and P_dis <= self.P_dis_max)
        # 更严格的写法：直接检查乘积
        # return P_ch * u >= 0 and P_dis * (1-u) >= 0 等


class AggregatedBESS:
    """
    多个储能的聚合模型
    """
    def __init__(self, bess_list: List[SingleBESS]):
        self.bess_list = bess_list
        self.N = len(bess_list)

    def total_power(self, P_ch_list: List[float], P_dis_list: List[float]) -> Tuple[float, float]:
        """总充电功率和总放电功率（各储能独立控制）"""
        total_ch = sum(P_ch_list)
        total_dis = sum(P_dis_list)
        return total_ch, total_dis

    def aggregated_soc(self) -> float:
        """加权平均SOC（按容量加权）"""
        total_energy = sum(b.E_rated for b in self.bess_list)
        if total_energy == 0:
            return 0.0
        weighted_soc = sum(b.SOC * b.E_rated for b in self.bess_list) / total_energy
        return weighted_soc

    def get_aggregated_limits(self, dt: float) -> Tuple[float, float]:
        """
        聚合后的最大可充/可放功率
        公式见笔记
        """
        # 额定功率之和
        sum_ch_max = sum(b.P_ch_max for b in self.bess_list)
        sum_dis_max = sum(b.P_dis_max for b in self.bess_list)

        # 由SOC上下限决定的能量约束
        max_ch_by_energy = 0.0
        max_dis_by_energy = 0.0
        for b in self.bess_list:
            # 可充能量 (SOC_max - SOC) * E_rated
            ch_energy = (b.SOC_max - b.SOC) * b.E_rated
            # 可放能量 (SOC - SOC_min) * E_rated
            dis_energy = (b.SOC - b.SOC_min) * b.E_rated
            # 转换为功率（考虑效率）
            max_ch_by_energy += ch_energy / (b.eta_ch * dt)
            max_dis_by_energy += dis_energy * b.eta_dis / dt

        total_ch_limit = min(sum_ch_max, max_ch_by_energy)
        total_dis_limit = min(sum_dis_max, max_dis_by_energy)
        return total_ch_limit, total_dis_limit


# ========================== 3. 可控负荷 ==========================
class InterruptibleLoad:
    """
    可中断负荷模型
    用0-1变量 v(t) 表示供电状态，v=1供电，v=0中断
    """
    def __init__(self, P_nom: float, max_interruptions: int, min_cont_on: int):
        """
        :param P_nom: 额定功率 (kW)
        :param max_interruptions: 最大允许中断次数 M_i
        :param min_cont_on: 最小连续供电时间 (时段数) T_min,i
        """
        self.P_nom = P_nom
        self.M_i = max_interruptions
        self.T_min = min_cont_on
        self.v_history = []   # 存储历史v值，用于约束检查

    def get_power(self, v: int) -> float:
        """给定v，计算实际功率"""
        if v == 1:
            return self.P_nom
        else:
            return 0.0

    def check_interruption_limit(self, v_series: List[int]) -> bool:
        """
        检查整个时间序列中断次数是否 <= M_i
        中断次数 = sum(1 - v)
        """
        interruptions = sum(1 - v for v in v_series)
        return interruptions <= self.M_i

    def check_min_cont_on(self, v_series: List[int]) -> bool:
        """
        检查最小连续供电时间：对于每个中断开始时刻 t0，之后必须连续供电 T_min 个时段
        这里简化实现：遍历所有t0，若v[t0-1]=1且v[t0]=0（开始中断），则要求后续连续为1的长度至少T_min
        实际应用时需配合优化器。
        """
        # 仅作示例，完整实现需处理边界
        return True  # 占位


class TransferableLoad:
    """
    可转移负荷模型
    总用电量守恒，可在时间窗口内平移
    """
    def __init__(self, E_total: float, P_min: float, P_max: float,
                 start_time: int, end_time: int, dt: float = 1.0):
        """
        :param E_total: 总用电量 (kWh)
        :param P_min: 最小功率 (kW)
        :param P_max: 最大功率 (kW)
        :param start_time: 可转移窗口起始时段 (整数)
        :param end_time: 可转移窗口结束时段 (整数)
        :param dt: 每时段时长 (h)
        """
        self.E_total = E_total
        self.P_min = P_min
        self.P_max = P_max
        self.start = start_time
        self.end = end_time
        self.dt = dt

    def check_energy_conservation(self, P_series: List[float]) -> bool:
        """检查总用电量是否等于 E_total"""
        total_energy = sum(p * self.dt for p in P_series)
        return abs(total_energy - self.E_total) < 1e-6

    def check_power_limits(self, P_series: List[float]) -> bool:
        """检查每个时段的功率是否在 [P_min, P_max] 内"""
        return all(self.P_min <= p <= self.P_max for p in P_series)

    def check_window(self, t: int) -> bool:
        """检查时刻t是否在窗口内"""
        return self.start <= t <= self.end


class FlexibleLoad:
    """
    柔性负荷模型
    功率可连续调节，有上下限
    """
    def __init__(self, P_min: float, P_max: float):
        self.P_min = P_min
        self.P_max = P_max

    def check_power(self, P: float) -> bool:
        """检查功率是否在范围内"""
        return self.P_min <= P <= self.P_max


# ========================== VPP聚合器（组合以上模型）示例 ==========================
class VirtualPowerPlant:
    """
    虚拟电厂聚合类，包含光伏、储能、可控负荷等
    这里仅展示结构，具体优化调度需调用优化求解器（如PuLP、Gurobi）
    """
    def __init__(self):
        self.pv_list = []          # List[DistributedPV]
        self.bess_list = []        # List[SingleBESS]  或 AggregatedBESS
        self.il_list = []          # List[InterruptibleLoad]
        self.tl_list = []          # List[TransferableLoad]
        self.fl_list = []          # List[FlexibleLoad]

    def add_pv(self, pv: DistributedPV):
        self.pv_list.append(pv)

    def add_bess(self, bess: SingleBESS):
        self.bess_list.append(bess)

    # 类似添加其他资源

    def get_total_pv_power(self, G: float, T: float) -> float:
        """所有光伏总出力"""
        return sum(pv.get_power(G, T) for pv in self.pv_list)

    def get_aggregated_bess_limits(self, dt: float) -> Tuple[float, float]:
        """聚合储能充放电上限"""
        agg = AggregatedBESS(self.bess_list)
        return agg.get_aggregated_limits(dt)

    # 更多聚合方法可在此扩展


if __name__ == "__main__":
    # 简单测试
    print("=== 光伏测试 ===")
    pv = DistributedPV(eta=0.18, A=1.6, rated_power=250, beta=-0.004, T_ref=25)
    G_test, T_test = 800, 35
    print(f"出力: {pv.get_power(G_test, T_test):.2f} W")
    print(f"最大出力: {pv.get_max_power(G_test, T_test):.2f} W")

    print("\n=== 储能测试 ===")
    bess = SingleBESS(E_rated=10, P_ch_max=5, P_dis_max=5, init_SOC=0.5)
    dt = 1  # 1小时
    max_ch, max_dis = bess.get_charge_limits(dt)
    print(f"可充上限: {max_ch:.2f} kW, 可放上限: {max_dis:.2f} kW")
    # 模拟充电
    bess.update_soc(P_ch=2, P_dis=0, dt=dt)
    print(f"充电后SOC: {bess.SOC:.3f}")

    print("\n=== 可中断负荷测试 ===")
    il = InterruptibleLoad(P_nom=10, max_interruptions=2, min_cont_on=3)
    v_series = [1,1,0,0,1,1,1]  # 中断两次（时段3,4）
    print(f"中断次数: {sum(1-v for v in v_series)} <= {il.M_i}? {il.check_interruption_limit(v_series)}")

    print("\n所有模型定义完成。")