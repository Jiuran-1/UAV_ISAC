import numpy as np

"""系统模型参数"""
M = 5               # 感知目标数量
T = 100             # 总时隙数
dt = 1              # 时隙长度 (s)
AREA = 400          # 区域边长 (m)
DC_POS = [AREA/2, AREA/2]  # 数据中心位于区域正中心
H = 300             # UAV固定高度 (m)

"""信道参数"""
fc = 3.5e9          # 载波频率 (Hz)
B = 50e6            # 系统带宽 (Hz)
c = 3e8             # 光速 (m/s)
# 天线增益
Gt_dB = 17.0        # UAV 发射天线增益 (dB)
Gr_dB = 17.0        # UAV 接收天线增益 (dB)
Gc_dB = 0.0         # 数据中心通信接收天线增益 (dBi)
G_t = 10 ** (Gt_dB / 10)
G_r = 10 ** (Gr_dB / 10)
G_c = 10 ** (Gc_dB / 10)
# 噪声
N0_dBm = -160.0     # 噪声功率谱密度 (dBm/Hz)
N0_W_Hz = (10 ** (N0_dBm / 10)) * 1e-3
noise = N0_W_Hz * B # 接收机总噪声功率 (W)
# 环境参数 (典型城市环境)
a_env = 9.61
b_env = 0.16
eta_los = 1.0       # LoS 链路额外衰减 (dB)
eta_nlos = 20.0     # NLoS 链路额外衰减 (dB)

"""物理约束"""
V_max = 20          # 最大飞行速度 (m/s)
c1 = 9.26e-4        # 寄生阻力系数
c2 = 2250           # 诱导阻力系数
g = 9.8             # 重力加速度 (m/s²)
P_max = 0.5         # 最大发射功率 (W)
E_max = 12000       # 无人机电池能量上限 (J)

"""感知与检测参数（预留，用于后续雷达检测模型扩展）"""
sigma = 10          # RCS 雷达散射截面积 (m²)
mu = 0.005          # 路径损耗指数修正因子
Gamma_min_dB = 20.0 # 最小可探测信噪比阈值 (dB)
Gamma_min = 10 ** (Gamma_min_dB / 10)
P_min_succ = 0.99   # 最小成功探测概率

"""雷达与计算参数（预留）"""
epsilon_0 = 0.02    # 单次雷达探测感知时间 (s)
C_j = 1000          # 处理 1 bit 数据所需 CPU 周期数
f_max = 2e9         # UAV CPU 最大运行频率 (Hz)

# 预留：扩展约束参数
V_min = 5           # 最小飞行速度 (m/s)
a_max = 5           # 最大加速度 (m/s²)
P_com_avg = 1.0     # 平均通信传输功率 (W)
P_rad_avg = 10.0    # 平均雷达感知功率 (W)

"""优化参数"""
THRESHOLD_AOI = 210.0   # AoI 更新判定数据量阈值 (bits)

"""优化方法选择"""
# 资源分配方法: "ML" (机器学习) / "EM" (期望最大化) / "Greedy" (贪心)
RESOURCE_METHOD = "ML"
# 轨迹优化方法: "DE" (差分进化) / "SCA" (连续凸近似) / "SLSQP" (序列二次规划)
TRAJECTORY_METHOD = "DE"
