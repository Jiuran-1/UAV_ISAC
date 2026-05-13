import numpy as np

"""模型参数"""
M = 5   # 感知目标数量
T = 100  # 总时隙
dt = 1  # 时隙长度
AREA = 400
DC_POS = [AREA/2, AREA/2]  # 将数据中心放置在区域正中心
H = 300 # UAV高度（固定）

"""信道参数"""
fc = 3.5e9         # 载波频率 (Hz)
B = 50e6           # 系统带宽 (Hz)
sigma = 10         # RCS (雷达散射截面积, m²) - 预留
c = 3e8            # 光速 (m/s)
mu = 0.005         # 路径损耗指数修正 - 预留
# 天线增益
Gt_dB = 17.0            # UAV 发射天线增益 (dB)
Gr_dB = 17.0            # UAV 接收天线增益 (dB)
Gc_dB = 0.0             # 数据中心通信接收天线增益 (dBi)
G_t = 10 ** (Gt_dB / 10)
G_r = 10 ** (Gr_dB / 10)
G_c = 10 ** (Gc_dB / 10)
# 噪声功率谱密度
N0_dBm = -160.0
N0_W_Hz = (10 ** (N0_dBm / 10)) * 1e-3
noise = N0_W_Hz * B     # 接收机总噪声功率

"""物理约束"""
V_max = 20
V_min = 5
a_max = 5
E_U = 12000
c1 = 9.26e-4      # 寄生阻力相关系数
c2 = 2250         # 诱导阻力相关系数
g = 9.8

# 速度与功率限制

P_max = 0.5   #最大发射功率
P_com_avg = 1.0         # 平均通信传输功率 (W)
P_rad_avg = 10.0        # 平均雷达感知功率 (W)


# 无人机电池能量上限
E_max = 12000

# 信噪比与概率阈值
Gamma_min_dB = 20.0     # 最小可探测信噪比阈值 (dB) [cite: 562]
Gamma_min = 10 ** (Gamma_min_dB / 10) # 转换为线性值
P_min_succ = 0.99       # 最小成功探测概率 (\mathcal{P}_{min}) [cite: 562]

# 以下参数在文中提及了符号，但未在 Table I 中给出具体数字，需设置合理的默认值：
epsilon_0 = 0.02        # 单次雷达探测的感知时间 (\epsilon_0, s) (假设为较短的脉冲时间)
C_j = 1000              # 处理 1 bit 数据所需的 CPU 周期数 (假设值) [cite: 170]
f_max = 2e9             # UAV CPU 的最大运行频率 (Hz, 例如 2 GHz) [cite: 168]


# 环境参数 (以典型的 Urban 城市环境为例)
a_env = 9.61        # 对应公式中的 a
b_env = 0.16        # 对应公式中的 b

# 额外衰减因子 (dB)
eta_los = 1.0       # LoS 链路额外衰减
eta_nlos = 20.0     # NLoS 链路额外衰减

THRESHOLD_AOI = 210.0

"""优化方法选择"""
# 资源分配方法: "ML" (机器学习) / "EM" (期望最大化) / "Greedy" (贪心)
RESOURCE_METHOD = "ML"
# 轨迹优化方法: "DE" (差分进化) / "SCA" (连续凸近似) / "SLSQP" (序列二次规划)
TRAJECTORY_METHOD = "DE"