import numpy as np
from config import epsilon_0, dt, V_max, c1, c2, g,E_max


def sen_energy(omega,p_sen):
    """雷达感知能耗"""
    # omega : 时隙内的雷达连续探测次数

    e_s = omega * dt * p_sen
    return e_s

def com_energy(tau,p_com):
    """通信能耗"""
    # tau : 通信回传时间

    e_t = tau * p_com
    return e_t


def calculate_propulsion_energy(q_2d):
    """计算无人机变加速飞行的推进能耗"""

    T_steps = q_2d.shape[0]
    dim = q_2d.shape[1]  # 动态获取维度，支持 3D 轨迹 (原本硬编码为 2 会报错)

    # 速度向量 v(t) (差分近似)
    v = np.zeros((T_steps, dim))
    v[:-1] = (q_2d[1:] - q_2d[:-1]) / dt
    v[-1] = v[-2]

    v_norm = np.linalg.norm(v, axis=1)
    v_norm = np.clip(v_norm, 1e-3, V_max)

    # 加速度向量 a(t)
    a = np.zeros((T_steps, dim))
    a[:-1] = (v[1:] - v[:-1]) / dt
    a[-1] = a[-2]

    a_norm_sq = np.sum(a ** 2, axis=1)

    # 向心加速度的平方
    a_dot_v = np.sum(a * v, axis=1)
    a_perp_sq = a_norm_sq - (a_dot_v ** 2) / (v_norm ** 2)
    a_perp_sq = np.maximum(a_perp_sq, 0)  # 防止浮点误差出现极小负数

    # 瞬时推进功率 P(t)
    P = c1 * (v_norm ** 3) + (c2 / v_norm) * (1 + a_perp_sq / (g ** 2))

    # 累计总能耗
    e_f = np.sum(P) * dt

    return e_f


def check_total_energy_constraint(e_s, e_c, e_t, e_f):
    """检查无人机在一个飞行周期内的总能耗是否满足机载能量上限约束"""

    # 返回:
    # total_energy (float): 总消耗能量
    # is_feasible (bool): 是否满足约束

    total_energy = np.sum(e_s + e_c + e_t + e_f)
    is_feasible = total_energy <= E_max
    return total_energy, is_feasible