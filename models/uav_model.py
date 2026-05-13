import numpy as np
from config import  V_max, dt, H, c1, c2, g


def get_3d_trajectory(q_2d):
    """将 2D 坐标 (X, Y) 转换为包含固定高度 H 的 3D 坐标 (X, Y, Z)"""
    T_steps = q_2d.shape[0]
    q_3d = np.zeros((T_steps, 3))
    q_3d[:, :2] = q_2d
    q_3d[:, 2] = H
    return q_3d
    # 返回: (T, 3) 的三维轨迹矩阵


def compute_propulsion_energy(q_2d):
    """计算无人机的推进总能耗"""

    T_steps = q_2d.shape[0]

    # 速度向量 v(t) (差分近似)
    v = np.zeros((T_steps, 2))
    v[:-1] = (q_2d[1:] - q_2d[:-1]) / dt
    v[-1] = v[-2]  # 最后一个时刻速度用前一个时刻补齐

    v_norm = np.linalg.norm(v, axis=1)
    v_norm = np.clip(v_norm,1e-3,V_max)

    # 加速度向量 a(t)
    a = np.zeros((T_steps, 2))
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
    total_propulsion = np.sum(P) * dt
    return total_propulsion


def compute_total_energy(q_2d, p_s, p_c, alpha):
    """
    计算无人机系统的总能耗（飞行推进 + 通感传输 + 基础电路）
    q_2d: 无人机二维轨迹矩阵 (T, 2)
    p_s: 感知发射功率矩阵 (T, M)
    p_c: 通信发射功率数组 (T,)
    alpha: 感知时间分配比例数组 (T,)
    """
    propulsion_energy = compute_propulsion_energy(q_2d)

    # 将 p_s (T, M) 按行求和，得到每个时隙分配出的总感知功率
    p_s_sum = np.sum(p_s, axis=1)
    # 计算当前轨迹与资源分配下的传输耗能
    tx_energy = np.sum(alpha * p_s_sum + (1 - alpha) * p_c) * dt

    return propulsion_energy + tx_energy