import numpy as np
from config import *


def channel_gain(q, targets):
    """基于概率 LoS 的空地(A2G)信道模型，计算无人机与目标之间的信道增益"""
    # q: (T, 3) UAV 轨迹矩阵
    # targets: (M, 2) 目标位置矩阵
    # 返回: h (T, M) 线性信道功率增益

    # 水平距离 r 和 三维距离 d
    diff = q[:, np.newaxis, :2] - targets[np.newaxis, :, :]
    r_sq = np.sum(diff ** 2, axis=-1)
    r = np.sqrt(r_sq)  # (T, M) 的水平距离矩阵
    d = np.sqrt(r_sq + H ** 2)  # (T, M) 的三维距离矩阵

    # 仰角 theta (转换为角度制 degree)
    # 使用 arctan2 避免除以零的错误，当 r=0 时，仰角为 90 度
    theta = np.degrees(np.arctan2(H, r))

    # LoS 概率 P_LoS
    p_los = 1 / (1 + a_env * np.exp(-b_env * (theta - a_env)))

    # 自由空间路径损耗 PL_FS (dB)
    pl_fs = 20 * np.log10(d) + 20 * np.log10(4 * np.pi * fc / c)

    # 平均路径损耗 PL_avg (dB)
    pl_db = p_los * (pl_fs + eta_los) + (1 - p_los) * (pl_fs + eta_nlos)

    # 将 dB 转换为线性的信道功率增益 h
    h = 10 ** (-pl_db / 10)

    return h


def dc_channel_gain(q):
    """基于概率 LoS 的空地(A2G)信道模型，计算无人机与数据中心之间的信道增益"""
    #返回: h_dc (T,) 线性信道功率增益

    # 水平距离 r 和 三维距离 d
    r_sq = (q[:, 0] - DC_POS[0]) ** 2 + (q[:, 1] - DC_POS[1]) ** 2
    r = np.sqrt(r_sq)
    d = np.sqrt(r_sq + H ** 2)

    # 仰角 theta
    theta = np.degrees(np.arctan2(H, r))

    # LoS 概率 P_LoS
    p_los = 1 / (1 + a_env * np.exp(-b_env * (theta - a_env)))

    # 自由空间路径损耗 (dB)
    pl_fs = 20 * np.log10(d) + 20 * np.log10(4 * np.pi * fc / c)

    # 平均路径损耗 (dB)
    pl_db = p_los * (pl_fs + eta_los) + (1 - p_los) * (pl_fs + eta_nlos)

    # 转换为线性增益
    h_dc = 10 ** (-pl_db / 10)

    return h_dc