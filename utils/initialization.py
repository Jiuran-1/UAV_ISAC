import numpy as np
import config

# 固定随机数种子方便复现实验
np.random.seed(42)


def init_uav(T=None, H=None):
    """初始轨迹：沿对角线飞行"""
    T = T if T is not None else config.T
    H = H if H is not None else config.H
    q = np.zeros((T, 3))
    for t in range(T):
        q[t] = [t * 2, t * 2, H]
    return q


def init_targets(M=None, AREA=None):
    """随机生成 M 个感知目标"""
    M = M if M is not None else config.M
    AREA = AREA if AREA is not None else config.AREA
    targets = np.random.rand(M, 2) * AREA
    return targets
