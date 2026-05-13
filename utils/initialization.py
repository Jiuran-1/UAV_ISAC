import numpy as np
from config import *

# 固定随机数种子方便复现实验
np.random.seed(42)

def init_uav():
    """初始轨迹：沿对角线飞行"""
    q = np.zeros((T, 3))
    for t in range(T):
        q[t] = [t * 2, t * 2, H]
    return q
    # 返回q: (T, 3) 的UAV轨迹矩阵

def init_targets():
    """随机生成 M 个感知目标"""
    targets = np.random.rand(M, 2) * AREA
    return targets
    # 返回targets: (M, 2) 的目标位置矩阵