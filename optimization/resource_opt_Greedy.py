import numpy as np
from config import T, M, P_max, noise
from models.channel_model import channel_gain, dc_channel_gain

def optimize_resources(q, targets, weight_aoi=500.0):
    """子问题 1：固定轨迹，优化资源分配 (启发式 + 闭式解)。
       weight_aoi 参数保留用于接口统一，贪心方法不直接使用该参数。"""
    h_s = channel_gain(q, targets)
    h_dc = dc_channel_gain(q)

    # 找寻最佳感知目标，分配感知功率
    # 贪心算法，每一个时隙挑选无线信道条件最好的目标
    p_s = np.zeros((T, M))
    best_targets = np.argmax(h_s, axis=1)
    for t in range(T):
        p_s[t, best_targets[t]] = P_max

    # 通信功率始终为最大
    p_c = np.ones(T) * P_max

    # 启发式优化 alpha (平衡感知与通信速率)
    r_s_max = np.log2(1 + h_s[np.arange(T), best_targets] * P_max / noise)
    r_c_max = np.log2(1 + h_dc * P_max / noise)

    alpha = r_c_max / (r_s_max + r_c_max + 1e-9)
    alpha = np.clip(alpha, 0, 1)

    return p_s, p_c, alpha