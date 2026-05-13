import numpy as np
from config import T, M, P_max, noise
from models.channel_model import channel_gain, dc_channel_gain


def optimize_resources(q, targets, weight_aoi=500.0, max_iters=50, tol=1e-4):
    """子问题 1：固定轨迹，使用 EM 算法优化资源分配。
       weight_aoi 参数保留用于接口统一，EM 方法不直接使用该参数。"""
    h_s = channel_gain(q, targets)  # 形状: (T, M)
    h_dc = dc_channel_gain(q)  # 形状: (T,)

    # 初始化参数 (与贪心算法不同，初始时均匀分配)
    p_s = np.ones((T, M)) * (P_max / M)  # 初始感知功率均匀分配给所有目标
    p_c = np.ones(T) * P_max  # 通信功率初始为最大
    alpha = np.ones(T) * 0.5  # 初始分配比例

    # EM 超参数：温度系数 beta。
    # beta 越大，越接近原先的贪心；beta 越小，分配越均匀。
    beta = 5.0

    # 开始EM算法迭代循环
    for iteration in range(max_iters):
        # 记录上一轮的值，用于后续判断是否收敛
        p_s_old = p_s.copy()
        alpha_old = alpha.copy()

        # E 步 ：在当前功率分配下，猜想无人机服务各个目标的概率
        # 假设隐变量 Z_{t,m} 表示时隙 t 是否分配给目标 m
        # 计算在当前功率和信道下，各目标的感知效用
        sensing_utility = np.log2(1 + h_s * p_s / noise)
        # 使用 Softmax 函数计算隐变量的期望值 gamma (即软分配概率)
        # 减去最大值是为了防止指数运算溢出 (数值稳定性)
        utility_max = np.max(sensing_utility, axis=1, keepdims=True)
        # 计算指数权重
        exp_utility = np.exp(beta * (sensing_utility - utility_max))
        # Softmax归一化，得到隐变量的期望值
        gamma = exp_utility / np.sum(exp_utility, axis=1, keepdims=True)  # 形状: (T, M)

        # M 步 ：利用E步计算出的概率分布，重新分配资源，实现效用最大化
        # 更新感知功率 p_s：根据 E 步计算出的期望概率分布，加权分配总功率 P_max
        p_s = gamma * P_max
        p_c = np.ones(T) * P_max
        # 计算在当前隐变量概率分布下的 "期望感知速率"
        expected_r_s = np.sum(gamma * np.log2(1 + h_s * p_s / noise), axis=1)
        r_c = np.log2(1 + h_dc * p_c / noise)
        # 更新 alpha：最大化期望效用下的平衡
        alpha = r_c / (expected_r_s + r_c + 1e-9)
        alpha = np.clip(alpha, 0, 1)

        # 收敛判断
        p_diff = np.linalg.norm(p_s - p_s_old)
        alpha_diff = np.linalg.norm(alpha - alpha_old)
        # 如果两次迭代之间变量几乎不动了（小于容忍度 tol），说明 EM 算法找到了局部最优，提前结束循环
        if p_diff < tol and alpha_diff < tol:
            # print(f"EM 算法在第 {iteration+1} 次迭代收敛。")
            break

    return p_s, p_c, alpha