import numpy as np
from models.uav_model import get_3d_trajectory, compute_total_energy
from scipy.optimize import differential_evolution
from config import T, AREA, V_max, dt, E_max, THRESHOLD_AOI
from models.channel_model import channel_gain, dc_channel_gain
from models.rate_model import compute_rates
from models.aoi_model import compute_smooth_aoi


def optimize_trajectory(q_init, p_s, p_c, alpha, targets, weight_aoi):
    """
    子问题 2：固定资源分配 (p_s, p_c, alpha)，优化无人机轨迹 q。

    使用差分进化 (Differential Evolution, DE) 算法。
    DE 是一种演化算法，模仿自然界"变异→交叉→选择"的进化过程：
      - 不需要梯度信息，不要求目标函数可导
      - 在全局范围内并行搜索，不易陷入局部最优
      - 尤其适合本问题中 np.minimum 等不可导操作

    但 DE 不天然支持约束，因此采用**外点罚函数法**：
      将速度/能量约束乘以巨大惩罚权重加入目标函数，违规个体自动被淘汰。

    参数:
        q_init    : (T, 2) 初始轨迹 (仅 x,y)，作为 DE 没有 warm start 时的参考
        p_s       : (T, M) 感知功率分配
        p_c       : (T,)   通信功率
        alpha     : (T,)   时间分割比例
        targets   : (M, 3) 地面目标位置
        weight_aoi: AoI 惩罚权重

    返回:
        q_opt     : (T, 3) 最优三维轨迹
    """

    # ============================================================
    # 1. 定义搜索空间边界
    # ============================================================

    # 决策变量：T 个时刻的 (x, y) 坐标，展平为一维向量 (x₀, y₀, x₁, y₁, ..., xₜ₋₁, yₜ₋₁)
    # 共 T*2 维，每维在 [0, AREA] 范围内
    bounds = [(0, AREA)] * (T * 2)

    # ============================================================
    # 2. 构造目标函数（含惩罚项）
    # ============================================================
    def objective_with_penalty(xy_flat):
        """
        DE 的适应度函数。DE 会调用此函数评估每个"个体"（候选轨迹）的好坏。

        xy_flat: (T*2,) 展平的二维坐标向量
        返回:    标量 loss，越小越好
        """
        # --- 2.1 展平向量还原为 (T, 2) 矩阵 ---
        xy = xy_flat.reshape((T, 2))

        # --- 2.2 将 2D 坐标补上固定高度 H，构成 3D 轨迹 ---
        q_3d = get_3d_trajectory(xy)

        # ========================================================
        # 计算系统收益（吞吐量 + AoI）
        # ========================================================

        # 基于当前轨迹重新计算信道增益
        h_s = channel_gain(q_3d, targets)   # (T, M) 感知信道
        h_dc = dc_channel_gain(q_3d)        # (T,)  通信信道

        # 代入已固定的资源分配 (p_s, p_c, alpha)，计算感知数据矩阵和通信数据向量
        sense_data_matrix, comm_data = compute_rates(h_s, h_dc, p_s, p_c, alpha)

        # 有效吞吐量：木桶效应 —— 取感知总量和通信总量的较小值
        #   np.minimum 对标量等价于 min
        eff_throughput = np.minimum(np.sum(sense_data_matrix), np.sum(comm_data))

        # 平均信息年龄：用 Sigmoid 平滑近似更新判定
        avg_aoi = compute_smooth_aoi(sense_data_matrix, THRESHOLD_AOI)

        # 基础损失：我们希望最大化吞吐、最小化 AoI，所以对吞吐量取负号
        base_loss = -eff_throughput + weight_aoi * avg_aoi

        # ========================================================
        # 计算约束违规惩罚
        # ========================================================
        penalty_weight = 1e6  # 惩罚权重极大，确保任何违规都不可接受

        # --- 约束 A：最大速度 ---
        # 相邻时刻位移的平方和: diffᵢ² = (xᵢ₊₁ - xᵢ)² + (yᵢ₊₁ - yᵢ)²
        diffs_sq = np.sum((xy[1:] - xy[:-1]) ** 2, axis=1)
        # 最大允许位移的平方: (V_max * dt)²
        max_dist_sq = (V_max * dt) ** 2
        # 若 diff² > max_dist²，超出部分累加为违规量；否则为 0
        v_violation = np.sum(np.maximum(0, diffs_sq - max_dist_sq))

        # --- 约束 B：电池能量上限 ---
        # 计算整个飞行过程消耗的总推进能量
        total_energy = compute_total_energy(xy, p_s, p_c, alpha)
        # 超出电池上限的部分，未超出则为 0
        e_violation = max(0, total_energy - E_max)

        # ========================================================
        # 最终损失 = 基础损失 + 惩罚
        # ========================================================
        # 若所有约束满足，惩罚项为 0，loss = base_loss
        # 若违规，loss 暴涨至 ~1e6 量级 → 该个体在进化中立即被淘汰
        total_loss = base_loss + penalty_weight * v_violation + penalty_weight * e_violation

        return total_loss

    # ============================================================
    # 3. 调用 SciPy 的差分进化求解器
    # ============================================================
    res = differential_evolution(
        func=objective_with_penalty,  # 目标函数（含罚函数）
        bounds=bounds,                # 每个决策变量的搜索范围
        strategy='best1bin',          # 变异策略: best1bin = 以当前最优个体为基准做差分变异
        maxiter=30,                   # 最大进化代数（外层迭代）
        popsize=10,                   # 种群大小（每代保留的个体数）
        tol=0.01,                     # 收敛容差：若最优值变化小于 tol 则提前终止
        mutation=(0.5, 1.0),          # 差分变异因子 F 的范围，控制变异步长
        recombination=0.7,            # 交叉概率 CR：子代从变异向量继承每个维度的概率
        disp=False                    # 不在控制台打印每代信息
    )

    # ============================================================
    # 4. 输出结果并转换格式
    # ============================================================
    print(f"      [AI 演化优化] 完成！最优 Loss: {res.fun:.2f}")

    # res.x 为最优个体的展平坐标，reshape 回 (T, 2) 再补高度 H
    return get_3d_trajectory(res.x.reshape((T, 2)))
