import numpy as np
from models.uav_model import get_3d_trajectory, compute_total_energy
from scipy.optimize import differential_evolution
from config import T, AREA, V_max, dt, E_max,THRESHOLD_AOI
from models.channel_model import channel_gain, dc_channel_gain
from models.rate_model import compute_rates
from models.aoi_model import compute_smooth_aoi


def optimize_trajectory(q_init, p_s, p_c, alpha, targets, weight_aoi):
    """
    子问题 2：固定资源分配，优化轨迹 (基于演化 AI 的差分进化算法 DE)
    优点：全局寻优能力极强，完全不需要计算梯度，无惧非凸函数和 np.minimum 等不可导项。
    """

    # 定义决策变量的物理边界
    bounds = [(0, AREA)] * (T * 2)

    def objective_with_penalty(xy_flat):
        """
        演化算法的核心损失函数 (Loss Function)
        将目标函数和物理约束融合在一起，违反约束将受到极其严厉的“惩罚”。
        """
        xy = xy_flat.reshape((T, 2))
        q_3d = get_3d_trajectory(xy)

        # ================= 1. 计算系统收益 (Reward) =================
        h_s = channel_gain(q_3d, targets)
        h_dc = dc_channel_gain(q_3d)
        sense_data_matrix, comm_data = compute_rates(h_s, h_dc, p_s, p_c, alpha)

        threshold = THRESHOLD_AOI
        eff_throughput = np.minimum(np.sum(sense_data_matrix), np.sum(comm_data))
        avg_aoi = compute_smooth_aoi(sense_data_matrix, threshold)

        # 基础 Loss (我们要最小化 Loss，所以吞吐量加负号)
        base_loss = -eff_throughput + weight_aoi * avg_aoi

        # ================= 2. 计算违规惩罚 (Penalty) =================
        penalty_weight = 1e6  # 极大的惩罚权重，迫使模型遵守物理规则

        # 约束 A：最大速度约束
        diffs_sq = np.sum((xy[1:] - xy[:-1]) ** 2, axis=1)
        max_dist_sq = (V_max * dt) ** 2
        # 如果距离平方差大于最大允许值，则产生违规值 (大于 0)；否则为 0
        v_violation = np.sum(np.maximum(0, diffs_sq - max_dist_sq))

        # 约束 B：电池最大容量约束
        total_energy = compute_total_energy(xy, p_s, p_c, alpha)
        e_violation = max(0, total_energy - E_max)

        # ================= 3. 最终 Loss =================
        # 如果模型不违规，惩罚项全为0；一旦违规，Loss 爆炸，该“基因”将被淘汰
        total_loss = base_loss + penalty_weight * v_violation + penalty_weight * e_violation

        return total_loss


    # 启动差分进化算法
    # popsize: 种群大小；maxiter: 最大进化代数；seed: 固定随机种子保证结果可复现
    res = differential_evolution(
        func=objective_with_penalty,
        bounds=bounds,
        strategy='best1bin',  # 经典的变异策略
        maxiter=30,  # 限制最大代数，避免计算时间过长
        popsize=10,  # 种群个体数量
        tol=0.01,
        mutation=(0.5, 1.0),
        recombination=0.7,
        disp=False
    )

    print(f"      [AI 演化优化] 完成！最优 Loss: {res.fun:.2f}")

    return get_3d_trajectory(res.x.reshape((T, 2)))