import cvxpy as cp
import numpy as np
from config import T, AREA, V_max, dt, E_max, THRESHOLD_AOI
from models.channel_model import channel_gain, dc_channel_gain
from models.rate_model import compute_rates
from models.aoi_model import compute_smooth_aoi
from models.uav_model import get_3d_trajectory, compute_total_energy


def optimize_trajectory(q_init, p_s, p_c, alpha, targets, weight_aoi):
    """
    子问题 2：固定资源分配，优化轨迹
    包含完整的 SCA 内层迭代引擎。
    """
    xy_current = q_init[:, :2].copy()

    # 获取原始起点和终点，必须严格钉死
    start_point = q_init[0, :2]
    end_point = q_init[-1, :2]

    def get_all_gradients(xy):
        """计算数值一阶梯度"""
        eps = 1e-4
        grad_s, grad_c = np.zeros((T, 2)), np.zeros((T, 2))
        grad_aoi, grad_energy = np.zeros((T, 2)), np.zeros((T, 2))

        # 基准状态
        q_3d_base = get_3d_trajectory(xy)
        h_s_base = channel_gain(q_3d_base, targets)
        h_dc_base = dc_channel_gain(q_3d_base)
        s_data_base, c_data_base = compute_rates(h_s_base, h_dc_base, p_s, p_c, alpha)

        s_sum_base = np.sum(s_data_base)
        c_sum_base = np.sum(c_data_base)
        aoi_base = compute_smooth_aoi(s_data_base, threshold=THRESHOLD_AOI)
        energy_base = compute_total_energy(xy, p_s, p_c, alpha)

        # 差分计算
        for t in range(T):
            for i in range(2):
                xy_plus = xy.copy()
                xy_plus[t, i] += eps

                q_3d_p = get_3d_trajectory(xy_plus)
                s_data_p, c_data_p = compute_rates(
                    channel_gain(q_3d_p, targets),
                    dc_channel_gain(q_3d_p),
                    p_s, p_c, alpha
                )

                grad_s[t, i] = (np.sum(s_data_p) - s_sum_base) / eps
                grad_c[t, i] = (np.sum(c_data_p) - c_sum_base) / eps
                grad_aoi[t, i] = (compute_smooth_aoi(s_data_p, threshold=THRESHOLD_AOI) - aoi_base) / eps
                grad_energy[t, i] = (compute_total_energy(xy_plus, p_s, p_c, alpha) - energy_base) / eps

        return s_sum_base, grad_s, c_sum_base, grad_c, aoi_base, grad_aoi, energy_base, grad_energy

    # ==========================================
    # SCA 内层大循环 (核心修复所在)
    # ==========================================
    max_sca_iter = 15  # SCA 内层最多迭代15次

    for sca_iter in range(max_sca_iter):

        # 1. 每次根据最新的轨迹重新计算梯度和基准值
        s_base, grad_s, c_base, grad_c, aoi_base, grad_aoi, e_base, grad_e = get_all_gradients(xy_current)

        # 2. 构建 CVXPY 模型
        q_var = cp.Variable((T, 2))
        v_var = (q_var[1:] - q_var[:-1]) / dt
        U = cp.Variable(nonneg=True)

        # 构建一阶泰勒代理模型
        s_approx = s_base + cp.sum(cp.multiply(grad_s, q_var - xy_current))
        c_approx = c_base + cp.sum(cp.multiply(grad_c, q_var - xy_current))
        aoi_approx = aoi_base + cp.sum(cp.multiply(grad_aoi, q_var - xy_current))
        e_approx = e_base + cp.sum(cp.multiply(grad_e, q_var - xy_current))

        # 目标：最大化吞吐量并控制 AoI
        objective = cp.Maximize(U - weight_aoi * aoi_approx)

        # 约束条件
        constraints = [
            U <= s_approx,
            U <= c_approx,
            q_var >= 0,
            q_var <= AREA,

            q_var[0] == start_point,
            q_var[-1] == end_point,

            cp.norm(v_var, 2, axis=1) <= V_max,

            # 重要：确保能耗上限大于初始状态能耗，否则给予极小宽容度防止崩溃
            e_approx <= max(E_max, e_base * 1.01),

            # 信任域可以稍微再放大一点，让它迈的步子更大
            cp.norm(q_var - xy_current, 2, axis=1) <= V_max * dt * 0.8
        ]

        prob = cp.Problem(objective, constraints)

        # 加上 verbose=False 抑制底层日志，但捕捉异常
        try:
            prob.solve()
        except Exception as e:
            print(f"      [SCA 求解器异常] {e}")
            break

        # 3. 检查结果与收敛判定
        # 增加判断：状态必须是 'optimal' 或 'optimal_inaccurate'
        if q_var.value is not None and prob.status in ["optimal", "optimal_inaccurate"]:
            max_move = np.max(np.linalg.norm(q_var.value - xy_current, axis=1))
            xy_current = q_var.value
            if max_move < 0.5:
                break
        else:
            break

    return get_3d_trajectory(xy_current)