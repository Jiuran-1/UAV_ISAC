import numpy as np
from models.uav_model import get_3d_trajectory, compute_total_energy
from scipy.optimize import minimize
from config import T, AREA, V_max, dt, E_max, THRESHOLD_AOI
from models.channel_model import channel_gain, dc_channel_gain
from models.rate_model import compute_rates
from models.aoi_model import compute_smooth_aoi

def optimize_trajectory(q_init, p_s, p_c, alpha, targets,weight_aoi):
    """子问题 2：固定资源分配，优化轨迹 (SLSQP 非线性规划)"""
    #SLSQP的优点：处理硬约束能力极强，收敛速度快
    xy_init = q_init[:, :2].flatten()   #取X,Y坐标并拉平成长度为2T的一维向量

    def objective(xy_flat):
        #SLSQP是基于梯度下降和海塞矩阵（Hessian）的算法，它会不断调用这个目标函数来评估当前轨迹的好坏，并计算寻找最优解的方向。

        #还原轨迹形状
        xy = xy_flat.reshape((T, 2))
        q_3d = get_3d_trajectory(xy)

        #h_s = sen_channel_gain(q_3d, targets)
        h_s = channel_gain(q_3d, targets)
        #h_dc = com_channel_gain(q_3d)
        h_dc = dc_channel_gain(q_3d)
        sense_data_matrix, comm_data = compute_rates(h_s, h_dc, p_s, p_c, alpha)

        eff_throughput = np.minimum(np.sum(sense_data_matrix), np.sum(comm_data))
        avg_aoi = compute_smooth_aoi(sense_data_matrix, threshold=THRESHOLD_AOI)

        #构建联合目标
        return -eff_throughput + weight_aoi * avg_aoi

    def max_velocity_constraint(xy_flat):
        #非线性不等式约束条件
        xy = xy_flat.reshape((T, 2))
        diffs_sq = np.sum((xy[1:] - xy[:-1]) ** 2, axis=1)
        max_dist_sq = (V_max * dt) ** 2
        return max_dist_sq - diffs_sq

    def energy_constraint(xy_flat):
        #非线性不等式约束条件
        xy = xy_flat.reshape((T, 2))
        total_energy = compute_total_energy(xy, p_s, p_c, alpha)
        return E_max - total_energy

    #约束组装为字典列表格式
    cons = [
        {'type': 'ineq', 'fun': max_velocity_constraint},
        {'type': 'ineq', 'fun': energy_constraint}
    ]
    bounds = [(0, AREA)] * (T * 2)

    res = minimize(
        objective, xy_init, method='SLSQP', bounds=bounds,
        constraints=cons, options={'maxiter': 50, 'disp': False}
    )

    return get_3d_trajectory(res.x.reshape((T, 2)))
