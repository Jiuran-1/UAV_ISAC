from models.channel_model import channel_gain, dc_channel_gain
from models.rate_model import compute_rates, compute_system_throughput
from models.aoi_model import compute_smooth_aoi
from config import THRESHOLD_AOI, RESOURCE_METHOD, TRAJECTORY_METHOD

# 根据配置选择资源分配方法
if RESOURCE_METHOD == "ML":
    from optimization.resource_opt_ML import optimize_resources
elif RESOURCE_METHOD == "EM":
    from optimization.resource_opt_EM import optimize_resources
elif RESOURCE_METHOD == "Greedy":
    from optimization.resource_opt_Greedy import optimize_resources
else:
    raise ValueError(f"未知的资源分配方法: {RESOURCE_METHOD}")

# 根据配置选择轨迹优化方法
if TRAJECTORY_METHOD == "DE":
    from optimization.trajectory_opt_DE import optimize_trajectory
elif TRAJECTORY_METHOD == "SCA":
    from optimization.trajectory_opt_SCA import optimize_trajectory
elif TRAJECTORY_METHOD == "SLSQP":
    from optimization.trajectory_opt_SLSQP import optimize_trajectory
else:
    raise ValueError(f"未知的轨迹优化方法: {TRAJECTORY_METHOD}")


def run_alternating_optimization(q_init, targets, weight_aoi, max_iter=5):
    """
    交替优化，联合优化轨迹与资源分配。

    当前配置:
        资源分配: {RESOURCE_METHOD}
        轨迹优化: {TRAJECTORY_METHOD}
    """.format(RESOURCE_METHOD=RESOURCE_METHOD, TRAJECTORY_METHOD=TRAJECTORY_METHOD)
    q = q_init.copy()
    eff_list, s_list, c_list, aoi_list = [], [], [], []
    p_s, p_c, alpha = None, None, None

    for i in range(max_iter):
        print(f"\n--- Iteration {i + 1} ---")

        # 子问题1:资源优化
        p_s, p_c, alpha = optimize_resources(q, targets, weight_aoi)

        # 子问题2:轨迹优化
        q = optimize_trajectory(q, p_s, p_c, alpha, targets,weight_aoi)

        # 记录
        h_s = channel_gain(q, targets)
        h_dc = dc_channel_gain(q)
        sense_data_matrix, c_data = compute_rates(h_s, h_dc, p_s, p_c, alpha)

        #print(f"当前平均每个目标每时隙的感知数据量: {sense_data_matrix.mean():.2f}")

        threshold = THRESHOLD_AOI
        eff_data, tot_s, tot_c = compute_system_throughput(sense_data_matrix, c_data)
        current_aoi = compute_smooth_aoi(sense_data_matrix, threshold)

        eff_list.append(eff_data)
        s_list.append(tot_s)
        c_list.append(tot_c)
        aoi_list.append(current_aoi)

        print(f"  > 累计感知: {tot_s:.2f} | 累计回传: {tot_c:.2f}")
        print(f"  > 有效吞吐量: {eff_data:.2f} Mb")
        print(f"  > 平均信息年龄 (AoI): {current_aoi:.2f} 个时隙")

    return q, alpha, eff_list, s_list, c_list, aoi_list