import numpy as np


def compute_smooth_aoi(sense_data_matrix, threshold=210.0, steepness=1.0):
    # sense_data_matrix: (T, M) 每个时隙每个目标的感知数据量 (bits)
    # threshold: 判定为”成功更新”的数据量阈值
    # steepness: Sigmoid 函数的陡峭程度

    T_slots, M_targets = sense_data_matrix.shape

    exponent = -steepness * (sense_data_matrix - threshold)
    # 对指数项进行上下截断防止溢出
    exponent_safe = np.clip(exponent, -700, 700)

    # Sigmoid 公式：当感知速率远大于阈值时，u 趋近于 1（必定更新）；远小于时，u 趋近于 0
    u = 1.0 / (1.0 + np.exp(exponent_safe))


    # 初始化 AoI
    aoi_current = np.ones(M_targets)  # 初始信息年龄为 1
    total_aoi_sum = 0.0

    # AoI 演变循环
    for t in range(T_slots):
        # 如果 u=1，AoI被重置为1；如果 u=0，AoI加1
        aoi_current = (1.0 - u[t, :]) * aoi_current + 1.0

        # 累加当前时隙所有目标的平均 AoI
        total_aoi_sum += np.mean(aoi_current)

    # 返回整个飞行周期的全局平均 AoI
    return total_aoi_sum / T_slots