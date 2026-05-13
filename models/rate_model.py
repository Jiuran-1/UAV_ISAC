import numpy as np
import cvxpy as cp
from config import noise, dt,B


def compute_rates(h_s, h_dc, p_s, p_c, alpha):
    """计算感知数据量和通信回传数据量（基于香农公式）"""
    # alpha: 感知时间占比 (0~1)，则通信时间占比为 1-alpha

    # 感知速率
    snr_s = (h_s * p_s) / noise
    r_s_matrix = B * np.log2(1 + snr_s)
    # 感知数据量
    sense_data_matrix = alpha[:, np.newaxis] * dt * r_s_matrix  # (T,1) 该时隙收集的感知数据

    # 通信回传速率
    snr_c = (h_dc * p_c) / noise
    r_c = B * np.log2(1 + snr_c)
    # 回传数据量
    comm_data = (1 - alpha) * dt * r_c  # (T,1) 该时隙回传的通信数据

    return sense_data_matrix, comm_data


def compute_system_throughput(sense_data_matrix, comm_data):
    """计算端到端有效吞吐量"""
    total_sense = np.sum(sense_data_matrix)
    total_comm = np.sum(comm_data)
    return min(total_sense, total_comm), total_sense, total_comm

