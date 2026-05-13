import numpy as np
from config import epsilon_0, dt, E_max


def sen_energy(omega, p_sen):
    """雷达感知能耗: omega 为时隙内雷达连续探测次数"""
    e_s = omega * epsilon_0 * p_sen
    return e_s


def com_energy(tau, p_com):
    """通信传输能耗: tau 为通信回传时间"""
    e_c = tau * p_com
    return e_c


def check_total_energy_constraint(e_s, e_c, e_f):
    """检查无人机总能耗是否满足机载能量上限"""
    total_energy = np.sum(e_s + e_c + e_f)
    is_feasible = total_energy <= E_max
    return total_energy, is_feasible
