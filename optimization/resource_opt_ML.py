import numpy as np
import torch
import torch.optim as optim
from config import T, M, P_max, noise, B, dt, THRESHOLD_AOI
from models.channel_model import channel_gain, dc_channel_gain


def optimize_resources(q, targets, weight_aoi=500.0, max_epochs=100, lr=0.1):
    """
    子问题 1：固定轨迹 q，使用可微编程（Adam 优化器）分配通信与感知资源。

    核心思想：
      将资源分配建模为无监督学习问题。定义可学习参数（alpha_logits, p_s_logits），
      通过 Sigmoid/Softmax 将原始参数映射到满足物理约束的区间，构造损失函数 =
      -有效吞吐量 + 加权 AoI，利用 PyTorch 自动微分 + Adam 反向传播求解最优分配。

    参数:
        q          : (T, 3) 无人机轨迹
        targets    : (M, 3) 地面目标位置
        weight_aoi : AoI 惩罚权重，越大越优先降低信息年龄
        max_epochs : Adam 最大迭代轮数
        lr         : Adam 学习率

    返回:
        p_s_opt    : (T, M) 最优感知功率分配
        p_c_opt    : (T,)   最优通信功率（恒为 P_max）
        alpha_opt  : (T,)   最优时间分割比例
    """

    # ============================================================
    # 1. 计算信道增益，并转换为 PyTorch 张量
    # ============================================================

    # h_s_np: (T, M) 每时刻无人机到每个目标的感知信道增益（复数模平方）
    h_s_np = channel_gain(q, targets)
    # h_dc_np: (T,)  每时刻无人机到基站的通信信道增益
    h_dc_np = dc_channel_gain(q)

    # 转为 float32 张量，作为前向计算中的常数（不需要梯度）
    h_s = torch.tensor(h_s_np, dtype=torch.float32)
    h_dc = torch.tensor(h_dc_np, dtype=torch.float32)

    # ============================================================
    # 2. 定义可学习参数（logits 形式）
    # ============================================================

    # 为什么用 logits 而非直接优化 p_s 和 alpha？
    #   - alpha 必须 ∈ (0,1) → Sigmoid(logits) 天然保证
    #   - p_s 每行必须 ≥0 且和为 P_max → Softmax(logits) 天然保证
    #   不直接优化带约束变量，而是优化无约束的 logits，再通过激活函数映射到可行域

    # alpha_logits: (T,)  每时刻 ISAC/通信 时间分割的原始参数
    alpha_logits = torch.zeros(T, requires_grad=True)
    # p_s_logits: (T, M)  每时刻对每个目标的感知功率原始参数
    p_s_logits = torch.zeros((T, M), requires_grad=True)

    # ============================================================
    # 3. 构造 Adam 优化器
    # ============================================================

    # Adam 结合动量与自适应学习率，对非凸问题收敛鲁棒，是 DL 中最常用的优化器
    optimizer = optim.Adam([alpha_logits, p_s_logits], lr=lr)

    # ============================================================
    # 4. 梯度下降迭代（"训练"）
    # ============================================================
    for epoch in range(max_epochs):
        # --- 4.1 清空上一轮的梯度 ---
        optimizer.zero_grad()

        # ========================================================
        # 前向传播：将 logits 映射到满足物理约束的变量空间
        # ========================================================

        # alpha ∈ (0,1)，表示每个时隙中用于感知的时间比例
        alpha = torch.sigmoid(alpha_logits)

        # p_s 每行经过 Softmax → 和为 1，再乘以 P_max → 总功率恒为 P_max
        p_s = torch.softmax(p_s_logits, dim=1) * P_max

        # 通信功率拉满：香农公式中速率随功率单调增，且通信与感知功率独立约束
        p_c = P_max

        # ========================================================
        # 计算系统性能指标
        # ========================================================

        # --- 感知吞吐量 ---
        # snr_s: (T, M) 每个目标在每个时刻的感知信噪比
        snr_s = (h_s * p_s) / noise
        # r_s_matrix: (T, M) 每个目标的感知速率 (bps/Hz)，由香农公式给出
        r_s_matrix = torch.log2(1 + snr_s)
        # sense_data_matrix: (T, M) 每个目标实际采集的数据量 (bits)
        #   alpha.unsqueeze(1) 将 (T,) 变为 (T,1) 以便广播乘到 (T,M) 上
        sense_data_matrix = alpha.unsqueeze(1) * dt * B * r_s_matrix
        # sense_data_total: 标量，所有目标在所有时刻的感知数据总量
        sense_data_total = torch.sum(sense_data_matrix)

        # --- 通信吞吐量 ---
        # snr_c: (T,) 每时刻通信信噪比
        snr_c = (h_dc * p_c) / noise
        # r_c_array: (T,) 每时刻通信速率
        r_c_array = torch.log2(1 + snr_c)
        # comm_data_total: 标量，(1-alpha) 比例的时间用于回传
        comm_data_total = torch.sum((1 - alpha) * dt * B * r_c_array)

        # --- 有效吞吐量 ---
        # 木桶效应：系统吞吐受限于感知和通信中较小的那一端
        #   感知多了传不回去 = 无用；通信空闲感知不足 = 浪费
        eff_throughput = torch.min(sense_data_total, comm_data_total)

        # --- 信息年龄 (AoI) 递归计算 ---
        steepness = 5.0  # Sigmoid 陡度，控制 u 从 0→1 的过渡锐度

        # u: (T, M) 每个目标在每个时刻的"更新概率"
        #   当 sense_data_matrix >> THRESHOLD_AOI 时 u→1（已更新）
        #   当 sense_data_matrix << THRESHOLD_AOI 时 u→0（未更新）
        u = torch.sigmoid(steepness * (sense_data_matrix - THRESHOLD_AOI))

        # 按递归公式 Δ_t = (1 - u_t) * Δ_{t-1} + 1 逐时刻计算 AoI
        #   - 若 u_t=1（数据量足够）→ Δ 重置为 1
        #   - 若 u_t=0（未更新）    → Δ 线性增长 1
        aoi_current = torch.ones(M)  # 初始 AoI = 1
        total_aoi_sum = 0.0

        for t in range(T):
            aoi_current = (1.0 - u[t, :]) * aoi_current + 1.0
            total_aoi_sum = total_aoi_sum + torch.mean(aoi_current)

        # avg_aoi: 标量，所有目标在所有时刻的平均 AoI
        avg_aoi = total_aoi_sum / T

        # ========================================================
        # 损失函数
        # ========================================================

        # 目标：最大化有效吞吐量 + 最小化 AoI
        #   → 对吞吐量取负（最小化负吞吐 = 最大化吞吐）
        #   → weight_aoi 控制两个目标的相对重要程度
        loss = -eff_throughput + weight_aoi * avg_aoi

        # ========================================================
        # 反向传播 + 参数更新
        # ========================================================

        # autograd 自动计算 loss 对 alpha_logits 和 p_s_logits 的梯度
        loss.backward()
        # Adam 沿梯度方向更新参数，同时自适应调整步长
        optimizer.step()

    # ============================================================
    # 5. 提取最优解，从计算图剥离并转为 NumPy
    # ============================================================

    # .detach() 切断梯度图，.numpy() 转回 NumPy 供外层迭代使用
    alpha_opt = torch.sigmoid(alpha_logits).detach().numpy()
    p_s_opt = (torch.softmax(p_s_logits, dim=1) * P_max).detach().numpy()
    # 通信功率恒为最大值
    p_c_opt = np.ones(T) * P_max

    return p_s_opt, p_c_opt, alpha_opt
