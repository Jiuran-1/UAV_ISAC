import numpy as np
import torch
import torch.optim as optim
from config import T, M, P_max, noise,B,dt,THRESHOLD_AOI
from models.channel_model import channel_gain, dc_channel_gain

def optimize_resources(q, targets,weight_aoi=500.0, max_epochs=100, lr=0.1):
    """
    子问题 1：固定轨迹，使用基于机器学习框架的可微编程（Adam优化器）分配资源
    将资源分配建模为一个无监督的深度学习反向传播过程。
    """
    # 1. 获取信道增益，并将其转化为 PyTorch 张量 (Tensors)
    h_s_np = channel_gain(q, targets)
    h_dc_np = dc_channel_gain(q)

    h_s = torch.tensor(h_s_np, dtype=torch.float32)
    h_dc = torch.tensor(h_dc_np, dtype=torch.float32)

    # 2. 定义可学习的网络参数 (Learnable Parameters)
    # 我们不直接优化 p_s 和 alpha，而是优化它们的对数几率 (logits)
    # 这是深度学习中处理物理硬约束的标准做法
    alpha_logits = torch.zeros(T, requires_grad=True)
    p_s_logits = torch.zeros((T, M), requires_grad=True)

    # 3. 选用深度学习中最经典的 Adam 优化器
    optimizer = optim.Adam([alpha_logits, p_s_logits], lr=lr)

    # 4. 开始 "训练" (梯度下降迭代)
    for epoch in range(max_epochs):
        optimizer.zero_grad() # 清空上一轮的梯度

        # ==========================================
        # 前向传播 (Forward Pass)：变量映射与物理约束
        # ==========================================
        # 使用 Sigmoid 激活函数，严格保证时间比例 alpha 永远在 (0, 1) 之间
        alpha = torch.sigmoid(alpha_logits)

        # 使用 Softmax 激活函数，保证所有目标的感知功率之和等于 1，再乘以 P_max
        # 完美契合 "总功率受限" 的物理规律
        p_s = torch.softmax(p_s_logits, dim=1) * P_max

        # 通信回传通常独立于目标选择，且根据香农定理，拉满功率收益最高
        p_c = P_max

        # ==========================================
        # 计算系统性能 (相当于计算神经网络的 Loss)
        # ==========================================
        # 感知吞吐量
        snr_s = (h_s * p_s) / noise
        r_s_matrix = torch.log2(1 + snr_s)
        sense_data_matrix = alpha.unsqueeze(1) * dt * B * r_s_matrix
        sense_data_total = torch.sum(sense_data_matrix)

        # 通信吞吐量
        snr_c = (h_dc * p_c) / noise
        r_c_array = torch.log2(1 + snr_c)
        comm_data_total = torch.sum((1 - alpha) * dt * B * r_c_array)

        # 系统有效吞吐量 (木桶效应：两者取极小值)
        eff_throughput = torch.min(sense_data_total, comm_data_total)


        steepness = 5.0  # 与 aoi_model.py 保持一致或微调
        # 计算平滑更新概率 u (T, M)
        # u = 1 / (1 + exp(-steepness * (R - Rth)))
        u = torch.sigmoid(steepness * (sense_data_matrix - THRESHOLD_AOI))

        aoi_current = torch.ones(M)  # 初始 AoI 为 1
        total_aoi_sum = 0.0

        # 用 PyTorch 张量循环模拟递归公式：Delta(n) = (1-u)Delta(n-1) + 1 [cite: 179]
        for t in range(T):
            aoi_current = (1.0 - u[t, :]) * aoi_current + 1.0
            total_aoi_sum = total_aoi_sum + torch.mean(aoi_current)

        avg_aoi = total_aoi_sum / T

        # ==========================================
        # 损失函数：最大化吞吐量 (取负) + 最小化 AoI (正惩罚)
        # ==========================================
        loss = -eff_throughput + weight_aoi * avg_aoi

        # ==========================================
        # 反向传播 (Backward Pass)
        # ==========================================
        loss.backward()  # 自动计算极其复杂的偏导数
        optimizer.step() # Adam 根据梯度方向更新资源分配方案

    # 5. 训练结束，将张量剥离梯度图并转回 Numpy 格式供外层物理环境使用
    alpha_opt = torch.sigmoid(alpha_logits).detach().numpy()
    p_s_opt = (torch.softmax(p_s_logits, dim=1) * P_max).detach().numpy()
    p_c_opt = np.ones(T) * P_max

    return p_s_opt, p_c_opt, alpha_opt