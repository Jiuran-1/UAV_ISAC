import matplotlib.pyplot as plt
import numpy as np
from config import AREA, DC_POS


def plot_trajectory(q_init, q_opt, targets, filename):
    plt.figure(figsize=(8, 8))

    # 绘制目标点与数据中心
    plt.scatter(targets[:, 0], targets[:, 1], c='red', marker='^', s=120, label='Sensing Targets', zorder=3)
    plt.scatter(DC_POS[0], DC_POS[1], c='purple', marker='*', s=300, label='Data Center (DC)', zorder=4)

    # 绘制轨迹
    plt.plot(q_init[:, 0], q_init[:, 1], 'b--', label='Initial Trajectory', alpha=0.6, linewidth=1.5)
    plt.plot(q_opt[:, 0], q_opt[:, 1], 'g-', label='Optimized Trajectory', linewidth=2, zorder=2)

    plt.scatter(q_opt[0, 0], q_opt[0, 1], c='green', marker='o', s=80, label='Start Point', zorder=5)
    plt.scatter(q_opt[-1, 0], q_opt[-1, 1], c='black', marker='s', s=80, label='End Point', zorder=5)

    plt.xlim(0, AREA)
    plt.ylim(0, AREA)
    plt.xlabel('X coordinate (m)', fontsize=12)
    plt.ylabel('Y coordinate (m)', fontsize=12)
    plt.title('UAV Joint Sensing and Communication Trajectory', fontsize=14)
    plt.legend(loc='lower right')
    plt.grid(True, linestyle=':', alpha=0.7)

    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Plot saved to {filename}")


def plot_alpha(alpha, filename="alpha_allocation.png"):
    """
    绘制感知与通信时间分配比例（alpha）随时间步的变化
    """
    plt.figure(figsize=(8, 4))
    plt.plot(range(1, len(alpha) + 1), alpha, 'b-', linewidth=2, label=r'Sensing Time Ratio ($\alpha$)')
    plt.plot(range(1, len(alpha) + 1), 1 - alpha, 'r--', linewidth=2, label=r'Comm Time Ratio ($1-\alpha$)')

    plt.xlim(1, len(alpha))
    plt.ylim(0, 1.05)
    plt.xlabel('Time Slot $t$', fontsize=12)
    plt.ylabel('Time Allocation Ratio', fontsize=12)
    plt.title('Time Allocation between Sensing and Communication', fontsize=14)

    # 图例放到右上角 (内部)
    plt.legend(loc='upper right')
    plt.grid(True, linestyle=':', alpha=0.7)

    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Plot saved to {filename}")


def plot_convergence(eff_list, s_list, c_list, filename="throughput_convergence.png"):
    """
    绘制随迭代次数增加，系统有效吞吐量的收敛曲线
    """
    iters = range(1, len(eff_list) + 1)

    plt.figure(figsize=(8, 5))
    plt.plot(iters, s_list, 'g-o', label='Total Sensing Data', linewidth=2)
    plt.plot(iters, c_list, 'm-s', label='Total Comm Data', linewidth=2)

    # 突出显示有效吞吐量（瓶颈值）
    plt.plot(iters, eff_list, 'k-*', label='Effective Throughput (Bottleneck)', linewidth=3, markersize=10)

    plt.xlabel('Iteration Number', fontsize=12)
    plt.ylabel('Data Amount (Mb)', fontsize=12)
    plt.title('System Throughput Convergence', fontsize=14)

    # 确保横坐标为整数迭代次数
    plt.xticks(iters)
    plt.legend(loc='lower right')
    plt.grid(True, linestyle=':', alpha=0.7)

    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Plot saved to {filename}")


def plot_aoi(aoi_list, filename="aoi_convergence.png"):
    """
    绘制系统平均信息年龄 (AoI) 随迭代次数的收敛曲线
    """
    # 生成从 1 开始的迭代次数列表作为横坐标
    iters = range(1, len(aoi_list) + 1)

    plt.figure(figsize=(8, 5))

    # 绘制 AoI 曲线，这里用红色实线和菱形标记 ('r-D') 让它看起来醒目
    plt.plot(iters, aoi_list, 'r-D', label='Average Age of Information (AoI)', linewidth=2.5, markersize=8)

    # 设置图表文字和格式
    plt.xlabel('Iteration Number', fontsize=12)
    plt.ylabel('Average AoI (Time Slots)', fontsize=12)
    plt.title('System AoI Convergence', fontsize=14)

    # 确保横坐标刻度是整数
    plt.xticks(iters)
    plt.legend(loc='upper right')
    plt.grid(True, linestyle=':', alpha=0.7)

    # 保存图片
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Plot saved to {filename}")