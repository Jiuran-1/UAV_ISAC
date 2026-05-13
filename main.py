from utils.initialization import init_uav, init_targets
from utils.plot_tools import plot_trajectory, plot_alpha, plot_convergence, plot_aoi
from optimization.alternating import run_alternating_optimization

def main():
    print("=== UAV Joint Sensing and Communication (ISAC) ===")

    # 初始化环境
    q_init = init_uav()
    targets = init_targets()

    # 调用交替优化算法
    print("Starting Alternating Optimization...")
    q, alpha, eff_list, s_list, c_list, aoi_list = run_alternating_optimization(q_init, targets, 500, max_iter=20)

    # 结果可视化
    print("Optimization Finished!")
    # 1. 绘制最终的无人机飞行轨迹
    plot_trajectory(q_init, q, targets, filename="isac_trajectory.png")
    # 2. 绘制最后一次迭代确定的时间分配比例 (alpha)
    plot_alpha(alpha, filename="alpha_allocation.png")
    # 3. 绘制系统吞吐量随迭代次数的收敛曲线
    plot_convergence(eff_list, s_list, c_list, filename="throughput_convergence.png")
    # 4. 绘制 AoI 收敛图
    plot_aoi(aoi_list, filename="aoi_convergence.png")

if __name__ == "__main__":
    main()