"""
参数敏感性分析：扫描关键参数，分析其对系统性能的影响。

支持扫描的参数:
  - M:      感知目标数量
  - P_max:  最大发射功率
  - weight_aoi: AoI 权重
  - T:      总时隙数
  - H:      UAV 高度

用法:
  python parameter_sweep.py --param M --values 3 5 7 9
  python parameter_sweep.py --param P_max --values 0.1 0.3 0.5 1.0 2.0
"""

import argparse
import numpy as np
import matplotlib.pyplot as plt

import config
from utils.initialization import init_uav, init_targets
from optimization.alternating import run_alternating_optimization


def run_single(config_overrides):
    """运行单次优化并返回性能指标"""
    # 保存并覆盖 config
    saved = {}
    for k, v in config_overrides.items():
        saved[k] = getattr(config, k)
        setattr(config, k, v)

    q_init = init_uav()
    targets = init_targets()
    weight_aoi = config_overrides.get("weight_aoi", 500)

    _, _, eff_list, s_list, c_list, aoi_list = run_alternating_optimization(
        q_init, targets, weight_aoi, max_iter=5
    )

    # 恢复 config
    for k, v in saved.items():
        setattr(config, k, v)

    return {
        "eff": eff_list[-1],
        "sensing": s_list[-1],
        "comm": c_list[-1],
        "aoi": aoi_list[-1],
    }


def sweep(param_name, values):
    """对指定参数进行扫描"""
    results = {v: run_single({param_name: v}) for v in values}

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    param_labels = {
        "M": "Number of Sensing Targets M",
        "P_max": "Max Transmit Power P_max (W)",
        "weight_aoi": "AoI Weight λ",
        "T": "Number of Time Slots T",
        "H": "UAV Altitude H (m)",
    }
    xlabel = param_labels.get(param_name, param_name)

    # 有效吞吐量
    ax = axes[0, 0]
    ax.plot(values, [r["eff"] for r in results.values()], "k-*", linewidth=2)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Effective Throughput (Mb)")
    ax.set_title("Effective Throughput")
    ax.grid(True, linestyle=":", alpha=0.7)

    # AoI
    ax = axes[0, 1]
    ax.plot(values, [r["aoi"] for r in results.values()], "r-D", linewidth=2)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Average AoI (slots)")
    ax.set_title("Average Age of Information")
    ax.grid(True, linestyle=":", alpha=0.7)

    # 感知 vs 通信数据量
    ax = axes[1, 0]
    ax.plot(values, [r["sensing"] for r in results.values()], "g-o", label="Sensing Data")
    ax.plot(values, [r["comm"] for r in results.values()], "m-s", label="Comm Data")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Data Amount (Mb)")
    ax.set_title("Sensing vs Communication Data")
    ax.legend()
    ax.grid(True, linestyle=":", alpha=0.7)

    # 平衡比 (感知/通信)
    ax = axes[1, 1]
    ratios = [r["sensing"] / max(r["comm"], 1) for r in results.values()]
    ax.bar(range(len(values)), ratios, tick_label=[str(v) for v in values])
    ax.axhline(y=1.0, color="r", linestyle="--", label="Balance (ratio=1)")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Sensing / Comm Ratio")
    ax.set_title("Sensing-Communication Balance")
    ax.legend()
    ax.grid(True, linestyle=":", alpha=0.7)

    filename = f"sweep_{param_name}.png"
    plt.suptitle(f"Parameter Sweep: {xlabel}", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Sweep plot saved to {filename}")

    return results


def main():
    parser = argparse.ArgumentParser(description="UAV-ISAC 参数敏感性分析")
    parser.add_argument("--param", type=str, required=True,
                        choices=["M", "P_max", "weight_aoi", "T", "H"],
                        help="要扫描的参数名")
    parser.add_argument("--values", type=float, nargs="+", required=True,
                        help="参数取值列表")
    args = parser.parse_args()

    print(f"=== 参数敏感性分析: {args.param} ===")
    print(f"取值列表: {args.values}")

    results = sweep(args.param, args.values)

    print("\n=== 结果汇总 ===")
    header = f"{'参数值':>10} | {'有效吞吐量':>12} | {'AoI':>8} | {'感知数据':>10} | {'通信数据':>10}"
    print(header)
    print("-" * len(header))
    for v, r in zip(args.values, results.values()):
        print(f"{v:>10.2f} | {r['eff']:>12.2f} | {r['aoi']:>8.2f} | {r['sensing']:>10.2f} | {r['comm']:>10.2f}")


if __name__ == "__main__":
    main()
