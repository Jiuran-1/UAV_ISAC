"""
参数敏感性分析：扫描关键参数，分析其对系统性能的影响。

支持扫描的参数:
  - M:          感知目标数量
  - P_max:      最大发射功率
  - weight_aoi: AoI 权重

用法:
  python parameter_sweep.py --param M --values 3 5 7 9
  python parameter_sweep.py --param P_max --values 0.1 0.3 0.5 1.0
"""

import sys
import argparse
import numpy as np
import matplotlib.pyplot as plt

import config
from utils.initialization import init_uav, init_targets
from optimization.alternating import run_alternating_optimization


def set_param_all_modules(name, value):
    """修改 config 参数并同步到所有已导入的子模块"""
    setattr(config, name, value)
    for mod_name, mod in sys.modules.items():
        if mod_name.startswith(("models", "optimization", "utils")) and hasattr(mod, name):
            setattr(mod, name, value)


def run_single(param_overrides):
    """运行单次优化并返回性能指标"""
    # 保存原始值
    saved = {}
    for k, v in param_overrides.items():
        saved[k] = getattr(config, k)
        set_param_all_modules(k, v)

    # 根据可能已修改的 M, T 初始化
    M_val = param_overrides.get("M", config.M)
    T_val = param_overrides.get("T", config.T)
    H_val = param_overrides.get("H", config.H)
    AREA_val = param_overrides.get("AREA", config.AREA)

    q_init = init_uav(T=T_val, H=H_val)
    targets = init_targets(M=M_val, AREA=AREA_val)
    weight_aoi = param_overrides.get("weight_aoi", 500)

    _, _, eff_list, s_list, c_list, aoi_list = run_alternating_optimization(
        q_init, targets, weight_aoi, max_iter=3
    )

    # 恢复原始值
    for k, v in saved.items():
        set_param_all_modules(k, v)

    return {
        "eff": eff_list[-1],
        "sensing": s_list[-1],
        "comm": c_list[-1],
        "aoi": aoi_list[-1],
    }


def sweep(param_name, values):
    """对指定参数进行扫描"""
    int_params = {"M", "T"}
    results = {}
    for v in values:
        v_casted = int(v) if param_name in int_params else v
        print(f"\n--- 扫描 {param_name} = {v_casted} ---")
        results[v] = run_single({param_name: v_casted})
        print(f"  有效吞吐量: {results[v]['eff']:.2f} | AoI: {results[v]['aoi']:.2f}")

    param_labels = {
        "M": "Number of Sensing Targets M",
        "P_max": "Max Transmit Power P_max (W)",
        "weight_aoi": "AoI Weight λ",
        "T": "Number of Time Slots T",
        "H": "UAV Altitude H (m)",
    }
    xlabel = param_labels.get(param_name, param_name)
    tick_labels = [str(int(v)) if param_name in ("M", "T") else str(v) for v in values]

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # 有效吞吐量
    ax = axes[0, 0]
    ax.plot(tick_labels, [r["eff"] for r in results.values()], "k-*", linewidth=2)
    ax.set_xlabel(xlabel); ax.set_ylabel("Effective Throughput (Mb)")
    ax.set_title("Effective Throughput"); ax.grid(True, linestyle=":", alpha=0.7)

    # AoI
    ax = axes[0, 1]
    ax.plot(tick_labels, [r["aoi"] for r in results.values()], "r-D", linewidth=2)
    ax.set_xlabel(xlabel); ax.set_ylabel("Average AoI (slots)")
    ax.set_title("Average Age of Information"); ax.grid(True, linestyle=":", alpha=0.7)

    # 感知 vs 通信
    ax = axes[1, 0]
    ax.plot(tick_labels, [r["sensing"] for r in results.values()], "g-o", label="Sensing")
    ax.plot(tick_labels, [r["comm"] for r in results.values()], "m-s", label="Comm")
    ax.set_xlabel(xlabel); ax.set_ylabel("Data Amount (Mb)")
    ax.set_title("Sensing vs Communication Data"); ax.legend(); ax.grid(True, linestyle=":", alpha=0.7)

    # 平衡比
    ax = axes[1, 1]
    ratios = [r["sensing"] / max(r["comm"], 1) for r in results.values()]
    ax.bar(range(len(values)), ratios, tick_label=tick_labels)
    ax.axhline(y=1.0, color="r", linestyle="--", label="Balance (ratio=1)")
    ax.set_xlabel(xlabel); ax.set_ylabel("Sensing / Comm Ratio")
    ax.set_title("Sensing-Communication Balance"); ax.legend(); ax.grid(True, linestyle=":", alpha=0.7)

    filename = f"sweep_{param_name}.png"
    plt.suptitle(f"Parameter Sweep: {xlabel}", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"\nSweep plot saved to {filename}")
    return results


def main():
    parser = argparse.ArgumentParser(
        description="UAV-ISAC 参数敏感性分析 —— 扫描关键参数对系统性能的影响",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python parameter_sweep.py --param M --values 3 5 7 9
  python parameter_sweep.py --param P_max --values 0.1 0.3 0.5 1.0
  python parameter_sweep.py --param weight_aoi --values 100 500 1000
        """)
    parser.add_argument("--param", type=str,
                        choices=["M", "P_max", "weight_aoi", "T", "H"],
                        help="要扫描的参数名")
    parser.add_argument("--values", type=float, nargs="+",
                        help="参数取值列表")

    # 无参数时运行默认扫描
    if len(sys.argv) == 1:
        print("未指定参数，运行默认扫描: M (目标数量) = [3, 5, 7]")
        print("用法: python parameter_sweep.py --param <参数名> --values <值1> <值2> ...")
        print()
        results = sweep("M", [3, 5, 7])
    else:
        args = parser.parse_args()
        if not args.param or not args.values:
            parser.error("必须同时指定 --param 和 --values")
        print(f"=== 参数敏感性分析: {args.param} ===")
        print(f"取值: {args.values}")
        results = sweep(args.param, args.values)

    print("\n=== 结果汇总 ===")
    print(f"{'参数值':>10} | {'有效吞吐量':>12} | {'AoI':>8} | {'感知数据':>10} | {'通信数据':>10}")
    print("-" * 65)
    keys = list(results.keys())
    for v in keys:
        r = results[v]
        label = str(int(v)) if isinstance(v, float) and v == int(v) else str(v)
        print(f"{label:>10} | {r['eff']:>12.2f} | {r['aoi']:>8.2f} | {r['sensing']:>10.2f} | {r['comm']:>10.2f}")


if __name__ == "__main__":
    main()
