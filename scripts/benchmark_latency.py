"""测量单帧感知、速度场积分和 UR5e 关节计划的同步延迟。"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from inference import integrate_pose
from reflow import REFLOW_WEIGHTS
from sim.depth_policy import WEIGHTS, load_model, observe
from sim.env import MugGraspEnv
from sim.ur5e import UR5E_BASE, UR5eController, ur5e_model


OUT = Path("results")


def measure(operation, warmup, repeat):
    # 同步 GPU 后用墙钟计时，包含 Python 发起调用的实际开销。
    for _ in range(warmup):
        operation()
    torch.cuda.synchronize()
    times = []
    for _ in range(repeat):
        start = perf_counter()
        operation()
        torch.cuda.synchronize()
        times.append((perf_counter() - start) * 1000)
    average, std = float(np.mean(times)), float(np.std(times, ddof=1))
    return {"ms": average, "std": std, "hz": 1000 / average}


def run(warmup, repeat, seed, network_only=False):
    if warmup < 0 or repeat < 2:
        raise ValueError("预热次数须为非负，至少记录两次测量")
    if not torch.cuda.is_available():
        raise RuntimeError("延迟协议要求 CUDA")
    device = torch.device("cuda")
    env = MugGraspEnv(model=ur5e_model())
    arm = UR5eController(env)
    arm.reset(0, 0, 0)
    # 采图在计时区间外，把深度与掩码视为传感器提供的帧。
    frame = env.capture_depth()

    def preprocess():
        return observe(env, np.random.default_rng(seed), frame)[:3]

    def transfer(observation):
        return tuple(torch.from_numpy(array).unsqueeze(0).to(device) for array in observation)

    fixed_tensors = transfer(preprocess())
    points, rotation, position = fixed_tensors
    base = load_model(WEIGHTS, device)
    student = load_model(REFLOW_WEIGHTS, device)
    rows = json.loads((OUT / "latency.json").read_text(encoding="utf-8"))["rows"] if network_only else {}

    def record(label, operation):
        rows[label] = measure(operation, warmup, repeat)
        print(label, rows[label], flush=True)

    try:
        with torch.inference_mode():
            if not network_only:
                record("CPU 点云预处理与初始位姿", preprocess)
                # 单次规范化单独观察，积分器内部已执行，汇总时不重复加。
                record("GPU 局部坐标变换（单次，已包含在推理中）",
                       lambda: (points - position.unsqueeze(1)) @ rotation * 10.0)
            for label, model, steps in (
                ("Reflow 1-step", student, 1), ("Base ODE 5-step RK2", base, 5),
                ("Base ODE 10-step RK2", base, 10),
            ):
                # 从真实积分捕获每次前向的输入，再仅重放网络，不做位姿更新。
                calls = []
                with model.register_forward_pre_hook(lambda module, inputs: calls.append(inputs)):
                    integrate_pose(model, *fixed_tensors, steps)

                def forward_only():
                    for inputs in calls:
                        model(*inputs)

                record(f"{label} 纯网络前向", forward_only)
                if network_only:
                    continue
                record(f"{label} 模型与积分", lambda: integrate_pose(model, *fixed_tensors, steps))

                def pipeline():
                    R, p = integrate_pose(model, *transfer(preprocess()), steps)
                    # 从 GPU 读回目标，再调用与真实抓取相同的完整路点规划器。
                    plan, diagnostics = arm.plan_grasp(R[0].cpu().numpy(), p[0].cpu().numpy())
                    if plan is None:
                        raise RuntimeError(diagnostics)

                record(f"{label} 含 IK 全链路", pipeline)
    finally:
        env.close()

    gpu = torch.cuda.get_device_name()
    OUT.mkdir(exist_ok=True)
    lines = ["# 实测单帧算法链路延迟", "",
             f"设备 **{gpu}**。每项预热 {warmup} 次，连续计时 {repeat} 次，batch=1，FP32。"
             f"使用种子 {seed} 固定下采样，杯子在桌面中心，UR5e 底座 {UR5E_BASE}。", "",
             "| 区间 | 均值 ± 样本标准差 (ms) | 等效频率 (Hz) |", "|---|---:|---:|"]
    for label, value in rows.items():
        lines.append(f"| {label} | {value['ms']:.3f} ± {value['std']:.3f} | {value['hz']:.2f} |")
    lines.extend(["", "全链路从缓存的深度和分割帧到关节路线，含反投影、采样、先验估计、设备传输、"
                  "模型和积分、UR5e IK 与碰撞抽检。MuJoCo 渲染、传感器传输和机械臂物理动作均在计时区间外。"
                  "频率按平均延迟倒数换算，表示这个场景的串行算法吞吐，与伺服控制环和真实抓取周期分开。"])
    (OUT / "latency_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (OUT / "latency.json").write_text(json.dumps({"gpu": gpu, "rows": rows}, ensure_ascii=False, indent=2),
                                     encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--repeat", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--network-only", action="store_true", help="在已有测量中补充独立纯前向计时")
    args = parser.parse_args()
    run(args.warmup, args.repeat, args.seed, args.network_only)
