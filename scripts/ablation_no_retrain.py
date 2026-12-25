"""在冻结的 100 帧 UR5e 点云上比较积分器与步数。"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from core.manifold import se3_euler_step
from reflow import REFLOW_WEIGHTS
from sim.depth_policy import WEIGHTS, load_model


TEST = Path("results/ur5e_seed42_observations.npz")
STEPS = (1, 2, 5, 10)


@torch.no_grad()
def rollout(model, points, rotation, position, steps, method, trace=None):
    # 一步 RK2 也实际查询中点，保证与一步欧拉的比较有意义。
    dt = 1 / steps
    if trace is not None:
        trace.append((rotation, position))
    for i in range(steps):
        t = position.new_full((len(points), 1), i * dt)
        v, omega = model(rotation, position, points, t)
        if method == "RK2":
            R_mid, p_mid = se3_euler_step(rotation, position, v, omega, dt / 2)
            v, omega = model(R_mid, p_mid, points, t + dt / 2)
        rotation, position = se3_euler_step(rotation, position, v, omega, dt)
        if trace is not None:
            trace.append((rotation, position))
    return rotation, position


def pose_error(prediction, truth):
    # 用 atan2 得到小角度和接近 180° 时都稳定的旋转角。
    rotation, position = prediction
    target_R, target_p = truth
    delta = rotation.transpose(-1, -2) @ target_R
    sine = torch.stack((delta[:, 2, 1] - delta[:, 1, 2],
                        delta[:, 0, 2] - delta[:, 2, 0],
                        delta[:, 1, 0] - delta[:, 0, 1]), dim=-1).norm(dim=-1) / 2
    cosine = (delta.diagonal(dim1=-2, dim2=-1).sum(dim=-1) - 1) / 2
    return (position - target_p).norm(dim=-1) * 1000, torch.rad2deg(torch.atan2(sine, cosine))


def test_tensors(path, device):
    # 以物理盲测采集的逐帧点索引作为统一测试输入。
    with np.load(path) as data:
        keys = ("points", "R_0", "p_0", "R_1", "p_1")
        return tuple(torch.as_tensor(data[key], dtype=torch.float32, device=device) for key in keys)


def summarize(prediction, truth):
    mm, deg = pose_error(prediction, truth)
    # 几何命中同时满足位置和姿态阈值，独立于抓取物理结果。
    return {"mm": mm.mean().item(), "deg": deg.mean().item(),
            "hits": int(((mm <= 5) & (deg <= 5)).sum().item()), "n": len(mm)}


def run(path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    inputs = test_tensors(path, device)
    base = load_model(WEIGHTS, device)
    student = load_model(REFLOW_WEIGHTS, device)
    rows = []
    for name, model in (("Base ODE", base), ("Reflow", student)):
        for method in ("Euler", "RK2"):
            for steps in STEPS:
                batches = [rollout(model, *(item[i:i+32] for item in inputs[:3]), steps, method)
                           for i in range(0, len(inputs[0]), 32)]
                prediction = tuple(torch.cat(values) for values in zip(*batches))
                row = summarize(prediction, inputs[3:])
                row.update(model=name, integrator=method, steps=steps, calls=steps * (2 if method == "RK2" else 1))
                rows.append(row)
                print(row, flush=True)
    lines = ["# 免重训积分器和 Reflow 消融", "",
             f"冻结测试数据 `{path}`。几何命中定义为位置误差 ≤5 mm 且旋转误差 ≤5°。"
             "一步 RK2 真实查询中点，共两次网络调用。此处所有权重固定。", "",
             "| 权重 | 积分器 | 步数 | 网络前向 | 位置 mm | 旋转 ° | 几何命中 |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['model']} | {r['integrator']} | {r['steps']} | {r['calls']} | "
                     f"{r['mm']:.3f} | {r['deg']:.3f} | {r['hits']}/{r['n']} |")
    Path("results/ablation_no_retrain.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    Path("results/ablation_no_retrain.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", type=Path, default=TEST)
    run(parser.parse_args().test)
