"""将 UR5e 逐次结果转换为失败归因和杯柄角度分桶。"""

import argparse
from collections import Counter
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


CATEGORIES = ("感知/策略偏差", "IK 不可达 / 限位 / 碰撞桌面", "夹爪擦边 / 滑脱", "其他物理异常")
BUCKETS = ("0°–45° 正面", "45°–90° 侧前", "90°–135° 侧后", "135°–180° 背对遮挡")


def cause(row):
    # 先看目标偏差，再看执行阶段。每次失败只分配一个类别。
    if (row["stage"] == "observation" or row.get("target_error_mm", 0) > 15
            or row.get("target_error_deg", 0) > 15):
        return CATEGORIES[0]
    if row["stage"] in ("ik", "planning_collision") or "table" in row.get("contact_penetration_mm", {}):
        return CATEGORIES[1]
    if row["stage"] in ("closure", "lift_or_hold"):
        return CATEGORIES[2]
    return CATEGORIES[3]


def analyze(source):
    report = json.loads(source.read_text(encoding="utf-8"))
    records = report["records"]
    groups = [[] for _ in BUCKETS]
    failed = []
    for record in records:
        # 左闭右开，最后一桶包含 180°。
        angle = record["handle_angle_deg"]
        groups[min(int(angle // 45), 3)].append(record)
        if not record["reflow_one"]["success"]:
            failed.append((record, cause(record["reflow_one"])))
    counts = Counter(label for _, label in failed)
    sizes = [len(group) for group in groups]
    wins = [sum(row["reflow_one"]["success"] for row in group) for group in groups]
    rates = [100 * win / size if size else 0 for win, size in zip(wins, sizes)]

    out = Path("results")
    figure, ax = plt.subplots(figsize=(8.8, 4.7), layout="constrained")
    bars = ax.bar(range(4), rates, color=("#257b78", "#32918a", "#81a55b", "#d58a55"), width=0.66)
    ax.bar_label(bars, labels=[f"{win}/{size}" for win, size in zip(wins, sizes)], padding=5)
    ax.set_xticks(range(4), ("0–45°\nFront", "45–90°\nFront side", "90–135°\nRear side", "135–180°\nBack"))
    ax.set_ylim(0, 109)
    ax.set_ylabel("Physical grasp success (%)")
    ax.set_title(f"UR5e · Reflow one-step · {len(records)} placements · seed {report['seed']}", loc="left")
    ax.grid(axis="y", alpha=0.22)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    figure.savefig(out / "occlusion_bucket_success.png", dpi=190)
    plt.close(figure)

    lines = ["# UR5e Reflow 失败归因与杯柄遮挡分桶", "",
             f"种子 **{report['seed']}**，成功 **{len(records) - len(failed)}/{len(records)}**，失败 **{len(failed)}**。",
             "角度以杯心指向相机的水平向量为参考，与杯柄轴夹角越大越背离相机。",
             "分桶按几何角度，杯柄突出部检测由深度观测另行判定。", "",
             "优先把目标误差大于 15 mm 或 15°、或观测失败的试验归入感知/策略；"
             "再检查 IK、规划碰撞或实际桌面接触，其次检查闭合与抬升，剩余归为其他。"
             "这是互斥的操作性归因，可同时存在多个物理因素。", "",
             "| 归因 | 失败次数 | 占全部失败 |", "|---|---:|---:|"]
    for label in CATEGORIES:
        share = f"{100 * counts[label] / len(failed):.1f}%" if failed else "—"
        lines.append(f"| {label} | {counts[label]} | {share} |")
    lines.extend(["", "| 角度桶 | 成功/试验 | 成功率 | 突出部检出 |", "|---|---:|---:|---:|"])
    for label, win, size, rate, group in zip(BUCKETS, wins, sizes, rates, groups):
        detected = sum(row["handle_observed"] is True for row in group)
        lines.append(f"| {label} | {win}/{size} | {f'{rate:.1f}%' if size else '—'} | {detected}/{size} |")
    lines.extend(["", "| 失败编号 | 角度 | 位置误差 mm | 旋转误差 ° | 实际失败阶段 | 优先归因 |",
                  "|---:|---:|---:|---:|---|---|"])
    for record, label in failed:
        row = record["reflow_one"]
        mm = f"{row['target_error_mm']:.2f}" if "target_error_mm" in row else "—"
        deg = f"{row['target_error_deg']:.2f}" if "target_error_deg" in row else "—"
        lines.append(f"| {record['trial']} | {record['handle_angle_deg']:.1f}° | {mm} | {deg} | {row['stage']} | {label} |")
    (out / "failure_analysis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"成功 {len(records) - len(failed)}/{len(records)}，失败原因 {dict(counts)}，分桶 {list(zip(wins, sizes))}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("results/ur5e_seed42.json"))
    analyze(parser.parse_args().source)
