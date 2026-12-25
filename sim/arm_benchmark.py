"""在同一批桌面摆放上对照评估六轴臂的专家目标与点云策略。"""

import argparse
from collections import Counter
import json
from pathlib import Path
from time import sleep

from mujoco import viewer
import numpy as np
import torch

from sim.arm_control import ArmController, arm_model
from sim.depth_policy import WEIGHTS, load_model, observe, placements, predict
from sim.env import MugGraspEnv


RESULTS = Path(__file__).with_name("arm_benchmark_results.json")


def failure_stage(result):
    # 以最早可判定的执行环节归类。碰撞另外记录，可能与任一结果同时出现。
    if result["success"]:
        return "success"
    if "observation_error" in result:
        return "observation"
    if result.get("planning_collision"):
        return "planning_collision"
    if "ik_stage" in result:
        return "ik"
    if result["tracking_mm"] > 3 or result["tracking_deg"] > 5:
        return "tracking"
    if not result["bilateral_at_close"]:
        return "closure"
    return "lift_or_hold"


def contact_sampler(window, env, arm, contacts_mm):
    """创建每个物理步的接触统计与窗口刷新回调。"""
    arm_geoms = arm.arm_geoms
    nonpad_geoms = arm_geoms - env.pad_geoms
    def sample_step():
        # 每个物理步检查接触，窗口只间隔刷新，以免可视化放大评估耗时。
        for contact in env.data.contact:
            if contact.efc_address < 0 or contact.dist >= -0.0002:
                continue
            first, second = int(contact.geom1), int(contact.geom2)
            pair = {first, second}
            if first in arm_geoms and second in arm_geoms:
                kind = "self"
            elif pair & arm.obstacles.keys() and pair & arm_geoms:
                obstacle = next(iter(pair & arm.obstacles.keys()))
                kind = arm.obstacles[obstacle]
            elif pair & env.mug_geoms and pair & nonpad_geoms:
                kind = "mug_nonpad"
            else:
                continue
            # 接触距离为负时代表几何重叠，单位由米换成毫米。
            contacts_mm[kind] = max(contacts_mm.get(kind, 0), -float(contact.dist) * 1000)
        if round(env.data.time / env.model.opt.timestep) % 80 == 0:
            window.sync()
            sleep(0.004)

    return sample_step


def evaluate(window, env, arm, policies, include_expert, count, seed, snapshots=None):
    # 记录执行层的真实接触，使用与规划抽检相同的机械臂几何集合。
    contacts_mm = {}
    env.on_step = contact_sampler(window, env, arm, contacts_mm)
    rng = np.random.default_rng(seed)
    records = []
    for index, (x, y, yaw) in enumerate(placements(rng, count), start=1):
        if not window.is_running():
            raise SystemExit("窗口提前关闭，未生成完整评估记录")
        arm.reset(x, y, yaw)
        record = {"trial": index, "placement_m_rad": [x, y, yaw], "handle_observed": None}
        # 杯柄沿杯体 +X；相机方向从实际落稳的杯心指向相机，均投影到桌面。
        mug = env.data.body("mug")
        mug_rotation = mug.xmat.reshape(3, 3).copy()
        mug_position = mug.xpos.copy()
        handle = mug_rotation[:2, 0]
        view = env.data.camera("depth").xpos[:2] - mug_position[:2]
        cosine = (handle @ view) / (np.linalg.norm(handle) * np.linalg.norm(view))
        record["handle_angle_deg"] = float(np.rad2deg(np.arccos(np.clip(cosine, -1, 1))))
        record["mug_position_m"] = mug_position.tolist()
        record["mug_rotation"] = mug_rotation.tolist()
        if policies:
            try:
                observation = observe(env, rng)
            except ValueError as error:
                for method in policies:
                    record[method] = {"success": False, "observation_error": str(error)}
            else:
                # 所有方法使用同一批 512 个点。专家真值只用于预测后的误差计算。
                record["handle_observed"] = observation[3]
                targets = {
                    method: predict(model, observation, num_steps=steps)
                    for method, (model, steps) in policies.items()
                }
                expert_rotation, expert_position = env.expert_pose()
                if snapshots is not None:
                    # 保存生成当前结果的真实输入，后续消融不再重新采样点。
                    snapshots.append((index, np.array([x, y, yaw]), *observation[:3],
                                      expert_rotation, expert_position, observation[3]))
                for attempt, (method, (target_rotation, target_position)) in enumerate(targets.items()):
                    if attempt:
                        arm.reset(x, y, yaw)
                    contacts_mm.clear()
                    result = arm.grasp(target_rotation, target_position)
                    result["contact_penetration_mm"] = contacts_mm.copy()
                    # 目标误差与控制器的跟踪误差分别记录。
                    result["target_error_mm"] = float(np.linalg.norm(target_position - expert_position) * 1000)
                    cosine = np.clip((np.trace(target_rotation.T @ expert_rotation) - 1) / 2, -1, 1)
                    result["target_error_deg"] = float(np.rad2deg(np.arccos(cosine)))
                    record[method] = result
        if include_expert:
            # 对照实验为专家恢复完全相同的初始物理状态。
            if policies:
                arm.reset(x, y, yaw)
            contacts_mm.clear()
            expert = arm.grasp(*env.expert_pose())
            expert["contact_penetration_mm"] = contacts_mm.copy()
            record["expert"] = expert
        methods = ("expert", *policies) if include_expert else tuple(policies)
        for method in methods:
            result = record[method]
            result["stage"] = failure_stage(result)
            result["success_without_recorded_collision"] = bool(
                result["success"] and not result.get("contact_penetration_mm")
            )
        records.append(record)
        if index % 10 == 0 or index == count:
            print(f"已评估 {index}/{count} 个摆放", flush=True)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=100, help="随机杯子摆放数量")
    parser.add_argument("--seed", type=int, help="摆放与点云下采样种子，Reflow 默认 12501，其余默认 8104")
    parser.add_argument("--output", type=Path, help="逐次评估结果路径")
    parser.add_argument("--ur5e", action="store_true", help="评估 UR5e 工业臂")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--expert-only", action="store_true", help="只评估专家目标，用于底座调试")
    mode.add_argument("--reflow", action="store_true", help="对比教师五步、教师一步和 Reflow 一步")
    mode.add_argument("--reflow-only", action="store_true", help="只执行 Reflow 一步，用于遮挡归因")
    parser.add_argument("--observations", type=Path, help="保存本次推理的实际点云、起点和专家目标")
    parser.add_argument("--base-m", nargs=3, type=float, metavar=("X", "Y", "Z"),
                        help="UR5e 底座世界位置，单位米")
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("--trials 必须大于零")
    if args.base_m is not None and (
        not args.ur5e or not np.isfinite(args.base_m).all() or args.base_m[2] <= 0
    ):
        parser.error("--base-m 需要 --ur5e、有限坐标和正安装高度")
    if (args.reflow or args.reflow_only) and not args.ur5e:
        parser.error("Reflow 评估需要 --ur5e")
    if args.expert_only and args.observations:
        parser.error("只评专家时没有策略点云可保存")
    seed = args.seed if args.seed is not None else (12501 if args.reflow else 8104)
    policies = {}
    if not args.expert_only:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.reflow or args.reflow_only:
            from reflow import REFLOW_WEIGHTS

            student = load_model(REFLOW_WEIGHTS, device)
            if args.reflow:
                teacher = load_model(WEIGHTS, device)
                policies.update(teacher_five=(teacher, 5), teacher_one=(teacher, 1))
            policies["reflow_one"] = (student, 1)
        else:
            policies["tuned"] = (load_model(WEIGHTS, device), 5)
    include_expert = not (args.reflow or args.reflow_only)
    if args.ur5e:
        from sim.ur5e import UR5E_BASE, UR5eController, ur5e_model

        base = tuple(args.base_m) if args.base_m is not None else UR5E_BASE
        env = MugGraspEnv(model=ur5e_model(base))
        arm = UR5eController(env)
        output = args.output or RESULTS.with_name(
            "ur5e_reflow_results.json" if args.reflow or args.reflow_only else "ur5e_benchmark_results.json"
        )
    else:
        env = MugGraspEnv(model=arm_model())
        arm = ArmController(env)
        base = env.model.body(arm.base_name).pos.tolist()
        output = args.output or RESULTS
    snapshots = [] if args.observations else None
    try:
        # 小规模机械臂检查默认使用图形窗口，镜头同时对准底座与杯子。
        with viewer.launch_passive(env.model, env.data) as window:
            with window.lock():
                window.cam.lookat[:] = (0.20, 0.08, 0.28) if args.ur5e else (0.19, 0.03, 0.15)
                window.cam.distance = 1.24 if args.ur5e else 0.82
                window.cam.azimuth = 130
                window.cam.elevation = -28
            records = evaluate(window, env, arm, policies, include_expert, args.trials, seed, snapshots)
            # 给图形线程留出退出时间，避免 WSLg 在进程退出时仍交换缓冲区。
            window.close()
            sleep(0.25)
    finally:
        env.close()

    # 完整跑完才写结果，避免中途关闭窗口后把半份结果当成完整基准。
    report = {
        "robot": "ur5e" if args.ur5e else "custom", "base_m": base, "seed": seed,
        "integration_steps": {method: steps for method, (_, steps) in policies.items()},
        "records": records,
    }
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if args.observations:
        fields = ("trial", "placement", "points", "R_0", "p_0", "R_1", "p_1", "visible")
        np.savez_compressed(args.observations, seed=seed,
                            **{name: np.asarray(data) for name, data in zip(fields, zip(*snapshots))})
    methods = ("expert", *policies) if include_expert else tuple(policies)
    for method in methods:
        rows = [record[method] for record in records]
        stages = Counter(row["stage"] for row in rows)
        contacts = Counter(kind for row in rows for kind in row.get("contact_penetration_mm", {}))
        clean = sum(row["success_without_recorded_collision"] for row in rows)
        print(f"{method} {stages['success']}/{len(rows)} 抬杯成功，{clean}/{len(rows)} 成功且无记录异常接触")
        scored = [row for row in rows if "target_error_mm" in row]
        if scored:
            mm = np.mean([row["target_error_mm"] for row in scored])
            deg = np.mean([row["target_error_deg"] for row in scored])
            print(f"相对专家目标平均误差 {mm:.3f} mm / {deg:.3f} deg，计入 {len(scored)} 个")
        print(f"执行阶段 {dict(stages)}，异常接触场景 {dict(contacts)}")


if __name__ == "__main__":
    main()
