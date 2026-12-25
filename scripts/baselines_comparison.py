"""同数据、近似等容量的流形与抓取位姿基线。"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from core.lie_algebra import hat, so3_log, vee
from core.manifold import sample_local_se3_noise, sample_so3_uniform, se3_geodesic_interpolate
from models.vector_field import SE3EquivariantVectorField
from reflow import REFLOW_WEIGHTS
from scripts.ablation_no_retrain import TEST, rollout, summarize, test_tensors
from sim.depth_policy import DATA, WEIGHTS, load_model


OUT = Path("results")
CKPTS = OUT / "baseline_checkpoints"
METHODS = ("manifold_local", "nlerp_local", "manifold_world", "direct_pose")


class WorldField(SE3EquivariantVectorField):
    """容量接近主干的世界坐标消融，额外显式输入当前位姿。"""

    def __init__(self):
        super().__init__()
        self.pose = nn.Linear(12, 256)

    def forward(self, R_t, p_t, points_world, t):
        # 保留表征主干和注意力池化，整个世界坐标直接输入网络。
        feat = self.point_encoder(points_world * 10)
        weights = torch.softmax(self.attn_score(feat), dim=1)
        current = torch.cat((R_t.flatten(1), p_t * 10), dim=-1)
        condition = self.time_embed(t) + self.pose(current)
        hidden = self.input_proj(torch.cat(((feat * weights).sum(1), feat.amax(1), condition), dim=-1))
        v = self.out_head(self.res_blocks(hidden))
        # 直接回归世界线速度以及与监督一致的自身角速度。
        return v[:, :3], v[:, 3:]


class DirectPose(SE3EquivariantVectorField):
    """从点云直接回归世界位姿的逐点 MLP。"""

    def __init__(self):
        super().__init__()
        del self.time_embed
        self.out_head[-1] = nn.Linear(256, 9)

    def forward(self, points):
        # 用均值特征替代时间条件，保留三路聚合与残差头的容量。
        feat = self.point_encoder(points * 10)
        weights = torch.softmax(self.attn_score(feat), dim=1)
        hidden = self.input_proj(torch.cat(((feat * weights).sum(1), feat.amax(1), feat.mean(1)), dim=-1))
        output = self.out_head(self.res_blocks(hidden))
        # 由两个列向量正交化生成合法旋转矩阵，第三列保证右手系。
        x = F.normalize(output[:, 3:6], dim=-1)
        y_raw = output[:, 6:]
        y = F.normalize(y_raw - (x * y_raw).sum(-1, keepdim=True) * x, dim=-1)
        return torch.stack((x, y, torch.cross(x, y, dim=-1)), dim=-1), output[:, :3] / 10


def nlerp(R0, p0, R1, p1, t):
    # q1 是相对旋转的正半球单位四元数，q0 为恒等旋转。
    relative = R0.transpose(-1, -2) @ R1
    w = ((relative.diagonal(dim1=-2, dim2=-1).sum(-1, keepdim=True) + 1) / 4).clamp_min(1e-8).sqrt()
    vector = vee(relative - relative.transpose(-1, -2)) / (4 * w)
    scalar = 1 - t + t * w
    raw_vector = t * vector
    norm_sq = scalar.square() + raw_vector.square().sum(-1, keepdim=True)
    q_w, q_v = scalar / norm_sq.sqrt(), raw_vector / norm_sq.sqrt()
    skew = hat(q_v)
    identity = torch.eye(3, dtype=R0.dtype, device=R0.device)
    rotation = identity + 2 * q_w.unsqueeze(-1) * skew + 2 * (skew @ skew)
    # 对归一化线段求导，体角速度为 2*q1.xyz / ||(1-t)*q0+t*q1||²。
    velocity = p1 - p0
    return R0 @ rotation, p0 + t * velocity, velocity, 2 * vector / norm_sq


def create_model(name, device):
    models = {"direct_pose": DirectPose, "manifold_world": WorldField}
    return models.get(name, SE3EquivariantVectorField)().to(device)


@torch.no_grad()
def predict_all(name, model, inputs):
    # 四种新训练对照的流模型使用统一五步 RK2。Reflow 使用部署的一步欧拉。
    model.eval()
    outputs = []
    for i in range(0, len(inputs[0]), 32):
        points, rotation, position = (array[i:i+32] for array in inputs[:3])
        if name == "direct_pose":
            outputs.append(model(points))
        else:
            steps, integrator = (1, "Euler") if name == "reflow" else (5, "RK2")
            outputs.append(rollout(model, points, rotation, position, steps, integrator))
    return tuple(torch.cat(items) for items in zip(*outputs))


def fit(name, train, val, steps, seed):
    torch.manual_seed(seed)
    device = train[0].device
    model = create_model(name, device)
    parameters = sum(value.numel() for value in model.parameters())
    # 所有对照从头训练，模型初始化之后重置采样种子。
    torch.manual_seed(seed + 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=1e-5)
    best = float("inf")
    selected = 0
    path = CKPTS / f"{name}.pt"
    for step in range(1, steps + 1):
        model.train()
        ids = torch.randint(len(train[0]), (32,), device=device)
        points, R_prior, p_prior, R1, p1 = (array[ids] for array in train)
        if name == "direct_pose":
            R, p = model(points)
            # 对旋转的前两列直接监督，位置按分米量级配平。
            loss = F.mse_loss(10 * p, 10 * p1) + F.mse_loss(R[:, :, :2], R1[:, :, :2])
        else:
            R_noise, p_noise = sample_local_se3_noise(R1, p1, trans_scale=0.03, rot_scale=0.5)
            angle = so3_log(R_prior.transpose(-1, -2) @ R1).norm(dim=-1)
            common = (torch.arange(32, device=device) < 16) & (angle < 1.2)
            R0 = torch.where(common[:, None, None], R_prior, R_noise)
            p0 = torch.where(common[:, None], p_prior, p_noise)
            t = torch.rand(32, 1, device=device).pow(0.75) * 0.98
            interpolation = nlerp if name == "nlerp_local" else se3_geodesic_interpolate
            R_t, p_t, v, omega = interpolation(R0, p0, R1, p1, t)
            v_pred, omega_pred = model(R_t, p_t, points, t)
            loss = F.mse_loss(v_pred, v) + 0.2 * F.l1_loss(v_pred, v)
            loss += F.mse_loss(omega_pred, omega) + 0.2 * F.l1_loss(omega_pred, omega)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        schedule.step()
        if step % 300 == 0 or step == steps:
            metric = summarize(predict_all(name, model, val), val[3:])
            score = metric["mm"] + 65 * np.deg2rad(metric["deg"])
            if score < best:
                best, selected = score, step
                torch.save(model.state_dict(), path)
            print(name, step, metric, flush=True)
    return {"parameters": parameters, "selected": selected, "budget": steps}


def train_all(steps, seed, device):
    CKPTS.mkdir(parents=True, exist_ok=True)
    with np.load(DATA) as data:
        train, val = (
            tuple(torch.as_tensor(data[f"{group}_{key}"], device=device)
                  for key in ("points", "R_0", "p_0", "R_1", "p_1"))
            for group in ("train", "val")
        )
    metadata = {method: fit(method, train, val, steps, seed) for method in METHODS}
    (CKPTS / "training.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def transform(inputs, seed):
    torch.manual_seed(seed + 662)
    points, R0, p0, R1, p1 = inputs
    Q = sample_so3_uniform((len(points),), device=points.device)
    shift = (torch.rand_like(p0) - 0.5) * 0.4
    return (points @ Q.transpose(-1, -2) + shift[:, None], Q @ R0,
            (Q @ p0.unsqueeze(-1)).squeeze(-1) + shift, Q @ R1,
            (Q @ p1.unsqueeze(-1)).squeeze(-1) + shift)


def physical_eval(placement, trial, predictions):
    from time import sleep
    from mujoco import viewer

    from sim.arm_benchmark import contact_sampler, failure_stage
    from sim.env import MugGraspEnv
    from sim.ur5e import UR5eController, ur5e_model

    env = MugGraspEnv(model=ur5e_model())
    arm = UR5eController(env)
    rows = []
    contacts = {}
    try:
        with viewer.launch_passive(env.model, env.data) as window:
            with window.lock():
                window.cam.lookat[:] = (0.20, 0.08, 0.28)
                window.cam.distance = 1.24
                window.cam.azimuth = 130
                window.cam.elevation = -28
            env.on_step = contact_sampler(window, env, arm, contacts)
            for i, (x, y, yaw) in enumerate(placement):
                if not window.is_running():
                    raise SystemExit("可视窗口关闭，物理对照未完成")
                row = {"trial": int(trial[i])}
                for name, (rotations, positions) in predictions.items():
                    # 各方法使用同一落稳状态、网格、联动和控制参数。
                    arm.reset(x, y, yaw)
                    contacts.clear()
                    result = arm.grasp(rotations[i], positions[i])
                    result["stage"] = failure_stage(result)
                    result["contact_penetration_mm"] = contacts.copy()
                    result["clean_success"] = bool(result["success"] and not contacts)
                    row[name] = result
                rows.append(row)
                if (i + 1) % 10 == 0 or i + 1 == len(placement):
                    print(f"基线物理对照 {i + 1}/{len(placement)}", flush=True)
            window.close()
            sleep(0.25)
    finally:
        env.close()
    return rows


def evaluate_all(path, seed, device):
    metadata = json.loads((CKPTS / "training.json").read_text(encoding="utf-8"))
    inputs = test_tensors(path, device)
    rotated = transform(inputs, seed)
    with np.load(path) as data:
        visible = torch.as_tensor(data["visible"], dtype=torch.bool, device=device)
        placement, trial = data["placement"], data["trial"]
    rows = {}
    predictions = {}
    parameter_counts = {}
    methods = (*METHODS, "base_ode", "reflow")
    for name in methods:
        if name in METHODS:
            model = create_model(name, device)
            model.load_state_dict(torch.load(CKPTS / f"{name}.pt", map_location=device, weights_only=True))
        else:
            model = load_model(REFLOW_WEIGHTS if name == "reflow" else WEIGHTS, device)
        parameter_counts[name] = sum(value.numel() for value in model.parameters())
        prediction = predict_all(name, model, inputs)
        predictions[name] = tuple(array.cpu().numpy() for array in prediction)
        rows[name] = {}
        rows[name]["table"] = summarize(prediction, inputs[3:])
        rows[name]["rotated"] = summarize(predict_all(name, model, rotated), rotated[3:])
        for group, selector in (("visible", visible), ("occluded", ~visible)):
            # 由单视角深度是否检测到突出部定义分组。
            rows[name][group] = summarize(tuple(t[selector] for t in prediction),
                                           tuple(t[selector] for t in inputs[3:])) if selector.any() else None
        print(name, rows[name], flush=True)

    # Reflow 已在任务 2 原样执行，复用其逐次物理结果和同一批输入。
    reflow_trials = {r["trial"]: r["reflow_one"]
                     for r in json.loads((OUT / "ur5e_seed42.json").read_text(encoding="utf-8"))["records"]}
    physical = physical_eval(placement, trial, {name: predictions[name] for name in methods if name != "reflow"})
    for row in physical:
        row["reflow"] = reflow_trials[row["trial"]]
        row["reflow"]["clean_success"] = row["reflow"]["success_without_recorded_collision"]
    visible_list = visible.cpu().tolist()
    for name in methods:
        for group, selection in (("all", [True] * len(physical)), ("visible", visible_list),
                                 ("occluded", [not present for present in visible_list])):
            entries = [row[name] for row, include in zip(physical, selection) if include]
            rows[name][f"physics_{group}"] = {
                "n": len(entries), "success": sum(row["success"] for row in entries),
                "clean": sum(row["clean_success"] for row in entries),
            }
        print(name, rows[name]["physics_all"], flush=True)
    payload = {"metrics": rows, "training": metadata, "parameters": parameter_counts}
    (OUT / "baselines_metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (OUT / "baselines_trials.json").write_text(json.dumps(physical, indent=2), encoding="utf-8")

    labels = {"manifold_local": "匹配流形/局部对照", "nlerp_local": "四元数 NLerp",
              "manifold_world": "世界坐标直输入", "direct_pose": "直接位姿 MLP",
              "base_ode": "现有 Base ODE 五步", "reflow": "现有 Reflow 一步"}
    lines = ["# 核心消融与基线比较", "",
             "四个匹配对照从头训练，共用 Phase 2 的 2,048/256 训练和验证帧。优化预算、批大小和采样规则对匹配流模型一致，"
             "均用五步 RK2 推理。现有 Base 与 Reflow 使用已收敛权重。"
             "NLerp 只改变训练路径与该路径的解析速度标签，部署积分保持一致。", "",
             "| 模型 | 参数数 | 验证选中步 | 桌面 mm / ° | 未见整体 SE(3) mm / ° | UR5e 抬杯 | 无异常接触抬杯 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for name in methods:
        r, m = rows[name], metadata.get(name, {})
        a, b, p = r["table"], r["rotated"], r["physics_all"]
        lines.append(f"| {labels[name]} | {parameter_counts[name]:,} | {m.get('selected', '已有')} | "
                     f"{a['mm']:.3f} / {a['deg']:.3f} | {b['mm']:.3f} / {b['deg']:.3f} | "
                     f"{p['success']}/{p['n']} | {p['clean']}/{p['n']} |")
    lines.extend(["", "| 模型 | 检出杯柄误差 mm / ° | 未检出杯柄误差 mm / ° | 检出时抬杯 | 未检出时抬杯 |",
                  "|---|---:|---:|---:|---:|"])
    for name in methods:
        r = rows[name]
        v, h = r["visible"], r["occluded"]
        vp, hp = r["physics_visible"], r["physics_occluded"]
        visible_error = f"{v['mm']:.3f} / {v['deg']:.3f}" if v else "—"
        occluded_error = f"{h['mm']:.3f} / {h['deg']:.3f}" if h else "—"
        lines.append(f"| {labels[name]} | {visible_error} | {occluded_error} | "
                     f"{vp['success']}/{vp['n']} | {hp['success']}/{hp['n']} |")
    lines.extend(["", "未见 SE(3) 试验对同一批点云、起点和专家标签施加相同的随机三维旋转和平移，"
                  "用于几何泛化检查。该坐标变换试验没有让杯子在重力场中倾倒。"
                  "数据每帧只有一个专家标签，遮挡分组用来量化部分可观测性；多模态抓取分布尚无专门样本。",
                  "", "Oracle 参考为先前种子 12501 的独立评估 **94/100**，本表物理行使用种子 42。"])
    (OUT / "baselines_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "evaluate"))
    parser.add_argument("--steps", type=int, default=1800)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test", type=Path, default=TEST)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps 必须大于零")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.action == "train":
        train_all(args.steps, args.seed, device)
    else:
        evaluate_all(args.test, args.seed, device)


if __name__ == "__main__":
    main()
