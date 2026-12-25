"""单视角数据采集、速度场微调与桌面盲测。"""

import argparse
import json
from pathlib import Path
from time import sleep

import numpy as np
import torch
import torch.nn.functional as F

from core.lie_algebra import so3_log
from core.manifold import sample_local_se3_noise, se3_geodesic_interpolate
from inference import integrate_pose
from models.vector_field import SE3EquivariantVectorField


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "sim" / "depth_dataset.npz"
BASE = ROOT / "checkpoints" / "lierect_flow.pt"
WEIGHTS = ROOT / "checkpoints" / "lierect_flow_depth.pt"
RESULTS = ROOT / "sim" / "phase2_results.json"


def observe(env, rng, frame=None):
    """从当前深度和已标定相机求观测起点，再抽取 512 点供网络使用。"""
    points = env.points_world(frame)
    if len(points) < 512:
        raise ValueError(f"杯面深度点不足，仅有 {len(points)} 个点")

    # 桌面 z=0。杯柄最低约 z=20 mm，拟合其下方的圆柱截面可避开杯柄。
    rim = points[(points[:, 2] > 0.005) & (points[:, 2] < 0.018), :2]
    if len(rim) < 6:
        raise ValueError("无法从桌面附近的深度点拟合杯身")
    origin = rim.mean(axis=0)
    local = rim - origin
    # 展开圆方程，线性拟合截面中心，再平移回世界系。
    system = np.column_stack((2 * local, np.ones(len(local))))
    coeff, _, rank, _ = np.linalg.lstsq(system, np.sum(local**2, axis=1), rcond=None)
    if rank != 3:
        raise ValueError("圆柱截面拟合退化")
    center = origin + coeff[:2]

    # 杯身半径 40 mm。用半径超过 43 mm 的观测点估计杯柄朝向。
    offsets = points[:, :2] - center
    handle = offsets[np.linalg.norm(offsets, axis=1) > 0.043]
    has_handle = len(handle) >= 5
    if has_handle:
        direction = handle.mean(axis=0)
    else:
        # 看不到杯柄时，背向相机是桌面场景的粗先验，仍计入总体盲测。
        direction = center - env.data.camera("depth").xpos[:2]
    direction /= np.linalg.norm(direction)
    dx, dy = direction
    rotation = np.array([[-dx, dy, 0], [-dy, -dx, 0], [0, 0, 1]], dtype=np.float32)
    # 状态先验仅用观测与已知桌面/杯体尺寸。专家位姿从此函数之外取。
    position = np.array([*(center + 0.065 * direction), 0.05], dtype=np.float32)
    sample = points[rng.choice(len(points), 512, replace=False)]
    return sample, rotation, position, has_handle


def placements(rng, count):
    # 与专家物理基准采用同一摆放范围，分别使用独立随机种子。
    return np.column_stack((rng.uniform(-0.12, 0.12, (count, 2)), rng.uniform(-np.pi, np.pi, count)))


def collect():
    from sim.env import MugGraspEnv

    env = MugGraspEnv()
    arrays = {}
    try:
        # 固定分割以便复查。独立的盲测摆放不进入这个文件。
        for name, seed, count in (("train", 8101, 2048), ("val", 8102, 256)):
            rng = np.random.default_rng(seed)
            samples = []
            for x, y, yaw in placements(rng, count):
                env.reset(x, y, yaw)
                point_cloud, R_0, p_0, visible = observe(env, rng)
                R_1, p_1 = env.expert_pose()
                samples.append((point_cloud, R_0, p_0, R_1, p_1, visible))
            for key, values in zip(("points", "R_0", "p_0", "R_1", "p_1", "visible"), zip(*samples)):
                arrays[f"{name}_{key}"] = np.asarray(values, dtype=np.bool_ if key == "visible" else np.float32)
            print(f"{name} {count} 帧，估计可见杯柄 {arrays[f'{name}_visible'].sum()} 帧", flush=True)
        np.savez_compressed(DATA, **arrays)
    finally:
        env.close()


def load_model(path, device):
    # 两个阶段复用同一个网络结构。微调权重与原始合成权重分别保存。
    model = SE3EquivariantVectorField().to(device)
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return model.eval()


def fit(steps):
    if steps < 1:
        raise ValueError("训练步数必须大于零")
    torch.manual_seed(8103)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with np.load(DATA) as dataset:
        keys = ("points", "R_0", "p_0", "R_1", "p_1")
        train, val = (
            tuple(torch.from_numpy(dataset[f"{split}_{key}"]).to(device) for key in keys)
            for split in ("train", "val")
        )
    model = load_model(BASE, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=5e-6)
    best = float("inf")
    for step in range(1, steps + 1):
        model.train()
        indices = torch.randint(len(train[0]), (32,), device=device)
        points, R_prior, p_prior, R_1, p_1 = (array[indices] for array in train)
        # 半批使用部署时的观测先验，半批保留夹爪局部扰动训练。
        # 观测先验只有在专家附近时才作为训练起点，避免跨割迹监督。
        R_noise, p_noise = sample_local_se3_noise(R_1, p_1, trans_scale=0.03, rot_scale=0.5)
        angle = so3_log(R_prior.transpose(-1, -2) @ R_1).norm(dim=-1)
        near_prior = (torch.arange(len(indices), device=device) < 16) & (angle < 1.2)
        R_0 = torch.where(near_prior[:, None, None], R_prior, R_noise)
        p_0 = torch.where(near_prior[:, None], p_prior, p_noise)
        t = torch.rand(len(indices), 1, device=device).pow(0.75) * 0.98
        R_t, p_t, v, omega = se3_geodesic_interpolate(R_0, p_0, R_1, p_1, t)
        v_pred, omega_pred = model(R_t, p_t, points, t)
        loss = F.mse_loss(v_pred, v) + 0.2 * F.l1_loss(v_pred, v)
        loss += F.mse_loss(omega_pred, omega) + 0.2 * F.l1_loss(omega_pred, omega)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        scheduler.step()

        if step == 1 or step % 300 == 0 or step == steps:
            model.eval()
            # 只用验证集的观测起点，按物理位姿误差选择 checkpoint。
            points, R_0, p_0, R_1, p_1 = val
            with torch.no_grad():
                endpoints = [
                    integrate_pose(model, points[i:i+32], R_0[i:i+32], p_0[i:i+32], 5)
                    for i in range(0, len(points), 32)
                ]
                R = torch.cat([item[0] for item in endpoints])
                p = torch.cat([item[1] for item in endpoints])
                mm = (p - p_1).norm(dim=-1).mean().item() * 1000
                deg = torch.rad2deg(so3_log(R.transpose(-1, -2) @ R_1).norm(dim=-1)).mean().item()
            # 同时看毫米与度，使用杯柄 65 mm 力臂把旋转误差近似换成毫米。
            score = mm + np.deg2rad(deg) * 65
            if score < best:
                best = score
                torch.save(model.state_dict(), WEIGHTS)
            print(f"{step}/{steps}  loss {loss.item():.5f}  val {mm:.2f} mm / {deg:.2f} deg", flush=True)


def predict(model, observation, num_steps=5):
    points, rotation, position, _ = observation
    device = next(model.parameters()).device
    # 盲测积分只接触点云和由该点云算出的起点。
    tensors = [torch.from_numpy(array).unsqueeze(0).to(device) for array in (points, rotation, position)]
    R, p = integrate_pose(model, *tensors, num_steps=num_steps)
    return R[0].cpu().numpy(), p[0].cpu().numpy()


def evaluate(window, env):
    # 观测 100 个独立随机场景。每个方法从同一物理初态开始。
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base = load_model(BASE, device)
    tuned = load_model(WEIGHTS, device)
    rng = np.random.default_rng(8104)
    records = []
    for index, (x, y, yaw) in enumerate(placements(rng, 100), start=1):
        if not window.is_running():
            raise SystemExit("查看器提前关闭，未完成 100 次盲测")
        env.reset(x, y, yaw)
        observation = observe(env, rng)
        targets = {
            "prior": observation[1:3],
            "phase1": predict(base, observation),
            "tuned": predict(tuned, observation),
        }
        record = {"trial": index, "placement": [x, y, yaw], "handle_observed": observation[3]}
        # 专家位姿只用于在预测完成后计算几何误差。
        R_1, p_1 = env.expert_pose()
        for name, (R, p) in targets.items():
            env.reset(x, y, yaw)
            result = env.grasp(R, p)
            result["position_mm"] = float(np.linalg.norm(p - p_1) * 1000)
            cosine = np.clip((np.trace(R.T @ R_1) - 1) / 2, -1, 1)
            result["rotation_deg"] = float(np.rad2deg(np.arccos(cosine)))
            record[name] = result
        records.append(record)
        if index % 20 == 0:
            print(f"已评估 {index}/100 个摆放", flush=True)
    RESULTS.write_text(json.dumps(records, indent=2), encoding="utf-8")
    for subset in (records, [r for r in records if r["handle_observed"]], [r for r in records if not r["handle_observed"]]):
        for key in ("prior", "phase1", "tuned"):
            rows = [r[key] for r in subset]
            count = sum(row["success"] for row in rows)
            print(f"{key:<6} {count}/{len(rows)}  "
                  f"{np.mean([r['position_mm'] for r in rows]):.2f} mm / "
                  f"{np.mean([r['rotation_deg'] for r in rows]):.2f} deg")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("collect", "fit", "evaluate"))
    parser.add_argument("--steps", type=int, default=2400)
    args = parser.parse_args()
    if args.action == "fit":
        fit(args.steps)
    elif args.action == "collect":
        collect()
    else:
        # 盲测默认打开窗口，每隔若干物理步更新一次，批量速度高于演示。
        from mujoco import viewer
        from sim.env import MugGraspEnv

        env = MugGraspEnv()
        try:
            with viewer.launch_passive(env.model, env.data) as window:
                def show():
                    # 限制同步频率，避免每个 2 ms 物理步都将状态复制到窗口。
                    if round(env.data.time / env.model.opt.timestep) % 80 == 0:
                        window.sync()
                        sleep(0.005)

                env.on_step = show
                evaluate(window, env)
        finally:
            env.close()


if __name__ == "__main__":
    main()
