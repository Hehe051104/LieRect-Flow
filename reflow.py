"""在 SO(3) × R³ 上把五步教师蒸馏成一步速度场。"""

import argparse

import numpy as np
import torch
import torch.nn.functional as F

from core.lie_algebra import so3_log
from core.manifold import se3_geodesic_interpolate
from inference import integrate_pose
from sim.depth_policy import DATA, ROOT, WEIGHTS, load_model


REFLOW_WEIGHTS = ROOT / "checkpoints" / "lierect_flow_reflow.pt"
TEACHER_STEPS = 5


@torch.no_grad()
def endpoints(model, condition, steps):
    # 逐批推理，整套点云无需一次堆到网络中间层。
    points, rotation, position = condition
    pairs = [
        integrate_pose(model, points[i:i+64], rotation[i:i+64], position[i:i+64], steps)
        for i in range(0, len(points), 64)
    ]
    return tuple(torch.cat(values) for values in zip(*pairs))


def pose_errors(prediction, reference):
    # 平移用欧氏距离，旋转用相对旋转的短弧角。
    R, p = prediction
    R_ref, p_ref = reference
    mm = (p - p_ref).norm(dim=-1).mean().item() * 1000
    rad = so3_log(R.transpose(-1, -2) @ R_ref).norm(dim=-1).mean().item()
    return mm, np.rad2deg(rad)


def train(steps, seed):
    if steps < 1:
        raise ValueError("训练步数必须大于零")
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    teacher = load_model(WEIGHTS, device)
    with np.load(DATA) as dataset:
        # 只加载原训练/验证点云与观测起点，监督来自教师终点。
        train_inputs, val_inputs = (
            tuple(torch.from_numpy(dataset[f"{split}_{key}"]).to(device)
                  for key in ("points", "R_0", "p_0"))
            for split in ("train", "val")
        )
    train_target = endpoints(teacher, train_inputs, TEACHER_STEPS)
    val_target = endpoints(teacher, val_inputs, TEACHER_STEPS)
    for name, inputs, target in (("train", train_inputs, train_target), ("val", val_inputs, val_target)):
        # 用迹检查角度是否在主值区间内部，避免在接近半圈处构造测地线标签。
        relative = inputs[1].transpose(-1, -2) @ target[0]
        cosine = (relative.diagonal(dim1=-2, dim2=-1).sum(dim=-1) - 1) / 2
        max_angle = torch.rad2deg(cosine.clamp(-1, 1).acos()).max().item()
        if not np.isfinite(max_angle) or max_angle >= 170:
            raise ValueError(f"{name} 教师轨迹转角 {max_angle:.2f}° 超出蒸馏范围")
        print(f"{name} 教师配对 {len(inputs[0])} 个，最大相对转角 {max_angle:.2f}°", flush=True)
    mm, deg = pose_errors(endpoints(teacher, val_inputs, 1), val_target)
    print(f"验证集原模型一步对五步的终点偏差 {mm:.3f} mm / {deg:.3f} deg", flush=True)

    # 从教师权重热启动，学生输出仍然是世界线速度和自身角速度。
    student = load_model(WEIGHTS, device)
    optimizer = torch.optim.AdamW(student.parameters(), lr=1e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=3e-6)
    best = float("inf")
    best_step = 0
    batch = 48
    for step in range(1, steps + 1):
        student.train()
        index = torch.randint(len(train_inputs[0]), (batch,), device=device)
        points, R_0, p_0, R_1, p_1 = (
            array[index] for array in (*train_inputs, *train_target)
        )
        # 半批覆盖原有时间域，半批直接监督一步部署所用的 t=0。
        t = torch.rand(batch, 1, device=device).pow(0.75) * 0.98
        t[:batch // 2] = 0
        R_t, p_t, v, omega = se3_geodesic_interpolate(R_0, p_0, R_1, p_1, t)
        v_pred, omega_pred = student(R_t, p_t, points, t)
        loss = F.mse_loss(v_pred, v) + 0.2 * F.l1_loss(v_pred, v)
        loss += F.mse_loss(omega_pred, omega) + 0.2 * F.l1_loss(omega_pred, omega)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        scheduler.step()

        if step == 1 or step % 300 == 0 or step == steps:
            student.eval()
            mm, deg = pose_errors(endpoints(student, val_inputs, 1), val_target)
            # 按一步能否到达老师终点选权重，角度乘 65 mm 转成抓取尺度的位移。
            score = mm + np.deg2rad(deg) * 65
            if score < best:
                best = score
                best_step = step
                torch.save(student.state_dict(), REFLOW_WEIGHTS)
            print(f"{step}/{steps} loss {loss.item():.5f} val {mm:.3f} mm / {deg:.3f} deg", flush=True)
    print(f"选中第 {best_step} 步，权重保存至 {REFLOW_WEIGHTS}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=2400, help="优化步数")
    parser.add_argument("--seed", type=int, default=13021, help="训练随机种子")
    args = parser.parse_args()
    train(args.steps, args.seed)


if __name__ == "__main__":
    main()
