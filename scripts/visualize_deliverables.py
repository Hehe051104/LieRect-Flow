"""生成流轨迹图和 UR5e 三个不同杯子朝向的无头录像。"""

import argparse
import json
from pathlib import Path
import shutil
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import findfont
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from core.manifold import se3_geodesic_interpolate
from reflow import REFLOW_WEIGHTS
from scripts.ablation_no_retrain import TEST, rollout, test_tensors
from sim.depth_policy import WEIGHTS, load_model
from sim.env import MugGraspEnv
from sim.ur5e import UR5eController, ur5e_model


OUT = Path("results")


def trace(model, inputs, steps, method):
    history = []
    rollout(model, *inputs, steps, method, trace=history)
    return history


def trajectory_figure(base, student, inputs, trials):
    histories = (trace(base, inputs, 5, "RK2"), trace(base, inputs, 10, "RK2"),
                 trace(student, inputs, 1, "Euler"))
    # 选十步路径对端点连线偏离最明显的一帧，作为可视化示例。
    positions = torch.stack([p for _, p in histories[1]])
    times = torch.linspace(0, 1, len(positions), device=positions.device)[:, None, None]
    chord = positions[0] + times * (positions[-1] - positions[0])
    departures = (positions - chord).norm(dim=-1).amax(0)
    index = int(departures.argmax().item())
    origin = positions[0, index].cpu().numpy()
    curves = [np.stack([(p[index].cpu().numpy() - origin) * 1000 for _, p in h]) for h in histories]
    joined = np.concatenate(curves)
    center = (joined.max(0) + joined.min(0)) / 2
    span = max(float(np.ptp(joined, axis=0).max()), 1.0)
    arrow = span * 0.085
    radius = span * 0.67
    figure = plt.figure(figsize=(10, 6.9), layout="constrained")
    ax = figure.add_subplot(projection="3d")
    colors = ("#26768a", "#6650a4", "#d97435")
    labels = ("Base · 5 RK2", "Base · 10 RK2", "Reflow · 1 Euler")

    def triad(R, p):
        # RGB 三轴显示落在世界系的夹爪方向，长度只是图示尺度。
        position = (p.detach().cpu().numpy() - origin) * 1000
        rotation = R.detach().cpu().numpy()
        for axis, color in enumerate(("#c83846", "#269354", "#2362b6")):
            ax.quiver(*position, *(arrow * rotation[:, axis]), color=color,
                      linewidth=1.1, alpha=0.8, arrow_length_ratio=0.24)

    triad(histories[0][0][0][index], histories[0][0][1][index])
    for path, history, color, label in zip(curves, histories, colors, labels):
        ax.plot(*path.T, marker="o", markersize=3, linewidth=2, color=color, label=label)
        # 用相邻积分点之间的测地线表示 t=0.5 时的插值姿态。
        middle = (len(history) - 1) / 2
        low, high = int(np.floor(middle)), int(np.ceil(middle))
        R, p, _, _ = se3_geodesic_interpolate(
            history[low][0][index], history[low][1][index], history[high][0][index],
            history[high][1][index], positions.new_tensor([middle - low]),
        )
        triad(R, p)
        triad(history[-1][0][index], history[-1][1][index])
    for axis, adjust in enumerate((ax.set_xlim, ax.set_ylim, ax.set_zlim)):
        adjust(center[axis] - radius, center[axis] + radius)
    ax.set_box_aspect((1, 1, 1))
    ax.set(xlabel="World ΔX (mm)", ylabel="World ΔY (mm)", zlabel="World ΔZ (mm)")
    ax.view_init(elev=24, azim=-58)
    ax.legend(loc="upper left")
    ax.set_title(f"Flow integration from the same pose · trial {trials[index]}\n"
                 "RGB tool axes at start, midpoint and final pose", loc="left", pad=12)
    figure.savefig(OUT / "trajectory_straightness.png", dpi=195)
    plt.close(figure)
    excursion = float(departures[index].item() * 1000)
    print(f"轨迹图试验 {trials[index]}，十步路径相对等时刻直线最大偏差 {excursion:.3f} mm", flush=True)
    return {"trial": int(trials[index]), "base_timed_chord_max_mm": excursion}


def demo_video(student, inputs, placement, trial, report_path):
    success = {r["trial"] for r in json.loads(report_path.read_text(encoding="utf-8"))["records"]
               if r["reflow_one"]["success"]}
    candidates = [i for i, number in enumerate(trial) if int(number) in success]
    chosen = []
    # 用实测成功记录覆盖三个明显不同的杯柄朝向。
    for ideal in (-120, 0, 120):
        index = min((i for i in candidates if i not in chosen), key=lambda i: abs(np.rad2deg(placement[i, 2]) - ideal))
        chosen.append(index)
    env = MugGraspEnv(model=ur5e_model())
    arm = UR5eController(env)
    width, height, fps = 480, 360, 24
    camera = mujoco.MjvCamera()
    camera.lookat[:] = (0.2, 0.06, 0.24)
    camera.distance = 1.13
    camera.azimuth, camera.elevation = 130, -29
    font = ImageFont.truetype(findfont("DejaVu Sans"), size=14)
    frames, clips = [], []
    try:
        with mujoco.Renderer(env.model, height=height, width=width) as renderer:
            for number, index in enumerate(chosen, 1):
                yaw = float(np.rad2deg(placement[index, 2]))
                label = f"{number}/3  |  UR5e  |  Reflow one-step  |  mug yaw {yaw:+.1f} deg"
                next_frame = 0.0

                def capture():
                    nonlocal next_frame
                    if env.data.time + 1e-9 < next_frame:
                        return
                    renderer.update_scene(env.data, camera=camera)
                    frame = Image.fromarray(renderer.render().copy())
                    draw = ImageDraw.Draw(frame)
                    draw.rectangle((0, 0, width, 34), fill=(18, 29, 37))
                    draw.text((11, 7), label, font=font, fill="white")
                    frames.append(frame)
                    next_frame += 1 / fps

                env.on_step = capture
                arm.reset(*placement[index])
                R, p = rollout(student, *(values[index:index + 1] for values in inputs), 1, "Euler")
                result = arm.grasp(R[0].cpu().numpy(), p[0].cpu().numpy())
                if not result["success"]:
                    raise RuntimeError(f"录像中的试验 {trial[index]} 未复现抬杯: {result}")
                # 最终保持画面，读者可以看清双指与桌面的高度差。
                label = f"{number}/3  |  Lift held  |  {result['min_lift_m'] * 1000:.1f} mm"
                next_frame = env.data.time
                capture()
                frames.extend([frames[-1]] * fps)
                clips.append({"trial": int(trial[index]), "yaw_deg": yaw, "lift_mm": result["min_lift_m"] * 1000})
                print(clips[-1], flush=True)
    finally:
        env.close()
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        output = OUT / "demo_ur5e_reflow.mp4"
        with subprocess.Popen([ffmpeg, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                               "-s", f"{width}x{height}", "-r", str(fps), "-i", "-", "-an",
                               "-c:v", "libx264", "-pix_fmt", "yuv420p", str(output)], stdin=subprocess.PIPE) as proc:
            for frame in frames:
                proc.stdin.write(frame.tobytes())
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError("ffmpeg 编码失败")
    else:
        output = OUT / "demo_ur5e_reflow.gif"
        frames[0].save(output, save_all=True, append_images=frames[1:], duration=round(1000 / fps), loop=0)
    print(f"{output}，{len(frames)} 帧", flush=True)
    return {"path": str(output), "frames": len(frames), "fps": fps, "clips": clips}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", type=Path, default=TEST)
    parser.add_argument("--report", type=Path, default=OUT / "ur5e_seed42.json")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test = test_tensors(args.test, device)[:3]
    with np.load(args.test) as data:
        placement, trials = data["placement"], data["trial"]
    teacher = load_model(WEIGHTS, device)
    student = load_model(REFLOW_WEIGHTS, device)
    metadata = {"trajectory": trajectory_figure(teacher, student, test, trials),
                "video": demo_video(student, test, placement, trials, args.report)}
    (OUT / "visualization_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
