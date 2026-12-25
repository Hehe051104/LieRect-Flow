"""悬浮夹爪抓杯场景。命令行默认打开 MuJoCo 可视窗口。"""

import argparse
from pathlib import Path
from threading import Event
from time import monotonic, sleep

import mujoco
import numpy as np


class MugGraspEnv:
    def __init__(self, on_step=None, model=None):
        # model 存放场景常量，data 存放当前仿真状态和控制量。
        self.model = model if model is not None else mujoco.MjModel.from_xml_path(
            str(Path(__file__).with_name("mug_grasp.xml"))
        )
        self.data = mujoco.MjData(self.model)
        self.mug_qpos = self.model.joint("mug_free").qposadr[0]
        self.mug_geoms = {self.model.geom(name).id for name in ("mug_body", "mug_handle")}
        self.pad_geoms = {self.model.geom(name).id for name in ("left_pad", "right_pad")}
        self.renderer = None
        # 演示时每个物理步可以通知查看器，批量运行时保持快速步进。
        self.on_step = on_step

    def reset(self, x=0.0, y=0.0, yaw=0.0, initialize=None):
        """重置桌面摆放的平移与偏航角，再让水杯在重力下落稳。"""
        mujoco.mj_resetData(self.model, self.data)
        pose = self.data.qpos[self.mug_qpos:self.mug_qpos + 7]
        pose[:2] = (x, y)
        # 自由关节使用 xyz 位置和 wxyz 四元数，yaw 的单位是弧度。
        pose[3:] = (np.cos(yaw / 2), 0, 0, np.sin(yaw / 2))
        # 机械臂在杯子落稳前设置待机关节位置和保持指令。
        if initialize is not None:
            initialize()
        self._step(0.4)

    def expert_pose(self):
        """从仿真真值生成专家位姿，用于物理基准与训练标注。"""
        mug = self.data.body("mug")
        rotation = mug.xmat.reshape(3, 3)
        # 与合成数据共用杯体坐标约定，夹爪局部 +X 朝向杯柄。
        return rotation @ np.diag([-1.0, -1.0, 1.0]), mug.xpos + rotation @ [0.065, 0, 0]

    def capture_depth(self):
        """采集可供计时或回放的深度图和分割图。"""
        if self.renderer is None:
            self.renderer = mujoco.Renderer(self.model, height=240, width=320)
        renderer = self.renderer
        mujoco.mj_forward(self.model, self.data)
        renderer.update_scene(self.data, camera="depth")
        # 深度是沿相机光轴的距离，分割图只用于筛选可见杯面像素。
        renderer.enable_depth_rendering()
        depth = renderer.render()
        renderer.disable_depth_rendering()
        renderer.enable_segmentation_rendering()
        segmentation = renderer.render()
        renderer.disable_segmentation_rendering()
        return depth, segmentation

    def points_world(self, frame=None):
        """从当前相机或预采集帧反投影可见杯面。"""
        depth, segmentation = self.capture_depth() if frame is None else frame
        mug_mask = (
            (segmentation[..., 1] == mujoco.mjtObj.mjOBJ_GEOM)
            & np.isin(segmentation[..., 0], tuple(self.mug_geoms))
            & np.isfinite(depth)
            & (depth > 0)
        )
        row, col = np.nonzero(mug_mask)
        camera = self.model.camera("depth")
        camera_data = self.data.camera("depth")
        height, width = depth.shape
        # 从垂直视场角换算像素焦距，像素中心距边缘半个像素。
        focal = height / (2 * np.tan(np.deg2rad(camera.fovy[0]) / 2))
        z = depth[row, col]
        # 图像行向下，相机 +Y 向上，视线沿相机 -Z。
        points_camera = np.column_stack((
            (col + 0.5 - width / 2) * z / focal,
            (height / 2 - row - 0.5) * z / focal,
            -z,
        ))
        # 行向量右乘相机旋转矩阵的转置，再加上相机世界位置。
        return (points_camera @ camera_data.xmat.reshape(3, 3).T + camera_data.xpos).astype(np.float32)

    def grasp(self, rotation, position):
        """执行接近、闭合、抬起和保持，并返回成功判据与诊断量。"""
        self.data.ctrl[:] = 0
        # 悬浮夹爪用 mocap 驱动。关节机械臂复用观察和成功判据。
        mocap_id = self.model.body("gripper_target").mocapid[0]
        gripper_qpos = self.model.joint("gripper_free").qposadr[0]
        position = np.asarray(position, dtype=np.float64)
        # 预抓取点位于目标局部 -X 方向，接近过程沿局部 +X。
        start = position - 0.08 * rotation[:, 0]
        quaternion = np.empty(4)
        mujoco.mju_mat2Quat(quaternion, np.ascontiguousarray(rotation, dtype=np.float64).reshape(9))
        self.data.mocap_pos[mocap_id] = start
        self.data.mocap_quat[mocap_id] = quaternion
        # 仅在预抓取初始化时直接设置手掌状态，后续运动交给物理约束。
        pose = self.data.qpos[gripper_qpos:gripper_qpos + 7]
        pose[:3] = start
        pose[3:] = quaternion
        self._step(0.08)
        initial_z = float(self.data.body("mug").xpos[2])
        self._move(start, position, 0.4)
        # 两指同时闭合。抬升时仍维持该伺服设定值。
        self.data.ctrl[:] = 0.023
        self._step(0.35)
        self._move(position, position + [0, 0, 0.15], 0.75)
        return self._hold_result(initial_z)

    def _hold_result(self, initial_z):
        # 每隔 20 ms 检查一次，在 0.4 秒保持期统计最小杯体抬升量。
        min_lift = float("inf")
        bilateral_hold = True
        for _ in range(20):
            self._step(0.02)
            lift = float(self.data.body("mug").xpos[2]) - initial_z
            min_lift = min(min_lift, lift)
            bilateral_hold &= self._mug_pad_contacts() == self.pad_geoms
        return {
            "success": min_lift >= 0.08 and bilateral_hold,
            "min_lift_m": min_lift,
            "bilateral_hold": bilateral_hold,
        }

    def _step(self, duration):
        # 仿真以物理秒计时。前向更新保证碰撞、位姿与当前状态对齐。
        steps = round(duration / self.model.opt.timestep)
        if self.on_step is None:
            mujoco.mj_step(self.model, self.data, nstep=steps)
        else:
            for _ in range(steps):
                mujoco.mj_step(self.model, self.data)
                self.on_step()
        mujoco.mj_forward(self.model, self.data)

    def _move(self, start, end, duration):
        # 三次插值使接近和抬升的起止速度为零。
        steps = round(duration / self.model.opt.timestep)
        mocap_id = self.model.body("gripper_target").mocapid[0]
        for index in range(1, steps + 1):
            u = index / steps
            alpha = u * u * (3 - 2 * u)
            self.data.mocap_pos[mocap_id] = start + alpha * (end - start)
            mujoco.mj_step(self.model, self.data)
            if self.on_step is not None:
                self.on_step()
        mujoco.mj_forward(self.model, self.data)

    def _mug_pad_contacts(self):
        # 只记录与杯体之间确实存在正法向力的夹垫。
        pads = set()
        force = np.empty(6)
        for index, contact in enumerate(self.data.contact):
            pair = {contact.geom1, contact.geom2}
            if pair & self.mug_geoms and pair & self.pad_geoms:
                mujoco.mj_contactForce(self.model, self.data, index, force)
                if force[0] > 0:
                    pads.update(pair & self.pad_geoms)
        return pads

    def close(self):
        # 释放渲染器和 EGL 上下文，纯物理运行时无需渲染器。
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None


def main():
    parser = argparse.ArgumentParser(description="观察悬浮平行夹爪的专家抓杯过程")
    parser.add_argument("--yaw-deg", type=float, default=0, help="杯子的初始偏航角（度）")
    parser.add_argument("--x-mm", type=float, default=0, help="杯子沿世界 X 的摆放偏移（毫米）")
    parser.add_argument("--y-mm", type=float, default=0, help="杯子沿世界 Y 的摆放偏移（毫米）")
    parser.add_argument("--offset-y-mm", type=float, default=0, help="抓取目标沿世界 Y 的偏移（毫米）")
    parser.add_argument("--headless", action="store_true", help="运行批量检查用的无头模式")
    arm_choice = parser.add_mutually_exclusive_group()
    arm_choice.add_argument("--arm", action="store_true", help="使用自建六轴机械臂")
    arm_choice.add_argument("--ur5e", action="store_true", help="使用 Menagerie 的 UR5e 工业臂")
    parser.add_argument("--base-m", nargs=3, type=float, metavar=("X", "Y", "Z"),
                        help="UR5e 底座世界位置，单位米，Z 为台面上方高度")
    parser.add_argument("--policy", choices=("expert", "prior", "phase1", "tuned", "tuned-one", "reflow"),
                        help="选择专家、深度先验、速度场五步、原模型一步或 Reflow 一步")
    parser.add_argument("--show-points", action="store_true", help="叠加抓取开始时的 512 个深度点")
    args = parser.parse_args()
    if args.base_m is not None and (
        not args.ur5e or not np.isfinite(args.base_m).all() or args.base_m[2] <= 0
    ):
        parser.error("--base-m 需要 --ur5e、有限坐标和正安装高度")
    # UR5e 默认展示专家流程。传入 --policy tuned 时执行实际点云策略。
    args.policy = args.policy or ("tuned" if args.arm else "expert")
    controller = None
    if args.ur5e:
        from sim.ur5e import UR5eController, ur5e_model

        env = MugGraspEnv(model=ur5e_model(args.base_m))
        controller = UR5eController(env)
    elif args.arm:
        from sim.arm_control import ArmController, arm_model

        env = MugGraspEnv(model=arm_model())
        controller = ArmController(env)
    else:
        env = MugGraspEnv()
    placement = (args.x_mm / 1000, args.y_mm / 1000, np.deg2rad(args.yaw_deg))
    executor = controller if controller is not None else env
    model = None
    if args.policy in ("phase1", "tuned", "tuned-one", "reflow"):
        import torch
        from sim.depth_policy import BASE, WEIGHTS, load_model

        # 演示和盲测读取相同权重，网络仅负责积分目标位姿。
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        weights = BASE if args.policy == "phase1" else WEIGHTS
        if args.policy == "reflow":
            from reflow import REFLOW_WEIGHTS

            weights = REFLOW_WEIGHTS
        model = load_model(weights, device)

    def run_trial(window=None):
        # 每次回放从相同的桌面摆放开始，仅按参数移动抓取目标。
        executor.reset(*placement)
        observation = None
        if args.policy != "expert" or args.show_points:
            from sim.depth_policy import observe, predict

            observation = observe(env, np.random.default_rng(8105))
            print(f"深度先验检测到杯柄突出部 {observation[3]}", flush=True)
        if args.policy == "expert":
            rotation, position = env.expert_pose()
        elif model is None:
            rotation, position = observation[1:3]
        else:
            # 一步模式沿 t=0 的速度做一次指数映射更新。
            steps = 1 if args.policy in ("tuned-one", "reflow") else 5
            rotation, position = predict(model, observation, num_steps=steps)
        if window is not None and args.show_points:
            # 青色点固定在抓取开始时的观测坐标，可对照杯子抬起后的位置。
            with window.lock():
                scene = window.user_scn
                points = observation[0][:scene.maxgeom]
                scene.ngeom = len(points)
                for index, point in enumerate(points):
                    mujoco.mjv_initGeom(
                        scene.geoms[index], mujoco.mjtGeom.mjGEOM_SPHERE,
                        np.full(3, 0.0012), point.astype(np.float64), np.eye(3).ravel(),
                        np.array([0.05, 0.9, 1.0, 0.85], dtype=np.float32),
                    )
        position[1] += args.offset_y_mm / 1000
        return executor.grasp(rotation, position)

    try:
        if args.headless:
            # 无头模式顺带验证点云渲染，显式通过 MUJOCO_GL 选择后端。
            executor.reset(*placement)
            points = env.points_world()
            print(f"可见杯面点数 {len(points)}", flush=True)
            result = run_trial()
            print(f"抓取结果 {result}", flush=True)
            return 0 if len(points) and result["success"] else 1

        # 被动查看器只显示状态，接近、闭合与抬升仍由同一套物理代码驱动。
        from mujoco import viewer

        replay = Event()

        def handle_key(keycode):
            # GLFW 的 R 键码等于大写字母 R 的编码。
            if keycode == ord("R"):
                replay.set()

        with viewer.launch_passive(env.model, env.data, key_callback=handle_key) as window:
            # 把初始自由相机对准抓取区域，人仍可以拖动和缩放。
            with window.lock():
                if args.ur5e:
                    window.cam.lookat[:] = (0.20, 0.08, 0.28)
                    window.cam.distance = 1.24
                elif args.arm:
                    window.cam.lookat[:] = (0.19, 0.03, 0.15)
                    window.cam.distance = 0.82
                else:
                    window.cam.lookat[:] = (0.03, 0, 0.10)
                    window.cam.distance = 0.42
                window.cam.azimuth = 130
                window.cam.elevation = -28
            print("MuJoCo 演示已打开。抓取完成后按 R 重放，关闭窗口退出。", flush=True)
            while window.is_running():
                start_time = monotonic()
                next_frame = 0.0

                def show_step():
                    nonlocal next_frame
                    # 每 1/60 个仿真秒刷新一次，按半速播放以便看清手指闭合。
                    if env.data.time >= next_frame and window.is_running():
                        window.sync()
                        next_frame += 1 / 60
                        sleep(max(0, start_time + 2 * env.data.time - monotonic()))

                env.on_step = show_step
                result = run_trial(window)
                print(f"抓取结果 {result}", flush=True)
                # 保持在最终画面，等待用户观察、转动相机或按键重放。
                while window.is_running() and not replay.wait(0.03):
                    window.sync()
                replay.clear()
        return 0
    finally:
        env.close()


if __name__ == "__main__":
    raise SystemExit(main())
