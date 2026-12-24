"""六轴机械臂的末端逆运动学与关节位置伺服。"""

from pathlib import Path
from xml.etree import ElementTree

import mujoco
import numpy as np


JOINTS = ("base_yaw", "shoulder", "elbow", "wrist_pitch", "wrist_roll", "wrist_yaw")
DRIVES = ("drive_base", "drive_shoulder", "drive_elbow", "drive_pitch", "drive_roll", "drive_yaw")
HOME = np.array([-0.35, -1.5, 2.45, -0.95, 0.0, 0.35])


def arm_model():
    # 复制原物理场景的杯子、相机和夹指，把原手掌装到腕部工具座。
    folder = Path(__file__).parent
    scene = ElementTree.parse(folder / "mug_grasp.xml").getroot()
    arm = ElementTree.parse(folder / "arm.xml").getroot()
    world = scene.find("worldbody")
    hand = world.find("body[@name='gripper']")
    world.remove(hand)
    world.remove(world.find("body[@name='gripper_target']"))
    scene.remove(scene.find("equality"))
    hand.remove(hand.find("freejoint"))
    hand.set("pos", "0 0 0")
    arm.find(".//body[@name='arm_tool']").append(hand)
    world.extend(arm.find("worldbody"))
    scene.find("actuator").extend(arm.find("actuator"))
    return mujoco.MjModel.from_xml_string(ElementTree.tostring(scene, encoding="unicode"))


class ArmController:
    def __init__(self, env):
        self.env = env
        self.model = env.model
        self.data = env.data
        # 规划用独立状态做正运动学，IK 迭代不会移动正在显示的机械臂。
        self.kinematics = mujoco.MjData(self.model)
        self.tool = self.model.site("tool_center").id
        joints = [self.model.joint(name) for name in JOINTS]
        self.qpos = np.array([joint.qposadr[0] for joint in joints])
        self.dofs = np.array([joint.dofadr[0] for joint in joints])
        self.limits = np.array([joint.range for joint in joints])
        self.drives = [self.model.actuator(name).id for name in DRIVES]
        self.fingers = [self.model.actuator(name).id for name in ("left_close", "right_close")]

    def reset(self, x, y, yaw):
        # 先重置状态，再在杯子落稳期间持续发送待机关节目标。
        def initialize():
            self.data.qpos[self.qpos] = HOME
            self.data.ctrl[self.drives] = HOME

        self.env.reset(x, y, yaw, initialize)

    def _ik(self, goal_rotation, goal_position, seed):
        # Jacobian 的上三行对应世界线速度，下三行对应世界角速度。
        jac_p = np.zeros((3, self.model.nv))
        jac_r = np.zeros_like(jac_p)
        quat = np.empty(4)
        angular = np.empty(3)
        q = seed.copy()
        for _ in range(100):
            self.kinematics.qpos[self.qpos] = q
            mujoco.mj_forward(self.model, self.kinematics)
            position_error = goal_position - self.kinematics.site_xpos[self.tool]
            current = self.kinematics.site_xmat[self.tool].reshape(3, 3)
            relative = goal_rotation @ current.T
            mujoco.mju_mat2Quat(quat, np.ascontiguousarray(relative).ravel())
            # 取最短轴角分支，得到世界系角度残差。
            if quat[0] < 0:
                quat *= -1
            mujoco.mju_quat2Vel(angular, quat, 1.0)
            if np.linalg.norm(position_error) < 0.0002 and np.linalg.norm(angular) < 0.002:
                return q
            mujoco.mj_jacSite(self.model, self.kinematics, jac_p, jac_r, self.tool)
            # 用 100 mm 力臂统一平移与旋转的尺度。阻尼抑制近奇异位姿的关节跳变。
            jac = np.vstack((jac_p[:, self.dofs], 0.1 * jac_r[:, self.dofs]))
            error = np.r_[position_error, 0.1 * angular]
            delta = jac.T @ np.linalg.solve(jac @ jac.T + 0.003**2 * np.eye(6), error)
            q = np.clip(q + np.clip(delta, -0.12, 0.12), *self.limits.T)
        raise ValueError("末端路点的逆运动学未收敛")

    def _path(self, rotation, start, end, seed):
        # 每个路点以前一个解作为初值，在同一条关节分支上连续求解。
        path = [seed]
        for alpha in np.linspace(0, 1, 9)[1:]:
            path.append(self._ik(rotation, start + alpha * (end - start), path[-1]))
        return np.asarray(path)

    def _drive(self, path, duration):
        steps = round(duration / self.model.opt.timestep)
        for step in range(1, steps + 1):
            u = step / steps
            # 三次时间缩放让每段轨迹从静止开始，并在末端平滑停下。
            knot = (len(path) - 1) * u * u * (3 - 2 * u)
            index = min(int(knot), len(path) - 2)
            fraction = knot - index
            self.data.ctrl[self.drives] = path[index] + fraction * (path[index + 1] - path[index])
            mujoco.mj_step(self.model, self.data)
            if self.env.on_step is not None:
                self.env.on_step()
        mujoco.mj_forward(self.model, self.data)

    def grasp(self, rotation, position):
        # 速度场给最终夹持位姿。执行器生成高位靠近、下降、直线接近和垂直抬升。
        pregrasp = position - 0.08 * rotation[:, 0]
        above = pregrasp + [0, 0, 0.12]
        try:
            q_above = self._ik(rotation, above, self.data.qpos[self.qpos])
            descend = self._path(rotation, above, pregrasp, q_above)
            approach = self._path(rotation, pregrasp, position, descend[-1])
            lift = self._path(rotation, position, position + [0, 0, 0.15], approach[-1])
        except ValueError as error:
            return {"success": False, "reason": str(error)}

        initial_z = float(self.data.body("mug").xpos[2])
        self._drive(np.stack((self.data.qpos[self.qpos], q_above)), 1.0)
        self._drive(descend, 0.8)
        self._drive(approach, 0.65)
        self.env._step(0.25)
        # 打印闭合前跟踪偏差，可把 IK 规划误差与抓取策略误差区分开。
        tracking_mm = float(np.linalg.norm(self.data.site_xpos[self.tool] - position) * 1000)
        self.data.ctrl[self.fingers] = 0.023
        self.env._step(0.45)
        self._drive(lift, 1.0)
        result = self.env._hold_result(initial_z)
        result["tracking_mm"] = tracking_mm
        return result
