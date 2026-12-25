"""六轴机械臂的末端逆运动学与关节位置伺服。"""

from pathlib import Path
from xml.etree import ElementTree

import mujoco
import numpy as np


JOINTS = ("base_yaw", "shoulder", "elbow", "wrist_pitch", "wrist_roll", "wrist_yaw")
DRIVES = ("drive_base", "drive_shoulder", "drive_elbow", "drive_pitch", "drive_roll", "drive_yaw")
HOME = np.array([-0.35, -1.5, 2.45, -0.95, 0.0, 0.35])


class ReachLimitError(ValueError):
    """腕部超过连杆长度给出的几何上界。"""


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
    joint_names = JOINTS
    drive_names = DRIVES
    home = HOME
    base_name = "arm_base"
    shoulder_name = "arm_upper"
    length_bodies = ("arm_fore", "arm_wrist", "arm_roll", "arm_yaw")
    tracking_settle = 0.25
    check_all_paths = False

    def __init__(self, env):
        self.env = env
        self.model = env.model
        self.data = env.data
        # 规划用独立状态做正运动学，IK 迭代不会移动正在显示的机械臂。
        self.kinematics = mujoco.MjData(self.model)
        self.tool = self.model.site("tool_center").id
        joints = [self.model.joint(name) for name in self.joint_names]
        self.qpos = np.array([joint.qposadr[0] for joint in joints])
        self.dofs = np.array([joint.dofadr[0] for joint in joints])
        self.limits = np.array([joint.range for joint in joints])
        self.drives = [self.model.actuator(name).id for name in self.drive_names]
        self.fingers = [self.model.actuator(name).id for name in ("left_close", "right_close")]
        self.base = self.model.body(self.base_name).id
        self.shoulder = self.model.body(self.shoulder_name).id
        # 目标工具坐标系和末端偏航关节共用轴方向，工具座偏移直接取自 XML。
        self.tool_offset = self.model.body("arm_tool").pos.copy()
        self.link_lengths = np.array([
            np.linalg.norm(self.model.body(name).pos)
            for name in self.length_bodies
        ])
        # 沿模型树收集机械臂几何体，规划和验收共用同一组碰撞标签。
        arm_bodies = {self.base}
        for body in range(self.model.nbody):
            if self.model.body_parentid[body] in arm_bodies:
                arm_bodies.add(body)
        self.arm_geoms = {geom for geom, body in enumerate(self.model.geom_bodyid) if body in arm_bodies}
        self.table = self.model.geom("table").id
        # 规划与物理统计共用场景障碍标签。
        self.obstacles = {self.table: "table"}

    def reset(self, x, y, yaw):
        # 先重置状态，再在杯子落稳期间持续发送待机关节目标。
        def initialize():
            self.data.qpos[self.qpos] = self.home
            self.data.ctrl[self.drives] = self.home

        self.env.reset(x, y, yaw, initialize)

    def _wrist_distance(self, rotation, position):
        # 从末端工具中心反推腕部中心。三角不等式给出不依赖关节限位的必要条件。
        wrist = position - rotation @ self.tool_offset
        return float(np.linalg.norm(wrist - self.data.xpos[self.shoulder]))

    def _ik(self, goal_rotation, goal_position, seed):
        distance = self._wrist_distance(goal_rotation, goal_position)
        if distance > self.link_lengths.sum() + 0.0002:
            raise ReachLimitError(f"腕部距离 {distance * 1000:.1f} mm 超出连杆长度上界")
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

    def _pointing_seed(self, rotation, position):
        # 在底座坐标系里朝向腕部，减少从固定待机位跨较大底座转角的迭代。
        base_rotation = self.data.xmat[self.base].reshape(3, 3)
        wrist = position - rotation @ self.tool_offset
        local = base_rotation.T @ (wrist - self.data.xpos[self.shoulder])
        yaw = np.arctan2(local[1], local[0])
        # 把两段短腕连杆近似并入前臂，平面两连杆公式只负责给出初值。
        upper = self.link_lengths[0]
        fore = self.link_lengths[1:].sum()
        elbow_cosine = (local @ local - upper**2 - fore**2) / (2 * upper * fore)
        elbow = np.arccos(np.clip(elbow_cosine, -1, 1))
        shoulder = np.arctan2(-local[2], np.linalg.norm(local[:2]))
        shoulder -= np.arctan2(fore * np.sin(elbow), upper + fore * np.cos(elbow))
        approach = base_rotation.T @ rotation[:, 0]
        wrist_yaw = np.arctan2(approach[1], approach[0]) - yaw
        wrist_yaw = np.arctan2(np.sin(wrist_yaw), np.cos(wrist_yaw))
        seed = [yaw, shoulder, elbow, -shoulder - elbow, 0, wrist_yaw]
        return np.clip(seed, *self.limits.T)

    def _seeds(self, home, rotation, position):
        # 先保持当前分支，需要时再用按目标方位构造的初值。
        return (home, self._pointing_seed(rotation, position))

    def _path(self, rotation, start, end, seed):
        # 每个路点以前一个解作为初值，在同一条关节分支上连续求解。
        path = [seed]
        for alpha in np.linspace(0, 1, 9)[1:]:
            path.append(self._ik(rotation, start + alpha * (end - start), path[-1]))
        return np.asarray(path)

    def _path_collision(self, path, check_mug):
        # 检查关节插值，角度间隔不超过 0.06 rad。抬升段没有杯随夹爪移动的预测状态。
        for start, end in zip(path[:-1], path[1:]):
            intervals = max(1, int(np.ceil(np.max(np.abs(end - start)) / 0.06)))
            for alpha in np.linspace(0, 1, intervals + 1):
                self.kinematics.qpos[self.qpos] = start + alpha * (end - start)
                mujoco.mj_forward(self.model, self.kinematics)
                for contact in self.kinematics.contact:
                    if contact.efc_address < 0 or contact.dist >= -0.0002:
                        continue
                    pair = {int(contact.geom1), int(contact.geom2)}
                    if pair <= self.arm_geoms or (pair & self.obstacles.keys() and pair & self.arm_geoms):
                        return True
                    if check_mug and pair & self.env.mug_geoms and pair & self.arm_geoms:
                        return True
        return False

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

    def plan_grasp(self, rotation, position):
        """只规划关节轨迹，返回轨迹和诊断，不推进物理状态。"""
        # 策略保持同一抓取目标。先试原路径，后试后撤更短、高度适中的预抓取。
        home = self.data.qpos[self.qpos]
        self.kinematics.qpos[:] = self.data.qpos
        lift_goal = position + [0, 0, 0.15]
        reach_mm = {
            "limit": float(self.link_lengths.sum() * 1000),
            "grasp": self._wrist_distance(rotation, position) * 1000,
            "lift": self._wrist_distance(rotation, lift_goal) * 1000,
        }
        # 末端夹持点或抬升终点越界时，更换接近路线也无法完成同一任务。
        for stage in ("grasp", "lift"):
            if reach_mm[stage] > reach_mm["limit"] + 0.2:
                return None, {
                    "success": False, "reason": "必经终点的腕部距离超出连杆长度上界",
                    "ik_stage": stage, "ik_failure": "reach_bound", "wrist_reach_mm": reach_mm,
                }
        selected = None
        failure = None
        collision_rejected = False
        for setback, height in ((0.08, 0.12), (0.06, 0.09), (0.04, 0.07), (0, 0.10)):
            pregrasp = position - setback * rotation[:, 0]
            above = pregrasp + [0, 0, height]
            for seed in self._seeds(home, rotation, above):
                stage = "above_pregrasp"
                try:
                    q_above = self._ik(rotation, above, seed)
                    stage = "descend"
                    descend = self._path(rotation, above, pregrasp, q_above)
                    stage = "approach"
                    approach = self._path(rotation, pregrasp, position, descend[-1])
                    stage = "lift"
                    lift = self._path(rotation, position, lift_goal, approach[-1])
                except ValueError as error:
                    failure = {
                        "success": False, "reason": str(error), "ik_stage": stage,
                        "ik_failure": "reach_bound" if isinstance(error, ReachLimitError) else "solver",
                    }
                    # 同一路点超过长度上界时，换关节初值无法改变几何距离。
                    if isinstance(error, ReachLimitError):
                        break
                    continue
                move_above = np.stack((home, q_above))
                # 新装机械臂检查全部路径。旧基准只对新增备选做这一检查。
                if self.check_all_paths or setback != 0.08:
                    opening = np.concatenate((move_above, descend[1:], approach[1:]))
                    if self._path_collision(opening, check_mug=True) or self._path_collision(lift, check_mug=False):
                        collision_rejected = True
                        continue
                selected = {"setback_mm": setback * 1000, "height_mm": height * 1000}
                break
            if selected is not None:
                break
        if selected is None:
            if collision_rejected:
                return None, {
                    "success": False, "reason": "备选路线的采样碰撞检查未通过",
                    "planning_collision": True, "wrist_reach_mm": reach_mm,
                }
            failure["wrist_reach_mm"] = reach_mm
            return None, failure
        return (move_above, descend, approach, lift), {"pregrasp": selected, "wrist_reach_mm": reach_mm}

    def grasp(self, rotation, position):
        # 计时与执行调用同一规划器，规划失败时保持机器人静止。
        plan, diagnostics = self.plan_grasp(rotation, position)
        if plan is None:
            return diagnostics
        move_above, descend, approach, lift = plan
        initial_z = float(self.data.body("mug").xpos[2])
        self._drive(move_above, 1.0)
        self._drive(descend, 0.8)
        self._drive(approach, 0.65)
        self.env._step(self.tracking_settle)
        # 打印闭合前跟踪偏差，可把 IK 规划误差与抓取策略误差区分开。
        tracking_mm = float(np.linalg.norm(self.data.site_xpos[self.tool] - position) * 1000)
        actual_rotation = self.data.site_xmat[self.tool].reshape(3, 3)
        cosine = np.clip((np.trace(actual_rotation.T @ rotation) - 1) / 2, -1, 1)
        tracking_deg = float(np.rad2deg(np.arccos(cosine)))
        # 逐渐增加闭合目标，避免阶跃伺服让两指因惯性越过最小夹缝。
        for fraction in np.linspace(0.1, 1.0, 10):
            self.data.ctrl[self.fingers] = 0.023 * fraction
            self.env._step(0.02)
        self.env._step(0.25)
        bilateral_at_close = self.env._mug_pad_contacts() == self.env.pad_geoms
        self._drive(lift, 1.0)
        result = self.env._hold_result(initial_z)
        result["tracking_mm"] = tracking_mm
        result["tracking_deg"] = tracking_deg
        result["bilateral_at_close"] = bilateral_at_close
        result.update(diagnostics)
        return result
