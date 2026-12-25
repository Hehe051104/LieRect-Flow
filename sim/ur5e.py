"""将 Menagerie 的 UR5e 接入同一抓杯场景。"""

from pathlib import Path
from xml.etree import ElementTree

import mujoco
import numpy as np

from sim.arm_control import ArmController


# 专家开发集对照选中的安装位置，独立盲测沿用此位置。
UR5E_BASE = (0.40, 0.00, 0.10)


def ur5e_model(base_position=None):
    # 默认位置用于演示，显式参数用于对照不同底座安装点。
    if base_position is None:
        base_position = UR5E_BASE
    folder = Path(__file__).resolve().parent
    upstream = folder / "assets" / "ur5e"
    scene = ElementTree.parse(folder / "mug_grasp.xml").getroot()
    robot = ElementTree.parse(upstream / "ur5e.xml").getroot()
    world = scene.find("worldbody")
    hand = world.find("body[@name='gripper']")
    # 复用已经验证的夹指、夹垫和桌面。此处移除悬浮手掌及其约束。
    world.remove(hand)
    world.remove(world.find("body[@name='gripper_target']"))
    scene.remove(scene.find("equality"))
    hand.remove(hand.find("freejoint"))

    # 保持原厂末端法兰的安装方向。法兰沿腕部 +Y，夹爪局部 +X 对齐该轴。
    hand.set("pos", "0 0 0")
    hand.set("childclass", "task_gripper")
    wrist = robot.find(".//body[@name='wrist_3_link']")
    flange = wrist.find("site[@name='attachment_site']")
    flange_offset = np.fromstring(flange.attrib["pos"], sep=" ")
    tcp_offset = flange_offset + [0, 0.05, 0]
    # 工具中心比法兰前伸 50 mm，夹爪手掌在工具中心后方 40 mm。
    tcp = ElementTree.SubElement(wrist, "body", name="arm_tool", xyaxes="0 1 0 -1 0 0",
                                 pos=" ".join(map(str, tcp_offset)))
    ElementTree.SubElement(tcp, "site", name="tool_center", size="0.004", rgba="1 0.7 0 0.75")
    tcp.append(hand)

    base = robot.find(".//body[@name='base']")
    base.set("pos", " ".join(map(str, base_position)))
    # 用重力补偿减轻低层位置伺服的静态误差，保留原模型的质量与惯量。
    for link in base.findall(".//body"):
        if link.find("joint") is not None and link.find("inertial") is not None:
            link.set("gravcomp", "1")
    x_base, y_base, z_base = base_position
    ElementTree.SubElement(world, "geom", name="ur5e_riser", type="cylinder",
                           pos=f"{x_base} {y_base} {z_base / 2}", size=f"0.08 {z_base / 2}",
                           rgba="0.23 0.26 0.3 1")
    world.append(base)
    defaults = scene.find("default")
    defaults.extend(robot.find("default"))
    ElementTree.SubElement(defaults, "default", {"class": "task_gripper"})
    assets = robot.find("asset")
    # 使用固定版本的本地网格，运行仿真时无需网络。
    for mesh in assets.findall("mesh"):
        mesh.set("file", (upstream / "assets" / mesh.attrib["file"]).as_posix())
    scene.append(assets)
    scene.find("actuator").extend(robot.find("actuator"))
    return mujoco.MjModel.from_xml_string(ElementTree.tostring(scene, encoding="unicode"))


class UR5eController(ArmController):
    joint_names = (
        "shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
        "wrist_1_joint", "wrist_2_joint", "wrist_3_joint",
    )
    drive_names = ("shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3")
    base_name = "base"
    shoulder_name = "shoulder_link"
    # 以底座偏航轴为起点，肩部偏心也计入腕部距离的长度上界。
    length_bodies = ("upper_arm_link", "forearm_link", "wrist_1_link", "wrist_2_link", "wrist_3_link")
    home = np.array([0, -1.55, 2.15, -0.65, 1.50, 0.0])
    tracking_settle = 0.8
    check_all_paths = True

    def __init__(self, env):
        super().__init__(env)
        self.obstacles[self.model.geom("ur5e_riser").id] = "riser"
        # 父关节到工具中心是腕部坐标偏移，距离上界计算需要转到 TCP 轴表达。
        rotation = np.empty(9)
        mujoco.mju_quat2Mat(rotation, self.model.body("arm_tool").quat)
        self.tool_offset = rotation.reshape(3, 3).T @ self.tool_offset

    def _seeds(self, home, rotation, position):
        # UR5e 的肩肘轴约定与自建臂不同，显式尝试肘上、肘下和不同腕部朝向。
        return (home, np.array([0.25, -1.4, 2.0, -0.7, -1.5, 0]),
                np.array([-0.2, -1.5, 2.1, -2.1, -1.5, 1.5]),
                np.array([0.2, -0.3, -2.0, 2.3, 1.5, 0]),
                np.array([-0.3, -0.3, -2.0, 1.0, -1.5, 0]))
