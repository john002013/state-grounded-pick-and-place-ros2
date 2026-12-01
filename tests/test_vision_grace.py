import sys
import types
import time


# Stub ROS modules so the controller can be imported without a ROS runtime.
rclpy = types.ModuleType("rclpy")

class _Node:
    def __init__(self, name=None):
        self._name = name

    def create_subscription(self, *args, **kwargs):
        return None

    def get_logger(self):
        class _Logger:
            def info(self, *args, **kwargs):
                pass

            def warn(self, *args, **kwargs):
                pass

            def warning(self, *args, **kwargs):
                pass

            def error(self, *args, **kwargs):
                pass

        return _Logger()


class _DummyReentrantCallbackGroup:
    pass


rclpy.node = types.SimpleNamespace(Node=_Node)
rclpy.callback_groups = types.SimpleNamespace(ReentrantCallbackGroup=_DummyReentrantCallbackGroup)
rclpy.duration = types.SimpleNamespace(Duration=object)
rclpy.spin_once = lambda *args, **kwargs: None

std_msgs = types.ModuleType("std_msgs")
std_msgs.msg = types.SimpleNamespace(String=type("String", (), {}))

tf_transformations = types.ModuleType("tf_transformations")
tf_transformations.quaternion_from_euler = lambda r, p, y: (0.0, 0.0, 0.0, 1.0)

pymoveit2_mod = types.ModuleType("pymoveit2")

class _MoveIt2:
    def __init__(self, *args, **kwargs):
        self.max_velocity = 1.0
        self.max_acceleration = 1.0
        self.joint_state = {"ok": True}

    def move_to_configuration(self, *args, **kwargs):
        return True

    def wait_until_executed(self, *args, **kwargs):
        return True

    def move_to_pose(self, *args, **kwargs):
        return True


class _GripperInterface:
    def __init__(self, *args, **kwargs):
        pass

    def open(self, *args, **kwargs):
        return True

    def close(self, *args, **kwargs):
        return True

    def wait_until_executed(self, *args, **kwargs):
        return True


pymoveit2_mod.MoveIt2 = _MoveIt2
pymoveit2_mod.GripperInterface = _GripperInterface

robots_mod = types.ModuleType("pymoveit2.robots")

class _Panda:
    @staticmethod
    def joint_names():
        return ["j1", "j2", "j3"]

    @staticmethod
    def base_link_name():
        return "base"

    @staticmethod
    def end_effector_name():
        return "gripper"

    @staticmethod
    def MOVE_GROUP_ARM():
        return "arm"

    @staticmethod
    def end_effector_name():
        return "gripper"

    @staticmethod
    def gripper_joint_names():
        return ["g1", "g2"]

    OPEN_GRIPPER_JOINT_POSITIONS = [0.0, 0.0]
    CLOSED_GRIPPER_JOINT_POSITIONS = [1.0, 1.0]
    MOVE_GROUP_GRIPPER = "gripper"


robots_mod.panda = _Panda

sys.modules["rclpy"] = rclpy
sys.modules["rclpy.node"] = rclpy.node
sys.modules["rclpy.callback_groups"] = rclpy.callback_groups
sys.modules["std_msgs"] = std_msgs
sys.modules["std_msgs.msg"] = std_msgs.msg
sys.modules["tf_transformations"] = tf_transformations
sys.modules["pymoveit2"] = pymoveit2_mod
sys.modules["pymoveit2.robots"] = robots_mod

import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "robot_controller",
    Path(__file__).resolve().parents[1] / "src/pymoveit2/examples/robot_controller.py",
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
RobotController = module.RobotController


class _FakeMessage:
    def __init__(self, data):
        self.data = data


def test_recent_detection_grace_window(monkeypatch):
    monkeypatch.setattr(module.time, "sleep", lambda *_args, **_kwargs: None)
    controller = RobotController()
    controller.latest_coords["R"] = [1.0, 2.0, 3.0]
    controller.coords_time["R"] = time.time() - 12.0

    assert controller._is_color_recently_seen("R", max_age=15.0)
    assert not controller._is_color_recently_seen("R", max_age=5.0)


def test_fresh_color_window_allows_recent_stale_detection(monkeypatch):
    monkeypatch.setattr(module.time, "sleep", lambda *_args, **_kwargs: None)
    controller = RobotController()
    controller.latest_coords["G"] = [0.1, 0.2, 0.3]
    controller.coords_time["G"] = time.time() - 25.0

    assert "G" in controller._fresh_colors(max_age=30.0)
    assert "G" not in controller._fresh_colors(max_age=10.0)


def test_coords_callback_accepts_optional_yaw(monkeypatch):
    monkeypatch.setattr(module.time, "sleep", lambda *_args, **_kwargs: None)
    controller = RobotController()
    controller.coords_callback(_FakeMessage("B,1.0,2.0,3.0,0.75"))

    assert controller.latest_coords["B"] == [1.0, 2.0, 3.0]
    assert controller.latest_yaw["B"] == 0.75
    assert controller._grasp_quat_for("B") != module.QUAT_DOWN


def test_restart_vision_restarts_detector(monkeypatch):
    monkeypatch.setattr(module.time, "sleep", lambda *_args, **_kwargs: None)

    class _Proc:
        stdout = type("_Stdout", (), {"__iter__": lambda self: iter(())})()

        def poll(self):
            return None

    monkeypatch.setattr(module.subprocess, "run", lambda *args, **kwargs: None)
    monkeypatch.setattr(module.subprocess, "Popen", lambda *args, **kwargs: _Proc())

    controller = RobotController()
    result = controller.restart_vision()

    assert result["success"] is True
    assert result["message"] == "vision node restarted"


def test_pick_uses_last_seen_coordinates_when_detection_is_stale(monkeypatch):
    monkeypatch.setattr(module.time, "sleep", lambda *_args, **_kwargs: None)
    controller = RobotController()
    controller.detection_wait = 0.0
    controller.latest_coords["R"] = [0.5, 0.6, 0.7]
    controller.coords_time["R"] = time.time() - 120.0
    controller.check_grasp = lambda: {"success": True, "message": "both fingers touching a box"}

    result = controller.pick_object("R")

    assert result["success"] is True
    assert result["message"] == "R box picked up and held"
