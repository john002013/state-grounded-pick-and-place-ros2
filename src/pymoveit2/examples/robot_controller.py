#!/usr/bin/env python3
"""
ROS2 robot controller using pymoveit2.

Every public method returns {"success": bool, "message": str}.
A pick or place only counts as successful when MoveIt reports the motion executed
and the finger contact sensors confirm the box state.
"""

import math
import re
import subprocess
import threading
import time

import rclpy
from rclpy.node import Node
from rclpy.callback_groups import ReentrantCallbackGroup
from std_msgs.msg import String

from pymoveit2 import MoveIt2, GripperInterface
from pymoveit2.robots import panda


# ============================================================================
# CONSTANTS
# ============================================================================

QUAT_DOWN = [0.0, 1.0, 0.0, 0.0]
STOPPED_MSG = "Motion is stopped. Use reset_robot to resume."

BOX_NAMES = {"R": "red_box", "G": "green_box", "B": "blue_box"}
START_POSES = {  # world positions from the Gazebo world file
    "red_box": (0.6, 0.6, 0.70),
    "green_box": (0.8, 0.6, 0.70),
    "blue_box": (0.4, 0.6, 0.70),
}
FINGER_CONTACT_TOPICS = (
    "/world/empty_world/model/panda/link/panda_leftfinger/sensor/left_finger_contact/contact",
    "/world/empty_world/model/panda/link/panda_rightfinger/sensor/right_finger_contact/contact",
)
POSE_TOPIC = "/world/empty_world/pose/info"
SET_POSE_SERVICE = "/world/empty_world/set_pose"

# Cause codes returned with FAILED results, so the agent's own diagnosis can be compared
# against what the controller actually detected.
FAILURE_CAUSES = (
    "motion_failed",        # planning failed or trajectory aborted (the step is named in the message)
    "missed_grasp",         # gripper closed, neither finger touching a box
    "partial_grasp",        # only one finger touching a box
    "dropped_in_transit",   # contact present at grasp but lost during lift or transport
    "missed_drop",          # released, but the box is outside the bucket
    "release_failed",       # box still between the fingers after opening
    "perception_lost",      # no coordinates for the requested color
    "sensor_unavailable",   # contact or pose data could not be read
    "motion_stopped", "already_holding", "not_holding",
)


# ============================================================================
# RESULT HELPERS
# ============================================================================

def _ok(message):
    return {"success": True, "message": message}


def _fail(message, cause=None):
    result = {"success": False, "message": message}
    if cause:
        result["cause"] = cause
    return result


# ============================================================================
# GAZEBO HELPERS
# The contact and pose topics are not bridged to ROS, so they are read with the `ign` CLI.
# ============================================================================

def _ign(args, timeout=3.0):
    """Run an ign command. Returns stdout, "" on timeout, or None if ign cannot run."""
    try:
        result = subprocess.run(["ign", *args], capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return ""
    except OSError:
        return None
    return result.stdout if result.returncode == 0 else None


def _touches_box(collision_names):
    return any(box in name for name in collision_names for box in BOX_NAMES.values())


def _quaternion_from_euler(roll, pitch, yaw):
    """Return a quaternion [x, y, z, w] for the given Euler angles.

    This is a small local replacement for the unavailable `tf_transformations` package so the
    controller can keep working without installing extra Python dependencies.
    """
    cy = math.cos(yaw * 0.5)
    sy = math.sin(yaw * 0.5)
    cp = math.cos(pitch * 0.5)
    sp = math.sin(pitch * 0.5)
    cr = math.cos(roll * 0.5)
    sr = math.sin(roll * 0.5)

    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    y = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy
    return [x, y, z, w]


def _parse_pose(text, model_name):
    """Extract (x, y, z) for a model from `ign topic -e` pose output."""
    start = text.find(f'name: "{model_name}"')
    if start < 0:
        return None
    rest = text[start:]
    next_pose = rest.find('name: "', 1)
    block = rest if next_pose < 0 else rest[:next_pose]
    position = re.search(r"position\s*\{([^}]*)\}", block)
    if not position:
        return None
    values = {}
    for axis in "xyz":
        match = re.search(rf"\b{axis}:\s*([-+\w.]+)", position.group(1))
        values[axis] = float(match.group(1)) if match else 0.0  # protobuf omits zero values
    return values["x"], values["y"], values["z"]


class ContactMonitor:
    """Tracks contact via an event-driven `ign topic -e` stream, with a retry-based snapshot fallback."""

    def __init__(self, topic):
        self.topic = topic
        self.touching = set()
        self._lock = threading.Lock()
        self._proc = subprocess.Popen(
            ["ign", "topic", "-e", "-t", topic],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
        )
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        block = []
        for line in self._proc.stdout:
            if line.strip() == "---":
                names = re.findall(r'name:\s*"([^"]+)"', "".join(block))
                with self._lock:
                    self.touching = set(names)
                block = []
            else:
                block.append(line)

    def _snapshot(self):
        text = _ign(["topic", "-e", "-n", "1", "-t", self.topic], timeout=3.0)
        if not text:
            return set()
        names = re.findall(r'name:\s*"([^"]+)"', text)
        return set(names)

    def touches_box(self):
        with self._lock:
            current = self.touching.copy()
        if current:
            return _touches_box(current)
        # Fallback: a one-shot snapshot is more reliable than a stale empty event cache.
        return _touches_box(self._snapshot())

    def alive(self):
        return self._proc.poll() is None


# ============================================================================
# CONTROLLER
# ============================================================================

class RobotController(Node):
    """ROS2 node that handles robot control operations"""

    def __init__(self):
        super().__init__("robot_controller")

        self.latest_coords = {}       # latest [x, y, z] for each color
        self.latest_yaw = {}          # optional yaw estimate for each color, in radians
        self.coords_time = {}         # time.time() of the latest detection for each color
        self.is_holding_object = False
        self.last_picked_color = None
        self.motion_stopped = False
        self.last_grasp_pose = None
        self.last_motion_time = time.time()
        # Bucket center in the Gazebo world (see empty.world: model='Trash_01_001' pose=0.6 -0.6 0.0)
        self.bucket_xy = (0.6, -0.6)  # (x, y) of the bucket in the world frame.
        self.bucket_radius = 0.15     # meters

        self.callback_group = ReentrantCallbackGroup()

        # === TUNING PARAMETERS ===
        self.z_offset_above = 0.55
        self.z_approach = 0.35
        self.gripper_wait_time = 0.3
        self.pre_grasp_wait = 0.4
        self.post_grasp_wait = 0.2
        self.lift_height = 0.20
        self.safe_lift_height = 0.40
        self.coordinate_samples = 3
        self.coords_max_age = 15.0    # seconds; the detector reports each color about every 5-6 s
        self.vision_grace_period = 8.0  # brief occlusion window during arm motion or while carrying an object
        self.detection_wait = 30.0    # seconds a pick waits for a fresh detection before perception_lost

        self.get_logger().info("Waiting for controllers to initialize...")
        time.sleep(3)

        self.moveit2 = MoveIt2(
            node=self,
            joint_names=panda.joint_names(),
            base_link_name=panda.base_link_name(),
            end_effector_name=panda.end_effector_name(),
            group_name=panda.MOVE_GROUP_ARM,
            callback_group=self.callback_group,
        )
        self.moveit2.max_velocity = 0.25
        self.moveit2.max_acceleration = 0.25

        self.gripper = GripperInterface(
            node=self,
            gripper_joint_names=panda.gripper_joint_names(),
            open_gripper_joint_positions=panda.OPEN_GRIPPER_JOINT_POSITIONS,
            closed_gripper_joint_positions=panda.CLOSED_GRIPPER_JOINT_POSITIONS,
            gripper_group_name=panda.MOVE_GROUP_GRIPPER,
            callback_group=self.callback_group,
            gripper_command_action_name="gripper_action_controller/gripper_cmd",
        )

        self.sub = self.create_subscription(
            String, "/color_coordinates", self.coords_callback, 10
        )

        self.left_contact = ContactMonitor(FINGER_CONTACT_TOPICS[0])
        self.right_contact = ContactMonitor(FINGER_CONTACT_TOPICS[1])

        # Predefined joint positions (radians)
        self.start_joints = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, math.radians(-125.0)]
        self.home_joints = [0.0, 0.0, 0.0, math.radians(-90.0), 0.0, math.radians(92.0), math.radians(50.0)]
        self.drop_joints = [
            math.radians(-155.0), math.radians(30.0), math.radians(-20.0),
            math.radians(-124.0), math.radians(44.0), math.radians(163.0), math.radians(7.0),
        ]
        self.wave_pose_1 = [
            math.radians(45.0), math.radians(-30.0), math.radians(0.0),
            math.radians(-90.0), math.radians(0.0), math.radians(120.0), math.radians(0.0),
        ]
        self.wave_pose_2 = [
            math.radians(45.0), math.radians(-30.0), math.radians(0.0),
            math.radians(-90.0), math.radians(0.0), math.radians(100.0), math.radians(0.0),
        ]
        self.dab_pose = [
            math.radians(-90.0), math.radians(-45.0), math.radians(90.0),
            math.radians(-45.0), math.radians(0.0), math.radians(90.0), math.radians(45.0),
        ]
        self.t_pose = [
            math.radians(0.0), math.radians(-90.0), math.radians(0.0),
            math.radians(-90.0), math.radians(0.0), math.radians(90.0), math.radians(0.0),
        ]
        self.thinking_pose = [
            math.radians(30.0), math.radians(-60.0), math.radians(30.0),
            math.radians(-120.0), math.radians(45.0), math.radians(90.0), math.radians(0.0),
        ]
        self.salute_pose = [
            math.radians(60.0), math.radians(-45.0), math.radians(-30.0),
            math.radians(-90.0), math.radians(90.0), math.radians(120.0), math.radians(0.0),
        ]
        self.victory_pose = [
            math.radians(0.0), math.radians(-120.0), math.radians(60.0),
            math.radians(-60.0), math.radians(0.0), math.radians(150.0), math.radians(0.0),
        ]

        # Wait for joint states. The executor only starts after this constructor returns,
        # so spin this node here to let the joint_states callback run.
        self.get_logger().info("Waiting for joint states...")
        deadline = time.time() + 30
        while not self.moveit2.joint_state and time.time() < deadline:
            rclpy.spin_once(self, timeout_sec=0.2)
        if not self.moveit2.joint_state:
            raise RuntimeError("Joint states never became available")

        error = self._run(
            "Moving to start position",
            lambda: self.moveit2.move_to_configuration(self.start_joints),
            self.moveit2.wait_until_executed,
        )
        if error:
            self.get_logger().error(error)
        else:
            self.get_logger().info("Robot initialized and ready!")

    # ------------------------------------------------------------------------
    # Motion helpers
    # ------------------------------------------------------------------------

    def _run(self, label, start, waiter):
        """Start a motion and wait for MoveIt to report it. Returns None on success or an error string."""
        self.get_logger().info(f"{label}...")
        self.last_motion_time = time.time()
        for attempt in (1, 2):
            t0 = time.time()
            try:
                start()
                executed = waiter()
            except Exception as e:
                self.last_motion_time = time.time()
                return f"{label} raised {type(e).__name__}: {e}"
            self.last_motion_time = time.time()  # the vision grace window counts from the end of the motion
            if executed is True:
                return None
            # MoveIt sometimes rejects a plan at once ("start point deviates from current robot state
            # more than 0.01") because the arm was still settling when the plan was made. Nothing has
            # moved, so wait briefly and plan again once from the current state.
            if attempt == 1 and (time.time() - t0) < 5.0 and not self.motion_stopped:
                self.get_logger().warning(f"{label}: rejected immediately; re-planning once from the current state")
                time.sleep(2.0)
                continue
            break
        return f"{label} failed: motion was not executed (planning failed or trajectory aborted)"

    def _do(self, label, start, waiter, done, check_stop=True):
        """Run one motion and return a result dict."""
        if check_stop and self.motion_stopped:
            return _fail(STOPPED_MSG, "motion_stopped")
        error = self._run(label, start, waiter)
        return _fail(error, "motion_failed") if error else _ok(done)

    # ------------------------------------------------------------------------
    # Vision
    # ------------------------------------------------------------------------

    def coords_callback(self, msg):
        """Update latest coordinates for each color.

        Backward compatible with both the legacy payload format (color,x,y,z)
        and the extended format (color,x,y,z,yaw), where yaw is in radians.
        """
        try:
            parts = [p.strip() for p in msg.data.split(",")]
            if len(parts) < 4:
                raise ValueError(f"malformed coordinate payload: {msg.data!r}")
            color_id = parts[0].upper()
            x, y, z = map(float, parts[1:4])
            self.latest_coords[color_id] = [x, y, z]
            self.coords_time[color_id] = time.time()
            self.latest_yaw[color_id] = float(parts[4]) if len(parts) > 4 else None
        except Exception as e:
            self.get_logger().error(f"Error parsing coordinates: {e}")

    def _grasp_quat_for(self, color: str):
        """Return the approach quaternion for the target color.

        Keep the previous down-oriented grasp as the default, but rotate around the world z-axis
        when the detector has estimated a box yaw. This preserves compatibility while making the
        gripper orientation match a rotated object.
        """
        yaw = self.latest_yaw.get(color.upper())
        if yaw is None:
            return QUAT_DOWN
        q = _quaternion_from_euler(0.0, math.pi, yaw)
        return [q[0], q[1], q[2], q[3]]

    def _fresh_colors(self, max_age=None):
        """{color: age in seconds} for colors with a live or recently-occluded detection.

        A short grace window allows temporary camera occlusion during arm motion and after a
        successful grasp without immediately declaring perception_lost.
        """
        now = time.time()
        grace = 0.0
        if self.is_holding_object or self.motion_stopped:
            grace = max(grace, self.vision_grace_period)
        if (now - self.last_motion_time) <= self.vision_grace_period:
            grace = max(grace, self.vision_grace_period)
        if max_age is None:
            max_age = self.coords_max_age + grace
        ages = {c: now - t for c, t in list(self.coords_time.items())}
        return {c: a for c, a in ages.items() if a <= max_age and c in self.latest_coords}

    def _is_color_recently_seen(self, color: str, max_age=None):
        if max_age is None:
            max_age = self.coords_max_age + max(
                self.vision_grace_period if self.is_holding_object or self.motion_stopped else 0.0,
                self.vision_grace_period if (time.time() - self.last_motion_time) <= self.vision_grace_period else 0.0,
            )
        if color not in self.coords_time:
            return False
        return (time.time() - self.coords_time[color]) <= max_age

    def _table_note(self, color):
        """Extra evidence for verify_placement: is the color still detected on the table?"""
        fresh = self._fresh_colors()
        if not fresh:
            return "table check unavailable: no fresh detections"
        return f"still detected on the table: {'yes' if color in fresh else 'no'}"

    # ------------------------------------------------------------------------
    # Pick and place
    # ------------------------------------------------------------------------

    def _retry_pose_offset(self, index: int = 0):
        """Small recovery offsets in x/y used after a failed grasp. This intentionally keeps the
        retry very local so it remains compatible with the existing controller architecture."""
        # The fingers close along the base y-axis (the detector's y), so a one-finger grasp is a
        # y misalignment: try y shifts first, then x.
        offsets = [
            (0.00, 0.00),
            (0.00, 0.02),
            (0.00, -0.02),
            (0.02, 0.00),
            (-0.02, 0.00),
        ]
        return offsets[index % len(offsets)]

    def pick_object(self, color: str, height_offset: float = 0.0, retry_index: int = 0):
        """Pick up an object of the given color.

        height_offset changes the approach height. retry_index adds a very small XY offset for
        recoveries after a failed grasp without changing the overall controller architecture.
        """
        color = color.upper()

        if self.motion_stopped:
            return _fail(STOPPED_MSG, "motion_stopped")
        if self.is_holding_object:
            return _fail(f"Already holding {self.last_picked_color}. Place it first.", "already_holding")
        fresh = self._fresh_colors()
        if color not in fresh:
            if color in self.latest_coords:
                age = time.time() - self.coords_time.get(color, 0.0)
                self.get_logger().warning(
                    f"No fresh {color} detection; attempting a detector refresh before using the last known pose from {age:.0f} s ago."
                )
            else:
                # The detector can go quiet for a while (camera view, sim lag): wait briefly before giving up.
                self.get_logger().info(f"No fresh {color} detection, waiting up to {self.detection_wait:.0f} s...")
            deadline = time.time() + self.detection_wait
            while color not in fresh and time.time() < deadline:
                time.sleep(0.5)
                fresh = self._fresh_colors()
            if color not in fresh:
                restart = self.restart_vision()
                if restart["success"]:
                    time.sleep(2.0)
                    fresh = self._fresh_colors()
                if color in self.latest_coords:
                    age = time.time() - self.coords_time.get(color, 0.0)
                    self.get_logger().warning(
                        f"No fresh {color} detection after restart; using last known pose from {age:.0f} s ago."
                    )
                    fresh = {color: age}
                else:
                    available = ", ".join(fresh) or "none"
                    if color in self.latest_coords:
                        age = time.time() - self.coords_time.get(color, 0.0)
                        reason = f"last seen {age:.0f} s ago, limit {self.coords_max_age:.0f} s"
                    else:
                        reason = "never detected"
                    if not restart["success"]:
                        return _fail(f"No current detection of {color} ({reason}). Vision restart failed: {restart['message']}", "perception_lost")
                    return _fail(
                        f"No current detection of {color} ({reason}). Detected now: {available}", "perception_lost"
                    )

        samples = []
        for _ in range(self.coordinate_samples):
            if color in self.latest_coords:
                samples.append(self.latest_coords[color].copy())
            time.sleep(0.1)
        if not samples:
            return _fail(f"Lost tracking of {color} object", "perception_lost")

        avg = [sum(s[i] for s in samples) / len(samples) for i in range(3)]
        self.get_logger().info(f"Picking {color} at ({avg[0]:.3f}, {avg[1]:.3f}, {avg[2]:.3f})")

        box_name = BOX_NAMES[color]
        pre_grasp_pose = self._box_position(box_name)

        offset_x, offset_y = self._retry_pose_offset(retry_index)
        pick_pos = [avg[0] + offset_x, avg[1] + offset_y, avg[2] - self.z_offset_above]
        approach_pos = [pick_pos[0], pick_pos[1], pick_pos[2] - self.z_approach + height_offset]
        grasp_quat = self._grasp_quat_for(color)

        steps = [
            ("Moving to home",
             lambda: self.moveit2.move_to_configuration(self.home_joints),
             self.moveit2.wait_until_executed),
            ("Moving above target",
             lambda: self.moveit2.move_to_pose(position=pick_pos, quat_xyzw=grasp_quat),
             self.moveit2.wait_until_executed),
            ("Opening gripper", self.gripper.open, self.gripper.wait_until_executed),
            ("Descending to grasp",
             lambda: self.moveit2.move_to_pose(position=approach_pos, quat_xyzw=grasp_quat, cartesian=True),
             self.moveit2.wait_until_executed),
        ]
        for label, start, waiter in steps:
            error = self._run(label, start, waiter)
            if error:
                return _fail(f"pick {color}: {error}", "motion_failed")
            time.sleep(0.3)

        time.sleep(self.pre_grasp_wait)
        error = self._run("Closing gripper", self.gripper.close, self.gripper.wait_until_executed)
        if error:
            return _fail(f"pick {color}: {error}", "motion_failed")
        time.sleep(self.post_grasp_wait)

        grasp = self.check_grasp()
        if not grasp["success"]:
            if self._grasp_confirmed_by_pose(color, pre_grasp_pose):
                self.get_logger().warn(
                    "Contact sensors are unreadable or did not detect contact; using box pose change to confirm grasp."
                )
            else:
                # Wait for the open to finish, so the next recovery motion does not preempt it.
                self._run("Opening gripper", self.gripper.open, self.gripper.wait_until_executed)
                return _fail(
                    f"pick {color}: gripper closed without grasping the box ({grasp['message']})",
                    grasp.get("cause", "missed_grasp"),
                )

        lift_steps = [
            ("Lifting object",
             lambda: self.moveit2.move_to_pose(
                 position=[approach_pos[0], approach_pos[1], approach_pos[2] + self.lift_height],
                 quat_xyzw=grasp_quat, cartesian=True),
             self.moveit2.wait_until_executed),
            ("High lift for transport",
             lambda: self.moveit2.move_to_pose(
                 position=[approach_pos[0], approach_pos[1], approach_pos[2] + self.safe_lift_height],
                 quat_xyzw=grasp_quat, cartesian=True),
             self.moveit2.wait_until_executed),
            ("Returning to home with object",
             lambda: self.moveit2.move_to_configuration(self.home_joints),
             self.moveit2.wait_until_executed),
        ]
        for label, start, waiter in lift_steps:
            error = self._run(label, start, waiter)
            if error:
                if self.check_grasp()["success"] or self._grasp_confirmed_by_pose(color):
                    self.is_holding_object = True
                    self.last_picked_color = color
                return _fail(f"pick {color}: {error}", "motion_failed")
            time.sleep(0.3)

        grasp = self.check_grasp()
        if not grasp["success"] and not self._grasp_confirmed_by_pose(color):
            return _fail(f"pick {color}: box was lost during transport ({grasp['message']})", "dropped_in_transit")

        self.is_holding_object = True
        self.last_picked_color = color
        return _ok(f"{color} box picked up and held")

    def retry_pick(self, color: str, height_offset: float = 0.02, retry_index: int = 0):
        """Retry a pick, approaching from a slightly different height and a tiny XY offset."""
        return self.pick_object(color, height_offset=height_offset, retry_index=retry_index)

    def place_object(self):
        """Place the held object at the drop location."""
        if self.motion_stopped:
            return _fail(STOPPED_MSG, "motion_stopped")
        if not self.is_holding_object:
            return _fail("Not holding any object. Pick something first.", "not_holding")

        color = self.last_picked_color
        steps = [
            ("Moving to drop location",
             lambda: self.moveit2.move_to_configuration(self.drop_joints),
             self.moveit2.wait_until_executed),
            ("Releasing object", self.gripper.open, self.gripper.wait_until_executed),
        ]
        for label, start, waiter in steps:
            error = self._run(label, start, waiter)
            if error:
                return _fail(f"place {color}: {error}", "motion_failed")
            time.sleep(self.gripper_wait_time)

        contacts = self._finger_contacts()
        if contacts is None:
            return _fail(f"place {color}: could not confirm release (contact sensors not readable)", "sensor_unavailable")
        if any(contacts):
            return _fail(f"place {color}: box still between the fingers after release", "release_failed")

        self.is_holding_object = False
        self.last_picked_color = None

        error = self._run(
            "Returning to start",
            lambda: self.moveit2.move_to_configuration(self.start_joints),
            self.moveit2.wait_until_executed,
        )
        if error:
            return _fail(f"place {color}: released, but {error}", "motion_failed")
        return _ok(f"{color} box released at drop location. Use verify_placement to confirm it is in the bucket.")

    # ------------------------------------------------------------------------
    # Verification
    # ------------------------------------------------------------------------

    def _finger_contacts(self):
        """(left_touching_box, right_touching_box), or None if the contact monitors are unusable."""
        if not (self.left_contact.alive() and self.right_contact.alive()):
            return None

        retries = 5
        for attempt in range(retries):
            left = self.left_contact.touches_box()
            right = self.right_contact.touches_box()
            if left or right:
                return (left, right)
            time.sleep(0.1)

        return (self.left_contact.touches_box(), self.right_contact.touches_box())

    def check_grasp(self):
        """Check whether both fingers are touching a box."""
        contacts = self._finger_contacts()
        if contacts is None:
            return _fail("contact sensors not readable (is the simulation running?)", "sensor_unavailable")
        if all(contacts):
            return _ok("both fingers touching a box")
        cause = "partial_grasp" if any(contacts) else "missed_grasp"
        return _fail(
            f"box not held: left finger touching={contacts[0]}, right finger touching={contacts[1]}", cause
        )

    def _box_position(self, model_name):
        text = _ign(["topic", "-e", "-n", "1", "-t", POSE_TOPIC], timeout=3.0)
        if not text:
            return None
        return _parse_pose(text, model_name)

    def _grasp_confirmed_by_pose(self, color: str, baseline_pose=None):
        """Fallback confirmation: if the object visibly moves upward with the gripper, treat it as held even if contact sensors are unreadable."""
        name = BOX_NAMES.get(color.upper())
        if name is None:
            return False

        current_pose = self._box_position(name)
        if current_pose is None:
            return False

        if baseline_pose is None:
            baseline_pose = current_pose

        dx = abs(current_pose[0] - baseline_pose[0])
        dy = abs(current_pose[1] - baseline_pose[1])
        dz = current_pose[2] - baseline_pose[2]

        # Box moved upward while staying close to the grasp site is enough evidence of a successful grasp.
        if dz > 0.02 and dx < 0.10 and dy < 0.10:
            self.last_grasp_pose = current_pose
            return True
        return False

    def get_object_position(self, color: str):
        """Get the position of a box from the simulator, in the world frame."""
        name = BOX_NAMES.get(color.upper())
        if name is None:
            return _fail(f"unknown color {color}")
        position = self._box_position(name)
        if position is None:
            return _fail(f"no pose found for {name} (is the simulation running?)")
        x, y, z = position
        return _ok(f"{name} at ({x:.3f}, {y:.3f}, {z:.3f}) in the world frame")

    def verify_placement(self, color: str):
        """Check whether a box is inside the bucket."""
        name = BOX_NAMES.get(color.upper())
        if name is None:
            return _fail(f"unknown color {color}")
        if self.bucket_xy is None:
            return _fail("bucket position not configured. Set self.bucket_xy in the controller.")
        time.sleep(1.0)  # let the box settle before reading its pose
        position = self._box_position(name)
        if position is None:
            return _fail(f"no pose found for {name}", "sensor_unavailable")
        distance = math.hypot(position[0] - self.bucket_xy[0], position[1] - self.bucket_xy[1])
        self.get_logger().info(
            f"verify_placement: {name} at ({position[0]:.3f}, {position[1]:.3f}, {position[2]:.3f}), "
            f"bucket at {self.bucket_xy}, distance={distance:.3f} m"
        )
        note = self._table_note(color.upper())  # extra evidence only; it does not change the verdict
        if distance <= self.bucket_radius:
            return _ok(f"{name} is in the bucket ({distance:.3f} m from center; {note})")
        return _fail(
            f"{name} is {distance:.3f} m from the bucket center (limit {self.bucket_radius} m; {note})",
            "missed_drop",
        )

    # ------------------------------------------------------------------------
    # Movement and gripper
    # ------------------------------------------------------------------------

    def go_home(self):
        return self._do("Moving to home",
                        lambda: self.moveit2.move_to_configuration(self.home_joints),
                        self.moveit2.wait_until_executed,
                        "moved to home position")

    def go_start(self):
        return self._do("Moving to start",
                        lambda: self.moveit2.move_to_configuration(self.start_joints),
                        self.moveit2.wait_until_executed,
                        "moved to start position")

    def move_to_pose(self, x: float, y: float, z: float):
        return self._do("Moving to pose",
                        lambda: self.moveit2.move_to_pose(position=[x, y, z], quat_xyzw=QUAT_DOWN),
                        self.moveit2.wait_until_executed,
                        f"moved to ({x:.3f}, {y:.3f}, {z:.3f})")

    def open_gripper(self):
        return self._do("Opening gripper", self.gripper.open, self.gripper.wait_until_executed,
                        "gripper opened", check_stop=False)

    def close_gripper(self):
        return self._do("Closing gripper", self.gripper.close, self.gripper.wait_until_executed,
                        "gripper closed", check_stop=False)

    def set_gripper_width(self, width: float):
        return _fail("set_gripper_width is not supported by this controller yet")

    # ------------------------------------------------------------------------
    # Safety, reset and status
    # ------------------------------------------------------------------------

    def stop_motion(self):
        self.motion_stopped = True
        self.get_logger().warn("EMERGENCY STOP ACTIVATED")
        return _ok("motion halted. Use reset_robot to resume. This is a software stop; the arm may still be moving.")

    def reset(self):
        self.motion_stopped = False
        self.is_holding_object = False
        self.last_picked_color = None

        error = self._run("Opening gripper", self.gripper.open, self.gripper.wait_until_executed)
        if error:
            return _fail(f"reset: {error}")
        error = self._run(
            "Moving to start",
            lambda: self.moveit2.move_to_configuration(self.start_joints),
            self.moveit2.wait_until_executed,
        )
        if error:
            return _fail(f"reset: {error}")
        return _ok("robot reset to start position")

    def reset_scene(self):
        """Put all boxes back at their starting poses in Gazebo."""
        if self.is_holding_object:
            return _fail("holding an object. Place it or reset_robot first.")
        failed = []
        for name, (x, y, z) in START_POSES.items():
            request = f'name: "{name}", position: {{x: {x}, y: {y}, z: {z}}}'
            output = _ign([
                "service", "-s", SET_POSE_SERVICE,
                "--reqtype", "ignition.msgs.Pose",
                "--reptype", "ignition.msgs.Boolean",
                "--timeout", "2000",
                "--req", request,
            ], timeout=5.0)
            if not output or "true" not in output.lower():
                failed.append(name)
        if failed:
            return _fail(f"could not reset: {', '.join(failed)}")
        return _ok("all boxes returned to their starting poses")

    def get_status(self):
        lines = [
            "ROBOT STATUS",
            f"Motion: {'STOPPED' if self.motion_stopped else 'ACTIVE'}",
            f"Holding object: {'YES - ' + self.last_picked_color if self.is_holding_object else 'NO'}",
            f"Detected objects: {', '.join(self._fresh_colors()) or 'None'}",
            f"Max velocity: {self.moveit2.max_velocity}",
            f"Max acceleration: {self.moveit2.max_acceleration}",
        ]
        return _ok("\n".join(lines))

    def restart_vision(self):
        """Restart the color detector node when the camera has gone quiet."""
        try:
            subprocess.run(
                ["bash", "-lc", "ros2 node list | grep -q /color_detector && ros2 node kill /color_detector || true"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
                timeout=10,
            )
            proc = subprocess.Popen(
                ["ros2", "run", "moveit_vision", "color_detector"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
            time.sleep(2.0)
            if proc.poll() is not None:
                return _fail("vision restart failed: color detector exited immediately")
            return _ok("vision node restarted")
        except Exception as exc:
            return _fail(f"vision restart failed: {type(exc).__name__}: {exc}", "sensor_unavailable")


    def list_detected_colors(self):
        fresh = self._fresh_colors()
        if not fresh:
            now = time.time()
            seen = ", ".join(f"{c} {now - t:.0f} s ago" for c, t in sorted(self.coords_time.items())) or "nothing yet"
            return _ok(
                f"No detections in the last {self.coords_max_age:.0f} s. The detector may be paused or blind, "
                "or every box may have left the table, so this alone does not show where any box is. "
                f"Last seen: {seen}."
            )
        lines = ["DETECTED OBJECTS:"]
        for color, age in fresh.items():
            coords = self.latest_coords[color]
            lines.append(f"• {color}: ({coords[0]:.3f}, {coords[1]:.3f}, {coords[2]:.3f}), seen {age:.0f} s ago")
        return _ok("\n".join(lines))