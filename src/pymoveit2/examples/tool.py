#!/usr/bin/env python3
"""
Robot control tools for pick-and-place operations.

Every controller method should return either:
  - a dict: {"success": bool, "message": str}, or
  - a bool.
Anything else is reported as FAILED, so an unverified result is never treated as success.
"""

import json
import os
from datetime import datetime

from langchain_core.tools import StructuredTool

# ============================================================================
# GLOBAL ROBOT CONTROLLER REFERENCE
# ============================================================================
_robot_controller = None
ATTEMPT_LOG_PATH = os.path.expanduser("~/pick_and_place/attempt_history.json")


def set_robot_controller(controller):
    """Set the robot controller instance for tools to use"""
    global _robot_controller
    _robot_controller = controller


# ============================================================================
# RESULT HANDLING
# ============================================================================

STATUS_NOTE = (
    " The result starts with SUCCESS or FAILED. Only say the task is done if the result is SUCCESS. "
    "If it is FAILED, report the failure and do not continue as if it worked. "
    "A FAILED result may name a cause in square brackets. To recover, call recover with that cause "
    "instead of choosing other moves yourself."
)


def make_tool(name, func, description):
    """Wrap a function as a LangChain StructuredTool with an explicit status rule."""
    return StructuredTool.from_function(
        func=func, name=name, description=description + STATUS_NOTE
    )


def _format_result(result):
    """Convert a controller result into an explicit SUCCESS or FAILED string."""
    if isinstance(result, bool):
        return "SUCCESS" if result else "FAILED"
    if isinstance(result, dict) and "success" in result:
        status = "SUCCESS" if result["success"] else "FAILED"
        if not result["success"] and result.get("cause"):
            status = f"{status} [{result['cause']}]"
        return f"{status}: {result.get('message', '')}".rstrip(": ")
    # Plain strings are not trusted as success: the controller must say so explicitly.
    return (
        f"FAILED: controller returned an unrecognized result ({result!r}). "
        "Treat the action as not done."
    )


_PICK_METHODS = {"pick_object", "retry_pick"}
_PLACE_METHODS = {"place_object", "verify_placement"}
_last_phase = "pick"  # "pick" or "place": which phase the most recent task action belonged to


def _call_controller(method_name, *args, **kwargs):
    """Call a controller method and return an explicit SUCCESS or FAILED result."""
    global _last_phase
    if method_name in _PICK_METHODS:
        _last_phase = "pick"
    elif method_name in _PLACE_METHODS:
        _last_phase = "place"
    if _robot_controller is None:
        return "FAILED: robot controller not initialized"
    method = getattr(_robot_controller, method_name, None)
    if method is None:
        return f"FAILED: controller method '{method_name}' is not implemented"
    try:
        return _format_result(method(*args, **kwargs))
    except Exception as e:
        return f"FAILED: {method_name} raised {type(e).__name__}: {e}"


# ============================================================================
# ATTEMPT MEMORY (stored locally, independent of the controller)
# ============================================================================

def _load_attempts():
    if not os.path.exists(ATTEMPT_LOG_PATH):
        return []
    try:
        with open(ATTEMPT_LOG_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return []


def _save_attempts(attempts):
    with open(ATTEMPT_LOG_PATH, "w", encoding="utf-8") as f:
        json.dump(attempts, f, indent=2)


# ============================================================================
# CORE ROBOT FUNCTIONS
# ============================================================================

def pick_red_func(input: str = ""):
    """Pick up the red object"""
    return _call_controller("pick_object", "R")


def pick_green_func(input: str = ""):
    """Pick up the green object"""
    return _call_controller("pick_object", "G")


def pick_blue_func(input: str = ""):
    """Pick up the blue object"""
    return _call_controller("pick_object", "B")


def place_object_func(input: str = ""):
    """Place the currently held object at drop location"""
    return _call_controller("place_object")


def go_home_func(input: str = ""):
    """Move robot to home position"""
    return _call_controller("go_home")


def go_start_func(input: str = ""):
    """Move robot to start position"""
    return _call_controller("go_start")


def open_gripper_func(input: str = ""):
    """Open the robot gripper"""
    return _call_controller("open_gripper")


def close_gripper_func(input: str = ""):
    """Close the robot gripper"""
    return _call_controller("close_gripper")


def stop_robot_func(input: str = ""):
    """Emergency stop - halt all robot motion"""
    return _call_controller("stop_motion")


def check_status_func(input: str = ""):
    """Check robot status and detected objects"""
    return _call_controller("get_status")


def reset_robot_func(input: str = ""):
    """Reset robot to initial state"""
    return _call_controller("reset")


def get_detected_colors_func(input: str = ""):
    """Get list of currently detected colored objects"""
    return _call_controller("list_detected_colors")


# ============================================================================
# VERIFICATION AND RECOVERY
# ============================================================================

# Allowed recovery moves for each failure cause. The agent can only pick a cause; the moves
# and their order are fixed here, and the number of recoveries per color is capped in code.
RECOVERY_MOVES = {
    "motion_failed": ["go_home"],
    "missed_grasp": ["open_gripper", "go_home", "retry_pick"],
    "partial_grasp": ["open_gripper", "go_home", "retry_pick"],
    "dropped_in_transit": ["open_gripper", "go_home", "retry_pick"],
    "missed_drop": ["go_home", "retry_pick"],
    "release_failed": ["open_gripper"],
    "perception_lost": [],  # no safe move: re-check detection and report
}
MAX_RECOVERIES = 3                  # recovery attempts allowed per task/action
RETRY_OFFSETS = (0.02, 0.03, 0.04)  # approach height offset (m) for each successive retry
_recovery_count = {}

PICK_RECOVERY_CAUSES = {"missed_grasp", "partial_grasp", "dropped_in_transit"}
PLACE_RECOVERY_CAUSES = {"missed_drop", "release_failed"}


def _recovery_task_key(task_name: str, color: str = "") -> str:
    """Build a per-task recovery key so each action gets its own retry budget."""
    task_name = str(task_name).strip().lower() or "task"
    color = str(color).upper().strip()
    return f"{task_name}:{color}" if color else task_name


def _recovery_task_for_cause(cause: str) -> str:
    cause = str(cause).strip().lower()
    if cause == "motion_failed":
        return _last_phase  # a motion can fail in either phase: charge the budget to the phase it failed in
    if cause in PICK_RECOVERY_CAUSES:
        return "pick"
    if cause in PLACE_RECOVERY_CAUSES:
        return "place"
    return "task"


def verify_grasp_func(input: str = ""):
    """Check whether the gripper is holding an object, using the finger contact sensors."""
    return _call_controller("check_grasp")


def verify_placement_func(color: str):
    """Check whether the box of the given color is inside the bucket."""
    color = str(color).upper()
    result = _call_controller("verify_placement", color)
    if result.startswith("SUCCESS"):
        # A verified placement finishes this color's task: clear its pick and place budgets.
        for task_key in list(_recovery_count):
            if task_key == color or task_key.endswith(f":{color}"):
                _recovery_count.pop(task_key, None)
    return result


def _recovery_limit_message(task_name: str, count: int):
    label = str(task_name).replace(":", " ")
    return (
        f"FAILED [retry_limit]: {label} already used {count} of {MAX_RECOVERIES} recovery attempts. "
        "Stop and report what went wrong."
    )


def retry_pick_func(color: str, height_offset: float = 0.02):
    """Retry picking the box of the given color, approaching from a different height and tiny XY offset."""
    color = str(color).upper()
    task_key = _recovery_task_key("pick", color)
    count = _recovery_count.get(task_key, 0)
    if count >= MAX_RECOVERIES:
        return _recovery_limit_message(task_key, count)
    _recovery_count[task_key] = count + 1
    return _call_controller("retry_pick", color, float(height_offset), retry_index=count)


def recover_func(color: str, cause: str):
    """Run the allowed recovery moves for a failure cause, within the per-task retry cap."""
    color = str(color).upper()
    cause = str(cause).strip().lower()
    moves = RECOVERY_MOVES.get(cause)
    if moves is None:
        return f"FAILED [unknown_cause]: '{cause}' is not an allowed cause. Allowed: {', '.join(RECOVERY_MOVES)}"
    if not moves:
        return f"FAILED [{cause}]: no recovery move is allowed for this cause. Check get_detected_colors, then report."

    task_name = _recovery_task_for_cause(cause)
    task_key = _recovery_task_key(task_name, color)
    count = _recovery_count.get(task_key, 0)
    if count >= MAX_RECOVERIES:
        return _recovery_limit_message(task_key, count)
    _recovery_count[task_key] = count + 1

    attempt = f"recovery attempt {count + 1}/{MAX_RECOVERIES} for {cause}"
    result = ""
    for move in moves:
        if move == "retry_pick":
            result = _call_controller("retry_pick", color, RETRY_OFFSETS[count % len(RETRY_OFFSETS)], retry_index=count)
        else:
            result = _call_controller(move)
        if result.startswith("FAILED"):
            return f"{result} ({attempt}, stopped at {move})"
    if moves[-1] == "retry_pick":
        return f"{result} ({attempt})"
    return (
        f"SUCCESS: recovery moves done ({', '.join(moves)}; {attempt}). This does not mean the task is "
        "complete. Re-check with verify_grasp or verify_placement."
    )


def get_object_position_func(color: str):
    """Get the current position of the box of the given color."""
    return _call_controller("get_object_position", str(color).upper())


def move_to_pose_func(x: float, y: float, z: float):
    """Move the end effector to a Cartesian position (meters, robot base frame)."""
    return _call_controller("move_to_pose", float(x), float(y), float(z))


def set_gripper_width_func(width: float):
    """Set the gripper opening width in meters."""
    return _call_controller("set_gripper_width", float(width))


def reset_scene_func(input: str = ""):
    """Put all boxes back at their starting poses."""
    _recovery_count.clear()  # a new scene starts a fresh recovery budget
    return _call_controller("reset_scene")


# ============================================================================
# ATTEMPT MEMORY
# ============================================================================

def log_attempt_func(color: str, action: str, outcome: str, notes: str = ""):
    """Record one pick or place attempt and its outcome."""
    attempts = _load_attempts()
    attempts.append({
        "time": datetime.now().isoformat(timespec="seconds"),
        "color": str(color).upper(),
        "action": action,
        "outcome": outcome,
        "notes": notes,
    })
    try:
        _save_attempts(attempts)
    except OSError as e:
        return f"FAILED: could not save attempt: {e}"
    return f"SUCCESS: attempt {len(attempts)} recorded"


def get_attempt_history_func(color: str = ""):
    """Get the recorded attempts, optionally filtered by color (last 20)."""
    attempts = _load_attempts()
    if color:
        attempts = [a for a in attempts if a.get("color") == str(color).upper()]
    if not attempts:
        return "No attempts recorded"
    return json.dumps(attempts[-20:], indent=2)


# ============================================================================
# LOGGING
# ============================================================================

def save_robot_log(data: str, filename: str = "robot_operations.log"):
    """Save robot operation log to file with timestamp"""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    try:
        with open(filename, "a", encoding="utf-8") as f:
            f.write(f"Timestamp: {timestamp}\n{data}\n{'=' * 40}\n\n")
        return f"SUCCESS: log saved to {filename}"
    except OSError as e:
        return f"FAILED: could not save log: {e}"


# ============================================================================
# TOOL DEFINITIONS
# ============================================================================

_TOOL_SPECS = [
    # Pick operations
    ("pick_red", pick_red_func,
     "Pick up the RED object. Use when the user asks to pick, grab, get, or retrieve the red object. "
     "No input parameters required."),
    ("pick_green", pick_green_func,
     "Pick up the GREEN object. Use when the user asks to pick, grab, get, or retrieve the green object. "
     "No input parameters required."),
    ("pick_blue", pick_blue_func,
     "Pick up the BLUE object. Use when the user asks to pick, grab, get, or retrieve the blue object. "
     "No input parameters required."),
    ("retry_pick", retry_pick_func,
     "Retry picking a box after a failed grasp, approaching from a different height. "
     "Input: color (R, G, or B) and optional height_offset in meters."),
    ("recover", recover_func,
     "Recover from a FAILED result using only the allowed moves for its cause. "
     "Input: color (R, G, or B) and cause (the code in square brackets in the FAILED result, "
     f"one of: {', '.join(RECOVERY_MOVES)}). Limited to {MAX_RECOVERIES} recovery attempts per task/action."),

    # Place operation
    ("place_object", place_object_func,
     "Place the currently held object at the drop location (bucket). Robot must be holding an object. "
     "No input parameters required."),
    ("verify_placement", verify_placement_func,
     "Check whether the box of a given color is in the bucket. Input: color (R, G, or B)."),

    # Movement
    ("go_home", go_home_func,
     "Move the robot arm to its HOME position (safe resting pose). No input parameters required."),
    ("go_start", go_start_func,
     "Move the robot arm to its START position (initial ready pose). No input parameters required."),
    ("move_to_pose", move_to_pose_func,
     "Move the end effector to a Cartesian position. Input: x, y, z in meters (robot base frame)."),

    # Gripper
    ("open_gripper", open_gripper_func,
     "Open the robot gripper. No input parameters required."),
    ("close_gripper", close_gripper_func,
     "Close the robot gripper. No input parameters required."),
    ("set_gripper_width", set_gripper_width_func,
     "Set the gripper opening to a specific width. Input: width in meters."),
    ("verify_grasp", verify_grasp_func,
     "Check whether the gripper is holding an object, using the finger contact sensors. "
     "Use after a pick to confirm it worked. No input parameters required."),

    # Safety and control
    ("stop_robot", stop_robot_func,
     "EMERGENCY STOP - immediately halt all robot motion. Use when the user says stop, halt, or emergency. "
     "No input parameters required."),
    ("reset_robot", reset_robot_func,
     "Reset the robot to its initial state and clear errors. No input parameters required."),
    ("reset_scene", reset_scene_func,
     "Put all boxes back at their starting poses. Use between test runs. No input parameters required."),

    # Status and information
    ("check_status", check_status_func,
     "Check the current status of the robot system. No input parameters required."),
    ("get_detected_colors", get_detected_colors_func,
     "List the colored objects currently detected by the vision system. No input parameters required."),
    ("get_object_position", get_object_position_func,
     "Get the current position of the box of a given color. Input: color (R, G, or B)."),

    # Attempt memory
    ("log_attempt", log_attempt_func,
     "Record one pick or place attempt and its outcome so failed fixes are not repeated. "
     "Input: color, action, outcome, and optional notes."),
    ("get_attempt_history", get_attempt_history_func,
     "Get recorded attempts, optionally filtered by color. Input: optional color."),

    # Logging
    ("save_robot_log", save_robot_log,
     "Save robot operation logs or status information to a file. Input: data (text) and optional filename."),
]

all_tools = [make_tool(name, func, desc) for name, func, desc in _TOOL_SPECS]
tools_by_name = {t.name: t for t in all_tools}


def _pick(*names):
    return [tools_by_name[n] for n in names]


pick_tools = _pick("pick_red", "pick_green", "pick_blue", "recover")
place_tools = _pick("place_object", "verify_placement")
movement_tools = _pick("go_home", "go_start", "move_to_pose")
gripper_tools = _pick("open_gripper", "close_gripper", "verify_grasp")
control_tools = _pick("stop_robot", "reset_robot", "reset_scene")
info_tools = _pick("check_status", "get_detected_colors", "get_object_position")
memory_tools = _pick("log_attempt", "get_attempt_history")
utility_tools = _pick("save_robot_log")