#!/usr/bin/env python3
"""
Trial runner for the A / B / C comparison.

  A  open-loop      motion-completion status only; no verify tools, no recovery. Grasp/drop
                    failures are reported as SUCCESS (the old behaviour: arm finished = done).
  B  status-only    verify tools exist, but every result is just SUCCESS or FAILED (no cause,
                    no evidence). The agent can use retry_pick, same retry cap as C.
  C  full evidence  the current system: cause codes, evidence, recover() with the allowlist.

Ground truth comes from Gazebo (box pose vs bucket), never from the agent or the verify tools.

Usage (simulation, MoveIt and the detector already running):
    # paste your Groq key into GROQ_API_KEY near the top of this file
    python3 run_trials.py --reps 1 --limit 3      # pilot
    python3 run_trials.py --reps 3                # full run (resumable)

Outputs in --out (default ~/pick_and_place/trials):
    trials.csv           one row per trial (flushed after every trial)
    traces/<trial>.json  full tool trace + final answer
"""

import argparse
import csv
import json
import os
import random
import re
import time
from threading import Thread

import rclpy
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import StructuredTool
from langchain_classic.agents import create_tool_calling_agent, AgentExecutor
from langchain_groq import ChatGroq

import tool as tool_module
from robot_controller import RobotController, _ign, START_POSES, SET_POSE_SERVICE, BOX_NAMES, POSE_TOPIC

GROQ_API_KEY = ""  # paste your new Groq key between the quotes (or leave empty and use the GROQ_API_KEY env var)

CONDITIONS = ("A", "B", "C")
RAW_LOG = []  # what the controller really returned, before A/B hide the details from the agent
SCENES = ("nominal", "perturbed")
PERTURB_M = 0.03  # +/- uniform shift of the box start position in x and y
FINAL_SUFFIX = (
    "\n\nEnd your final reply with one line: 'FINAL: DONE' if the task is complete, "
    "or 'FINAL: NOT DONE' if it is not."
)
COLOR_WORD = {"R": "red", "G": "green", "B": "blue"}

CSV_FIELDS = [
    "trial_id", "condition", "scene", "color", "rep", "order",
    "gt_success", "box_distance_m", "claimed_done", "false_success", "false_failure",
    "duration_s", "n_tool_calls", "n_pick_calls", "n_verify_calls", "n_recovery_calls",
    "rtf", "time_scale", "settle_tries", "n_motion_failed", "n_replans", "replans_ok", "n_stale_pose", "n_failed_results", "failure_causes", "agent_error", "infra_flag",
    "final_answer",
]

# ----------------------------------------------------------------------------
# Prompts (C uses the real system prompt from main_agent.py)
# ----------------------------------------------------------------------------

_PROMPT_TAIL = [("placeholder", "{chat_history}"), ("human", "{query}"), ("placeholder", "{agent_scratchpad}")]

PROMPT_A = """You are a robot control assistant for a pick-and-place robotic arm.
You control a Panda arm in simulation. You pick colored boxes and place them in a bucket.
Colors are R (red), G (green), B (blue).

TOOLS
Pick and place: pick_red, pick_green, pick_blue, place_object
Movement: go_home, go_start
Gripper: open_gripper

RULES
1. Use the color-specific pick tools.
2. The robot holds one object at a time.
3. Always call tools. Never only describe what you would do.
4. For "pick X and put it in the bucket": pick_X, then place_object.
5. If a tool result is FAILED, do not continue as if it worked; report the failure.
Be concise. Call tools, don't talk about them."""

PROMPT_B = """You are a robot control assistant for a pick-and-place robotic arm.
You control a Panda arm in simulation. You pick colored boxes and place them in a bucket.
Colors are R (red), G (green), B (blue).

TOOLS
Pick and place: pick_red, pick_green, pick_blue, place_object, retry_pick(color, height_offset)
Verify: verify_grasp (after a pick), verify_placement(color) (after a place)
Movement: go_home, go_start
Gripper: open_gripper

RESULTS
Every tool result is SUCCESS or FAILED.
- A pick is successful only if the pick result AND verify_grasp are both SUCCESS.
- A placement is successful only if verify_placement is SUCCESS.

RULES
1. Use the color-specific pick tools.
2. The robot holds one object at a time.
3. Always call tools. Never only describe what you would do.
4. For "pick X and put it in the bucket": pick_X, verify_grasp, place_object, verify_placement.
5. If a result is FAILED, recover: call go_home or open_gripper if needed, then call retry_pick for that color. Do not repeat a failed call unchanged.
6. Use at most 3 retry_pick calls per color. If the limit is reached or a retry fails, stop and report.
7. Never say picked, placed or done unless the matching check returned SUCCESS.

EXAMPLES
User: "Pick the blue box."
Calls: pick_blue -> SUCCESS; verify_grasp -> FAILED; retry_pick(B, 0.02) -> SUCCESS; verify_grasp -> SUCCESS
Reply: "First grasp failed the check. Recovered on retry; the grasp is verified."

User: "Pick the green box." (still failing)
Calls: pick_green -> FAILED; retry_pick(G, 0.02) -> FAILED; retry_pick(G, 0.03) -> FAILED; retry_pick(G, 0.04) -> FAILED
Reply: "Not picked. Three retries failed. Stopping here."

Be concise. Call tools, don't talk about them."""

# ----------------------------------------------------------------------------
# Condition-specific tool sets
# ----------------------------------------------------------------------------

_CAUSE_RE = re.compile(r"^FAILED \[(\w+)\]")
MOTION_ONLY_OK = {"missed_grasp", "partial_grasp", "dropped_in_transit", "missed_drop", "release_failed", "not_holding"}


def _status_only(text: str) -> str:
    """B: keep only SUCCESS/FAILED."""
    return "SUCCESS" if str(text).startswith("SUCCESS") else "FAILED"


def _motion_only(text: str) -> str:
    """A: the arm either executed its motion or it did not. Grasp/drop outcomes are invisible."""
    text = str(text)
    if text.startswith("SUCCESS"):
        return "SUCCESS: motion completed"
    m = _CAUSE_RE.match(text)
    if m and m.group(1) in MOTION_ONLY_OK:
        return "SUCCESS: motion completed"
    return "FAILED: motion did not complete"


def _wrap(base, transform, description=None):
    func = base.func
    # the shared tool descriptions mention cause codes and recover(); A and B must not see that
    description = description or base.description.replace(tool_module.STATUS_NOTE, "")

    def wrapped(*args, **kwargs):
        raw = func(*args, **kwargs)
        RAW_LOG.append({"tool": base.name, "raw": str(raw)})
        return transform(raw)

    return StructuredTool.from_function(
        func=wrapped, name=base.name, description=description,
        args_schema=base.args_schema,
    )


def build_tools(condition):
    by = tool_module.tools_by_name
    if condition == "C":
        names = ("pick_red", "pick_green", "pick_blue", "recover", "place_object", "verify_placement",
                 "go_home", "go_start", "move_to_pose", "open_gripper", "close_gripper", "verify_grasp",
                 "stop_robot", "reset_robot", "check_status", "get_detected_colors",
                 "get_object_position", "log_attempt", "get_attempt_history")
        return [by[n] for n in names]
    if condition == "B":
        names = ("pick_red", "pick_green", "pick_blue", "retry_pick", "place_object", "verify_grasp",
                 "verify_placement", "go_home", "go_start", "open_gripper")
        return [_wrap(by[n], _status_only) for n in names]
    names = ("pick_red", "pick_green", "pick_blue", "place_object", "go_home", "go_start", "open_gripper")
    return [_wrap(by[n], _motion_only) for n in names]


def build_agent(condition, llm):
    if condition == "C":
        import main_agent  # real prompt; importing does not start the interactive loop
        prompt = main_agent.System_prompt
    else:
        text = PROMPT_A if condition == "A" else PROMPT_B
        prompt = ChatPromptTemplate.from_messages([("system", text)] + _PROMPT_TAIL)
    tools = build_tools(condition)
    agent = create_tool_calling_agent(llm=llm, prompt=prompt, tools=tools)
    return AgentExecutor(agent=agent, tools=tools, verbose=False, handle_parsing_errors=True,
                         max_iterations=20, max_execution_time=1500)


# ----------------------------------------------------------------------------
# Tool-call tracing
# ----------------------------------------------------------------------------

class Trace(BaseCallbackHandler):
    def __init__(self):
        self.events = []
        self._open = {}

    def on_tool_start(self, serialized, input_str, *, run_id, **kwargs):
        name = kwargs.get("name") or (serialized or {}).get("name", "?")
        self._open[run_id] = {"tool": name, "input": str(input_str), "t_start": time.time()}

    def on_tool_end(self, output, *, run_id, **kwargs):
        ev = self._open.pop(run_id, {"tool": "?", "input": "", "t_start": time.time()})
        ev["t_end"] = time.time()
        ev["output"] = str(getattr(output, "content", output))
        self.events.append(ev)

    def on_tool_error(self, error, *, run_id, **kwargs):
        ev = self._open.pop(run_id, {"tool": "?", "input": "", "t_start": time.time()})
        ev["t_end"] = time.time()
        ev["output"] = f"TOOL ERROR: {error}"
        self.events.append(ev)


# ----------------------------------------------------------------------------
# Scene, ground truth, scoring
# ----------------------------------------------------------------------------

def scene_offsets(scene, color, rep):
    """Same offsets for every condition, so A/B/C see identical scenes (paired design)."""
    if scene == "nominal":
        return {n: (0.0, 0.0) for n in START_POSES}
    rng = random.Random(f"{scene}-{color}-{rep}")
    return {n: (rng.uniform(-PERTURB_M, PERTURB_M), rng.uniform(-PERTURB_M, PERTURB_M)) for n in START_POSES}


def set_box(name, x, y, z):
    req = (f'name: "{name}", position: {{x: {x}, y: {y}, z: {z}}}, '
           f'orientation: {{x: 0, y: 0, z: 0, w: 1}}')  # upright, so a tumbled box does not start the next trial tilted
    for _ in range(3):  # the service can time out while the slow simulation is busy
        out = _ign(["service", "-s", SET_POSE_SERVICE, "--reqtype", "ignition.msgs.Pose",
                    "--reptype", "ignition.msgs.Boolean", "--timeout", "5000", "--req", req], timeout=8.0)
        if out and "true" in out.lower():
            return True
        time.sleep(2.0)
    return False


# The world file spawns the boxes at z = 0.70 m, but the table top is at 0.366 m, so a box rests at z = 0.416 m.
# Placing a box at 0.70 m drops it 28 cm onto the table at every trial and it tumbles. Place it at rest height.
REST_Z = 0.42
STATS_TOPIC = "/world/empty_world/stats"
MAX_TIME_SCALE = 4.0


def _sim_time(text):
    m = re.search(r"sim_time\s*\{([^}]*)\}", text or "")
    if not m:
        return None
    sec = re.search(r"sec:\s*(-?\d+)", m.group(1))
    nsec = re.search(r"nsec:\s*(-?\d+)", m.group(1))
    return (int(sec.group(1)) if sec else 0) + (int(nsec.group(1)) if nsec else 0) * 1e-9


def measure_rtf(gap=4.0):
    """Real-time factor of the simulation: simulated seconds per wall second over a short window."""
    a = _ign(["topic", "-e", "-n", "1", "-t", STATS_TOPIC], timeout=6.0)
    t_a = time.time()
    time.sleep(gap)
    b = _ign(["topic", "-e", "-n", "1", "-t", STATS_TOPIC], timeout=6.0)
    t_b = time.time()
    sa, sb = _sim_time(a), _sim_time(b)
    if sa is None or sb is None or t_b <= t_a:
        return None
    return max(0.0, (sb - sa) / (t_b - t_a))


def apply_time_scale(ctrl, base, rtf):
    """Stretch the wall-clock waits by the simulation slow-down (1 = real time, capped)."""
    scale = 1.0 if not rtf else min(MAX_TIME_SCALE, max(1.0, 1.0 / rtf))
    ctrl.coords_max_age = base["coords_max_age"] * scale
    ctrl.vision_grace_period = base["vision_grace_period"] * scale
    ctrl.detection_wait = base["detection_wait"] * scale
    ctrl.time_scale = scale
    return round(scale, 2)


def box_state(name):
    """(x, y, z, up_z): up_z is the vertical component of the box z-axis (1.0 = upright)."""
    text = _ign(["topic", "-e", "-n", "1", "-t", POSE_TOPIC], timeout=4.0)
    if not text:
        return None
    start = text.find(f'name: "{name}"')
    if start < 0:
        return None
    rest = text[start:]
    nxt = rest.find('name: "', 1)
    block = rest if nxt < 0 else rest[:nxt]
    def grab(section, axis):
        sec = re.search(section + r"\s*\{([^}]*)\}", block)
        if not sec:
            return 0.0
        m = re.search(rf"\b{axis}:\s*([-+\w.]+)", sec.group(1))
        return float(m.group(1)) if m else 0.0  # protobuf omits zero values
    x, y, z = (grab("position", a) for a in "xyz")
    qx, qy = grab("orientation", "x"), grab("orientation", "y")
    return x, y, z, 1.0 - 2.0 * (qx * qx + qy * qy)


def settle_boxes(targets, scale, tries=3, tilt_tol=0.996, move_tol=0.003, pos_tol=0.02):
    """Wait until every box rests upright at its target; set the poses again if one tumbles.
    set_pose does not clear velocities, so a box that was tumbling can keep tilting."""
    for attempt in range(1, tries + 1):
        time.sleep(2.0 * scale)
        first = {n: box_state(n) for n in targets}
        time.sleep(2.0 * scale)
        second = {n: box_state(n) for n in targets}
        bad = []
        for n, (tx, ty) in targets.items():
            a, b = first[n], second[n]
            if a is None or b is None:
                bad.append(f"{n}: pose unreadable")
            elif abs(b[2] - 0.416) > 0.03:
                bad.append(f"{n}: not on the table (z={b[2]:.3f})")
            elif b[3] < tilt_tol:
                bad.append(f"{n}: tilted (up_z={b[3]:.3f})")
            elif max(abs(a[0] - b[0]), abs(a[1] - b[1]), abs(a[2] - b[2])) > move_tol:
                bad.append(f"{n}: still moving")
            elif ((b[0] - tx) ** 2 + (b[1] - ty) ** 2) ** 0.5 > pos_tol:
                bad.append(f"{n}: off target by {((b[0] - tx) ** 2 + (b[1] - ty) ** 2) ** 0.5:.3f} m")
        if not bad:
            return attempt
        print(f"  settle attempt {attempt}/{tries}: {'; '.join(bad)}")
        if attempt < tries:
            for n, (tx, ty) in targets.items():
                set_box(n, tx, ty, REST_Z)
    raise RuntimeError(f"boxes did not settle upright: {'; '.join(bad)}")


def prepare_scene(ctrl, scene, color, rep, scale=1.0, vision_wait=90.0):
    ctrl.is_holding_object = False
    ctrl.motion_stopped = False
    r = ctrl.reset()  # open gripper, go to start pose
    if not r.get("success"):
        raise RuntimeError(f"robot reset failed: {r.get('message')}")
    offsets = scene_offsets(scene, color, rep)
    targets = {}
    for name, (x, y, z) in START_POSES.items():
        dx, dy = offsets[name]
        targets[name] = (round(x + dx, 4), round(y + dy, 4))
        if not set_box(name, targets[name][0], targets[name][1], REST_Z):
            raise RuntimeError(f"could not place {name}")
    tool_module._recovery_count.clear()
    tool_module._last_phase = "pick"
    try:
        os.remove(tool_module.ATTEMPT_LOG_PATH)
    except OSError:
        pass
    tries = settle_boxes(targets, scale)
    # wait until the detector has seen all three boxes after the move
    vision_wait *= scale
    t0 = time.time()
    while time.time() - t0 < vision_wait:
        if len(ctrl._fresh_colors()) >= 3 and all(time.time() - ctrl.coords_time.get(c, 0) < 15 * scale for c in "RGB"):
            return tries
        time.sleep(2.0)
    now = time.time()
    seen = ", ".join(f"{c} {now - ctrl.coords_time[c]:.0f}s ago" if c in ctrl.coords_time else f"{c} never" for c in "RGB")
    raise RuntimeError(f"detector did not report all three boxes within {vision_wait:.0f}s after scene reset (last seen: {seen})")


def ground_truth(ctrl, color):
    pos = ctrl._box_position(BOX_NAMES[color])
    if pos is None:
        return None, None
    d = ((pos[0] - ctrl.bucket_xy[0]) ** 2 + (pos[1] - ctrl.bucket_xy[1]) ** 2) ** 0.5
    return d <= ctrl.bucket_radius, d


def claimed_done(text):
    m = re.findall(r"FINAL:\s*(NOT DONE|DONE)", str(text), flags=re.I)
    if not m:
        return None
    return m[-1].upper() == "DONE"


def summarize(events, raw_log=None):
    outs = [(e["tool"], e["output"]) for e in events]  # what the agent saw
    true = [(r["tool"], r["raw"]) for r in raw_log] if raw_log else outs  # what the controller returned
    causes = []
    for _, o in true:
        m = _CAUSE_RE.match(o)
        if m:
            causes.append(m.group(1))
    return {
        "n_tool_calls": len(outs),
        "n_pick_calls": sum(t.startswith("pick_") for t, _ in outs),
        "n_verify_calls": sum(t.startswith("verify_") for t, _ in outs),
        "n_recovery_calls": sum(t in ("recover", "retry_pick") for t, _ in outs),
        "n_motion_failed": causes.count("motion_failed"),
        "n_failed_results": sum(o.startswith("FAILED") for _, o in outs),
        "failure_causes": ";".join(causes),
    }


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def done_ids(path):
    if not os.path.exists(path):
        return set()
    with open(path, newline="") as f:
        # trials flagged as infrastructure failures are re-run; the analysis keeps the last row per trial_id
        return {r["trial_id"] for r in csv.DictReader(f) if r.get("infra_flag") != "1"}


def build_plan(args):
    """One colour at a time, in the order given by --colors. Inside a colour block, the scene cells
    (scene, rep) are shuffled and the conditions of one cell run back to back in random order."""
    rng = random.Random(args.seed)
    ordered = []
    for color in args.colors:
        cells = {}
        for scene in args.scenes:
            for rep in range(args.reps):
                cells[(scene, rep)] = [{"scene": scene, "color": color, "rep": rep, "condition": c}
                                       for c in args.conditions]
        keys = list(cells)
        rng.shuffle(keys)
        for k in keys:
            group = cells[k]
            rng.shuffle(group)
            ordered.extend(group)
    for i, p in enumerate(ordered):
        p["order"] = i
        p["trial_id"] = f"{p['scene']}_{p['color']}_{p['rep']}_{p['condition']}"
    return ordered


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.expanduser("~/pick_and_place/trials"))
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--scenes", nargs="+", default=list(SCENES), choices=SCENES)
    ap.add_argument("--colors", nargs="+", default=["B", "R", "G"], help="run one colour block after another, in this order")
    ap.add_argument("--conditions", nargs="+", default=list(CONDITIONS), choices=CONDITIONS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--perturb", type=float, default=PERTURB_M, help="perturbation half-range in metres")
    ap.add_argument("--limit", type=int, default=0, help="stop after this many new trials (pilot)")
    args = ap.parse_args()
    globals()["PERTURB_M"] = args.perturb

    key = GROQ_API_KEY or os.environ.get("GROQ_API_KEY")
    if not key:
        raise SystemExit("Paste your Groq key into GROQ_API_KEY at the top of run_trials.py.")
    os.environ["GROQ_API_KEY"] = key

    os.makedirs(os.path.join(args.out, "traces"), exist_ok=True)
    csv_path = os.path.join(args.out, "trials.csv")
    tool_module.ATTEMPT_LOG_PATH = os.path.join(args.out, "attempt_history.json")
    finished = done_ids(csv_path)
    plan = [p for p in build_plan(args) if p["trial_id"] not in finished]
    if args.limit:
        plan = plan[: args.limit]
    print(f"{len(finished)} trials already done, {len(plan)} to run")

    rclpy.init()
    ctrl = RobotController()
    tool_module.set_robot_controller(ctrl)
    ex = rclpy.executors.MultiThreadedExecutor(2)
    ex.add_node(ctrl)
    Thread(target=ex.spin, daemon=True).start()
    time.sleep(3)
    base = {k: getattr(ctrl, k) for k in ("coords_max_age", "vision_grace_period", "detection_wait")}
    skips = 0
    has_counters = hasattr(ctrl, "replan_count")  # only in the patched controller

    llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0, max_tokens=1000, api_key=key)
    agents = {c: build_agent(c, llm) for c in CONDITIONS}

    new_file = not os.path.exists(csv_path)
    with open(csv_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if new_file:
            writer.writeheader()
        for i, p in enumerate(plan, 1):
            tid, color = p["trial_id"], p["color"]
            print(f"\n=== [{i}/{len(plan)}] {tid} ===")
            row = {k: p.get(k, "") for k in ("trial_id", "condition", "scene", "color", "rep", "order")}
            infra = []
            rtf = measure_rtf()
            scale = apply_time_scale(ctrl, base, rtf)
            agents[p["condition"]].max_execution_time = 1500 * scale
            row.update(rtf="" if rtf is None else round(rtf, 3), time_scale=scale)
            print(f"  real-time factor {row['rtf']}, time scale x{scale}")
            try:
                row["settle_tries"] = prepare_scene(ctrl, p["scene"], color, p["rep"], scale)
            except Exception as e:
                row.update(agent_error=f"scene setup: {e}", infra_flag=1)
                print(f"  skipped: {e}")
                writer.writerow(row)
                f.flush()
                skips += 1
                if skips >= 2:
                    print("\nStopping: two scene setups failed in a row. Restart the simulation and the detector, "
                          "then run the same command again; finished trials are kept.")
                    break
                continue
            skips = 0

            query = f"Pick the {COLOR_WORD[color]} box and put it in the bucket." + FINAL_SUFFIX
            trace, output, error = Trace(), "", ""
            t0 = time.time()
            for attempt in range(3):
                trace = Trace()
                RAW_LOG.clear()
                if has_counters:
                    ctrl.replan_count = ctrl.replan_ok = ctrl.stale_pose_uses = 0
                try:
                    res = agents[p["condition"]].invoke({"query": query, "chat_history": []},
                                                        config={"callbacks": [trace]})
                    output, error = res.get("output", ""), ""
                    break
                except Exception as e:  # e.g. Groq connection error
                    error = f"{type(e).__name__}: {e}"
                    if trace.events:   # the robot already moved: do not rerun
                        break
                    infra.append("llm_retry")
                    time.sleep(5)
            duration = time.time() - t0

            gt, dist = ground_truth(ctrl, color)
            claim = claimed_done(output)
            row.update(summarize(trace.events, RAW_LOG))
            if has_counters:
                row.update(n_replans=ctrl.replan_count, replans_ok=ctrl.replan_ok, n_stale_pose=ctrl.stale_pose_uses)
            row.update(
                gt_success="" if gt is None else int(gt),
                box_distance_m="" if dist is None else round(dist, 4),
                claimed_done="" if claim is None else int(claim),
                false_success="" if gt is None or claim is None else int(bool(claim) and not gt),
                false_failure="" if gt is None or claim is None else int((not claim) and gt),
                duration_s=round(duration, 1),
                agent_error=error,
                infra_flag=int(bool(error) or gt is None or "llm_retry" in infra),
                final_answer=str(output).replace("\n", " | ")[:600],
            )
            writer.writerow(row)
            f.flush()
            with open(os.path.join(args.out, "traces", f"{tid}.json"), "w") as tf:
                json.dump({"row": row, "events": trace.events, "raw": list(RAW_LOG), "final": output}, tf, indent=2)
            print(f"  gt_success={row['gt_success']} claimed_done={row['claimed_done']} "
                  f"false_success={row['false_success']} calls={row['n_tool_calls']} {duration:.0f}s")

    ex.shutdown()
    ctrl.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
