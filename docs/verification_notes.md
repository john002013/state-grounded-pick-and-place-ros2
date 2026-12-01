> Internal code-verification notes: each value used in the methodology, with the source file it was checked against. File names refer to the project workspace in `src/`.

# Verification notes for 03_methodology.tex

Checked against the files in `pick_and_place.zip` (`src/pymoveit2/examples/`, `moveit_vision`, `moveit2_description`). The file compiles (booktabs, no vertical lines, labels kept). It has no `\section` line, so `sec:methodology` must be defined by the parent `\section{Methodology}`; add `\label{sec:methodology}` there if it is missing.

## a. Final values and sources

| Item | Final value | Source |
|---|---|---|
| ROS 2 | Humble | `john.launch.py` (`is_ignition` when `ros_distro == "humble"`) |
| Gazebo | Fortress (see d) | Ignition plugins in `empty.world`, `ign` CLI |
| LLM | `openai/gpt-oss-120b`, temperature 0, max_tokens 1000 | `run_trial.py` `main()` |
| Executor limits (all conditions) | 20 iterations, 1500 s | `run_trial.py` `build_agent` |
| Interactive agent (not used in trials) | temperature 0.1, 15 iterations | `main_agent.py` |
| Velocity / acceleration scale | 0.25 | `robot_controller.py` `__init__` |
| Planning defaults | 5 attempts, 0.5 s | `pymoveit2/moveit2.py` L2219-2220 |
| Boxes | 0.06x0.06x0.10 m, red (0.6,0.6,0.70), green (0.8,0.6,0.70), blue (0.4,0.6,0.70), world frame | `empty.world`, `START_POSES` |
| Bucket | `Trash_01_001`, static, (0.6,-0.6,0.0); hard-coded `bucket_xy`; radius 0.15 m | `empty.world`, `robot_controller.py` |
| Perturbation | independent uniform +/-0.03 m in x and y per box, seed `"{scene}-{color}-{rep}"`, z unchanged | `run_trial.py` `scene_offsets` |
| Order seed | `--seed`, default 0 | `build_plan` |
| Camera | 10 Hz, 640x320 RGB, FOV 1.0 rad, at (0.6,0,1.0) m from `panda_link0` | `sensor.xacro` |
| Detector | HSV thresholds, contour centre, assumed depth 0.1 m, empirical lateral scale, TF to `panda_link0`, G +0.01 / B -0.0215 m, yaw from min-area rectangle (+/-45 deg); one message per contour per frame | `color_detector.py` |
| Freshness | 15 s, +8 s grace, wait 30 s, then restart attempt, then last known pose of any age; `perception_lost` only if never detected | `_fresh_colors`, `pick_object` |
| Pick | home, above target (z-0.55), open, Cartesian descent (-0.35 + retry offset), 0.4 s, close, 0.2 s, check, lift +0.20, high lift +0.40, home, check | `pick_object` |
| Place | `drop`, open, 0.3 s, release check, `start` | `place_object` |
| Re-plan | one re-plan after 2 s if the first attempt fails in under 5 s and not stopped | `_run` |
| Contact check | both fingers on any box; 5 retries x 0.1 s | `check_grasp`, `_finger_contacts`, `_touches_box` |
| Box-rise fallback | after closing only: rise > 2 cm, within 10 cm in x and y | `_grasp_confirmed_by_pose` |
| A masking | grasp/drop/not_holding failures and SUCCESS -> `SUCCESS: motion completed`; other failures -> `FAILED: motion did not complete` | `run_trial.py` `_motion_only` |
| B masking | first word only; `STATUS_NOTE` stripped from descriptions | `_status_only`, `_wrap` |
| Tools | A 7, B 10, C 19 (no `retry_pick`, no `reset_scene` in C) | `build_tools` |
| Prompts | A 5 rules; B 7 rules + 2 examples; C 12 rules + 3 examples | `PROMPT_A`, `PROMPT_B`, `main_agent.System_prompt` |
| Cause codes, allowlist | 11 codes; moves as in Table `tab:cause_codes` | `FAILURE_CAUSES`, `RECOVERY_MOVES` |
| Budget | 3 per `pick:COLOR` / `place:COLOR`; incremented before the moves; cleared by `verify_placement` SUCCESS; `motion_failed` charged to `_last_phase` | `tool.py` |
| Retry offsets | height 0.02/0.03/0.04 m (C fixed, B chosen by agent); y shift 0, +0.02, -0.02 m (x entries never reached) | `RETRY_OFFSETS`, `_retry_pose_offset` |
| Verification vs scoring | same `ign` pose topic, same bucket centre, same 0.15 m, x/y only; verification waits 1 s, scoring reads after the agent ends | `verify_placement`, `ground_truth` |
| `FINAL:` parse | regex `FINAL:\s*(NOT DONE|DONE)`, last match, case-insensitive; none -> no claim | `claimed_done` |
| `infra_flag` = 1 | scene setup error, agent error, ground truth unreadable, LLM call retried | `main()` |
| Metrics logged | gt_success, distance, claim, false_success, false_failure, counts, causes, duration | `summarize`, `main()` |

## b. Figures

- **architecture.pdf:** the runner box is labelled `run_trials.py`; the file is `run_trial.py`. The A/B masking layer (in the runner, between tool layer and agent) is not drawn. The runner also sends the instruction and resets the scene, which the figure does not show. No arrow returns results from the tool layer to the agent.
- **recovery_loop.pdf:** it describes Condition C only; say so in the caption. "Log attempt" is requested by the prompt and not enforced by the loop. Some causes do not lead to a retry: `motion_failed` runs `go_home`, `release_failed` runs `open_gripper`, and the agent must re-call the task.
- **overview.pdf:** "Proceeds" and "(false success)" for A are the expected behaviour, not guaranteed. B's cap of 3 applies to the pick phase. "Hidden from the agent" holds for the score; C can still call `get_object_position`, which reads the same pose.

## c. Introduction (report only)

1. Line 14, "the tool layer checks finger contact and box pose". Contact checks run inside the controller, and the box-pose check happens only when the agent calls `verify_placement`. Suggested: "The controller checks finger contact after each grasp, lift and release, and a verification tool compares the box pose with the bucket."
2. Line 14, scoring. Add: "using the same pose source and radius as the placement check", otherwise a reviewer reads the scorer as independent of the verifier.
3. Line 23, Condition A. Add "unless the motion itself fails", since motion failures are reported as `FAILED`.
4. Line 29, "54 trials". Matches the runner's full plan. If you run the reduced design, replace it (see d).

## d. Not verified, or open

- **Counters are not in your zip.** `robot_controller.py` never increments `replan_count`, `replan_ok` or `stale_pose_uses`, so `n_replans`, `replans_ok` and `n_stale_pose` in `trials.csv` are always 0. `run.log` shows 15 re-plans and several stale-pose uses, so the zeros are wrong. My earlier statement that the re-plan never ran was based on these zeros and was wrong. Apply the three edits from my earlier `robot_controller.py`, then add to Section 3.2: "Re-plans and stale-pose uses are counted per trial."
- **API key.** The zip still contains a Groq key in `main_agent.py` (line 44) and `run_trial.py` (line 42). Rotate it and remove it before sharing the code.
- **Reduced design.** The text describes the full 54-trial plan. If you run blue x3 reps on both scenes plus red and green x1 on both scenes, that is 30 trials; replace the "Trials" sentence with: "Blue is run with 3 repetitions on both scenes (18 trials) and red and green with one repetition on both scenes (12 trials), 30 trials in total."
- **Analysis code.** No script computes SR, FSR, recovery yield, Wilson intervals or McNemar. The text defines them from the CSV columns. "Cause accuracy" is removed because nothing extracts the agent's stated cause.
- **Gazebo Fortress and package versions.** The code does not name Fortress, and LangChain, `langchain-groq`, MoveIt2 and `pymoveit2` versions are not pinned.
- **Citations.** I dropped `gao2026agm` and `wang2026agenticloop` from the principles, because I cannot confirm they support those sentences. `coleman2014moveit` is kept.
- **`restart_vision`.** `ros2 node kill` is not a verb I know in Humble, its failure is swallowed (`|| true`), and a new detector is launched anyway, which can leave duplicates. The text says only that the controller tries to restart the detector.
- **Box-rise fallback.** The later two calls pass no baseline, so they compare the box with itself and cannot fire. Only the check right after closing can use it.
- **Motion wait.** `wait_until_executed` has no timeout of its own.
- **C prompt.** It lists `reset_scene`, which C's tool set does not contain.
