<div align="center">

# Vision-Based Language-Conditioned Pick-and-Place with State-Grounded Verification and Bounded Recovery in ROS 2

**An LLM agent that does not take the robot's word for it: success is read from the simulator, failures carry named causes, and recovery is limited to an allowlist with a retry budget.**

![ROS 2](https://img.shields.io/badge/ROS_2-Humble-22314E?logo=ros&logoColor=white)
![Gazebo](https://img.shields.io/badge/Gazebo-Fortress-F58113)
![MoveIt2](https://img.shields.io/badge/MoveIt-2-1F6FEB)
![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-tool--calling-1C3C3C)
![LLM](https://img.shields.io/badge/LLM-gpt--oss--120b_via_Groq-8A2BE2)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Manuscript-in_preparation-lightgrey)

<img src="docs/images/overview.png" alt="Overview of the three feedback conditions in a missed grasp" width="92%">

<sub>The same missed grasp under three feedback conditions. Open-loop feedback hides it and the agent reports success. Status-only feedback exposes it but gives no cause. Full-evidence feedback names the cause and allows bounded recovery.</sub>

</div>

---

## Contents

1. [Why this project](#why-this-project)
2. [What is in this repository](#what-is-in-this-repository)
3. [The three feedback conditions](#the-three-feedback-conditions)
4. [System architecture](#system-architecture)
5. [State-grounded verification and cause codes](#state-grounded-verification-and-cause-codes)
6. [Bounded recovery](#bounded-recovery)
7. [Experimental protocol](#experimental-protocol)
8. [Results](#results)
9. [Simulation gallery](#simulation-gallery)
10. [Quick start](#quick-start)
11. [Reproducing the experiments](#reproducing-the-experiments)
12. [Repository structure](#repository-structure)
13. [Limitations](#limitations)
14. [Roadmap](#roadmap)
15. [Security note](#security-note)
16. [Third-party material and license](#third-party-material-and-license)
17. [Citation](#citation)
18. [Authors](#authors)

---

## Why this project

Most language-conditioned manipulation systems run open loop. A model proposes a plan, a controller executes it, and a finished trajectory is treated as a finished task. A gripper that closes on empty space and a gripper that closes on a box give the same completion signal, so the agent can report **false success**: it says the task is done while the object is still on the table.

This project builds a closed-loop pick-and-place system in simulation and measures how much feedback quality matters. A Franka Panda arm picks a coloured box and places it in a bucket from a typed instruction such as *"Pick the red box and put it in the bucket."* An LLM agent calls a fixed set of tools. After each step the tool layer checks finger contact and box pose, returns a named failure cause when a check fails, and allows recovery only through a fixed allowlist within a retry budget.

The key design rule is **scoring outside the agent**. The trial runner reads the box pose from Gazebo after the agent has finished and compares it with the bucket position. The agent never sees the score, and its own report is scored separately, so the study can measure both *task success* and *how truthful the agent's report is*.

**Research question.** How much does explicit simulator-state verification, combined with evidence-conditioned and bounded recovery, improve task success and reduce false-success reports in language-conditioned ROS 2 pick-and-place, compared with status-only feedback?

---

## What is in this repository

| Area | What it contains |
|---|---|
| **ROS 2 workspace** (`src/`) | Panda description and Gazebo world, MoveIt2 configuration, controllers, the HSV colour detector, bring-up launch files, and a vendored copy of `pymoveit2` |
| **Agent and tools** (`src/pymoveit2/examples/`) | `main_agent.py` (interactive agent), `tool.py` (tool layer, cause codes, recovery allowlist, retry budgets), `robot_controller.py` (pick, place and verification primitives) |
| **Trial runner** (`src/pymoveit2/examples/run_trial.py`) | Runs the A/B/C comparison on identical scenes, scores from Gazebo state, writes one CSV row and one tool trace per trial |
| **Data** (`data/`) | `trials.csv` with every run, including the nine runs flagged as infrastructure failures and repeated, plus the summary text |
| **Analysis** (`analysis/analyze.py`) | Reproduces every number and figure in the results: Wilson intervals, exact McNemar test, four figures |
| **Documentation** (`docs/`) | Figures, simulation screenshots, and code-verification notes |
| **Tests** (`tests/`) | Unit tests for recovery budgets and vision freshness |

---

## The three feedback conditions

All three conditions use **the same controller, the same scenes, the same instruction text and the same executor limits**. They differ only in what the agent sees of each result, and in the tools and prompt that go with it.

| | **A: Open loop** | **B: Status only** | **C: Full evidence** |
|---|---|---|---|
| Feedback | `SUCCESS: motion completed` for executed motions, including grasp and drop failures | `SUCCESS` or `FAILED` only | Cause code and evidence text |
| Tools | 7 motion tools | A plus `verify_grasp`, `verify_placement`, `retry_pick` | 19 tools, including `recover`, `log_attempt`, `get_attempt_history` |
| Recovery | None | `retry_pick`, at most 3 per colour | `recover()` allowlist, at most 3 per task and colour |
| Attempt memory | No | No | Yes |
| Prompt | 5 rules, no examples | 7 rules, 2 examples | 12 rules, 3 examples |

> **Note.** The prompts differ in length and content and are not matched beyond the feedback they describe. This is a known limitation of the design (see [Limitations](#limitations)). The controller stores the unmasked result of every call, so failure causes can be analysed even for A and B.

---

## System architecture

<div align="center">
<img src="docs/images/architecture.png" alt="System architecture" width="92%">
</div>

```mermaid
flowchart LR
    U["User instruction<br/>Pick the red box and put it in the bucket"] --> AG["LLM agent<br/>LangChain tool-calling<br/>gpt-oss-120b via Groq"]
    AG <--> FM["Feedback mask<br/>(A and B only)"]
    FM <--> TL["Tool layer<br/>tool.py<br/>allowlist, retry budgets"]
    TL <--> RC["Robot controller<br/>robot_controller.py"]
    RC <--> MG["MoveIt2 + Gazebo<br/>Panda, finger contact sensors"]
    CD["Colour detector<br/>HSV, overhead camera"] --> RC
    MG -. "box pose after the run" .-> GT["Ground truth<br/>box vs bucket"]
    GT -.-> TR["Trial runner<br/>run_trial.py"]
    TR -. "never shown to the agent" .-> AG

    style GT fill:#e8f5e9,stroke:#2e7d32
    style TR fill:#e8f5e9,stroke:#2e7d32
    style FM fill:#fff3e0,stroke:#ef6c00
```

**Platform.** ROS 2 Humble, Gazebo Fortress, MoveIt2 through `pymoveit2`. A Panda arm sits at the world origin in front of a table with three dynamic boxes (red, green, blue, 0.06 × 0.06 × 0.10 m) and a static bucket at (0.6, −0.6). A fixed overhead camera at (0.6, 0, 1.0) m publishes 640 × 320 RGB at 10 Hz. The detector segments each colour in HSV, projects the contour centre to `panda_link0`, and publishes `COLOR,x,y,z,yaw`.

---

## State-grounded verification and cause codes

Four checks follow the motion primitives:

- **Grasp.** After the gripper closes, both finger contact sensors must report contact with a box.
- **Transport.** The same check repeats after the lift and the return to `home`.
- **Release.** After the gripper opens at `drop`, no finger may touch a box.
- **Placement.** `verify_placement` reads the box pose from Gazebo and compares its x/y distance to the bucket centre with a 0.15 m radius.

Finger contacts and box poses are read with the `ign` command-line tool, because those topics are not bridged to ROS.

A failed check returns a named cause, and each cause maps to a fixed set of allowed recovery moves.

| Cause code | Trigger | Allowed recovery |
|---|---|---|
| `motion_failed` | Planning failed or a trajectory aborted, after one re-plan | `go_home` |
| `missed_grasp` | Gripper closed, no finger on a box | `open_gripper`, `go_home`, `retry_pick` |
| `partial_grasp` | One finger on a box | same as above |
| `dropped_in_transit` | No contact at the transport check | same as above |
| `missed_drop` | Box farther than 0.15 m from the bucket centre | `go_home`, `retry_pick` |
| `release_failed` | A finger still touches a box after the gripper opens | `open_gripper` |
| `perception_lost` | Target colour never detected | none |
| `sensor_unavailable` | Contact or pose data unreadable | none |
| `motion_stopped` | Emergency stop active | none |
| `already_holding`, `not_holding` | Pick while holding, place while not holding | none |

---

## Bounded recovery

<div align="center">
<img src="docs/images/recovery_loop.png" alt="Bounded recovery loop" width="38%">
</div>

The loop is *try, check, explain, adjust, verify, remember*. Four rules bound it:

1. `recover` accepts only causes that have a move in the table above and runs only the moves listed for the cause, in order.
2. At most **three** recovery attempts per task and colour. Pick and place keep separate budgets. A verified placement clears the budgets of that colour.
3. Each retry changes the approach: the grasp height is raised by 0.02, 0.03 and 0.04 m, and the grasp position shifts along the finger-closing axis by 0, +0.02 and −0.02 m.
4. When the budget is exhausted the tool returns `FAILED [retry_limit]` and the agent must stop and report.

The tool layer, not the prompt, enforces the allowlist and the budget. Attempt logging (`log_attempt`, `get_attempt_history`) is requested by the prompt and is not enforced.

---

## Experimental protocol

- **Scenes.** *Nominal*: boxes at their world-file positions, upright. *Perturbed*: each box additionally shifted by an independent uniform offset of up to ±3 cm in x and y, drawn from a generator seeded with scene name, colour and repetition, so A, B and C see identical scenes.
- **Per trial.** Reset the arm, place and settle the boxes, clear the recovery counters, wait for fresh detections, run the agent with an empty chat history, then read the target box pose from Gazebo and score it.
- **Scoring.** Success is a box within 0.15 m of the bucket centre in x/y. Box height is not checked.
- **Infrastructure flags.** A trial is excluded and repeated when scene setup fails, the agent call errors, the ground-truth pose cannot be read, or an LLM call failed before any tool call. The analysis keeps the last row per trial.
- **Metrics.** Task success rate (SR); false-success rate (FSR), the share of recorded claims that say `DONE` while the box is not in the bucket; false-failure rate; recovery yield; cost in tool calls and time; controller events. Wilson 95% intervals and exact McNemar tests on paired scenes.

**Executed design.** The full design is 54 trials. Because the simulator ran far slower than real time (real-time factor 0.015 to 0.145), **24 trials were executed**: the blue box in three nominal and three perturbed scenes, and the red box in one nominal and one perturbed scene, each under the three conditions. That gives eight scenes per condition. The green box was not run.

---

## Results

All numbers below are produced by [`analysis/analyze.py`](analysis/analyze.py) from [`data/trials.csv`](data/trials.csv).

### Headline outcomes

| | **A: Open loop** | **B: Status only** | **C: Full evidence** |
|---|:---:|:---:|:---:|
| Task success | 1/8 [0.02, 0.47] | 0/8 [0.00, 0.32] | **4/8** [0.22, 0.78] |
| Trials with a recorded claim | 7 | 8 | 8 |
| False-success rate | **3/7** [0.16, 0.75] | 0/8 [0.00, 0.32] | 0/8 [0.00, 0.32] |
| False-failure rate | 0/7 | 0/8 | 0/8 |
| Recovery yield | not applicable | 0/8 | 3/7 |
| Trials with a `motion_failed` | 3/8 | 8/8 | 6/8 |
| Median tool calls per trial | 2 | 5.5 | 7.5 |
| Median agent time per trial | 218 s | 500 s | 641 s |

<sub>Intervals are 95% Wilson intervals. Time is wall-clock in a simulator running at 0.015 to 0.145 of real time, so read it only as relative cost.</sub>

<div align="center">
<img src="docs/images/fig_outcomes.png" alt="Task success and false-success rate by condition" width="80%">
</div>

### Outcome of every scene

<div align="center">
<img src="docs/images/fig_paired.png" alt="Outcome of every scene under each condition" width="48%">
</div>

### What the data show

- **False success occurs only under open-loop feedback**, in 3 of 7 recorded claims. In A, a grasp failure is masked as `SUCCESS: motion completed`, and the agent reports success in every masked failure that left a recorded claim (3 of 3). When the failure was visible, the agent reported `NOT DONE` (3 of 3).
- **An honest status removes false success.** No false success and no false failure occurred under B or C. Every claim in B and C matched the simulator.
- **Evidence that names the cause enables recovery.** Full-evidence feedback reached the bucket in 4 of 8 scenes against 0 of 8 for status-only. All three recoveries came from one controller state: a lift or return motion fails while both fingers still touch the box, the controller enters a holding state, and a repeated pick returns `already_holding`. In C the cause code leads the agent to place the box. In B the agent retried `retry_pick` three times, received `already_holding` each time, and stopped (0 of 4).
- **No failed grasp was recovered** in any B or C trial. The geometric retry offsets did not turn a grasp failure into a success.
- **B never called a verification tool**, although both were available. Its reports were correct because its status was already truthful.

<div align="center">
<img src="docs/images/fig_causes.png" alt="Failed controller results by cause" width="46%">
&nbsp;&nbsp;
<img src="docs/images/fig_cost.png" alt="Agent time per trial by condition" width="46%">
</div>

### Statistical reading

The exact paired McNemar test does not separate the conditions at the 0.05 level: C against B gives 4 scenes won by C and none by B (p = 0.125), C against A gives 3 and none (p = 0.25), and A against B gives 1 and none (p = 1.0). With eight pairs the smallest possible p-value is about 0.008, so four discordant pairs cannot reach significance. The direction is consistent, and the evidence for a success advantage is **suggestive, not conclusive**. The false-success difference is the clearest effect, but its intervals also overlap (A: 0.16 to 0.75; B and C: 0.00 to 0.32).

---

## Simulation gallery

<table>
<tr>
<td width="50%"><img src="docs/images/gazebo_scene.png" alt="Gazebo scene"><br><sub><b>Gazebo scene.</b> Panda arm, table, bucket, and the three coloured boxes.</sub></td>
<td width="50%"><img src="docs/images/color_detection.png" alt="Colour detector output"><br><sub><b>Colour detector.</b> HSV segmentation with the B, R and G labels used by the agent's tools.</sub></td>
</tr>
<tr>
<td width="50%"><img src="docs/images/finger_contact_verification.png" alt="Finger contact verification"><br><sub><b>Grasp verification.</b> <code>verify_grasp</code> reports both fingers on a box.</sub></td>
<td width="50%"><img src="docs/images/verify_grasp_then_place.png" alt="Verified grasp then placement"><br><sub><b>Verified placement.</b> After a verified grasp the agent calls <code>place_object</code> over the bucket.</sub></td>
</tr>
<tr>
<td width="50%"><img src="docs/images/recovery_trace.png" alt="Recovery trace in Condition C"><br><sub><b>Recovery in Condition C.</b> <code>motion_failed</code>, <code>recover</code>, <code>already_holding</code>, then <code>place_object</code>.</sub></td>
<td width="50%"><img src="docs/images/recovery_second_example.png" alt="Second recovery example"><br><sub><b>Second recovery sequence.</b> A failed high lift, recovery to <code>go_home</code>, and placement of the held box.</sub></td>
</tr>
</table>

<sub>The terminal captures are from sessions in this setup and illustrate the event sequences. They are not additional scored trials.</sub>

---

## Quick start

### Prerequisites

- Ubuntu 22.04
- ROS 2 Humble
- Gazebo Fortress (`ign` command-line tools on `PATH`)
- MoveIt2 for Humble
- Python 3.10 with the packages in [`requirements.txt`](requirements.txt)
- A [Groq](https://console.groq.com) API key for the LLM agent

### Build

```bash
git clone https://github.com/<your-username>/state-grounded-pick-and-place-ros2.git
cd state-grounded-pick-and-place-ros2

pip install -r requirements.txt
rosdep install --from-paths src --ignore-src -r -y
colcon build
source install/setup.bash
```

### Configure the API key

The key is read from the environment and is never stored in the repository.

```bash
cp .env.example .env          # then edit .env
export GROQ_API_KEY="your-key-here"
```

### Launch the simulation

```bash
ros2 launch project_bringup john_bringup.launch.py
```

This starts Gazebo with the world, MoveIt2 and the colour detector. The scripted `pick_and_place` node and the standalone controller launch are commented out in the bring-up file, because the agent drives the arm.

### Talk to the robot

```bash
python3 src/pymoveit2/examples/main_agent.py
```

Then type, for example, `Pick the red box and put it in the bucket.`

---

## Reproducing the experiments

### 1. Re-run the analysis (no simulator needed)

```bash
pip install -r analysis/requirements.txt
python3 analysis/analyze.py data/trials.csv analysis/out
```

This rewrites `results_summary.txt` and the four result figures. Compare it with [`data/results_summary.txt`](data/results_summary.txt).

### 2. Re-run the trials (simulator running)

With the simulation, MoveIt2 and the detector already running:

```bash
export GROQ_API_KEY="your-key-here"
cd src/pymoveit2/examples
python3 run_trial.py --reps 1 --limit 3        # pilot
python3 run_trial.py --reps 3 --colors B R     # blue block, then red block
```

Useful options: `--scenes`, `--colors`, `--conditions`, `--seed`, `--perturb`, `--out`. The run is resumable and flushes one CSV row after every trial. The runner measures the simulator's real-time factor and scales its waits by up to a factor of four, because Gazebo can run far slower than real time.

### 3. Data columns

[`data/README.md`](data/README.md) documents every column of `trials.csv`.

---

## Repository structure

```text
state-grounded-pick-and-place-ros2/
├── src/                          ROS 2 workspace
│   ├── moveit2_description/      Panda URDF, Gazebo world, models, launch
│   ├── moveit/                   MoveIt2 configuration and launch
│   ├── moveit_controller/        ros2_control configuration and launch
│   ├── moveit_vision/            HSV colour detector node
│   ├── project_bringup/          Top-level launch file
│   └── pymoveit2/                Vendored pymoveit2 (BSD-3) with project examples
│       └── examples/
│           ├── main_agent.py     Interactive LLM agent
│           ├── tool.py           Tool layer, cause codes, allowlist, budgets
│           ├── robot_controller.py   Pick, place and verification primitives
│           └── run_trial.py      A/B/C trial runner
├── analysis/
│   └── analyze.py                Statistics and figures from trials.csv
├── data/
│   ├── trials.csv                Every run, including repeated infrastructure failures
│   ├── results_summary.txt       Output of analyze.py on trials.csv
│   └── README.md                 Column reference
├── docs/
│   ├── figures/                  Result and diagram figures (PDF)
│   ├── images/                   PNG versions and simulation screenshots
│   └── verification_notes.md     Each reported value and the file it was checked against
├── tests/                        Recovery-budget and vision-freshness tests
├── .github/workflows/            Continuous integration
├── CITATION.cff
├── LICENSE
├── THIRD_PARTY_NOTICES.md
├── SECURITY.md
└── requirements.txt
```

---

## Limitations

These are stated plainly because they bound what the results can support.

- **Small sample.** Eight scenes per condition on two of three box colours, and the paired tests do not reach significance. The planned 54-trial design was not completed, and the green box was not run.
- **Repetitions are not independent scenes.** Repetitions of a nominal scene share a layout and differ only through simulator and API variation.
- **C bundles several changes.** C differs from B in cause codes, evidence text, `recover`, attempt memory, prompt, and tool count. The study cannot say which component helped. A component ablation is the next experiment.
- **Prompts are not matched** across conditions beyond the feedback they describe.
- **The gain is narrow.** It comes from one controller state (a held box after a failed lift). No grasp failure was recovered.
- **Conditions A and B are partly true by construction.** A masks failures by design, and B reports honestly because its status is truthful. B never called a verification tool.
- **Verification shares its source with the scorer.** `verify_placement` and the ground-truth scorer use the same pose source, bucket centre and radius. The comparison tests whether the agent acts on a check that agrees with the scorer, not whether the check is independent of it.
- **Scoring is x/y only.** Box height is not checked.
- **One language model, one simulator, one run per cell.** There is no physical arm.
- **Not logged.** Re-plans and stale-pose fallbacks were not counted in the logs of the reported runs.
- **Replies.** Some final replies were garbled or truncated, which left one open-loop trial without a recorded claim. The false-success rate in A is therefore computed over seven claims.
- **Slow simulator.** Gazebo ran at 1.5% to 14.5% of real time, and boxes had to be settled before each trial.
- **Per-trial tool traces** for the reported trials are not included in this repository.

---

## Roadmap

- [ ] Complete the 54-trial design with all three colours and more scenes per condition
- [ ] Ablate Condition C: cause codes only, then plus `recover`, then plus attempt memory
- [ ] Match prompts across conditions, or publish all three prompts in an appendix
- [ ] Repeat with a second language model
- [ ] Add stronger recovery actions for grasp failures, such as re-detection before each retry or a regrasp from a new approach direction
- [ ] Test whether status-only feedback stays honest when the status itself is wrong
- [ ] Log re-plans and stale-pose fallbacks per trial
- [ ] Add a continuous-integration job that runs the tests against a headless simulator
- [ ] Transfer to a physical arm

---

## Security note

An earlier version of this code kept the LLM API key in source files. The key is now read from the `GROQ_API_KEY` environment variable, and `.env` files are ignored by git. If you ever pushed a key to a public repository, **rotate it**, because removing it from the latest commit does not remove it from history. See [`SECURITY.md`](SECURITY.md).

---

## Third-party material and license

The original code in this repository is released under the [MIT License](LICENSE). Third-party material keeps its own terms: `src/pymoveit2` is BSD 3-Clause (Andrej Orsula), and the Gazebo models in `src/moveit2_description/models` come from AWS RoboMaker. See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

---

## Citation

If you use this work, please cite it as below. A manuscript is in preparation, and this entry will be updated when it is available.

> Babalola, J. A. and Oladepo, C. O. (2026). Vision-Based Language-Conditioned Pick-and-Place with State-Grounded Verification and Bounded Recovery in ROS 2. *Discover Computer Vision*. (Manuscript submitted for publication).

GitHub's "Cite this repository" button reads [`CITATION.cff`](CITATION.cff).

---

## Authors

**John Abidemi Babalola** (corresponding author) and **Caleb Olugbenga Oladepo** (corresponding author)
Department of Electronic and Electrical Engineering, Faculty of Engineering and Technology, Ladoke Akintola University of Technology, Ogbomoso, Nigeria.

---

<div align="center">

*Built with ROS 2, Gazebo, MoveIt2, LangChain and Groq.*

</div>
