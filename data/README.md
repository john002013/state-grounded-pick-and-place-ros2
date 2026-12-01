# Data

`trials.csv` holds every run of the A/B/C comparison, in the order the runner wrote them. The analysis keeps the **last row per `trial_id`** and drops rows with `infra_flag = 1`.

The file has 33 rows. Nine rows are infrastructure failures (five detector stalls and four box-settling failures) that were flagged before the agent acted and then repeated. They leave **24 valid trials**: eight scenes per condition.

`results_summary.txt` is the output of `analysis/analyze.py` on this file.

## Columns

| Column | Meaning |
|---|---|
| `trial_id` | `<scene>_<colour>_<rep>_<condition>`, for example `nominal_B_0_C` |
| `condition` | `A` open loop, `B` status only, `C` full evidence |
| `scene` | `nominal` or `perturbed` |
| `color` | Target box colour: `B`, `R` or `G` |
| `rep` | Repetition index |
| `order` | Position of the trial in the run |
| `gt_success` | 1 if the target box ended within 0.15 m of the bucket centre in x/y (read from Gazebo), else 0 |
| `box_distance_m` | Final x/y distance from the box to the bucket centre |
| `claimed_done` | 1 if the last `FINAL:` line is `DONE`, 0 if `NOT DONE`, empty if there was no `FINAL:` line |
| `false_success` | 1 if `claimed_done = 1` and `gt_success = 0` |
| `false_failure` | 1 if `claimed_done = 0` and `gt_success = 1` |
| `duration_s` | Wall-clock time of the agent call |
| `n_tool_calls`, `n_pick_calls`, `n_verify_calls`, `n_recovery_calls` | Tool-call counts |
| `rtf` | Measured real-time factor of the simulator for this trial |
| `time_scale` | Scaling applied to waits and the executor limit, capped at 4 |
| `settle_tries` | Attempts needed to place the boxes upright and at rest |
| `n_motion_failed` | Number of `motion_failed` results (from the unmasked controller log) |
| `n_replans`, `replans_ok`, `n_stale_pose` | Left blank: the controller used for the reported runs does not count these |
| `n_failed_results` | Number of failed controller results |
| `failure_causes` | Controller causes in order, from the unmasked results, separated by `;` |
| `agent_error` | Error text if the agent call failed |
| `infra_flag` | 1 if the run was an infrastructure failure and was repeated |
| `final_answer` | The agent's final reply |

## Not included

The per-trial tool traces written by the runner (`trials/traces/<trial>.json`) for the reported trials are not part of this repository.
