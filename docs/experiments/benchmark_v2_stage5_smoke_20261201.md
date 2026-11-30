# Benchmark v2 Stage 5 smoke validation

Validated on node151 using isolated source snapshots based on accepted Stage 4
commit `1c56c361a8170eecae89c27b459d207601dc802f`, with the Stage 5 working
tree changes applied. Source hashes and run logs are under
`/home/hxai/mujoco/outputs/tmp/benchmark-v2-stage5-20261130/`.

## Scenario matrix

One episode per cell used seed `20280820`, 6.3 s maximum, 25 Hz control and
the six ID plus six S4 OOD scenarios. The frozen 50-shape bank has SHA-256
`5752a3c22b414f09be0b112cca838b84a54a9f686a69682dc9305aa1996979c5`.
All 168 runs completed and their native 1280×960 H.264 global videos, 50 Hz
physics-frame timestamps, full physics states, control actions, and decision
fields were checked. Physical states and actions were finite; control
transitions were positive and at most 0.04 s. The final transition can be
shorter on early termination. Wrist videos were not recorded for evaluation.

| Method | NERO | Panda | Weight or client |
|---|---:|---:|---|
| Scripted | 12/12 runs; 1 success | 12/12 runs; 5 successes | Existing scripted policy |
| PPO-State | 12/12; 0 successes | 12/12; 0 successes | One 32-step smoke update per robot |
| PPO-PC | 12/12; 0 successes | 12/12; 0 successes | One 32-step smoke update per robot |
| Visual DP | 12/12; 0 successes | 12/12; 0 successes | Untrained small random checkpoint |
| Low-Dim DP | 12/12; 0 successes | 12/12; 0 successes | Untrained small random checkpoint |
| DynamicVLA | 12/12; 0 successes | 12/12; 0 successes | Synchronous mock client |
| π0.5 | 12/12; 0 successes | 12/12; 0 successes | Mock policy client |

These are functional smoke results, not trained-policy performance estimates.
DP trajectories were individually checked for zero inference during the first
0.80 s. Both remote mocks asserted the same condition in every episode;
DynamicVLA's mock additionally checked its 20 optional warmup observations.
One 2-step delayed Low-Dim DP OOD run confirmed two held steps followed by a
new IK solve. The independent Scripted and PPO-State/PPO-PC evaluation CLIs
were also exercised with trajectories and global video. PPO-PC's sampled
control times were 0.04 s apart.

## Demonstrations and automated checks

Two genuine Scripted successes, seeds `20280820` and `20280843`, were recorded
on the periodic-deformation scene with 25 Hz dual-camera training images.
The collector retained failed attempts separately and the dataset index selects
only successful episodes. Resume on a copy preserved the trajectory SHA-256.
Visual and Low-Dim DP datasets were constructed and their small models ran a
forward/sample check. The two successes converted to LeRobot v2.1 at 25 Hz;
the DynamicVLA reader passed its train/test check, and the existing OpenPI
reader returned 277 frames, 6-D states, dual images and 16×7 actions. Action
labels use FK of the recorded requested joint targets, explicitly marked
`fk_joint_target_fallback` in the conversion manifest.

All 16 registered CLI entry points passed `--help`. A targeted server pytest
run had 53 passes and six failures caused by the Panda asset environment
variable being absent; all six passed when rerun with the existing Menagerie
path. Additional local Stage 5 contract checks passed, including the PPO
simulation-time display. A PPO teacher collector probe completed an OOD
attempt but did not meet the success quota; it was not counted as a successful
demonstration.

Level 1 assets were explicitly requested on the local D: drive and are stored
under `D:/Research/mujoco/outputs/tmp/benchmark-v2-slim/stage5/`. The source
run directories, raw manifests and logs remain on node151. The OpenPI format
check log is on node130 at
`/data/hxai/mujoco/outputs/tmp/benchmark-v2-stage5-format-check/openpi-check.log`.
