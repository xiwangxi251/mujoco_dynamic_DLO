# NERO enhanced7 target-conditioned transfer, 10M new samples

User authorized on 2026-10-30: transfer the ordinary enhanced7 policy into a
new designated-material grasping task, budget 10,000,000 additional samples,
choose the less occupied node151/node152. Read-only inspection selected node152
(72 logical CPUs, load about6.8, 113GB available memory; node151 load about48).
Existing Panda evaluation and all other jobs remain running.

Source base is dev fcecefd5063d730dcc7b67f5ad672a2249bf6965. Development remains
on train/targetnode-e7-10m-20261030; no dev integration is authorized by launch.
Actual frozen commit and per-file hashes are recorded in source_identity.json.

## Initialization and unchanged controls

Source NERO ordinary final policy has exactly20M samples, SHA256
83e928152bcdce5ded1e985732d0cbee8be1bc9cfc491ebdc858aa1d8dd90e34.
The99D actor/critic input layers expand to109D with ten zero goal columns;
other weights copy exactly. Optimizer, sample counter and curriculum reset.
The source20M is not charged against or counted as new progress.

Keep ordinary enhanced7 continuous execution, reference NERO PD, instantaneous
yaw and .018m/.080rad scales, velocity/table guards, all acceleration guards
off, fixed080 seven-scene family and bank SHA256
5752a3c22b414f09be0b112cca838b84a54a9f686a69682dc9305aa1996979c5.
Future observations off. Episodes15s including the original .82s ready wait.
CPU workers48, n_steps1024, batch512, epochs5. New task learning-rate schedule
1e-4 to3e-5, entropy .005 to.001 over the exact10M sample budget.

## Immutable goal and success

Profile session_target_e7_v1. Both static scenarios uniformly select among
material nodes whose initial XY lies inside the ordinary action-sector map;
TCP Z bounds do not filter cable nodes. Dynamic scenarios uniformly select
among all material nodes. Sample using a separate RNG; keep the node identity
for the episode. No hidden stepping, entry wait, resampling seeds or retargeting.
An empty static candidate population is an explicit configuration error.
Dynamic no-entry targets remain in the denominator. The sector is an action
request boundary, not certified robot reachability.

Retain ordinary peak-height/fraction thresholds and .8s public hold duration,
add confirmed retained material grasp within+/-2 at every500Hz physics check.
Log ordinary lift-only success and any-material qualified success separately.
This new criterion is stricter than the source lift-only task.

## Target adaptation of ordinary reward

Keep session_height_v1 coefficients and continuous reach/alignment differences,
evaluate approach geometry on the assigned material neighborhood. Contact,
pinch, secured/lift/hold/success progress requires matching material identity.
Use ordinary peak-height reversible session credit and ordinary cable-fraction
paid-interval accounting, qualified by retained target holding. Loss of target
holding settles the lift balance; falling fraction repays previously credited
intervals. Preserve ordinary release penalty amounts/caps, including zero slip
coefficient, and all safety/action penalties. Add no wrong-target event penalty.
Do not import historical target v6 or Oct21 candidate reward designs wholesale.

## Three-stage course

1. Static adaptation: simple/complex static80/20. After at least200k new steps,
   each scene's most recent100 completed training episodes must have target
   success>=40%, target loaded>=50%, target secured>=40%.
2. Dynamic adaptation: both static scenes20% each; five remaining scenes12%
   each, nominal motion. After at least500k steps in this stage, each scene's
   most recent50 completed episodes must have target success>=30%, loaded>=40%,
   secured>=30%. These are explicit new-target gates, not inherited mastery.
3. Seven-scene adaptive mixing to10M: reuse adaptive_scene_success_v1,
   500k-step interval, last100 episodes per scene, EMA alpha.25, weight8%-30%,
   max3percentage-point change. Initial ordinary mix gives complex-static and
   complex-initial-shape global-motion30% each, other scenes8%. Rates reset to.5.

All stage gates use designated-target success, never ordinary lift-only success.
Targets/rewards/tolerance stay fixed across stages. A PPO rollout keeps one
scene mix; active episodes keep their original phase. Checkpoints persist
stage, weights, queues and EMA and restore them before the first worker reset.
Training-episode statistics are not held-out evaluation. No periodic or final
independent test is silently appended to the10M training request.

## Evidence and operation

Use isolated failed-worker probe and two-worker1600-sample full-checkpoint smoke
through the same supervisor; exclude both from formal progress. Verify warm-start
actions, empty fresh optimizer, NERO/Panda x seven-scene finite reset/step and
seeded target identity, wrong-node lift reward gates and ordinary regressions.
Source-root outputs use explicit paths and independent process supervision.

Run root: /home/hxai/mujoco/outputs/targetnode_e7_10m_20261030 on node152.
Source: /home/hxai/mujoco/worktrees/targetnode-e7-10m-20261030.
Interpreter: /home/hxai/mujoco/envs/ppo-panda-cpu-20261022/bin/python.
Local evidence: workspace outputs/targetnode_e7_10m_20261030.
Supervisor heartbeat10s; stale120s; progress deadline30min; wall budget72h;
bounded engineering recovery limit2 without scientific/configuration changes.
Confirm worker-ready and a finite normal PPO update after launcher exit, then
schedule90minute checks. Preserve source timestamps separately from local sync.
Completion requires exact10M final checkpoint, finite normal training and report.
