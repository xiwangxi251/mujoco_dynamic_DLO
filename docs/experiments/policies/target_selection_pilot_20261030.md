# NERO enhanced7 target selection pilot, 2026-10-30

The user observed that the 8.8M target policy still lifts arbitrary material nodes
and authorized implementing a target-selection course and bounded wrong-grasp
feedback. This is a new isolated experiment, not a modification or recovery of
`targetnode_e7_10m_20261030`. Main dev and both existing training/video artifacts
are preserved.

Task branch: `experiment/targetnode-e7-selection-20261030`, forked from e12ce2b.
Output: `C:/Users/27642/Desktop/mujoco/outputs/targetnode_e7_selection_pilot_20261030`.
Entry: `tools/experiments/target_selection_pilot.py`, independent hidden pythonw.
Pilot budget: exactly 200,000 NEW samples; separate real PPO smoke 4,096 samples.
Four CPU training workers, two probe workers, sequential stages. Wall budget 3h,
progress deadline 30min, heartbeat 5s, stale 120s, recovery limit 0. No automatic
extension to 10M and no automatic dev integration.

## Scientific contract

Start from original ordinary enhanced7 20M policy, SHA256
83e928152bcdce5ded1e985732d0cbee8be1bc9cfc491ebdc858aa1d8dd90e34.
Expand 99 to 109 inputs with zero new goal columns; fresh optimizer/counter and
empty course queues. Local frozen reference for goal response is the prior 8.8M
target policy, SHA256 087c838958a577af0d0efacbe25c435b575b7a0dd9a7cde80d59d820cfc069e2.
They have different adaptation budgets, so this pilot is not a controlled claim
of superiority over v1.

Retain original source physics, original enhanced7 no-acceleration guards,
velocity/table guards and PD, original named model/camera poses, fixed080 seven
scene family, 15s episodes including ready wait, no future geometry. Success
remains original lift geometry plus confirmed target ±2 retained for 0.8s at
500Hz. No scripted grasp, altered action, seed substitution or policy-assisted
target choice. Probes use deterministic actions, no video generation.

New behavior is opt-in with `--target-selection-course` plus E7 target profile;
ordinary and v1 defaults remain unchanged. Resumes inherit the opt-in flag and
require the selection course's own compatible saved state.

## Target course

1. Static selection: same two scenes 80/20; target reach/alignment and first
   correct capture are the promotion metrics. At least 100k samples and latest
   100 episodes per scene: reach ≥70%, target capture ≥60%, first capture correct
   ≥60%. Reach uses target ±2 geometry within 4cm and planar alignment ≥0.9;
   capture requires confirmed geometric holding of target for 0.1s, without a
   lift requirement. These are subskills, never relabelled as task success.
2. Static full lift: at least 200k more samples and 100 episodes per scene;
   original target success ≥40%, loaded ≥50%, secured ≥40%, first correct ≥60%.
3. Seven-scene full lift: static total40%, dynamics total60% at original nominal
   difficulty; ≥500k more samples, 100 episodes per scene; original target
   success ≥30%, loaded ≥40%, secured ≥30%, first correct ≥50%.
4. Original target-success-based adaptive scene sampler, including original
   500k update interval, EMA, probability bounds and per-update change bound.

Promotion and reward phase apply only to subsequent resets; active episodes
keep their phase and target. No gate relaxation or ordinary-statistic inheritance.

During training, uniformly choose a bank seed, keep its scene/initial integration
state identical across three episodes, and choose three target material nodes
uniformly without replacement. Static population is initial XY-sector nodes;
dynamic population is all nodes. Every target retains the full fixed ±2 criterion.
Pair reset checks exact state hash and scene, failing instead of replacing a seed.
Initial reset can be repeated at t=0 to enumerate candidates; zero physics steps
occur before the actual target is fixed. No policy action is inspected to choose it.

## Reward feedback

Retain target-qualified ordinary reward accounting. Phase0 doubles existing
target reach/alignment increments and scales lift/fraction/hold shaping to .25;
later phases use their original scale. Full task success remains worth25.
Wrong confirmed geometric holding earns no reach/alignment progress, even when
moving the entire cable brings the target closer. Parent potentials still update
so release cannot cash in deferred credit.

Wrong holding onset costs1 (cap4 per episode), wrong holding costs0.1/s (cap1).
Voluntary release of a wrong hold earns0.5 once, and target capture for0.1s earns2
once. Cycling wrong grasp/release has negative net return and all new events are
recorded. No forced release or action override.

## Diagnostic and completion

Before and after: seeds20260820..20260824, alternating simple/complex static3/2;
three separated target quantiles20/50/80% of valid nodes per identical initial
state, 15 episodes each. Retain failures. Save full action/actual-grasp traces,
first confirmed index, target capture and full success, initial-state hashes,
and action-only goal counterfactuals on one shared state immediately after ready.
Counterfactuals execute no alternative actions and restore the assigned goal;
verify integration state unchanged. This fixed-bank diagnostic is not a held-out
generalization success-rate estimate.

Pipeline: reference probe → real PPO smoke → 200k pilot → same paired probe.
Complete only with all 30 diagnostic episodes, exact final model step metadata,
finite normal PPO updates, worker physics audit and report.json. A successful
smoke alone is not pilot completion. Failure leaves artifacts and exact PID/birth
identities for handoff. Never restart a healthy worker or modify prior runs.

Validation before launch: 35 targeted tests passed (selection accounting, exact
paired reset physics, gate/persistence/adaptive bounds, existing E7 behavior,
penalty ramp/target continuity, and actual spawned resume configuration).
The supervisor's intentional failing child was correctly recorded as failed,
exit1, child not alive. Initial local missing-psutil setup failure was preserved;
the supervisor now uses standard-library process birth identity.

## Engineering continuation, 2026-10-30

The initial reference probe completed9 episodes and stopped before executing the
other6: interior20/50/80% quantiles for seed20260822 were5/8/12, and seed20260824
were28/32/36. Their ±2 neighborhoods overlap. This was an overly restrictive
layout assertion in the diagnostic, not a PPO or physical failure. No smoke or
pilot sample was committed. On the user's follow-up, finish the already-authorized
work without requiring another approval of this implementation detail.

Keep the original9 JSON files byte-for-byte, with SHA256 in continuation_preflight.
For a narrow population, use its valid endpoints and the valid node maximizing
minimum distance to both endpoints. Thus the two unexecuted seed groups use
2/8/15 and25/32/39. Apply the same deterministic rule in the postpilot probe.
No seed replacement, completed-episode retry, task-tolerance relaxation, reward
change, training extension or result selection occurs. Reuse verifies episode
identity, initial physics hash and trace completeness; incompatible files fail.

The old supervisor/probe and child groups were independently verified absent
before editing or continuation. Preserve original manifest, failed status, logs,
source commit and lock. A new clean source commit and child manifest retain the
original manifest hash as parent. Original3h wall deadline remains12:01:50UTC;
only previously unexecuted simulation work is continued, with no automatic
simulation retries. Source still uses exactly4 CPU training workers and200k steps.

Original coordinator did not durably save the post-ready action-only comparison
for the9 retained episodes. Do not rerun them to reconstruct that data. Their
initial-state goal-dependent actions and first/full grasp outcomes are available;
mark missing post-ready comparisons explicitly. New groups save their metadata
durably. Compare only available common measurements and retain that limitation.

Additional checks:6 tests passed covering narrow populations, immutable episode
reuse, mismatched-result rejection and existing selection reward/course behavior.

## Independent recovery after Windows process-group interruption

User asked why interruption was not recovered and checked. Inspecting the launch
path found the command process belongs to a Windows job with KILL_ON_JOB_CLOSE,
without breakaway permission. Hiding a child console did not establish independent
process lifetime. The old supervisor and trainer both disappeared without a fatal
Python log; this is consistent with job cleanup, but their exact termination event
was not recorded. No matching application-crash event was found.

A short process launched with Win32_Process.Create and pythonw was confirmed
outside the Windows job (IsProcessInJob=False), continued after launcher return,
and wrote its final tick after58 seconds. The new supervisor refuses a training
launch if it belongs to a job. Every descendant still uses hidden creation flags.
Its intentional failed child was correctly reported with exit1 and absent child.

No original pilot model survived at28,672 samples: the50k checkpoint threshold
was not reached. The4096-step smoke has a different schedule and is not silently
substituted as the pilot's continuation model. Preserve all old logs/status and
results, then use a distinct recovery1 directory and a fresh200k attempt from the
same ordinary20M source. Failed28,672 samples remain separately recorded, for
228,672 total pilot-attempt samples; separate4096 smoke is still excluded. This
is a fresh engineering replacement, not an exact continuation of lost weights.

Keep4 workers and all original PPO/scientific settings. Sample checkpoint interval
is now4096. Also atomically save policy, optimizer and course after every completed
PPO update, verifying finite tensors, with a hash receipt. A real tiny PPO test
verified an8-step/2-update checkpoint reload, preserved optimizer, and continuation
to12 steps. Six existing selection/probe tests plus this test passed (7 total).

Repaired supervisor tools/experiments/repair_target_selection_pilot.py performs
only pilot training and its15 postprobe episodes, directly reusing the completed
15 baseline episodes and already-passed smoke. It verifies frozen source, original
policy, parent manifest, baseline report and worker physics identity. No videos.
A new3h wall deadline starts with recovery launch because the earlier window was
consumed by interruption and diagnosis; do not extend training beyond200k. Future
compatible-checkpoint recoveries are bounded to2, with exact process-group absence
verification; never restart a healthy worker, discard failure counts, or reset a
trained model under the label of resume. Main dev remains unchanged.
