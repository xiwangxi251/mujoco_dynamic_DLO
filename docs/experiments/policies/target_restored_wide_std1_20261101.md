# Restored wide reward, unit initial action std: single 4M run

The user explicitly requested another run after the two code corrections:
restore the agreed wide grasp-quality curve and reset initial action std to one.
Use one configuration and exactly 4,000,000 NEW formal samples on node152.
No tuning grid, diagnostic-score stopping gate, new reward design, videos,
rule-generated actions, goal-branch pretraining or dev integration is included.

Grasp quality is q(e)=max(-1,3*(1-max(e-2,0)/20)): e<=2 gives3, e5 gives2.55,
e10 gives1.8, e20 gives0.3, e22 gives0, e29 and beyond give-1. Preserve signed
latest-quality difference settlement: first valid holding pays q, later valid
holding pays q-current_previous, including negative worsening. Releases never
reset or pay the ledger. The pregrasp discounted potential and closure remain
exactly as in62664b1; no other reward terms change.

Warm-start from the ordinary20M model SHA83e928152bcdce5ded1e985732d0cbee8be1bc9cfc491ebdc858aa1d8dd90e34.
Preserve all16 network tensors, zero the new10 input columns, reset five Gaussian
log_std entries to0 (std=1), fresh optimizer and formal counter. Initial model
and actual first formal warm-start receipt must prove this. Subsequent stage
resumes preserve learned std, optimizer, course, counters and the global4M
learning-rate/entropy horizon. Never use the prior signed/pregrasp trained weights.
Course/checkpoint version is target_selection_restored_wide_v1, exploration
initialization version reset_unit_std_v1. Narrow-curve signed-v1 checkpoints are
incompatible. This run includes both user-requested fixes and does not isolate
their individual learning effect.

All other settings remain: PPO state109, ReLU actor/critic256/256/128,
48workers,n_steps1024,batch512,epochs5,gamma.995,GAE.95,clip.2,targetKLNone,
LR3e-4 to3e-5,entropy.01 to.001,original15s including.82s ready, E7 no acceleration,
same velocity/table guards/PD, fixed080 seven scenes, paired training targets,
original course gates and adaptive final sampler, fixed target identity,
static initialXY candidate population/dynamic all material, original target±2,
physical lift geometry and.8s success. No future observations.

Separate4096sample4worker smoke precedes formal. Six NEW15-case diagnostics at
initial/100k/200k/1M/2M/4M,90new episodes. Seeds20260820..824 and all target groups
15/24/33;5/24/32;2/8/15;8/20/31;25/32/39. Keep every case, initial physical hash,
first/best grasp and errors, missing cases, actual TCP/actions, all rewards and
per-frame potential/quality ledger. Old models are not rerun. Compare against
both original-wide4M runs, signed4M and the cancelled pregrasp run through2M.

Local/remote source worktrees/targetnode-e7-restored-wide-std1-20261101, branch
train/targetnode-e7-restored-wide-std1-20261101. Output is
outputs/targetnode_e7_restored_wide_std1_20261101 on both machines. Remote Python
/home/hxai/mujoco/envs/ppo-panda-cpu-20261022/bin/python.
Fixed12h engineering deadline2026-11-01T21:46:35Z=2026-11-02 05:46:35HongKong;
never renew. Independent setsid supervisor and process groups, exclusive lock,
exact PID birth/PGID, persistent logs, atomic status, source heartbeat10s,
stale120s/progress30min. Windows subprocesses use CREATE_NO_WINDOW. Tiny
intentional child failure must report failed/exit1 and exact processes absent
before launch. Worker-ready and completed normal formal update are distinct.

Only one hourly monitor, healthy progress quiet, notify delivery/actionable
failure/required decision. Max2 compatible completed-update recoveries globally,
old group absent, finite policy+optimizer and checkpoint SHA/version/global
schedule/config match; resume remaining samples in new_resumeN output. Never
restart healthy workers, duplicate a job, reset counters or blindly rerun the
supervisor. Preserve partial data on budget/failure and record actual greatest
completed-update sample count. Source times are never renewed from cache.

Delivery requires exact4M model metadata+summary, finite normal health, original
48worker physics audits, all90 cases, clean retained source, downloaded outputs
and verified SHA. Audit unit initial std from preserved actual formal warm-start
metadata, not final std. Strict saved-case accounting verifies the restored
wide curve, signed grasp ledger and pregrasp transition settlement. Raw async
training JSONL reward_sums remain known mixed-worker aggregates and are not
per-episode-bound evidence. Make a candid practical comparison across all five
groups and all stages; full task success secondary. No held-out claim or claim
of correction from isolated later contacts. Upload and SHA-verify final reports,
delete only this run's hourly monitor after verified delivery/durable handoff,
record deletion and notify once. Main dev stays untouched.
