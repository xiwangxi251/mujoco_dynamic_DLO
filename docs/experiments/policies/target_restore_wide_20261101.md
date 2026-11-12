# Restore the agreed wide grasp-quality curve

The user requested a code correction on 2026-11-01 after identifying that the
latest signed run had replaced the original wide positive region with negative
quality for every error above two nodes. This change restores the original curve:

`q(e) = max(-1, 3 * (1 - max(e - 2, 0) / 20))`.

Examples: errors 0/2 give +3; 5 gives +2.55; 10 gives +1.8; 20 gives +0.3;
22 gives 0; 24 gives -0.3; 29 and beyond give -1.

This patch changes grasp-quality scoring only. Existing signed difference
settlement remains: first valid holding pays q, later valid holdings pay the
change from the previous valid q, including negative worsening; release does not
reset the ledger. The pregrasp discounted potential, other reward components,
physics, observations, actions, curriculum and all training parameters are
unchanged by the curve correction.

The corrected scoring uses checkpoint/course version
`target_selection_restored_wide_v1`; checkpoints with the previous narrow
`target_selection_signed_wide_v1` are rejected by resume validation. The existing
signed opt-in flag and function names describe signed settlement and remain
available. The recovery compatibility check follows the corrected version.

Implementation is retained on `fix/targetnode-e7-restore-wide-20261101`, based on
62664b118f85f109d3713f9628d133eb27ee6f8a. The completed run's frozen source,
models, reports and video source remain at their original commits. The older
`target_signed_wide_20261101.md` describes that historical run, not this fix.
No training, rollout, video or scheduled monitor is launched by this code fix.
No integration into dev is included.

## Follow-up: reset warm-start exploration, explicitly requested by the user

Target-task warm starts now preserve the source network weights, expand the new
goal-input columns with zeros, and initialize all five Gaussian `log_std`
parameters to zero (`std=1`). The new optimizer stays fresh; `log_std` stays
trainable. No changes are made to the learning rate, entropy coefficient, rewards,
physics, action interface or curriculum by this follow-up.

This reset occurs only in the 99-D ordinary-policy to 109-D target-policy
`warm_start_policy` path. Normal checkpoint resumes retain their learned std.
The actual source std and actual reset log_std/std are included in the returned
warm-start receipt and in saved model attribute `target_warm_start_exploration`
with version `reset_unit_std_v1`. Launcher receipts describe deterministic action
equality explicitly, since the stochastic distribution now deliberately differs.
This is still a code correction only; no training is authorized or launched here.
