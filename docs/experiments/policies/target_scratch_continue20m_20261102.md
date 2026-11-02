# Scratch lineage continuation to cumulative20M

User authorized continuation on2026-11-02. Resume2,786,432 complete samples from parent stopped_complete_model.zip SHAe9f1ff42fa8201561e49e89ae2b7887d5369e5b61699ac458c518a19a18cce26. Add17,213,568 formal samples, total20,000,000. Preserve actor,critic,optimizer,learnedstd,counters,course,penaltyramp. Separate4096sample fourworker continuation smoke never enters formal lineage. No initial replay, no random reinitialization.

Original saved LR3e-4 to3e-5 and entropy.01 to.001 cumulative4M schedule unchanged; clip to final values after4M. Explicit continuation-total-timesteps20M allows exceeding its decay horizon while preserving it in metadata. No retrospective20M rescaling or restart. All reward/env/physics/action/targets/success/PPO same as c2a1153.

48workers/nsteps1024/5epochs/batch512/gamma.995. Original15s and course gates. New fixed diagnostic15cases at4M/8M/12M/16M/20M; all original five seed/target triplets, distance-first/missing separately/paired comparisons. No tuning/early scoregate/videos or devintegration. Parent records retained.

Fixed96h engineering wall2026-11-06T13:20:35Z based on initial continuation handling; no renewal. Source heartbeat10s/stale120s/progress30min; hourly monitor. Two compatible checkpoint recoveries globally, exact oldgroups absent, source/config/schedule/parentlineage hashes checked. On budget preserve greatest finite complete update and partial reports, actual count.
