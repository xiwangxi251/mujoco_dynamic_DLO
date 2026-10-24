"""Separate, episode-scoped records for numerical and execution recovery."""
from collections import Counter
import json


RECOVERY_FIELDS = (
    'control_recovery_used', 'control_recovery_ik_steps',
    'control_recovery_execution_steps', 'control_recovery_min_violation_steps',
    'control_recovery_emergency_steps', 'control_recovery_reference_repairs',
    'control_recovery_seconds', 'control_recovery_longest_seconds',
    'control_recovery_max_table_residual_m_s', 'control_recovery_counts_json',
    'control_recovery_events_json',
)


class RecoveryLog:
    def __init__(self):
        self.counts = Counter()
        self.events = []
        self.max_residual = 0.

    def observe(self, kind, start, end, reason, residual=0., relaxed=()):
        self.counts[kind] += 1
        residual = float(residual)
        self.max_residual = max(self.max_residual, residual)
        # Merge per-kind contiguous samples; IK and execution intervals can
        # overlap, so total durations below use their union, never their sum.
        previous = next((e for e in reversed(self.events) if e['kind'] == kind), None)
        if (previous is not None and previous['reason'] == reason
                and abs(previous['end_s']-start) < 1e-8
                and previous['relaxed_constraints'] == list(relaxed)):
            previous['end_s'] = float(end)
            previous['samples'] += 1
            previous['max_table_residual_m_s'] = max(previous['max_table_residual_m_s'], residual)
        else:
            self.events.append(dict(kind=kind, start_s=float(start), end_s=float(end),
                reason=str(reason), samples=1, max_table_residual_m_s=residual,
                relaxed_constraints=list(relaxed)))

    def info(self):
        intervals = []
        for event in sorted(self.events, key=lambda e:e['start_s']):
            lo, hi = event['start_s'], event['end_s']
            if intervals and lo <= intervals[-1][1]+1e-8:
                intervals[-1][1] = max(hi, intervals[-1][1])
            else:
                intervals.append([lo, hi])
        durations = [hi-lo for lo, hi in intervals]
        return dict(control_recovery_used=bool(self.counts),
            control_recovery_ik_steps=sum(v for k,v in self.counts.items() if k.startswith('ik_')),
            control_recovery_execution_steps=sum(v for k,v in self.counts.items() if k.startswith('execution_')),
            control_recovery_min_violation_steps=self.counts['execution_min_violation'],
            control_recovery_emergency_steps=self.counts['execution_emergency'],
            control_recovery_reference_repairs=self.counts['ik_reference_repair'],
            control_recovery_seconds=sum(durations),
            control_recovery_longest_seconds=max(durations, default=0.),
            control_recovery_max_table_residual_m_s=self.max_residual,
            control_recovery_counts_json=json.dumps(dict(self.counts), allow_nan=False),
            control_recovery_events_json=json.dumps(self.events, allow_nan=False))


def recovery_log(base):
    if not hasattr(base, '_control_recovery_log'):
        base._control_recovery_log = RecoveryLog()
    return base._control_recovery_log


def recovery_fields(info):
    defaults = RecoveryLog().info()
    return {key: info.get(key, defaults[key]) for key in RECOVERY_FIELDS}


class RecoverySummary:
    """Aggregate completed episodes, retaining disjoint success denominators."""
    def __init__(self):
        self.groups = {name:dict(episodes=0, successes=0) for name in ('normal', 'with_recovery')}
        self.totals = Counter()
        self.counts = Counter()
        self.longest = self.residual = 0.

    def add(self, info, success):
        row = recovery_fields(info)
        used = row['control_recovery_used'] in (True, 1, '1', 'True', 'true')
        group = self.groups['with_recovery' if used else 'normal']
        group['episodes'] += 1
        group['successes'] += int(success)
        for key in RECOVERY_FIELDS[1:8]:
            if key != 'control_recovery_longest_seconds':
                self.totals[key] += float(row[key])
        self.longest = max(self.longest, float(row['control_recovery_longest_seconds']))
        self.residual = max(self.residual, float(row['control_recovery_max_table_residual_m_s']))
        self.counts.update(json.loads(row['control_recovery_counts_json']))

    def result(self):
        episodes = sum(g['episodes'] for g in self.groups.values())
        successes = sum(g['successes'] for g in self.groups.values())
        return dict(episodes=episodes, affected_episodes=self.groups['with_recovery']['episodes'],
            affected_episode_fraction=self.groups['with_recovery']['episodes']/episodes if episodes else None,
            successes=successes, success_rate=successes/episodes if episodes else None,
            groups={k:dict(v, success_rate=v['successes']/v['episodes'] if v['episodes'] else None)
                    for k,v in self.groups.items()}, totals=dict(self.totals),
            longest_continuous_seconds=self.longest, max_table_residual_m_s=self.residual,
            counts=dict(self.counts),
            units=dict(ik='policy steps (default 50 Hz)', execution='physics substeps (default 500 Hz)', duration='seconds',
                       table_residual='m/s of monitored point normal velocity'))
