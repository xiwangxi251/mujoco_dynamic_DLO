from panda_cable_grasp.dataset import collect
from panda_cable_grasp.policies import rule_v2
from panda_cable_grasp.rl import environment


def test_collector_factory_passes_mode_and_shared_decoder(monkeypatch):
    calls = {}
    wrapped = object()

    def make_env(**kwargs):
        calls.update(kwargs)
        return wrapped

    monkeypatch.setattr(environment, 'make_rl_env', make_env)
    monkeypatch.setattr(rule_v2, 'RuleV2Policy', lambda env, mode: (env, mode))
    config = object()
    env, policy = collect.POLICY_FACTORIES['rule_v2'](config, 'geom_immediate')
    assert env is wrapped
    assert policy == (wrapped, 'geom_immediate')
    assert calls == dict(env_config=config, action_mode='task_space_vertical_down',
                         control_pipeline='enhanced7_continuous_v1',
                         table_finger_collision_filter_enabled=False)
