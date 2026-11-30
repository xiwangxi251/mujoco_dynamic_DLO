"""Stage 4 calibrated OOD scenarios and compiled physical properties."""
import numpy as np
import pytest

from panda_cable_grasp.env.environment import CableGraspEnv
from panda_cable_grasp.env.factory import build_env_config
from panda_cable_grasp.scenarios.registry import get_scenario, list_scenario_names

SEED = 2026290100
OOD = (
    "ood_s4_length_low", "ood_s4_length_high",
    "ood_s4_stiffness_low", "ood_s4_stiffness_high",
    "ood_s4_speed_low", "ood_s4_speed_high",
)


def test_registered_frozen_ood_parameters_and_identity():
    assert len(list_scenario_names()) == 12
    for name in OOD:
        scene = get_scenario(name)
        first = build_env_config(scene, seed=SEED)
        second = build_env_config(scene, seed=SEED)
        assert first.scenario_id == second.scenario_id == scene.scenario_id
        assert first.cable_length_scale == second.cable_length_scale
        assert first.cable_stiffness_scale == second.cable_stiffness_scale
        assert first.cable_damping_scale == second.cable_damping_scale
        assert first.cable_density_scale == first.cable_friction_scale == 1.


@pytest.mark.parametrize("name", OOD)
def test_compiled_ood_model_is_deterministic(name):
    scene = get_scenario(name)
    first = CableGraspEnv._load_model(build_env_config(scene, seed=SEED))
    second = CableGraspEnv._load_model(build_env_config(scene, seed=SEED))
    assert first.nbody == second.nbody
    for attribute in ("geom_size", "pair_friction", "dof_damping", "plugin_attr"):
        np.testing.assert_array_equal(getattr(first, attribute), getattr(second, attribute))
from argparse import Namespace

@pytest.mark.parametrize("name", OOD)
def test_same_seed_across_policy_entrypoints(name):
    from panda_cable_grasp.cli import run_diffusion_policy, run_lowdim_diffusion_policy, run_dynamicvla, run_pi05
    from panda_cable_grasp.evaluation.benchmark import _scenario_config
    from panda_cable_grasp.rl.environment import make_rl_env

    scene = get_scenario(name)
    args = Namespace(scenario=name, seed=SEED, episode_seconds=6.3, robot="nero",
                     record_video=True, rigid_speed=None, control_pipeline=None)
    constructors = (
        _scenario_config(scene, seed=SEED, seconds=6.3, robot="nero"),
        build_env_config(scene, seed=SEED, record_cameras=True),
        run_diffusion_policy.env_config_from_args(args),
        run_lowdim_diffusion_policy.env_config_from_args(args),
        run_dynamicvla.env_config_from_args(args),
        run_pi05._env_config(scene, seed=SEED, episode_seconds=6.3, robot="nero"),
    )
    fields = ("cable_length_scale", "cable_stiffness_scale", "cable_damping_scale",
              "cable_density_scale", "cable_friction_scale", "two_wave_torque_nm",
              "two_wave_frequencies_hz", "rigid_motion_speed_range")
    values = [tuple(getattr(config, field) for field in fields) for config in constructors]
    assert all(value == values[0] for value in values)
    models = [CableGraspEnv._load_model(config) for config in constructors]
    for model in models[1:]:
        assert model.nbody == models[0].nbody
        for attribute in ("geom_size", "pair_friction", "dof_damping", "plugin_attr"):
            np.testing.assert_array_equal(getattr(model, attribute), getattr(models[0], attribute))
    env = make_rl_env(env_config=constructors[1])
    try:
        assert env.model.nbody == models[0].nbody
        for attribute in ("geom_size", "pair_friction", "dof_damping", "plugin_attr"):
            np.testing.assert_array_equal(getattr(env.model, attribute), getattr(models[0], attribute))
    finally:
        env.close()

@pytest.mark.parametrize("name", OOD[:4])
def test_variable_physics_recompiles_between_seeds(name):
    scene = get_scenario(name)
    assert scene.requires_per_episode_model
    first = build_env_config(scene, seed=SEED)
    second = build_env_config(scene, seed=SEED + 1)
    assert first.scenario_id == second.scenario_id
    assert (first.cable_length_scale, first.cable_stiffness_scale) != (
        second.cable_length_scale, second.cable_stiffness_scale)
    models = [CableGraspEnv._load_model(config) for config in (first, second)]
    if "length" in name:
        assert models[0].nbody != models[1].nbody or not np.array_equal(
            models[0].geom_size, models[1].geom_size)
    else:
        assert not np.array_equal(models[0].plugin_attr, models[1].plugin_attr)

def test_training_rejects_variable_physics():
    from panda_cable_grasp.rl.environment import make_rl_env
    with pytest.raises(ValueError, match="constructed per episode"):
        make_rl_env(scenario_names=("cable_static_v1", "ood_s4_length_low"))
