"""Resolve ordinary training defaults without redirecting explicit or saved runs."""
from ..env.control import FULL6_CONTROLLER_PROFILES


def configure_training_defaults(args, argv):
    supplied = {item.split('=', 1)[0] for item in argv if item.startswith('--')}
    # Only new ordinary session-height runs adopt the task-mode default.
    # Saved/reference RLConfig and missing historical fields keep their meaning.
    if args.lift_only_mode is None:
        args.lift_only_mode = bool(
            args.resume is None and args.rl_config_file is None
            and not args.target_node_task
            and args.ordinary_reward_profile == 'session_height_v1')
    scene_options = {'--training-scenarios', '--eval-scenarios',
                     '--training-distribution', '--eval-distribution'}
    saved = {}
    if args.resume is not None:
        from .target_defaults import checkpoint_configuration
        saved = checkpoint_configuration(args.resume)
        for key in ('rollout_ability_curriculum', 'ordinary_family_curriculum'):
            if getattr(args, key) is None:
                setattr(args, key, bool(saved.get(key, False)))
        if args.workspace_scene_family is None and not supplied.intersection(scene_options):
            args.workspace_scene_family = saved.get('workspace_scene_family')
        if '--rollout-gate-profile' not in supplied and saved.get('rollout_gate_profile') in {'strict', 'fast', 'consolidate'}:
            args.rollout_gate_profile = saved['rollout_gate_profile']
        # Old manifests without these keys keep the historical evaluation defaults.
        if args.eval_freq is None:
            args.eval_freq = saved.get('eval_freq', 100_000)
        if args.eval_workers is None:
            args.eval_workers = (4 if '--eval-freq' in supplied and args.eval_freq > 0
                                 else saved.get('eval_workers', 4 if args.eval_freq > 0 else 0))

    if args.eval_freq is None:
        evaluation_course = (args.workspace_curriculum or
                             (args.ordered_ability_curriculum and not args.rollout_ability_curriculum))
        args.eval_freq = 100_000 if args.target_node_task or evaluation_course else 0
    if args.eval_workers is None:
        args.eval_workers = 4 if args.eval_freq > 0 else 0

    # Explicit scene/curriculum choices retain their existing meaning. The
    # automatic seven-scene course is for a fresh ordinary default invocation.
    custom_course = supplied.intersection(scene_options | {
        '--workspace-scene-family', '--ordinary-family-curriculum', '--no-ordinary-family-curriculum',
        '--no-rollout-ability-curriculum', '--ordered-ability-curriculum',
        '--range-motion-curriculum', '--workspace-curriculum'})
    fresh_ordinary = (
        args.resume is None and not args.target_node_task and args.rl_config_file is None
        and args.robot in {'nero', 'panda'} and args.action_mode == 'task_space_vertical_down'
        and args.observation_mode == 'state' and args.controller_profile in FULL6_CONTROLLER_PROFILES
        and args.curriculum_stage_steps > 0 and args.eval_freq == 0 and not custom_course)
    if args.rollout_ability_curriculum is None:
        args.rollout_ability_curriculum = bool(fresh_ordinary)
    if args.rollout_ability_curriculum and not args.range_motion_curriculum and not args.target_node_task:
        if args.workspace_scene_family is None and not supplied.intersection(scene_options):
            args.workspace_scene_family = 'cable_x075_v1'
        if args.ordinary_family_curriculum is None:
            args.ordinary_family_curriculum = True
    if args.ordinary_family_curriculum is None:
        args.ordinary_family_curriculum = False
