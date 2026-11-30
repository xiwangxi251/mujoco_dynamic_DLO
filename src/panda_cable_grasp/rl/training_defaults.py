"""Resolve defaults for new and resumed PPO runs."""


def configure_training_defaults(args, argv):
    supplied = {item.split('=', 1)[0] for item in argv if item.startswith('--')}
    if args.lift_only_mode is None:
        args.lift_only_mode = bool(
            args.target_node_task or (args.resume is None and args.rl_config_file is None))
    if args.resume is not None:
        from .target_defaults import checkpoint_configuration
        saved = checkpoint_configuration(args.resume)
        scene_options = {'--training-scenarios', '--eval-scenarios',
                         '--training-distribution', '--eval-distribution'}
        if args.workspace_scene_family is None and not supplied.intersection(scene_options):
            args.workspace_scene_family = saved.get('workspace_scene_family')
        if args.eval_freq is None:
            args.eval_freq = saved.get('eval_freq', 100_000)
        if args.eval_workers is None:
            args.eval_workers = (4 if '--eval-freq' in supplied and args.eval_freq > 0
                                 else saved.get('eval_workers', 4 if args.eval_freq > 0 else 0))
    if args.eval_freq is None:
        args.eval_freq = 100_000 if args.target_node_task or args.workspace_curriculum else 0
    if args.eval_workers is None:
        args.eval_workers = 4 if args.eval_freq > 0 else 0
