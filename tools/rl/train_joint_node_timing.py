"""Train joint node and binary timing selection with one target-conditioned PPO."""
import argparse
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--upper', type=Path, required=True, help='Existing joint selector upper policy')
    parser.add_argument('--lower', type=Path, required=True, help='Existing joint selector PPO ZIP')
    parser.add_argument('--input-root', type=Path, required=True, help='Frozen target-PPO inputs and train configs')
    parser.add_argument('--recording-input', type=Path, required=True, help='Original scene catalog and held-out seeds')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--updates', type=int, required=True, help='Total PPO updates including warm-up')
    parser.add_argument('--warmup-updates', type=int, default=5)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--rollout-decisions', type=int, default=16)
    parser.add_argument('--rollout-steps', type=int, default=800,
                        help='Minimum physical controls per worker; finish the last active decision')
    parser.add_argument('--sampler', choices=('async_fixed_quota', 'sync'), default='async_fixed_quota')
    parser.add_argument('--seed', type=int, default=20261113)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if not (0 <= args.warmup_updates < args.updates and args.workers > 0 and
            args.rollout_decisions > 0 and args.rollout_steps > 0 and
            args.workers * args.rollout_decisions >= 2):
        parser.error('Require 0 <= warm-up < updates and at least two decisions per rollout')
    for name in ('upper', 'lower', 'input_root', 'recording_input', 'output'):
        setattr(args, name, getattr(args, name).resolve())
    os.environ.update(VIDEO_INPUT_ROOT=str(args.input_root), VIDEO_RUN_OUT=str(args.output),
                      VIDEO_RECORDING_INPUT=str(args.recording_input),
                      PYTHONPYCACHEPREFIX=str(args.output / 'cache'))

    from joint_node_timing_trainer import Trainer
    import torch

    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    trainer = Trainer(args)
    try:
        trainer.run()
    except BaseException as error:
        from joint_selector_env import recording
        from train_joint_selector import stamp
        recording.save(args.output / 'training_status.json', dict(status='failed',
            heartbeat_at=stamp(), error=repr(error), completed_updates=trainer.completed_updates,
            control_steps=trainer.steps))
        raise
    finally:
        trainer.close()


if __name__ == '__main__':
    main()
