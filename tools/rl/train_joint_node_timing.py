"""Train joint node and binary timing selection with one target-conditioned PPO."""
import argparse
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--upper', type=Path, required=True,
                        help='Reference upper architecture and candidate count; upper weights train afresh')
    parser.add_argument('--lower', type=Path, required=True, help='Existing joint selector PPO ZIP')
    parser.add_argument('--input-root', type=Path, required=True, help='Frozen target-PPO inputs and train configs')
    parser.add_argument('--recording-input', type=Path, required=True, help='Original scene catalog and held-out seeds')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=10_000_000, help='Total control-step budget')
    parser.add_argument('--freeze', type=int, default=1_000_000, help='Control steps with the lower policy frozen')
    parser.add_argument('--scene-sampler-checkpoint', type=Path, required=True,
                        help='Original joint checkpoint containing scene weights and success EMA')
    parser.add_argument('--workers', type=int, default=40)
    parser.add_argument('--rollout-steps', type=int, default=800,
                        help='Minimum physical controls per worker; finish the last active decision')
    parser.add_argument('--seed', type=int, default=20261113)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if not (0 < args.freeze < args.steps and args.workers >= 2 and args.rollout_steps > 0):
        parser.error('Require 0 < freeze < steps, at least two workers, and a positive rollout size')
    for name in ('upper', 'lower', 'input_root', 'recording_input', 'output', 'scene_sampler_checkpoint'):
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
            committed_control_steps=trainer.committed_steps, control_steps=trainer.steps))
        raise
    finally:
        trainer.close()


if __name__ == '__main__':
    main()
