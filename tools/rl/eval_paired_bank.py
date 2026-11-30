"""Run the standard PPO evaluator with an isolated held-out initial shape bank."""
from pathlib import Path
import argparse
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from panda_cable_grasp.rl import evaluate
from panda_cable_grasp.scenarios.registry import SHAPE_BANK_NAME


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--paired-bank-dir", type=Path, required=True)
    args, rest = parser.parse_known_args()
    bank_dir = args.paired_bank_dir.resolve()
    bank_file = bank_dir / f"{SHAPE_BANK_NAME}.npz"
    if not bank_file.is_file():
        raise FileNotFoundError(bank_file)
    sys.argv = [
        sys.argv[0], *rest,
        "--initial-shape-bank-dir", str(bank_dir),
        "--initial-shape-seed-fallback", "error",
    ]
    evaluate.main()


if __name__ == "__main__":
    main()
