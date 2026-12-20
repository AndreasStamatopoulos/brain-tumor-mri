"""Launch a single BRISC training run in a clean Python process."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
MODELS = {p.stem: p for folder in ("classification", "segmentation")
          for p in (ROOT / folder).glob("*.py")}
MODELS.update({f"hybrid_{key}": ROOT / f"hybrid/{key}/run_experiment_{key}.py"
               for key in ("a", "b")})


def command(model, seed, stage):
    cmd = [sys.executable, "-u", str(MODELS[model])]
    if model.startswith("hybrid_"):
        cmd += ["--seed", str(seed), "--stage", stage]
    elif stage != "all":
        raise ValueError("--stage is available only for hybrid_a and hybrid_b")
    return cmd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=sorted(MODELS))
    parser.add_argument("--seed", type=int, choices=[42, 100, 2026], default=42)
    parser.add_argument("--data", type=Path, default=ROOT / "data/brisc2025")
    parser.add_argument("--stage", choices=["all", "preflight", "train", "figures", "aggregate"], default="all")
    parser.add_argument("--dry-run", action="store_true", help="Print configuration without importing PyTorch")
    args = parser.parse_args()
    try:
        cmd = command(args.model, args.seed, args.stage)
    except ValueError as exc:
        parser.error(str(exc))
    data = args.data.resolve()
    print(f"{args.model} | seed {args.seed} | {data}", flush=True)
    if args.dry_run:
        print(cmd)
        return
    if MODELS[args.model].parent.name == "classification":
        if not (data / "classification_task/train").is_dir():
            parser.error("Expected classification_task/train inside --data")
    elif args.stage in ("all", "preflight", "train"):
        from data.prepare import prepare
        prepare(data, ROOT / "runs")
    env = dict(os.environ, BRISC_ROOT=str(data), BRISC_SEED=str(args.seed), PYTHONUTF8="1")
    subprocess.run(cmd, check=True, env=env, cwd=ROOT)


if __name__ == "__main__":
    main()
