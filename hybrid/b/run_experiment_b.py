# -*- coding: utf-8 -*-
"""Main entry point. Works from terminal or Spyder's Run File.

Edit ONLY the four directories below if necessary. The default runs all seeds
sequentially, with a full FP32/batch-24 preflight before training each seed.
Rerunning this file resumes each interrupted seed at its last completed epoch.
"""
from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime
import argparse
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def local_module(filename):
    # Spyder may still cache A's same-named modules in the current kernel.
    # Load these two stdlib-only helpers under B-specific names; all training
    # and plotting runs in fresh children with this package as sys.path[0].
    name = "_hybrid_b_launcher_" + Path(filename).stem
    spec = importlib.util.spec_from_file_location(name, ROOT / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


save_json = local_module("artifact_io.py").save_json
_config = local_module("experiment_config.py")
Config, SEEDS = _config.Config, _config.SEEDS

# ------------------------- EDIT PATHS HERE -------------------------
DATA_ROOT = str(Path(os.environ.get("BRISC_ROOT", "data/brisc2025")).resolve() / "segmentation_task")
COMMON_SPLITS_ROOT = str(Path("runs/segmentation/Common_Splits").resolve())
A_OUTPUT_ROOT = str(Path("runs/segmentation/Models/HYBRID_EXPERIMENT_A").resolve())
OUTPUT_ROOT = str(Path("runs/segmentation/Models/HYBRID_EXPERIMENT_B").resolve())
# A_OUTPUT_ROOT must contain the completed A Outputs/seed_*/ folders.
DEFAULT_SEEDS = (42, 100, 2026)
DEFAULT_STAGE = "all"  # Set to "preflight" for the first hardware check only.
# -----------------------------------------------------------------


@contextmanager
def exclusive_run(output_root):
    """OS lock is released on process exit; a crash cannot leave a stale lock."""
    path = Path(output_root) / ".experiment_b.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as f:
        if path.stat().st_size == 0:
            f.write(b"0")
            f.flush()
        f.seek(0)
        try:
            if sys.platform == "win32":
                import msvcrt
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError("Another Experiment B launcher is using this output folder.") from exc
        try:
            yield
        finally:
            f.seek(0)
            if sys.platform == "win32":
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)


def run_child(script, arguments, log_path):
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-u", str(ROOT / script), *map(str, arguments)]
    with log_path.open("a", encoding="utf-8") as log:
        log.write(f"\nSTART {datetime.now().astimezone().isoformat()}\n")
        log.flush()
        process = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                                   errors="replace", bufsize=1,
                                   env={**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"})
        try:
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
            code = process.wait()
        except BaseException:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            raise
        if code != 0:
            raise RuntimeError(f"{script} failed with exit code {code}. See {log_path}. "
                               "Completed epoch checkpoints are retained.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--seed", type=int, choices=SEEDS)
    group.add_argument("--seeds", type=int, nargs="+", choices=SEEDS)
    parser.add_argument("--stage", choices=("all", "preflight", "train", "figures", "aggregate"), default=DEFAULT_STAGE)
    parser.add_argument("--data-root", default=DATA_ROOT)
    parser.add_argument("--split-root", default=COMMON_SPLITS_ROOT)
    parser.add_argument("--output-root", default=OUTPUT_ROOT)
    parser.add_argument("--a-output-root", default=A_OUTPUT_ROOT)
    args = parser.parse_args(argv)
    for field in ("data_root", "split_root", "output_root", "a_output_root"):
        setattr(args, field, str(Path(getattr(args, field)).expanduser().resolve()))
    seeds = args.seeds or ((args.seed,) if args.seed is not None else DEFAULT_SEEDS)
    if len(seeds) != len(set(seeds)):
        raise ValueError("Seeds must not be repeated.")
    configs = [Config(seed=seed, data_root=args.data_root, split_root=args.split_root,
                      output_root=args.output_root, a_output_root=args.a_output_root) for seed in seeds]
    for cfg in configs:
        cfg.validate()  # Validate before creating any file or lock in the output directory.
    with exclusive_run(args.output_root):
        for cfg in configs:
            seed = cfg.seed
            config_path = Path(args.output_root) / f"launcher_config_seed_{seed}.json"
            save_json(config_path, asdict(cfg))
            log = cfg.run_dir / "Logs"
            print(f"\nEXPERIMENT B | SEED {seed} | STAGE {args.stage}\n{cfg.run_dir}", flush=True)
            base = ["--config", config_path, "--seed", seed]
            if args.stage in ("all", "preflight", "train"):
                run_child("train_experiment_b.py", [*base, "--mode", "preflight"], log / "preflight.log")
            if args.stage in ("all", "train"):
                status_path = cfg.run_dir / "run_status.json"
                status = json.loads(status_path.read_text()).get("status") if status_path.exists() else None
                if status not in ("evaluation_complete", "complete"):
                    run_child("train_experiment_b.py", [*base, "--mode", "train_eval"], log / "training_and_evaluation.log")
                else:
                    print("Saved evaluation already complete; no repeat training/test evaluation.", flush=True)
            if args.stage in ("all", "figures"):
                run_child("make_figures.py", ["--output-root", args.output_root, "--seed", seed], log / "figure_generation.log")
        if args.stage in ("all", "figures", "aggregate"):
            run_child("make_figures.py", ["--output-root", args.output_root, "--aggregate"],
                      Path(args.output_root) / "Summary" / "aggregate.log")


if __name__ == "__main__":
    main()
