"""Verify the completed A run before independently training B from its initial state."""
import hashlib
import json
from pathlib import Path
import shutil
import torch
from artifact_io import sha256_file, save_json
from experiment_config import architecture_spec, canonical_hash

ROOT = Path(__file__).resolve().parent
A_TRAINING_FILES = ("experiment_config.py", "artifact_io.py", "hybrid_model.py",
                    "segmentation_data.py", "segmentation_metrics.py", "train_experiment_a.py")


def load_reference_summary(cfg):
    """Use the locally reproduced A run and independently recorded preflight identity."""
    folder = cfg.a_run_dir / "Config"
    initial = json.loads((folder / "initial_model_identity.json").read_text())
    identity = json.loads((folder / "run_identity.json").read_text())
    return {"model": "R34_SWIN_SS2D_CA_A", "seed": initial["seed"],
            "parameters": 27532121, "test_n_images": 860,
            "run_identity": identity["run_identity"], "initial_model_sha256": initial["sha256"]}


def state_fingerprint(state):
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode() + str(value.dtype).encode() + str(tuple(value.shape)).encode())
        digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def expected_a_protocol(cfg):
    result = cfg.protocol().copy()
    result.pop("sdf_weight")
    result.update(bce_weight=0.5, dice_weight=0.5)
    return result


def verify_a_run(cfg, audit, env):
    a = cfg.a_run_dir
    required = ["Checkpoints/initial_model.pth", "Config/data_audit.json", "Config/source_hashes.json",
                "Config/config.json", "Config/architecture.json", "Config/environment.json",
                "Metrics/final_summary.json", "Metrics/history.csv", "Metrics/test_per_image_metrics.csv",
                "Metrics/final_validation_per_image.csv"]
    missing = [str(a / p) for p in required if not (a / p).is_file()]
    if missing:
        raise FileNotFoundError("A_OUTPUT_ROOT must point to the complete Experiment A output folder. "
                                "Missing required files: " + "; ".join(missing))
    summary = json.loads((a / "Metrics/final_summary.json").read_text())
    reference = load_reference_summary(cfg)
    for field in ("model", "seed", "run_identity", "initial_model_sha256", "parameters", "test_n_images"):
        if summary.get(field) != reference[field]:
            raise RuntimeError(f"A seed {cfg.seed}: {field} differs from the supplied completed A results.")
    initial_sha = sha256_file(a / "Checkpoints/initial_model.pth")
    if initial_sha != reference["initial_model_sha256"]:
        raise RuntimeError("The A initial checkpoint does not match the file used by the completed A run.")
    a_audit = json.loads((a / "Config/data_audit.json").read_text())
    if a_audit["data_fingerprint"] != audit["data_fingerprint"]:
        raise RuntimeError("A/B data differ: image/mask bytes, membership or row order changed.")
    saved = json.loads((a / "Config/source_hashes.json").read_text())
    shipped = json.loads((ROOT / "reference_a_source_hashes.json").read_text())
    for name in A_TRAINING_FILES:
        if saved.get(name) != shipped[name]:
            raise RuntimeError(f"The actual A training source differs from the packaged reference: {name}. "
                               "Preserve A and inspect the difference before starting B.")
    a_config = json.loads((a / "Config/config.json").read_text())
    a_protocol = expected_a_protocol(cfg)
    actual_protocol = {k: a_config.get(k) for k in a_protocol}
    if canonical_hash(actual_protocol) != canonical_hash(a_protocol):
        raise RuntimeError("A/B common protocol differs beyond the prescribed loss coefficients.")
    if json.loads((a / "Config/architecture.json").read_text()) != architecture_spec():
        raise RuntimeError("A/B architecture specifications differ.")
    a_env = json.loads((a / "Config/environment.json").read_text())
    for name in ("torch", "torchvision", "numpy", "gpu", "cuda_build", "cudnn"):
        if a_env.get(name) != env.get(name):
            raise RuntimeError(f"A/B runtime differs for {name}. Use the same A environment/GPU.")
    for name in ("Pillow",):
        if a_env.get("packages", {}).get(name) != env.get("packages", {}).get(name):
            raise RuntimeError(f"A/B image preprocessing library version changed: {name}.")
    return {"seed": cfg.seed, "run_identity": summary["run_identity"],
            "initial_model_sha256": initial_sha, "data_fingerprint": audit["data_fingerprint"],
            "summary_sha256": sha256_file(a / "Metrics/final_summary.json"),
            "model_source_sha256": saved["hybrid_model.py"], "initialization": "exact saved A initial weights and RNG",
            "a_run_dir": str(a.resolve())}


def import_initial_from_a(cfg, pair, identity, env):
    path = cfg.a_run_dir / "Checkpoints/initial_model.pth"
    if sha256_file(path) != pair["initial_model_sha256"]:
        raise RuntimeError("A initial checkpoint changed since verification.")
    source = torch.load(path, map_location="cpu", weights_only=False)
    if source.get("kind") != "initial" or source.get("seed") != cfg.seed:
        raise RuntimeError("B requires A's initial checkpoint, never its best/last trained weights.")
    if source.get("run_identity") != pair["run_identity"]:
        raise RuntimeError("A checkpoint run identity differs from its completed result.")
    if source.get("architecture") != architecture_spec():
        raise RuntimeError("A checkpoint architecture differs.")
    if canonical_hash(source.get("protocol")) != canonical_hash(expected_a_protocol(cfg)):
        raise RuntimeError("A initial checkpoint protocol differs.")
    fingerprint = state_fingerprint(source["model_state_dict"])
    # These are the exact original tensors and RNG state. Only B metadata changes.
    return {**source, "kind": "initial", "run_identity": identity, "environment": env,
            "protocol": cfg.protocol(), "paired_a": pair,
            "initial_state_sha256": fingerprint, "experiment": "B"}


def save_a_reference_snapshot(cfg, pair):
    folder = cfg.run_dir / "Config" / "paired_A"
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("final_summary.json", "history.csv", "test_per_image_metrics.csv", "final_validation_per_image.csv"):
        shutil.copyfile(cfg.a_run_dir / "Metrics" / name, folder / name)
    save_json(folder / "provenance.json", pair)
