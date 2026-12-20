"""Numerical SDF, A/B provenance and reporting checks using synthetic inputs."""
from dataclasses import asdict, replace
import importlib.util
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiment_config import Config, architecture_spec
from artifact_io import save_json, save_csv, sha256_file
from sdf_maps import normalized_sdf, batch_sdf
from sdf_transport import SDFClient
from paired_experiment import (verify_a_run, import_initial_from_a, expected_a_protocol,
                               state_fingerprint, save_a_reference_snapshot)
from train_experiment_b import (BCEDiceLoss, BCEDiceSDFLoss, capture_rng, restore_rng,
                                environment_info, save_torch, seed_everything, sdf_tensor)
from segmentation_data import BRISCSegmentationDataset
from comparison_figures import paired_image_table
from test_experiment_b import TinyModel, fixture_frames


def a_fixture(folder):
    cfg = replace(Config(), output_root=str(Path(folder) / "B"), a_output_root=str(Path(folder) / "A"))
    a, env = cfg.a_run_dir, environment_info()
    seed_everything(cfg.seed)
    state = {"kind": "initial", "seed": cfg.seed, "run_identity": "SYNTHETIC_A",
             "model_state_dict": TinyModel().state_dict(), "rng": capture_rng(),
             "environment": env, "architecture": architecture_spec(), "protocol": expected_a_protocol(cfg)}
    save_torch(a / "Checkpoints/initial_model.pth", state)
    reference = {"model": "R34_SWIN_SS2D_CA_A", "seed": cfg.seed, "run_identity": "SYNTHETIC_A",
                 "parameters": 27532121, "test_n_images": 860,
                 "initial_model_sha256": sha256_file(a / "Checkpoints/initial_model.pth")}
    save_json(a / "Metrics/final_summary.json", reference)
    save_json(a / "Config/data_audit.json", {"data_fingerprint": "SYNTHETIC_DATA"})
    save_json(a / "Config/config.json", {**asdict(cfg), **expected_a_protocol(cfg)})
    save_json(a / "Config/environment.json", env)
    save_json(a / "Config/architecture.json", architecture_spec())
    save_json(a / "Config/source_hashes.json", json.loads((ROOT / "reference_a_source_hashes.json").read_text()))
    for file in ("history.csv", "test_per_image_metrics.csv", "final_validation_per_image.csv"):
        save_csv(a / "Metrics" / file, pd.DataFrame({"id": ["synthetic"]}))
    return cfg, state, reference, {"data_fingerprint": "SYNTHETIC_DATA"}, env


class SDFTests(unittest.TestCase):
    def test_distances_against_independent_bruteforce_oracle(self):
        mask = np.zeros((7, 9), np.uint8); mask[1:6, 2:7] = 1
        pos, neg = np.argwhere(mask), np.argwhere(~mask.astype(bool))
        expected = np.zeros(mask.shape)
        for y, x in np.ndindex(mask.shape):
            points = neg if mask[y, x] else pos
            distance = np.sqrt(((points - [y, x]) ** 2).sum(axis=1)).min()
            expected[y, x] = (-(distance - 1) if mask[y, x] else distance) / math.hypot(*mask.shape)
        np.testing.assert_allclose(normalized_sdf(mask), expected, rtol=1e-6, atol=1e-7)
        self.assertLess(normalized_sdf(mask)[3, 4], 0)
        self.assertEqual(normalized_sdf(mask)[1, 4], 0)
        self.assertGreater(normalized_sdf(mask)[0, 0], 0)

    def test_empty_full_and_invalid_reference(self):
        for fill in (0, 1):
            result = normalized_sdf(np.full((8, 9), fill, np.uint8))
            np.testing.assert_array_equal(result, 0)
        with self.assertRaises(ValueError):normalized_sdf(np.array([[0, 2]]))

    def test_loss_components_and_signed_gradient(self):
        y = torch.zeros(2, 1, 7, 9, dtype=torch.double); y[:, :, 1:6, 2:7] = 1
        sdf = torch.from_numpy(batch_sdf(y.numpy())).double()
        z = torch.zeros_like(y, requires_grad=True)
        criterion = BCEDiceSDFLoss()
        total, bce, dice, boundary = criterion(z, y, sdf)
        old, old_bce, old_dice = BCEDiceLoss()(z, y)
        torch.testing.assert_close(bce, old_bce, rtol=0, atol=0)
        torch.testing.assert_close(dice, old_dice, rtol=0, atol=0)
        torch.testing.assert_close(total, 0.9 * old + 0.1 * (z.sigmoid() * sdf).mean())
        gradient = torch.autograd.grad(criterion.terms(z, y, sdf)[2], z)[0]
        torch.testing.assert_close(gradient, sdf / (4 * sdf.numel()))
        self.assertLess(float(gradient[0, 0, 3, 4]), 0)
        self.assertGreater(float(gradient[0, 0, 0, 0]), 0)
        perfect_logits = torch.where(y > 0, 30.0, -30.0)
        self.assertLess(float(criterion(perfect_logits, y, sdf)[3]), 0)

    def test_composite_loss_finite_difference_gradient(self):
        target = torch.tensor([[[[0., 0., 0.], [0., 1., 0.], [0., 0., 0.]]]], dtype=torch.double)
        sdf = torch.from_numpy(batch_sdf(target.numpy())).double()
        logits = torch.randn_like(target, requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(lambda z: BCEDiceSDFLoss()(z, target, sdf)[0],
                                                (logits,), fast_mode=True, eps=1e-6))

    def test_worker_equivalence_and_parent_rng_unchanged(self):
        masks = np.zeros((3, 1, 17, 21), np.uint8); masks[0, 0, 3:13, 5:18] = 1
        masks[1] = 1
        seed_everything(42); before = capture_rng()
        worker = SDFClient()
        try:
            for _ in range(2):np.testing.assert_array_equal(worker.compute(masks), batch_sdf(masks))
        finally:worker.close()
        after = capture_rng()
        self.assertEqual(before["python"], after["python"])
        np.testing.assert_array_equal(before["numpy"][1], after["numpy"][1])
        self.assertTrue(torch.equal(before["torch"], after["torch"]))

    def test_sdf_from_augmented_target_and_epoch_changes(self):
        with tempfile.TemporaryDirectory() as folder:
            ds = BRISCSegmentationDataset(fixture_frames(folder), True, Config())
            ds.set_epoch(4); first = ds[0]["mask"]
            ds.set_epoch(19); second = ds[0]["mask"]
            self.assertFalse(torch.equal(first, second))
            for target in (first, second):
                actual = sdf_tensor(target[None], torch.device("cpu")).numpy()[0, 0]
                np.testing.assert_array_equal(actual, normalized_sdf(target.numpy()[0]))

    def test_training_import_keeps_scipy_and_matplotlib_outside_process(self):
        code = "import train_experiment_b,sys; assert 'scipy' not in sys.modules; assert 'matplotlib' not in sys.modules"
        subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True)


class PairedRunTests(unittest.TestCase):
    def test_local_a_reference_and_modified_checkpoint(self):
        with tempfile.TemporaryDirectory() as folder:
            cfg, _, reference, audit, env = a_fixture(folder)
            config = cfg.a_run_dir / "Config"
            save_json(config / "run_identity.json", {"run_identity": reference["run_identity"]})
            save_json(config / "initial_model_identity.json",
                      {"seed": cfg.seed, "sha256": reference["initial_model_sha256"]})
            pair = verify_a_run(cfg, audit, env)
            self.assertEqual(pair["run_identity"], reference["run_identity"])
            (cfg.a_run_dir / "Checkpoints/initial_model.pth").write_bytes(b"modified")
            with self.assertRaises(RuntimeError):
                verify_a_run(cfg, audit, env)

    def test_exact_initial_weights_buffers_rng_and_readonly_A(self):
        with tempfile.TemporaryDirectory() as folder:
            cfg, source, reference, audit, env = a_fixture(folder)
            path = cfg.a_run_dir / "Checkpoints/initial_model.pth"; original_hash = sha256_file(path)
            with patch("paired_experiment.load_reference_summary", return_value=reference):
                pair = verify_a_run(cfg, audit, env)
            imported = import_initial_from_a(cfg, pair, "SYNTHETIC_B", env)
            self.assertEqual(state_fingerprint(source["model_state_dict"]), imported["initial_state_sha256"])
            for name in source["model_state_dict"]:
                torch.testing.assert_close(source["model_state_dict"][name], imported["model_state_dict"][name], rtol=0, atol=0)
            restore_rng(source["rng"]); a = (random.random(), np.random.rand(), torch.rand(4))
            restore_rng(imported["rng"]); b = (random.random(), np.random.rand(), torch.rand(4))
            self.assertEqual(a[:2], b[:2]); self.assertTrue(torch.equal(a[2], b[2]))
            self.assertNotIn("optimizer_state_dict", imported)
            self.assertEqual(imported["run_identity"], "SYNTHETIC_B")
            save_a_reference_snapshot(cfg, pair)
            self.assertEqual(original_hash, sha256_file(path))

    def test_reject_data_code_protocol_runtime_and_initial_mismatch(self):
        for field in ("data", "code", "protocol", "runtime", "checkpoint"):
            with self.subTest(field=field), tempfile.TemporaryDirectory() as folder:
                cfg, source, reference, audit, env = a_fixture(folder)
                if field == "data":audit["data_fingerprint"] = "CHANGED"
                if field == "code":save_json(cfg.a_run_dir / "Config/source_hashes.json", {})
                if field == "protocol":
                    p = cfg.a_run_dir / "Config/config.json"; data = json.loads(p.read_text()); data["batch_size"] = 8; save_json(p, data)
                if field == "runtime":env = {**env, "torch": "DIFFERENT"}
                if field == "checkpoint":
                    p = cfg.a_run_dir / "Checkpoints/initial_model.pth"
                    with p.open("ab") as f:f.write(b"changed")
                with patch("paired_experiment.load_reference_summary", return_value=reference), self.assertRaises(RuntimeError):
                    verify_a_run(cfg, audit, env)

    def test_reject_trained_checkpoint_as_initialization(self):
        with tempfile.TemporaryDirectory() as folder:
            cfg, source, reference, audit, env = a_fixture(folder)
            source["kind"] = "best"
            path = cfg.a_run_dir / "Checkpoints/initial_model.pth"; save_torch(path, source)
            pair = {"initial_model_sha256": sha256_file(path), "run_identity": source["run_identity"]}
            with self.assertRaises(RuntimeError):import_initial_from_a(cfg, pair, "B", env)

    def test_architecture_and_data_code_byte_identical_to_A(self):
        hashes = json.loads((ROOT / "reference_a_source_hashes.json").read_text())
        for name in ("hybrid_model.py", "segmentation_data.py", "segmentation_metrics.py"):
            self.assertEqual(sha256_file(ROOT / name), hashes[name])

    def test_protect_A_output_from_overlapping_B_output(self):
        with tempfile.TemporaryDirectory() as folder:
            a = Path(folder) / "A"
            for b in (a, a / "child", a.parent):
                with self.assertRaises(ValueError):replace(Config(), a_output_root=str(a), output_root=str(b)).validate()

    def test_launcher_rejects_overlapping_paths_before_creating_files(self):
        spec = importlib.util.spec_from_file_location("b_launcher_overlap", ROOT / "run_experiment_b.py")
        launcher = importlib.util.module_from_spec(spec); spec.loader.exec_module(launcher)
        with tempfile.TemporaryDirectory() as folder:
            a = Path(folder) / "A"
            a.mkdir()
            marker = a / "original_A.txt"; marker.write_text("preserve A", encoding="utf-8")
            before = sorted(p.relative_to(folder) for p in Path(folder).rglob("*"))
            for b in (a, a / "child", a.parent):
                with self.assertRaises(ValueError):
                    launcher.main(["--seed", "42", "--stage", "aggregate", "--a-output-root", str(a),
                                   "--output-root", str(b)])
                self.assertEqual(before, sorted(p.relative_to(folder) for p in Path(folder).rglob("*")))
                self.assertEqual(marker.read_text(encoding="utf-8"), "preserve A")

    def test_spyder_launcher_ignores_cached_A_config(self):
        fake = types.ModuleType("experiment_config"); fake.Config = object; fake.SEEDS = ()
        with patch.dict(sys.modules, {"experiment_config": fake}):
            spec = importlib.util.spec_from_file_location("b_launcher_fixture", ROOT / "run_experiment_b.py")
            module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
            self.assertEqual(module.Config().sdf_weight, 0.10)
            self.assertEqual(module.SEEDS, (42, 100, 2026))


class ComparisonTests(unittest.TestCase):
    def test_hd95_pairing_keeps_undefined_cases_and_failure_counts(self):
        a = pd.DataFrame({"id": ["a", "b", "c", "d"], "dice": [0, .5, .4, 0],
                          "iou": [0, .3, .2, 0], "precision": [.1]*4, "recall": [.2]*4,
                          "hd95_pixels": [np.nan, 3, 4, np.nan], "gt_pixels": [7]*4})
        b = a.copy(); b["dice"] = [.4, 0, .5, 0]; b["hd95_pixels"] = [2, np.nan, 2, np.nan]
        joined, stats = paired_image_table(a, b.iloc[::-1])
        self.assertEqual(stats["hd95_on_common_defined_images"]["n"], 1)
        self.assertEqual(stats["hd95_on_common_defined_images"]["mean_delta"], -2)
        self.assertEqual(stats["zero_dice_recovered"], 1); self.assertEqual(stats["new_zero_dice"], 1)
        self.assertEqual(stats["hd95_status_counts"], {"B_only": 1, "A_only": 1, "both_defined": 1, "neither_defined": 1})
        with self.assertRaises(RuntimeError):paired_image_table(a, b.iloc[:-1])


if __name__ == "__main__":
    unittest.main(verbosity=2)
