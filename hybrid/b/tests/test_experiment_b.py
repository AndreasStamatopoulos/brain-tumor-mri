"""CPU correctness tests. Synthetic fixtures are never benchmark results."""
import copy
from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import random
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiment_config import Config, architecture_spec
from artifact_io import atomic_write, save_json, sha256_file
from hybrid_model import HybridExperimentA, selective_scan, scan_routes, merge_routes, SS2D
from segmentation_metrics import image_metrics, hd95_numpy
from segmentation_data import make_loader, BRISCSegmentationDataset, read_reference, check_common_split
from train_experiment_b import (BCEDiceLoss, BCEDiceSDFLoss, sdf_tensor, capture_rng, restore_rng, save_torch, load_own_checkpoint,
    cpu_tree, optimizer_for, seed_everything, train_epoch, train_and_evaluate, environment_info)

torch.set_num_threads(2)


class TinyModel(nn.Module):
    def __init__(self, pretrained=False):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(3, 3, 1), nn.BatchNorm2d(3), nn.ReLU(),
                                 nn.Dropout2d(0.15), nn.Conv2d(3, 1, 1))

    def forward(self, x):
        return self.net(x)

    def parameter_report(self):
        n = sum(p.numel() for p in self.parameters())
        return {"total": n, "trainable": n, "modules": {"fixture": n}}


def fixture_frames(folder):
    folder = Path(folder)
    rows = []
    yy, xx = np.mgrid[:224, :224]
    for i in range(4):
        sid = f"synthetic_{i}_gl_ax_t1"
        mask = (((xx - 95 - i * 6) ** 2 + (yy - 110) ** 2) < (12 + i * 2) ** 2).astype(np.uint8)
        image = (25 + (xx // 4) + mask * 110).clip(0, 255).astype(np.uint8)
        ip, mp = folder / f"{sid}.jpg", folder / f"{sid}.png"
        Image.fromarray(image).save(ip)
        Image.fromarray(mask * 255).save(mp)
        rows.append({"id": sid, "image_path": str(ip), "mask_path": str(mp)})
    return pd.DataFrame(rows)


class ScanTests(unittest.TestCase):
    def inputs(self, length=7):
        torch.manual_seed(12)
        u = torch.randn(1, 4, 2, length, dtype=torch.double)
        delta = torch.rand_like(u) * 0.08 + 0.001
        b, c = [torch.randn(1, 4, 3, length, dtype=torch.double) for _ in range(2)]
        a = -torch.rand(4, 2, 3, dtype=torch.double)
        d = torch.randn(4, 2, dtype=torch.double)
        return [v.requires_grad_() for v in (u, delta, b, c, a, d)]

    def test_four_route_geometry(self):
        # Non-square fixture catches swapped H/W during column route inversion.
        x = torch.arange(2 * 3 * 5 * 7, dtype=torch.float32).reshape(2, 3, 5, 7)
        y = scan_routes(x)
        self.assertTrue(torch.equal(y[:, 2], y[:, 0].flip(-1)))
        self.assertTrue(torch.equal(y[:, 3], y[:, 1].flip(-1)))
        self.assertTrue(torch.equal(merge_routes(y, 5, 7), 4 * x))

    def test_scan_against_independent_numpy_recurrence(self):
        args = self.inputs()
        u, dt, b, c, a, d = [x.detach().numpy() for x in args]
        state = np.zeros((1, 4, 2, 3))
        expected = np.empty_like(u)
        for t in range(u.shape[-1]):
            for k in range(4):
                for channel in range(2):
                    for n in range(3):
                        state[0, k, channel, n] = (
                            np.exp(dt[0, k, channel, t] * a[k, channel, n]) * state[0, k, channel, n]
                            + dt[0, k, channel, t] * b[0, k, n, t] * u[0, k, channel, t])
                    expected[0, k, channel, t] = (state[0, k, channel] @ c[0, k, :, t]
                                                  + d[k, channel] * u[0, k, channel, t])
        actual = selective_scan(*args, chunk_size=3, recompute=False)
        np.testing.assert_allclose(actual.detach().numpy(), expected, rtol=1e-10, atol=1e-10)

    def test_checkpoint_values_and_all_gradients_match(self):
        plain = self.inputs(length=19)
        replay = [x.detach().clone().requires_grad_() for x in plain]
        y = selective_scan(*plain, chunk_size=5, recompute=False)
        z = selective_scan(*replay, chunk_size=5, recompute=True)
        weight = torch.linspace(-0.4, 1.2, y.numel(), dtype=y.dtype).reshape_as(y)
        (y * weight).sum().backward()
        (z * weight).sum().backward()
        torch.testing.assert_close(y, z, rtol=1e-10, atol=1e-10)
        for left, right in zip(plain, replay):
            self.assertIsNotNone(right.grad)
            torch.testing.assert_close(left.grad, right.grad, rtol=1e-9, atol=1e-10)

    def test_scan_finite_difference_gradcheck(self):
        args = self.inputs(length=3)
        self.assertTrue(torch.autograd.gradcheck(
            lambda *v: selective_scan(*v, chunk_size=2, recompute=False), args,
            eps=1e-6, atol=1e-5, rtol=1e-4, fast_mode=True))


class ArchitectureTests(unittest.TestCase):
    def test_full_model_shapes_gradients_and_update(self):
        seed_everything(42)
        model = HybridExperimentA(pretrained=False)
        self.assertEqual(model.parameter_report()["total"], 27_532_121)
        shapes = {}
        handles = []
        for name in ("swin28", "swin14", "ss2d", "deep_fusion", "up28", "up56", "up112"):
            handles.append(getattr(model, name).register_forward_hook(
                lambda m, a, o, key=name: shapes.update({key: tuple(o.shape)})))
        x = torch.randn(2, 3, 224, 224)
        target = (torch.rand(2, 1, 224, 224) > 0.9).float()
        old = model.ss2d.a_log.detach().clone()
        optimizer = optimizer_for(model, Config())
        out = model(x)
        loss = BCEDiceSDFLoss()(out, target, sdf_tensor(target, torch.device("cpu")))[0]
        loss.backward()
        for name, parameter in model.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(torch.isfinite(parameter.grad).all(), name)
        optimizer.step()
        self.assertFalse(torch.equal(old, model.ss2d.a_log))
        self.assertEqual(tuple(out.shape), (2, 1, 224, 224))
        expected = {"swin28": (128, 28, 28), "swin14": (256, 14, 14),
                    "ss2d": (512, 14, 14), "deep_fusion": (256, 14, 14),
                    "up28": (128, 28, 28), "up56": (64, 56, 56), "up112": (32, 112, 112)}
        for name, shape in expected.items():
            self.assertEqual(shapes[name][1:], shape)
        for handle in handles:
            handle.remove()
        del model, optimizer

    def test_encoder_weights_are_not_reinitialized(self):
        from torchvision.models import resnet34
        base = resnet34(weights=None)
        reference = {n: v.clone() for n, v in base.state_dict().items() if not n.startswith("fc.")}
        with patch("hybrid_model.resnet34", return_value=base):
            model = HybridExperimentA(pretrained=False)
        for name, value in reference.items():
            translated = name.replace("conv1.", "stem.0.", 1) if name.startswith("conv1.") else (
                name.replace("bn1.", "stem.1.", 1) if name.startswith("bn1.") else name)
            self.assertTrue(torch.equal(model.state_dict()[translated], value), name)
        self.assertEqual(model.layer4[0].conv1.stride, (1, 1))
        self.assertEqual(model.layer4[0].downsample[0].stride, (1, 1))
        self.assertTrue(all(b.conv1.dilation == (2, 2) and b.conv2.dilation == (2, 2) for b in model.layer4))


class ProtocolTests(unittest.TestCase):
    def test_exact_parity_with_supplied_baseline_dataset_and_loss(self):
        import baseline_oracle
        with tempfile.TemporaryDirectory() as folder:
            frame = fixture_frames(folder)
            for seed in (42, 100, 2026):
                cfg = Config(seed=seed)
                baseline_oracle.CFG = cfg
                for training in (False, True):
                    old = baseline_oracle.BRISCSegmentationDataset(frame, training)
                    new = BRISCSegmentationDataset(frame, training, cfg)
                    old.set_epoch(17); new.set_epoch(17)
                    for i in range(len(frame)):
                        torch.testing.assert_close(old[i]["image"], new[i]["image"], rtol=0, atol=0)
                        torch.testing.assert_close(old[i]["mask"], new[i]["mask"], rtol=0, atol=0)
            z = torch.randn(3, 1, 224, 224)
            y = (torch.rand_like(z) > 0.9).float()
            before = baseline_oracle.BCEDiceLoss()(z, y)
            after = BCEDiceLoss()(z, y)
            for a, b in zip(before, after):
                torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_protocol_changes_are_rejected(self):
        Config().validate()
        for cfg in (replace(Config(), batch_size=8), replace(Config(), initial_lr=0.001),
                    replace(Config(), threshold=0.6), replace(Config(), seed=7)):
            with self.assertRaises(ValueError):
                cfg.validate()

    @unittest.skipUnless((ROOT.parents[1] / "runs/reference_manifests/provenance.json").is_file(), "prepare the local BRISC splits first")
    def test_common_split_order_and_membership_are_locked(self):
        refs = {p: read_reference(42, p) for p in ("train", "val", "test")}
        common = pd.concat([refs["train"], refs["val"]], ignore_index=True)
        for key in ("image", "mask"):
            common[key + "_path"] = "C:/anything/" + common[key + "_name"]
        check_common_split(common, refs)
        with self.assertRaises(RuntimeError):
            check_common_split(common.iloc[::-1].reset_index(drop=True), refs)
        modified = common.copy()
        modified.loc[0, "image_sha256"] = "0" * 64
        with self.assertRaises(RuntimeError):
            check_common_split(modified, refs)

    def test_loss_uses_mean_of_per_image_soft_dice(self):
        z = torch.tensor([[[[-2., 2.], [0., 1.]]], [[[1., -1.], [3., -3.]]]])
        y = torch.tensor([[[[0., 1.], [0., 1.]]], [[[0., 0.], [1., 0.]]]])
        p = z.sigmoid()
        expected_dice = np.mean([1 - (2 * float((p[i] * y[i]).sum()) + 1e-6) /
                                (float(p[i].sum() + y[i].sum()) + 1e-6) for i in range(2)])
        total, bce, dice = BCEDiceLoss()(z, y)
        self.assertAlmostEqual(float(dice), expected_dice, places=6)
        self.assertAlmostEqual(float(total), 0.5 * float(bce) + 0.5 * expected_dice, places=6)

    def test_metric_empty_and_boundary_cases(self):
        a = np.zeros((16, 16), dtype=np.uint8)
        b = a.copy(); b[5:9, 6:10] = 1
        self.assertEqual(image_metrics(a, a)["dice"], 1)
        self.assertTrue(np.isnan(hd95_numpy(a, b)))
        self.assertEqual(hd95_numpy(b, b), 0)
        c = np.roll(b, 1, axis=1)
        self.assertAlmostEqual(hd95_numpy(b, c), 1.0)
        metric = image_metrics(b, c)
        self.assertEqual(metric["tp"], 12)
        self.assertEqual(metric["fp"], 4)
        self.assertEqual(metric["fn"], 4)
        self.assertAlmostEqual(metric["dice"], 0.75)

    def test_augmentation_is_id_epoch_seed_deterministic(self):
        with tempfile.TemporaryDirectory() as folder:
            frame = fixture_frames(folder)
            ds = BRISCSegmentationDataset(frame, True, Config())
            ds.set_epoch(7)
            first = ds[0]
            random.seed(555); np.random.seed(555); torch.manual_seed(555)
            second = ds[0]
            self.assertTrue(torch.equal(first["image"], second["image"]))
            self.assertTrue(torch.equal(first["mask"], second["mask"]))
            ds.set_epoch(8)
            self.assertFalse(torch.equal(first["image"], ds[0]["image"]))


class PersistenceTests(unittest.TestCase):
    def test_atomic_write_failure_preserves_old_file(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "checkpoint.bin"
            path.write_bytes(b"original")
            def fail(f):
                f.write(b"partial")
                raise OSError("simulated full disk")
            with self.assertRaises(OSError):
                atomic_write(path, fail)
            self.assertEqual(path.read_bytes(), b"original")
            self.assertEqual(list(Path(folder).glob("*.tmp")), [])

    def test_resume_reproduces_next_epoch_and_sgd_momentum(self):
        with tempfile.TemporaryDirectory() as folder:
            frame = fixture_frames(folder)
            cfg = replace(Config(), batch_size=2)
            seed_everything(42)
            model, criterion = TinyModel(), BCEDiceSDFLoss()
            optimizer = optimizer_for(model, cfg)
            loader = make_loader(frame, True, cfg)
            train_epoch(model, loader, optimizer, criterion, cfg, torch.device("cpu"), 1)
            path = Path(folder) / "resume.pth"
            save_torch(path, {"model": cpu_tree(model.state_dict()), "optimizer": cpu_tree(optimizer.state_dict()),
                              "rng": capture_rng({"train": loader})})
            a, order_a = train_epoch(model, loader, optimizer, criterion, cfg, torch.device("cpu"), 2)
            expected = cpu_tree(model.state_dict())
            other = TinyModel()
            other_optimizer = optimizer_for(other, cfg)
            other_loader = make_loader(frame, True, cfg)
            state = load_own_checkpoint(path)
            other.load_state_dict(state["model"])
            other_optimizer.load_state_dict(state["optimizer"])
            restore_rng(state["rng"], {"train": other_loader})
            b, order_b = train_epoch(other, other_loader, other_optimizer, criterion, cfg, torch.device("cpu"), 2)
            self.assertEqual(order_a, order_b)
            self.assertEqual(a["loss"], b["loss"])
            for name, value in expected.items():
                torch.testing.assert_close(other.state_dict()[name], value, rtol=0, atol=0)


class PipelineTest(unittest.TestCase):
    def test_training_checkpoint_export_and_resume_after_completion(self):
        with tempfile.TemporaryDirectory() as folder:
            frame = fixture_frames(folder)
            cfg = replace(Config(), output_root=folder, batch_size=2, max_epochs=2)
            for name in ("Config", "Checkpoints", "Metrics"):
                (cfg.run_dir / name).mkdir(parents=True)
            identity, env = "SYNTHETIC_TEST_ONLY", environment_info()
            seed_everything(42)
            model = TinyModel()
            save_torch(cfg.run_dir / "Checkpoints" / "initial_model.pth", {
                "model_state_dict": cpu_tree(model.state_dict()), "rng": capture_rng(),
                "run_identity": identity, "environment": env})
            save_json(cfg.run_dir / "Config" / "preflight.json", {"status": "passed", "run_identity": identity})
            frames = {p: frame.copy() for p in ("train", "val", "test")}
            with patch("train_experiment_b.HybridExperimentA", TinyModel):
                train_and_evaluate(cfg, frames, {}, identity, env, torch.device("cpu"))
                before = sha256_file(cfg.run_dir / "Checkpoints" / "last_checkpoint.pth")
                train_and_evaluate(cfg, frames, {}, identity, env, torch.device("cpu"))
            self.assertEqual(before, sha256_file(cfg.run_dir / "Checkpoints" / "last_checkpoint.pth"))
            history = pd.read_csv(cfg.run_dir / "Metrics" / "history.csv")
            self.assertEqual(len(history), 2)
            for part in ("validation", "test"):
                files = list((cfg.run_dir / "Probabilities" / part).glob("*.npz"))
                self.assertEqual(len(files), 4)
                for path in files:
                    with np.load(path, allow_pickle=False) as data:
                        self.assertEqual(data["probability"].dtype, np.float32)
                        np.testing.assert_allclose(data["probability"], 1 / (1 + np.exp(-data["logit"])), rtol=1e-6)
                        png = np.asarray(Image.open(cfg.run_dir / "Predictions" / part / (path.stem + ".png")))
                        np.testing.assert_array_equal(png >= 128, data["probability"] >= 0.5)
            state = load_own_checkpoint(cfg.run_dir / "Checkpoints" / "last_checkpoint.pth")
            self.assertTrue(state["training_complete"])
            self.assertIn("best_model_state_dict", state)
            self.assertEqual(len(state["rng"]["loaders"]), 3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
