"""Post hoc runs on the synthetic F12 fixture only."""

import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import test_f12_test_run as f12
from rsvt.data.m3dsynth_store import sha256_path
from rsvt.experiments import m3d_followup as follow
from rsvt.experiments import m3d_followup_stats as stats
from rsvt.experiments import m3d_hexmil as hexmil
from rsvt.experiments import m3d_repeats as repeats
from rsvt.experiments import m3d_traces as traces
from rsvt.experiments.hexmil_layers import HexMIL, SliceMIL


class TinyEncoder(torch.nn.Module):
    feat_dim = 8

    def __init__(self):
        super().__init__()
        self.layers = torch.nn.Sequential(
            torch.nn.Conv2d(1, 8, 3, stride=4), torch.nn.AdaptiveAvgPool2d(1)
        )

    def encode_patch(self, x):
        return self.layers(x).flatten(1)


def tiny(**kwargs):
    return SliceMIL(TinyEncoder(), proj_dim=8)


class TestControls(unittest.TestCase):
    def test_colab_routes_all_followups(self):
        path = Path(__file__).resolve().parents[1] / "notebooks/01_RSVT_TRAINING.ipynb"
        cells = {c["id"]: "".join(c["source"]) for c in json.loads(path.read_bytes())["cells"]}
        env = {}
        exec(cells["settings"], env)
        self.assertEqual(env["RUN"], "seed_repeats")
        self.assertTrue(env["HEXMIL_PILOT_ONLY"])
        self.assertEqual(env["RESUME_SESSION"], "auto")
        for run in follow.RUNS:
            session = unittest.mock.Mock()
            session.has_store.return_value = True
            env.update(RUN=run, session=session)
            exec(cells["crop_check"], env)
            if run == "published_detector":
                session.run_check.assert_called_once_with(pilot=True)
                env["HEXMIL_PILOT_ONLY"] = False
                exec(cells["crop_check"], env)
                session.run_check.assert_called_with(pilot=False)
            else:
                session.run_check.assert_called_once_with()

    @torch.no_grad()
    def test_full_volume_padding_and_logits(self):
        torch.set_num_threads(1)
        enc = tiny().eval()
        head = HexMIL(enc, 8, 32).eval()
        x = torch.randn(35, 1, 1, 64, 64)
        vec = enc.aggregator(enc.encode_patches(x))[0]
        a = head(x[:32], torch.arange(32))[0]
        z = torch.tensor([32, 33, 34] + [-1] * 29)
        b = head(torch.cat([x[32:], torch.zeros_like(x[:29])]), z)[0]
        self.assertAlmostEqual(
            hexmil.whole_volume(head, vec, torch.device("cpu")),
            float(torch.sigmoid(torch.maximum(a, b))),
            6,
        )
        self.assertTrue(all(not p.requires_grad for p in enc.parameters()))

    def test_interventions_and_whole_grid(self):
        base = np.random.default_rng(1).integers(0, 5000, (13, 64, 64), dtype=np.uint16)
        edited = base.copy()
        edited[3:6, 19:43, 20:32] = 12345
        mask = np.zeros_like(base, dtype=bool)
        mask[:5, 20:30, 20:30] = True
        variants = traces.interventions(base, edited, mask)
        self.assertTrue(
            np.array_equal(np.where(mask, variants["inside"], variants["outside"]), edited)
        )
        self.assertTrue(np.array_equal(variants["sham"][~mask], base[~mask]))
        spacing = np.array([2.0, 0.75, 0.75])
        v = {"box_start_zyx": [2, 10, 10], "box_stop_zyx": [7, 50, 50]}
        v["diff_bbox"] = [[3, 19, 20], [6, 43, 32]]
        for name in traces.GLOBAL:
            lo, patch_ = traces.processed_box(base, v, edited[2:7, 10:50, 10:50], name, spacing)
            result = traces.transform(base, name, spacing)
            result[traces.region(lo, lo + patch_.shape)] = patch_
            if name != "resampled":
                self.assertEqual(patch_.shape[0], 3)
                np.testing.assert_array_equal(result, traces.transform(edited, name, spacing))
                continue
            np.testing.assert_allclose(
                result, traces.transform(edited, name, spacing), atol=1, rtol=0
            )

    def test_localization_uses_distinct_crops_and_half_open_bounds(self):
        kept = {
            "places": [0, 2],
            "starts": np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0]]),
            "shape": [2, 2, 2],
            "candidates": np.arange(3),
        }
        loc = repeats.localization(kept, np.array([2, 0, 0]), np.random.default_rng(1))
        self.assertFalse(loc["hit_1"])
        self.assertTrue(loc["hit_16"])
        self.assertEqual(loc["chance_1"], 2 / 3)
        self.assertEqual(loc["chance_16"], 1.0)
        self.assertEqual(stats.fixed_points(range(1, 104)), {"0.05": 98.0, "0.1": 93.0})

    def test_patient_weighting_and_ties(self):
        # Positive patient 0 has three scans, negative patient 0 has two.
        p, q = np.array([0, 0, 0, 1]), np.array([0, 0, 1])
        pos, neg = np.array([2.0, 2.0, 2.0, 0.0]), np.array([1.0, 1.0, 2.0])
        self.assertAlmostEqual(stats.auc_samples(pos, neg, p, q, np.ones((1, 2)), True)[0], 0.375)


class TestFollowups(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        f12.TestRun.setUpClass.__func__(cls)
        path = cls.output / follow.test.SCORES
        cls.inputs = dict(
            frozen=cls.frozen,
            specs=f12.SPECS,
            device="cpu",
            draws=40,
            code_commit="a" * 40,
            test_scores={
                "run": cls.output.parent.name,
                "path": "test/" + path.name,
                "sha256": sha256_path(path),
            },
        )
        cls.before = {p: sha256_path(p) for p in cls.parent.rglob("*") if p.is_file()}

    @classmethod
    def tearDownClass(cls):
        f12.TestRun.tearDownClass.__func__(cls)

    def execute(self, run, **overrides):
        settings = {**self.inputs, "progress": lambda x: None, **overrides}
        with patch.object(
            follow.test, "test_run", side_effect=AssertionError("Frozen run invoked")
        ):
            return follow.run_experiment(self.parent, self.store, self.test_store, run, **settings)

    def tearDown(self):
        self.assertEqual(self.before, {p: sha256_path(p) for p in self.before})

    def test_seed_restart_and_integrity(self):
        def stop(s):
            if "series verified" in s:
                raise InterruptedError

        with self.assertRaises(InterruptedError):
            self.execute("seed_repeats", progress=stop)
        with self.assertRaises(ValueError):
            self.execute("seed_repeats", code_commit="b" * 40)
        with patch.object(repeats.stage, "train_epoch", side_effect=AssertionError("retrained")):
            result, opened = self.execute("seed_repeats")
        self.assertLess(opened, result["volumes"])
        for name in stats.REPEATS:
            self.assertIsInstance(result["training"][name]["last_epoch_fallback"], bool)
        for op in stats.OPS:
            r = result["operations"][op]
            self.assertIn("mean_repeat_minus_logistic", r)
            self.assertIn("chance_16", r["localization"])
            self.assertTrue(set(stats.REPEATS) <= set(r["models"]))
        self.assertEqual(self.execute("seed_repeats", device=None), (result, 0))
        path = self.parent / follow.ROOT / "seed_repeats/scores.json"
        data = json.loads(path.read_text())
        data["data"]["training"] = {}
        path.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "receipt mismatch"):
            self.execute("seed_repeats")

    def test_trace(self):
        result, n = self.execute("trace_controls")
        self.assertEqual(n, result["volumes"])
        models = result["operations"]["insertion"]["models"]
        self.assertIn("crop_smoothed", models)
        self.assertEqual(len(models), 18)
        self.assertLess(result["max_absolute_reproduction_error"], 0.001)
        self.assertEqual(self.execute("trace_controls"), (result, 0))
        self.assertIn("paired_increase", models["sham"]["validation_fixed"]["0.05"])
        from rsvt.training.m3d_notebook import M3DNotebookSession
        from test_f11_m3dsynth import REPO

        session = M3DNotebookSession(
            self.root / "project",
            REPO,
            run="trace_controls",
            code_commit=self.inputs["code_commit"],
            test_store_root=self.test_store.root,
            test_cache_root=self.root / "nb_test",
            **self.common,
        )
        settings = {k: v for k, v in self.inputs.items() if k != "code_commit"}
        self.assertEqual(session.run_check(**settings), result)
        self.assertEqual(session.test_opened, 0)
        self.assertIn("followup_report.json", session.verify_saved())

    def test_published(self):
        with patch.object(hexmil, "build_slicemil", tiny), patch.object(hexmil, "EPOCHS", 2):
            pilot, n = self.execute("published_detector", pilot=True)
            self.assertIn("pilot", pilot)
            self.assertEqual(n, 0)
            result, n = self.execute("published_detector")
            self.assertEqual(n, result["volumes"])
            self.assertIn(
                "hexmil minus rsvt", result["operations"]["removal"]["paired_differences"]
            )
            self.assertEqual(self.execute("published_detector"), (result, 0))

    def test_ledger_epoch_restart(self):
        import tempfile

        with tempfile.TemporaryDirectory() as location:
            ledger = follow.Journal(location, "seed_repeats", {"a": 123})
            ledger.save("a_1", 1, weights=torch.ones(2))
            ledger.save("a_0", 2, weights=torch.zeros(2))
            self.assertEqual(ledger.latest("a")["epoch"], 2)
            (ledger.root / "a_0.pt").write_bytes(b"partial")
            self.assertEqual(ledger.latest("a")["epoch"], 1)

    def test_hash_mismatch(self):
        with self.assertRaisesRegex(ValueError, "frozen test"):
            self.execute(
                "trace_controls", test_scores={**self.inputs["test_scores"], "sha256": "invalid"}
            )
