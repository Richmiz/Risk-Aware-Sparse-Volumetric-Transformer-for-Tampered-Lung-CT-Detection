"""F12: the frozen test run (plan of 1 Dec 2026) on procedural CT with publisher test patients.

Tiny models stand in for the frozen runs, under the frozen runs' folder layout; the frozen checksums are those of the
tiny files. No medical image is read.
"""

import json
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest import mock

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import test_f11_m3dsynth as f11
from rsvt.data import m3dsynth_store as store_mod
from rsvt.data.m3dsynth_dataset import M3DDataset, M3DStore
from rsvt.data.m3dsynth_store import digest_json, sha256_path, write_json
from rsvt.experiments import m3d_baselines as dense
from rsvt.experiments import m3d_place_training as places
from rsvt.experiments import m3d_scan_check as scan
from rsvt.experiments import m3d_test_run as test
from rsvt.training import coarse_to_fine as trainer
from rsvt.training.checkpoint import save_checkpoint

TEST_PATIENTS = {"LIDC-IDRI-0004": ("test", "3000004"), "LIDC-IDRI-0006": ("test", "3000006")}
TEST_SITES = [("rem_7", "LIDC-IDRI-0004", (10, 30, 34)), ("inj_8", "LIDC-IDRI-0004", (7, 36, 24)),
              ("rem_9", "LIDC-IDRI-0006", (11, 28, 30)), ("inj_10", "LIDC-IDRI-0006", (9, 40, 38))]
# Fixture runs under the frozen runs' layout; the real run names map onto these.
RUNS = {test.RUN3: "c2f_20261127T120000_000000Z", test.CROP_RUN: "c2f_20261130T100000_000000Z",
        test.RUN4: "c2f_20261130T110000_000000Z", test.DENSE_RUN: "c2f_20261130T150000_000000Z"}
SPECS = {"resnet3d_192": {"arch": "resnet", "size": 32, "width": 2, "micro": 2},
         "vit3d_96": {"arch": "vit", "size": 96, "patch": 16, "dimension": 8, "layers": 1, "heads": 2, "micro": 4},
         "resnet3d_96": {"arch": "resnet", "size": 96, "width": 2, "micro": 2}}
FAST = {"resamples": 20, "batch": 4, "timing_scans": 2}


class Fixture(f11.Fixture):
    """F11's procedural fixture whose author archives also hold the test patients' edits (the training store does not)."""

    def acquire(self, *, half_mm=12.):
        import tarfile
        from io import BytesIO
        from rsvt.data.m3dsynth_dataset import coarse_builder
        meta = store_mod.load_metadata(self.meta_dir)
        selection = store_mod.select_subset(meta, patients_per_split={"train": None, "validation": None, "test": 0},
                                            generators=f11.GENS, seed=13)
        build, real_meta = coarse_builder(), {}
        for item in selection["series"]:
            real_meta[item["series_key"]] = store_mod.acquire_real_series(item, self.store, self.work, lidc_root=self.lidc,
                                                                          coarse_builder=build)
        self.u16 = {key: store_mod.convert_series(self.lidc / item["dicom_path"], item)[0]
                    for key, item in meta["series"].items()}
        for generator in f11.GENS:
            members = []
            for img_id, patient, center in f11.SITES:
                key = store_mod.series_key(patient, f11.PATIENTS[patient][1])
                edited, mask = f11.manipulate(self.u16[key], center, hash((generator, img_id)) % 1000)
                members += [(f"{generator}/label/{img_id}/slide{z:04d}.tiff", f11.tiff(mask[z])) for z in range(f11.SHAPE[0])]
                members += [(f"{generator}/scan/{img_id}/slide{z:04d}.tiff", f11.tiff(edited[z])) for z in range(f11.SHAPE[0])]
            members.sort(key=lambda m: (0 if "/label/" in m[0] else 1, m[0]))
            with tarfile.open(self.root / f"{generator}.tgz", "w:gz") as tar:
                for name, data in members:
                    info = tarfile.TarInfo(name)
                    info.size = len(data)
                    tar.addfile(info, BytesIO(data))
            store_mod.stream_generator(generator, selection["samples"], real_meta, self.store, self.work,
                                       source=self.root / f"{generator}.tgz", half_mm=half_mm)
        self.selection, self.meta = selection, meta
        return store_mod.build_manifest(self.store, selection, meta)


def frozen_for(parent):
    """The frozen plan with the fixture's runs and the checksums of the fixture's files."""
    out = {}
    for name, item in test.FROZEN.items():
        run = RUNS[item["run"]]
        path = Path(parent) / run / item["path"]
        entry = {"run": run, "path": item["path"], "sha256": sha256_path(path)}
        if "epoch" in item:
            entry["epoch"] = json.loads(path.with_name(path.name + ".json").read_text(encoding="utf-8"))["epoch"]
        out[name] = entry
    return out


def build_frozen_runs(parent, store, cache):
    """Run 3 (trained), its hard-negative crop network, run 4 and three dense baselines, as the frozen runs saved them."""
    from rsvt.experiments import m3d_hard_negative_check as negatives
    parent = Path(parent)
    training = parent / RUNS[test.RUN3] / "training"
    trainer.run_training(store.root, cache, f11.small_config(), training)
    for name in ("best.pt", "best.pt.json"):  # the selected checkpoint: the last epoch of the tiny run
        shutil.copyfile(training / name.replace("best", "last"), training / name)
    trained = scan.find_trained_run(parent, str(parent / RUNS[test.RUN3]))
    model, config, _ = scan.load_trained(trained["folder"], store, "cpu")
    _, validation = trainer.build_datasets(store, config)
    write_json(training / "best_validation_predictions.json", trainer.evaluate(model, validation, "cpu", config)[1])
    negatives.hard_negative_check(store, trained, parent / RUNS[test.CROP_RUN] / "hard_negative_check", device="cpu",
                                  rounds=1, steps=2, batch_pairs=2, batch_negatives=2, per_scan=2, per_operation_train=0,
                                  per_operation_validation=0, batch=4, resamples=10)
    crop = places.find_crop_weights(parent, str(parent / RUNS[test.CROP_RUN]), trained["run"])
    model, config, record = places.load_model(trained, crop, store, "cpu")
    cache_ = places.build_cache(model, store, validation.rows, crop_mm=config["data"]["crop_mm"], batch=4)
    _, rows = places.evaluate(model, store, validation.rows, cache_, config, "cpu")
    folder = parent / RUNS[test.RUN4] / "place_training"
    save_checkpoint(folder / places.BEST, {"format_version": places.STATE_FORMAT, "contract_sha256": "run4-fixture",
                                           "epoch": 2, "model": {k: v.clone() for k, v in model.state_dict().items()}})
    write_json(folder / places.PREDICTIONS, rows)
    write_json(folder / places.RESULT, {"model": record, "crop_weights": crop, "best_epoch": 2})
    for i, (name, spec) in enumerate(SPECS.items()):
        torch.manual_seed(i)
        net = dense.build(spec).eval()
        views = dense.Views(store, validation.rows, spec["size"], "cpu")
        _, rows = dense.evaluate(net, views, validation.rows, config, "cpu", spec["micro"])
        folder = parent / RUNS[test.DENSE_RUN] / "baselines" / name
        save_checkpoint(folder / "best.pt", {"format_version": dense.STATE_FORMAT, "contract_sha256": "dense-" + name,
                                             "epoch": 1, "model": net.state_dict()})
        write_json(folder / "best_validation_predictions.json", rows)
        write_json(folder / dense.MODEL_RESULT, {"name": name, "spec": spec, "config_sha256": digest_json(config)})
    return config


class TestRun(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from rsvt.training.m3d_notebook import M3DNotebookSession
        cls.tmp = TemporaryDirectory(ignore_cleanup_errors=True)
        root = cls.root = Path(cls.tmp.name)
        with mock.patch.dict(f11.PATIENTS, TEST_PATIENTS), mock.patch.object(f11, "SITES", f11.SITES + TEST_SITES):
            cls.fx = Fixture(root)
            cls.fx.acquire()
        cls.store = M3DStore(cls.fx.store, root / "cache")
        cls.parent = root / "project/outputs/rsvt_training"
        cls.config = build_frozen_runs(cls.parent, cls.store, root / "cache_train")
        cls.frozen = frozen_for(cls.parent)
        cls.common = dict(configuration=f11.small_config(), epochs=2, learning_rate=1e-3, patience=0, seed=13,
                          patients_train=2, patients_validation=1, generators=f11.GENS, metadata_dir=cls.fx.meta_dir,
                          lidc_root=cls.fx.lidc, enforce_drive=False, display_enabled=False, store_root=cls.fx.store,
                          cache_root=root / "nb_cache")
        # The test store, built by the notebook session from the same author archives.
        (root / "build_project").mkdir()
        builder = M3DNotebookSession(root / "build_project", f11.REPO, run="test", test_store_root=root / "test_store",
                                     test_cache_root=root / "test_cache", **cls.common)
        cls.archives = {g: cls.fx.root / f"{g}.tgz" for g in f11.GENS}
        builder.prepare_data(test=True, archive_sources=cls.archives)
        cls.test_store = M3DStore(root / "test_store", root / "test_local")
        cls.report = test.test_run(cls.parent, M3DStore(cls.fx.store, root / "cache_run"), cls.test_store,
                                   cls.parent / "c2f_20261201T000000_000000Z" / test.FOLDER, device="cpu",
                                   frozen=cls.frozen, specs=SPECS, code_commit="f" * 40, settings=FAST)
        cls.output = cls.parent / "c2f_20261201T000000_000000Z" / test.FOLDER

    @classmethod
    def tearDownClass(cls):
        import gc
        gc.collect()
        cls.tmp.cleanup()

    def copy_project(self, name):
        """The frozen runs alone (no test scores) in a project of their own."""
        parent = self.root / name / "outputs/rsvt_training"
        for run in RUNS.values():
            shutil.copytree(self.parent / run, parent / run)
        return parent

    def test_the_test_store_holds_only_test_patients_apart_from_training(self):
        manifest = self.test_store.manifest
        self.assertEqual({v["split"] for v in manifest["volumes"]}, {"test"})
        self.assertEqual({v["patient_id"] for v in manifest["volumes"]}, set(TEST_PATIENTS))
        self.assertEqual(manifest["box_rules"], self.store.manifest["box_rules"])
        self.assertEqual(manifest["counts"]["ineligible"], 0)
        self.assertFalse({v["patient_id"] for v in self.store.manifest["volumes"]} & set(TEST_PATIENTS))
        test.check_test_store(self.test_store, self.store)
        mixed = json.loads(json.dumps(manifest))
        mixed["volumes"][0] = {**mixed["volumes"][0], "patient_id": "LIDC-IDRI-0001"}
        with self.assertRaisesRegex(ValueError, "also in the training store"):
            test.check_test_store(M3DStore(self.test_store.root, self.root / "x", manifest=mixed), self.store)
        capped = json.loads(json.dumps(manifest))
        capped["selection"]["patients_per_split"]["test"] = 1
        with self.assertRaisesRegex(ValueError, "every publisher test patient"):
            test.check_test_store(M3DStore(self.test_store.root, self.root / "x", manifest=capped), self.store)
        other = json.loads(json.dumps(manifest))
        other["box_rules"] = ["v1"]
        with self.assertRaisesRegex(ValueError, "another rule"):
            test.check_test_store(M3DStore(self.test_store.root, self.root / "x", manifest=other), self.store)

    def test_frozen_files_are_checked_before_anything_is_loaded(self):
        record = test.verify_frozen(self.parent, self.frozen, SPECS)
        self.assertEqual(set(record["files"]), set(test.FROZEN))
        changed = dict(self.frozen, run4_weights={**self.frozen["run4_weights"], "sha256": "0" * 64})
        with self.assertRaisesRegex(ValueError, "differs from the test plan: c2f_20261130T110000_000000Z/place_training/best.pt"):
            test.verify_frozen(self.parent, changed, SPECS)
        wrong_epoch = dict(self.frozen, run3_weights={**self.frozen["run3_weights"], "epoch": 12})
        with self.assertRaisesRegex(ValueError, "receipt differs"):
            test.verify_frozen(self.parent, wrong_epoch, SPECS)
        with self.assertRaisesRegex(ValueError, "does not match its specification"):
            test.verify_frozen(self.parent, self.frozen, {**SPECS, "vit3d_96": {**SPECS["vit3d_96"], "layers": 2}})
        missing = dict(self.frozen, crop_validation={**self.frozen["crop_validation"], "path": "nowhere.json"})
        with self.assertRaises(FileNotFoundError):
            test.verify_frozen(self.parent, missing, SPECS)
        # Run 4 must hold the frozen crop network itself.
        models = test.load_models(record, "cpu", SPECS)
        self.assertEqual(set(models), {test.RUN4_NAME, test.RUN3_NAME, *test.DENSE})
        other = self.root / "other_crop.pt"
        state = torch.load(record["paths"]["crop_weights"], weights_only=True)
        state["fine"] = {k: v + 1 if v.is_floating_point() else v for k, v in state["fine"].items()}
        save_checkpoint(other, state)
        with self.assertRaisesRegex(ValueError, "differs from the frozen crop network"):
            test.load_models({**record, "paths": {**record["paths"], "crop_weights": other}}, "cpu", SPECS)

    def test_scores_come_from_each_models_validation_code_path(self):
        document = json.loads((self.output / test.SCORES).read_text(encoding="utf-8"))
        volumes = M3DDataset(self.test_store, "test", train=False, seed=13, grid=12, crop_mm=16., generators=list(f11.GENS)).rows
        self.assertEqual([v["volume_id"] for v in document["volumes"]], [v["volume_id"] for v in volumes])
        self.assertEqual(len(volumes), 2 + 2 * 2 * len(f11.GENS))
        record = test.verify_frozen(self.parent, self.frozen, SPECS)
        models = test.load_models(record, "cpu", SPECS)
        store = M3DStore(self.test_store.root, self.root / "test_check")
        # Run 4: exactly what run 4 computed on validation (cached top places, then the scan classifier).
        cache = places.build_cache(models[test.RUN4_NAME], store, volumes, crop_mm=16., batch=4)
        _, rows = places.evaluate(models[test.RUN4_NAME], store, volumes, cache, self.config, "cpu")
        for r in rows:
            self.assertAlmostEqual(document["scores"][test.RUN4_NAME][r["volume_id"]], r["tamper_probability"], places=5)
            self.assertAlmostEqual(document["scores"][test.CROP_NAME][r["volume_id"]],
                                   cache[r["volume_id"]]["largest_logit"], places=4)
        for name in test.DENSE:
            views = dense.Views(store, volumes, SPECS[name]["size"], "cpu")
            _, rows = dense.evaluate(models[name], views, volumes, self.config, "cpu", SPECS[name]["micro"])
            for r in rows:
                self.assertAlmostEqual(document["scores"][name][r["volume_id"]], r["tamper_probability"], places=5)
        dataset = M3DDataset(store, "test", train=False, seed=13, grid=12, crop_mm=16., generators=list(f11.GENS))
        for r in trainer.evaluate(models[test.RUN3_NAME], dataset, "cpu", self.config)[1]:
            self.assertAlmostEqual(document["scores"][test.RUN3_NAME][r["volume_id"]], r["tamper_probability"], places=5)
        self.assertEqual(document["frozen"], {k: {"run": v["run"], "path": v["path"], "sha256": v["sha256"]}
                                              for k, v in self.frozen.items()})
        self.assertEqual(document["code_commit"], "f" * 40)

    def test_reproduction_ran_on_validation_before_the_test(self):
        reproduction = json.loads((self.output / test.REPRODUCTION).read_text(encoding="utf-8"))
        self.assertTrue(reproduction["match"])
        self.assertEqual(set(reproduction["models"]), set(test.MODEL_ORDER))
        self.assertEqual(reproduction["test_volumes_opened"], 0)
        self.assertEqual(reproduction["validation_patients"], 1)
        # A model that no longer gives its saved validation scores: the difference is recorded and reported, and the
        # test set is still scored (since 3 December 2026 the check does not stop the run).
        parent = self.copy_project("bad_reproduction")
        path = parent / RUNS[test.RUN4] / "place_training" / places.PREDICTIONS
        rows = json.loads(path.read_text(encoding="utf-8"))
        rows[0]["tamper_probability"] = min(1., rows[0]["tamper_probability"] + .1)
        write_json(path, rows)
        frozen = frozen_for(parent)
        output = parent / "c2f_20261201T000000_000000Z" / test.FOLDER
        report = test.test_run(parent, M3DStore(self.fx.store, self.root / "cache_bad"),
                               M3DStore(self.test_store.root, self.root / "test_bad"), output, device="cpu",
                               frozen=frozen, specs=SPECS, settings=FAST)
        saved = json.loads((output / test.REPRODUCTION).read_text(encoding="utf-8"))
        self.assertFalse(saved["match"])
        self.assertEqual([n for n, m in saved["models"].items() if not m["match"]], [test.RUN4_NAME])
        self.assertGreater(saved["models"][test.RUN4_NAME]["max_difference"], .05)
        self.assertEqual(report["reproduction"]["models"], saved["models"])
        self.assertEqual(test.find_scores(parent), [output / test.SCORES])
        self.assertGreater(report["test_volumes_opened"], 0)
        # A later attempt lists this one with its reproduction result.
        attempts = test.earlier_attempts(parent, parent / "c2f_20261201T010000_000000Z" / test.FOLDER)
        self.assertEqual([(a["run"], a["reproduction_match"]) for a in attempts], [("c2f_20261201T000000_000000Z", False)])

    def test_the_test_set_is_scored_once(self):
        self.assertEqual(test.find_scores(self.parent), [self.output / test.SCORES])
        with self.assertRaises(test.ScoresExist):
            test.test_run(self.parent, self.store, self.test_store, self.parent / "c2f_20261202T000000_000000Z/test",
                          device="cpu", frozen=self.frozen, specs=SPECS, settings=FAST)
        self.assertFalse((self.parent / "c2f_20261202T000000_000000Z").exists())

    def test_report_follows_the_plan_and_is_recomputed_from_the_scores_alone(self):
        report = self.report
        self.assertEqual([c["name"] for c in report["comparisons"]],
                         ["primary", "transformer_removal", "transformer_insertion", "insertion_dense"])
        primary = report["comparisons"][0]
        self.assertEqual((primary["first"], primary["second"], primary["operation"]), ("rsvt_run4", "resnet3d_192", "removal"))
        document = json.loads((self.output / test.SCORES).read_text(encoding="utf-8"))
        tuples = lambda name: {v["volume_id"]: (v["patient_id"], v["kind"], v["operation"], document["scores"][name][v["volume_id"]])
                               for v in document["volumes"]}
        expected = scan.paired_auroc_difference(tuples("rsvt_run4"), tuples("resnet3d_192"), "removal", 20, 13)
        self.assertEqual(primary["difference"], expected["difference"])
        self.assertEqual(primary["reading"], test.reading(expected))
        self.assertEqual(report["test_volumes_opened"], len(document["volumes"]))
        # Thresholds come from each model's saved validation predictions, never from the test scans.
        saved = json.loads((self.parent / RUNS[test.RUN4] / "place_training" / places.PREDICTIONS).read_text(encoding="utf-8"))
        authentic = [r["tamper_probability"] for r in saved if r["kind"] == "authentic"]
        for target in (.05, .10):
            point = report["models"]["rsvt_run4"]["operating_points"][f"fpr_{target:g}"]
            self.assertEqual(point["threshold"], trainer._threshold(authentic, target))
            self.assertEqual(point["validation_authentic_scans"], len(authentic))
        crop = json.loads((self.parent / RUNS[test.CROP_RUN] / "hard_negative_check/hard_negative_check_volumes.json")
                          .read_text(encoding="utf-8"))["records"]
        self.assertEqual(report["models"]["crop_network_alone"]["operating_points"]["fpr_0.05"]["threshold"],
                         trainer._threshold([r["largest_crop_logit_after"] for r in crop if r["kind"] == "authentic"], .05))
        self.assertEqual(set(report["compute"]["seconds_per_scan"]), set(test.MODEL_ORDER))
        self.assertEqual(report["compute"]["seconds_per_scan"]["rsvt_run4"]["scans"], 1)  # one warm-up scan not counted
        gmac = report["compute"]["gmac_per_scan_median"]
        self.assertGreater(gmac["rsvt_run4"], gmac["crop_network_alone"])  # the scan plus the scan classifier
        self.assertIn("Primary endpoint, removal AUROC on the test patients: run 4", report["interpretation"])
        self.assertEqual(report["data"]["patients_scored"], len(TEST_PATIENTS))
        # The saved report is shown again as it is; without it, the same report comes from the saved scores alone.
        again, computed = test.saved_report(self.output / test.SCORES)
        self.assertFalse(computed)
        self.assertEqual(again, json.loads((self.output / test.REPORT).read_text(encoding="utf-8")))
        copy = self.root / "report_copy" / test.FOLDER
        shutil.copytree(self.output, copy)
        (copy / test.REPORT).unlink()
        rebuilt, computed = test.saved_report(copy / test.SCORES)
        self.assertTrue(computed)
        self.assertEqual(json.loads(json.dumps(rebuilt)), again)
        write_json(copy / test.REPORT, rebuilt)
        (copy / test.SCORES).write_text((copy / test.SCORES).read_text(encoding="utf-8") + " ", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "changed after their report"):
            test.saved_report(copy / test.SCORES)

    def test_wording(self):
        self.assertEqual(test.reading({"difference": .1, "ci95": [.02, .2]}), "higher")
        self.assertEqual(test.reading({"difference": .1, "ci95": [-.02, .2]}), "no clear difference")
        self.assertEqual(test.reading({"difference": .0, "ci95": [0., 0.]}), "no clear difference")
        self.assertEqual(test.reading({"difference": -.1, "ci95": [-.2, -.01]}), "lower")
        self.assertEqual(test.reading(None), "not computed")
        entry = lambda a, lo, hi: {"auroc": a, "ci95": [lo, hi]}
        models = {"rsvt_run4": {"removal": entry(.8, .7, .9), "insertion": entry(.75, .7, .8)},
                  "resnet3d_192": {"removal": entry(.62, .5, .7)}}
        comparisons = [{"name": n, "second": s, "difference": d, "ci95": ci, "reading": test.reading({"ci95": ci})}
                       for n, s, d, ci in (("primary", "resnet3d_192", .18, [.08, .27]),
                                           ("transformer_removal", "crop_network_alone", .02, [-.01, .05]),
                                           ("transformer_insertion", "crop_network_alone", .01, [-.02, .03]),
                                           ("insertion_dense", "vit3d_96", .15, [.07, .22]))]
        text = test.interpret(models, comparisons)
        self.assertIn("run 4 0.80 (0.70–0.90), resnet3d_192 0.62 (0.50–0.70); run 4 minus resnet3d_192 +0.18 "
                      "(95% interval +0.08 to +0.27): higher", text)
        self.assertIn("Removal +0.02 (95% interval -0.01 to +0.05): no clear difference", text)
        self.assertNotIn("equivalent", text)

    def test_notebook_acquires_on_cpu_scores_once_on_gpu_and_never_again(self):
        from rsvt.training.m3d_notebook import M3DNotebookSession
        project = self.root / "nb_project"
        parent = self.copy_project("nb_project")
        frozen = frozen_for(parent)
        settings = dict(frozen=frozen, specs=SPECS, settings=FAST)
        session = lambda run="test", **extra: M3DNotebookSession(
            project, f11.REPO, run=run, test_store_root=self.root / "nb_test_store", test_cache_root=self.root / "nb_test_local",
            code_commit="a" * 40, **self.common, **extra)
        # CPU runtime: the test data is acquired and verified, nothing is scored.
        cpu = session()
        with mock.patch.object(torch.cuda, "is_available", return_value=False), \
                mock.patch.object(test, "test_run", side_effect=AssertionError("scored on CPU")):
            self.assertIsNone(cpu.run_check(archive_sources=self.archives))
        self.assertTrue((cpu.root / "test_dataset_verification.json").exists())
        self.assertTrue((cpu.root / "test_data_plan.json").exists())
        receipt = cpu.verify_saved()
        self.assertIn("test_dataset_verification.json", receipt)
        overview = (cpu.root / "run_overview.md").read_text(encoding="utf-8")
        self.assertIn("Test store: verified in this session", overview)
        self.assertIn("Test scans scored in this session: 0.", overview)
        status = dict(cpu.show_test_status())
        self.assertIn("acquired and verified", status["Test store (separate from the training store)"])
        self.assertEqual(status["Scored"], "not yet")
        # GPU runtime (the CPU here stands in): the saved test store is reused and scored once.
        gpu = session()
        with mock.patch.object(store_mod, "stream_generator", side_effect=AssertionError("streamed again")):
            report = gpu.run_check(device="cpu", **settings)
        self.assertEqual(report["scored_in"], gpu.root.name)
        self.assertEqual(gpu.test_opened, report["data"]["scored_volumes"])
        records = gpu.verify_saved()
        for name in ("test/test_scores.json", "test/test_report.json", "test/validation_reproduction.json",
                     "test/attempt.json", "figures/test_run.png"):
            self.assertIn(name, records)
        self.assertEqual(json.loads((gpu.root / "notebook_receipt.json").read_text(encoding="utf-8"))["test_volumes_opened"],
                         report["data"]["scored_volumes"])
        self.assertIn(f"Test run (scored once, in run {gpu.root.name}): ", (gpu.root / "run_overview.md").read_text(encoding="utf-8"))
        # Any later session shows that result and never scores again.
        later = session()
        with mock.patch.object(test, "test_run", side_effect=AssertionError("scored twice")), \
                mock.patch.object(store_mod, "acquire_real_series", side_effect=AssertionError("downloaded")):
            shown = later.run_check(device="cpu", **settings)
        self.assertEqual(shown, report)
        self.assertEqual(later.test_opened, 0)
        later.verify_saved()
        self.assertIn("shown again here, not rescored", (later.root / "run_overview.md").read_text(encoding="utf-8"))
        training = session(run="train")
        self.assertIsNone(training.run_test())
        self.assertEqual(dict(training.show_test_status())["Scored"], f"once, in run {gpu.root.name}")


if __name__ == "__main__":
    unittest.main()
