"""F13: the post hoc comparison with the M3Dsynth paper's detectors (plan of 16 Dec 2026) on procedural CT.

It reuses F12's fixture: tiny frozen runs, a test store of publisher test patients and the frozen test's scores. The
authors' centres are written for the fixture's test sites. No medical image is read.
"""

import csv
import json
import shutil
import sys
from pathlib import Path
import unittest
from unittest import mock

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import test_f11_m3dsynth as f11
import test_f12_test_run as f12
from rsvt.data.m3dsynth_dataset import COARSE_SHAPE, AreaResampler, M3DStore
from rsvt.data.m3dsynth_store import sha256_path, write_json
from rsvt.experiments import m3d_authors_comparison as comparison
from rsvt.experiments import m3d_scan_check as scan
from rsvt.experiments import m3d_test_run as test
from rsvt.training import coarse_to_fine as trainer
from rsvt.training.checkpoint import save_checkpoint

TEST_RUN = "c2f_20261201T000000_000000Z"
SMALL = {"image_shape": (16, 64, 64), "resamples": 20, "batch": 4}
OFFSETS = {"real": 2, "cycle": -2, "pix2pix": 3}  # the slab centre lies a few slices from the site, as in the release


def write_centers(path, extra=()):
    """The authors' centres for the fixture's test sites: in-plane the slice centre, along z a few slices off."""
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["img_id", "mod", "center_test_z", "center_test_y", "center_test_x"])
        for img_id, _, (z, _, _) in f12.TEST_SITES:
            for mod in ("real", *f11.GENS):
                writer.writerow([img_id, mod, f"{z + OFFSETS[mod]}.0", "32.0", "32.0"])
        for row in extra:
            writer.writerow(row)
    return Path(path)


class TestAuthorsComparison(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        f12.TestRun.setUpClass.__func__(cls)  # F12's fixture, including the frozen test's scores
        cls.test_scores = {"run": TEST_RUN, "path": f"{test.FOLDER}/{test.SCORES}",
                           "sha256": sha256_path(cls.parent / TEST_RUN / test.FOLDER / test.SCORES)}
        cls.centers = write_centers(cls.fx.meta_dir / "centers.csv",
                                    extra=[["rem_7", "diffusion", "10.0", "32.0", "32.0"],   # generator not acquired
                                           ["rem_99", "real", "10.0", "32.0", "32.0"]])      # site not in the store
        cls.inputs = dict(frozen=cls.frozen, specs=f12.SPECS, test_scores=cls.test_scores,
                          centers_sha256=sha256_path(cls.centers), settings=SMALL)
        cls.cmp_output = cls.parent / "c2f_20261216T000000_000000Z" / comparison.FOLDER
        cls.cmp_report = comparison.comparison_run(cls.parent, M3DStore(cls.test_store.root, cls.root / "cmp_local"),
                                                   cls.centers, cls.cmp_output, device="cpu", code_commit="c" * 40,
                                                   **cls.inputs)
        cls.document = json.loads((cls.cmp_output / comparison.SCORES).read_text(encoding="utf-8"))

    @classmethod
    def tearDownClass(cls):
        f12.TestRun.tearDownClass.__func__(cls)

    def model(self):
        return comparison.load_crop_network(test.verify_frozen(self.parent, self.frozen, f12.SPECS), "cpu")

    def test_images_follow_the_authors_centres(self):
        images, left_out = comparison.test_images(self.test_store, comparison.read_centers(self.centers,
                                                                                        sha256_path(self.centers)))
        self.assertEqual(len(images), len(f12.TEST_SITES) * (1 + len(f11.GENS)))
        self.assertEqual(left_out, {"edited sample not in the test store": 1, "authentic site not in the test store": 1})
        by_id = {i["image_id"]: i for i in images}
        for img_id, patient, (z, _, _) in f12.TEST_SITES:
            real = by_id["real:" + img_id]
            self.assertEqual((real["kind"], real["volume_id"]), ("authentic", "real:" + real["series_key"]))
            self.assertEqual(real["patient_id"], patient)
            self.assertEqual(real["center_zyx"], [z + OFFSETS["real"], 32, 32])
            for generator in f11.GENS:
                edited = by_id[f"{generator}:{img_id}"]
                self.assertEqual((edited["kind"], edited["generator"], edited["volume_id"]),
                                 ("manipulated", generator, f"{generator}:{img_id}"))
                self.assertEqual(edited["series_key"], real["series_key"])  # the same site of the same scan
        # An ineligible edited sample (box rule) is counted and left out, not replaced.
        manifest = json.loads(json.dumps(self.test_store.manifest))
        next(v for v in manifest["volumes"] if v["volume_id"] == "cycle:rem_7")["eligible"] = False
        _, left_out = comparison.test_images(M3DStore(self.test_store.root, self.root / "x", manifest=manifest),
                                             comparison.read_centers(self.centers, sha256_path(self.centers)))
        self.assertEqual(left_out["edited sample ineligible (box rule)"], 1)
        with self.assertRaisesRegex(ValueError, "pinned commit"):
            comparison.read_centers(self.centers)  # the fixture's table is not the authors' copy

    def test_an_image_is_cut_around_its_centre_with_zero_beyond_the_scan(self):
        volume = next(v for v in self.test_store.manifest["volumes"] if v["kind"] == "authentic")
        key, (depth, height, width) = volume["series_key"], SMALL["image_shape"]
        real = self.test_store.lut(key)[np.asarray(self.test_store.real(key))]
        for z in (10, 17):  # the second image reaches 5 slices beyond the scan's last slice
            image, valid, _ = self.test_store.crop(volume, [z, 32, 32], SMALL["image_shape"])
            start, stop = z - depth // 2, z - depth // 2 + depth
            inside = min(stop, real.shape[0]) - start
            np.testing.assert_array_equal(image[:inside], real[start:min(stop, real.shape[0]), :height, :width])
            np.testing.assert_array_equal(image[inside:], 0)
            self.assertTrue(valid[:inside].all() and not valid[inside:].any())

    def test_the_whole_scan_as_an_image_gives_the_frozen_test_score(self):
        """Scoring an image the size of the scan, centred on it, repeats the test's crop network alone."""
        model, saved = self.model(), json.loads((self.parent / TEST_RUN / test.FOLDER / test.SCORES)
                                                .read_text(encoding="utf-8"))["scores"][test.CROP_NAME]
        store, resampler = M3DStore(self.test_store.root, self.root / "whole_local"), AreaResampler(COARSE_SHAPE)
        for volume in [v for v in store.manifest["volumes"] if v["eligible"]][:4]:
            value, crops, empty = comparison.score_image(
                model, store, volume, [n // 2 for n in f11.SHAPE], f11.SHAPE, crop_mm=16., stride_fraction=.5, batch=4,
                device="cpu", resampler=resampler)
            self.assertAlmostEqual(value, saved[volume["volume_id"]], places=4)
            self.assertFalse(empty)
            self.assertGreater(crops, 0)
        # An image beyond the scan has no body: every crop is scored, and the image says so.
        value, crops, empty = comparison.score_image(model, store, volume, [-40, 32, 32], SMALL["image_shape"], crop_mm=16.,
                                                     stride_fraction=.5, batch=4, device="cpu", resampler=resampler)
        self.assertTrue(empty)
        self.assertEqual(crops, len(scan.lattice_starts(SMALL["image_shape"], (16, 32, 32))))

    def test_scores_are_saved_before_the_report_and_cover_every_image(self):
        document, report = self.document, self.cmp_report
        self.assertEqual(set(document["scores"]), {i["image_id"] for i in document["images"]})
        self.assertEqual(document["settings"]["image_shape"], list(SMALL["image_shape"]))
        self.assertEqual(document["frozen"], {k: {x: self.frozen[k][x] for x in ("run", "path", "sha256")}
                                              for k in ("run4_weights", "crop_weights")})
        self.assertEqual(document["test_scores"], self.test_scores)
        self.assertEqual(document["data"]["scored"], {"authentic": 4, "removal": 4, "insertion": 4})
        self.assertEqual(document["data"]["images_without_body_crop"], [])
        self.assertEqual(report["scores_sha256"], sha256_path(self.cmp_output / comparison.SCORES))
        self.assertEqual(report["test_images_opened"], 12)
        self.assertEqual(report["paper"]["same_generator"]["cycle"], {"accuracy": 96.0, "pd_at_1_percent": 99.4})
        self.assertEqual(document["code_commit"], "c" * 40)
        # One saved score, recomputed.
        image = next(i for i in document["images"] if i["kind"] == "manipulated")
        volume = next(v for v in self.test_store.manifest["volumes"] if v["volume_id"] == image["volume_id"])
        value, _, _ = comparison.score_image(self.model(), M3DStore(self.test_store.root, self.root / "again_local"),
                                             volume, image["center_zyx"], SMALL["image_shape"], crop_mm=16.,
                                             stride_fraction=.5, batch=4, device="cpu", resampler=AreaResampler(COARSE_SHAPE))
        self.assertAlmostEqual(document["scores"][image["image_id"]], value, places=5)

    def test_it_is_run_once_and_reported_from_the_saved_scores(self):
        self.assertEqual(comparison.find_scores(self.parent), [self.cmp_output / comparison.SCORES])
        with self.assertRaises(comparison.ScoresExist):
            comparison.comparison_run(self.parent, self.test_store, self.centers,
                                      self.parent / "c2f_20261217T000000_000000Z" / comparison.FOLDER, device="cpu",
                                      **self.inputs)
        self.assertFalse((self.parent / "c2f_20261217T000000_000000Z").exists())
        again, computed = comparison.saved_report(self.cmp_output / comparison.SCORES, self.parent)
        self.assertFalse(computed)
        self.assertEqual(again, json.loads((self.cmp_output / comparison.REPORT).read_text(encoding="utf-8")))
        copy = self.root / "cmp_copy" / "c2f_x" / comparison.FOLDER
        shutil.copytree(self.cmp_output, copy)
        (copy / comparison.REPORT).unlink()
        rebuilt, computed = comparison.saved_report(copy / comparison.SCORES, self.parent)
        self.assertTrue(computed)
        self.assertEqual(json.loads(json.dumps(rebuilt)), again)
        write_json(copy / comparison.REPORT, rebuilt)
        (copy / comparison.SCORES).write_text((copy / comparison.SCORES).read_text(encoding="utf-8") + " ",
                                              encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "changed after their report"):
            comparison.saved_report(copy / comparison.SCORES, self.parent)

    def test_inputs_are_checked_before_any_image_is_opened(self):
        parent = self.root / "inputs_project" / "outputs/rsvt_training"
        for run in (*f12.RUNS.values(), TEST_RUN):
            shutil.copytree(self.parent / run, parent / run)
        frozen = f12.frozen_for(parent)
        output = parent / "c2f_20261218T000000_000000Z" / comparison.FOLDER
        run = lambda store=self.test_store, **changes: comparison.comparison_run(
            parent, store, self.centers, output, device="cpu", **{**self.inputs, "frozen": frozen, **changes})
        with self.assertRaisesRegex(ValueError, "differ from those of the frozen test"):
            run(test_scores={**self.test_scores, "sha256": "0" * 64})
        with self.assertRaisesRegex(ValueError, "pinned commit"):
            run(centers_sha256="0" * 64)
        other = self.root / "other_test_store"
        other.mkdir()
        manifest = json.loads(json.dumps(self.test_store.manifest))
        manifest["created_utc"] = "another build"
        write_json(other / "manifest.json", manifest)
        with self.assertRaisesRegex(ValueError, "not the one the frozen test scored"):
            run(store=M3DStore(other, self.root / "other_local"))
        with self.assertRaisesRegex(ValueError, "even"):
            run(settings={**SMALL, "image_shape": (15, 64, 64)})
        self.assertFalse(output.exists())
        # Run 4 must hold the frozen crop network itself.
        record = test.verify_frozen(parent, frozen, f12.SPECS)
        state = torch.load(record["paths"]["crop_weights"], weights_only=True)
        state["fine"] = {k: v + 1 if v.is_floating_point() else v for k, v in state["fine"].items()}
        save_checkpoint(self.root / "other_crop.pt", state)
        with self.assertRaisesRegex(ValueError, "differs from the frozen crop network"):
            comparison.load_crop_network({**record, "paths": {**record["paths"],
                                                              "crop_weights": self.root / "other_crop.pt"}}, "cpu")

    def test_measures(self):
        settings = {**comparison.SETTINGS, "resamples": 50}
        negative = [-3.] * 98 + [1., 2.]
        positive = [.5, 1.5, 3., -1.]
        point = comparison.measure(positive, negative, settings)
        self.assertEqual(point["threshold_logit"], trainer._threshold(negative, .01))
        self.assertEqual(point["threshold_logit"], 1.)  # at most 1 of 100 authentic items above it
        self.assertEqual(point["authentic_flagged"], .01)
        self.assertEqual(point["pd_at_false_alarm"], .5)
        self.assertAlmostEqual(point["accuracy"], (3 / 4 + 98 / 100) / 2)  # balanced, at probability 0.5 (logit 0)
        self.assertAlmostEqual(point["auroc"], scan._auroc(positive, negative))
        self.assertIsNone(comparison.measure([], negative, settings))
        rows = ([(f"P{i}", "authentic", "", "", s) for i, s in enumerate(negative)]
                + [("P0", "manipulated", "cycle", "removal", .5), ("P1", "manipulated", "cycle", "insertion", 1.5),
                   ("P2", "manipulated", "pix2pix", "removal", 3.), ("P3", "manipulated", "pix2pix", "removal", -1.)])
        summary = comparison.summarize(rows, settings)
        self.assertEqual(set(summary), {"all:all", "all:removal", "all:insertion", "cycle:all", "cycle:removal",
                                        "cycle:insertion", "pix2pix:all", "pix2pix:removal"})
        whole = summary["all:all"]
        self.assertEqual((whole["edited"], whole["authentic"], whole["patients"]), (4, 100, 100))
        self.assertEqual({m: whole[m]["value"] for m in comparison.MEASURES},
                         {m: point[m] for m in comparison.MEASURES})
        low, high = whole["auroc"]["ci95"]
        self.assertLessEqual(low, high)
        self.assertEqual(summary["pix2pix:removal"]["edited"], 2)
        text = comparison.interpret(summary, summary)
        self.assertIn("Post hoc, descriptive.", text)
        self.assertIn(f"balanced accuracy of {100 * point['accuracy']:.1f}%", text)
        self.assertIn("set on the authentic test images", text)

    def test_localization_and_mask_clipping(self):
        starts = np.array([[0, 0, 0], [0, 2, 2], [2, 2, 2]])
        mask = np.ones((2, 2, 2), bool)
        volume = {"center_zyx": [2, 2, 2], "mask_bbox": [[2]*3, [4]*3],
                  "mask_voxels": 8, "box_start_zyx": [2]*3}
        loc = comparison.localize_edit(starts, [0, 1, 2], (2, 2, 2), np.zeros(3, int),
                                       (3, 4, 4), [2, 1, 1], volume, mask)
        self.assertFalse(loc["hit_1"])
        self.assertTrue(loc["hit_5"])
        self.assertAlmostEqual(loc["chance_1"], 1/3)
        self.assertEqual(loc["chance_16"], 1)
        self.assertAlmostEqual(loc["distance_mm"], 1.5 * np.sqrt(6))
        self.assertFalse(loc["full_mask_inside"])
        self.assertEqual(loc["mask_fraction_16"], .5)

    def test_exact_control_and_diagnostics(self):
        doc, report = self.document, self.cmp_report
        item = next(i for i in doc["images"] if i["kind"] == "manipulated")
        detail = doc["details"][item["image_id"]]
        real = next(v for v in self.test_store.manifest["volumes"] if v["volume_id"] == "real:" + item["series_key"])
        value, _, _ = comparison.score_image(self.model(), self.test_store, real, item["center_zyx"],
                                             SMALL["image_shape"], crop_mm=16., stride_fraction=.5, batch=4,
                                             device="cpu", resampler=AreaResampler(COARSE_SHAPE))
        self.assertAlmostEqual(detail["authentic_logit"], value)
        self.assertEqual(detail["top_crops"][0]["logit"], doc["scores"][item["image_id"]])
        self.assertEqual(report["coverage"]["edited"], 8)
        self.assertEqual(report["matched"]["all:all"]["pairs"], 8)
        self.assertEqual(report["localization"]["all:all"]["hit_5"]["valid_draws"], SMALL["resamples"])
        self.assertEqual(sum(r["edited"] for r in report["padding"].values()), 8)
        self.assertGreater(report["data"]["additional_authentic_windows"], 0)
        tied = json.loads(json.dumps(doc))
        for name, record in tied["details"].items():
            if "authentic_logit" in record:
                record["authentic_logit"] = tied["scores"][name]
        matched = comparison.stats.diagnostics(tied)["matched"]["all:all"]
        self.assertEqual(matched["concordance"]["ci95"], [.5, .5])
        self.assertEqual(matched["median_logit_difference"]["value"], 0.)

    def test_low_fpr_ties_and_paired_patient_weights(self):
        point = comparison.measure([1, 1], [1]*100, comparison.SETTINGS)
        self.assertAlmostEqual(point["partial_auc_0_10"], .005)
        self.assertEqual(point["pd_at_10"], 0)
        self.assertAlmostEqual(comparison.measure([2], [1], comparison.SETTINGS)["partial_auc_0_10"], .1)
        point = comparison.measure([94, 95, 99], list(range(100)), comparison.SETTINGS)
        self.assertEqual([x["false_positives"] for x in point["operating_points"].values()], [1, 5, 10])
        self.assertAlmostEqual(point["pd_at_5"], 2/3)
        rows = [("a", "authentic", "", "", 0, "real"),
                ("a", "manipulated", "cycle", "removal", 1, "a1"),
                ("a", "manipulated", "cycle", "removal", 1, "a2"),
                ("b", "manipulated", "cycle", "removal", -1, "b1")]
        tables = comparison.stats.compare(rows, rows, {**comparison.SETTINGS, **SMALL})
        self.assertAlmostEqual(tables["images"]["all:all"]["auroc"]["value"], 2/3)
        self.assertEqual(tables["centered_minus_whole"]["all:all"]["auroc"]["ci95"], [0., 0.])
        balanced = comparison.stats.compare(rows, rows, {**comparison.SETTINGS, **SMALL}, balanced=True)
        self.assertAlmostEqual(balanced["images"]["all:all"]["auroc"]["value"], .5)
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            comparison.measure([float("nan")], [1], comparison.SETTINGS)

    def test_interruption_resumes_verified_windows_only(self):
        parent = self.root / "resume_cmp"
        for run in (*f12.RUNS.values(), TEST_RUN):
            shutil.copytree(self.parent / run, parent / run)
        settings = dict(self.inputs, frozen=f12.frozen_for(parent), settings={**SMALL, "checkpoint_every": 4})

        def run(name, commit="d" * 40, progress=None):
            return comparison.comparison_run(parent, self.test_store, self.centers,
                                             parent / ("c2f_" + name) / comparison.FOLDER,
                                             device="cpu", code_commit=commit, progress=progress, **settings)

        def stop(event):
            if event.get("verified") == 4:
                raise InterruptedError()

        with self.assertRaises(InterruptedError):
            run("first", progress=stop)
        self.assertFalse(comparison.find_scores(parent))
        with self.assertRaisesRegex(ValueError, "inputs changed"):
            run("wrong", "e" * 40)
        path = next(parent.glob("c2f_*/authors_comparison/checkpoints/*.json"))
        raw = path.read_bytes()
        path.write_text("{}", encoding="utf8")
        with self.assertRaisesRegex(ValueError, "checksum"):
            run("corrupt")
        path.write_bytes(raw)
        with mock.patch.object(comparison, "score_image", wraps=comparison.score_image) as score:
            report = run("resume")
        self.assertEqual(report["compute"]["restored_windows"], 4)
        self.assertEqual(score.call_count, report["data"]["unique_windows"] - 4)
        self.assertEqual(report["images"], self.cmp_report["images"])
        self.assertEqual(report["matched"], self.cmp_report["matched"])
        self.assertEqual(sha256_path(parent / TEST_RUN / test.FOLDER / test.SCORES), self.test_scores["sha256"])

    def test_duplicate_ids_block_inference(self):
        centers = comparison.read_centers(self.centers, sha256_path(self.centers))
        images, excluded = comparison.test_images(self.test_store, centers + centers[:1])
        frozen = json.loads((self.parent / TEST_RUN / test.FOLDER / test.SCORES).read_text(encoding="utf8"))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            comparison.verify_cohort(images, excluded, centers + centers[:1], {}, frozen)

    @unittest.skipUnless((f11.REPO / ".git").exists(), "needs a Git checkout")
    def test_comparison_archives_only_tracked_source(self):
        import subprocess
        from zipfile import ZipFile
        from rsvt.training.m3d_notebook import M3DNotebookSession
        head = subprocess.check_output(["git", "-C", str(f11.REPO), "rev-parse", "HEAD"], text=True).strip()
        folder = self.root / "source_snapshot"
        folder.mkdir()
        session = mock.Mock(code_root=f11.REPO, code_commit=head, root=folder, artifacts={})
        M3DNotebookSession._archive_comparison_source(session)
        with ZipFile(folder / "comparison_source.zip") as bundle:
            self.assertEqual(bundle.read("notebooks/01_RSVT_TRAINING.ipynb"),
                             (folder / "01_RSVT_TRAINING.ipynb").read_bytes())
            self.assertFalse(any(path.startswith(("data/", "outputs/", "private/")) for path in bundle.namelist()))

    def test_notebook_scores_once_on_gpu_and_never_again(self):
        from rsvt.training.m3d_notebook import M3DNotebookSession
        project = self.root / "nb_cmp_project"
        parent = project / "outputs/rsvt_training"
        for run in (*f12.RUNS.values(), TEST_RUN):
            shutil.copytree(self.parent / run, parent / run)
        settings = dict(self.inputs, frozen=f12.frozen_for(parent))
        session = lambda run="authors_comparison": M3DNotebookSession(
            project, f11.REPO, run=run, test_store_root=self.test_store.root, test_cache_root=self.root / "nb_cmp_local",
            code_commit="b" * 40, **self.common)
        cpu = session()
        with mock.patch.object(torch.cuda, "is_available", return_value=False), \
                mock.patch.object(comparison, "comparison_run", side_effect=AssertionError("scored on CPU")):
            self.assertIsNone(cpu.run_check())
        self.assertEqual(dict(cpu.show_test_status())["Comparison with the M3Dsynth paper (post hoc)"], "not yet")
        gpu = session()  # the CPU stands in for the GPU
        report = gpu.run_check(device="cpu", **settings)
        self.assertEqual(report["scored_in"], gpu.root.name)
        self.assertEqual(gpu.test_opened, report["data"]["unique_windows"])
        records = gpu.verify_saved()
        for name in ("comparison_scores.json", "comparison_report.json", "attempt.json"):
            self.assertIn(f"{comparison.FOLDER}/{name}", records)
        self.assertIn(f"Comparison with the M3Dsynth paper (post hoc, scored once, in run {gpu.root.name}): Post hoc",
                      (gpu.root / "run_overview.md").read_text(encoding="utf-8"))
        later = session()
        with mock.patch.object(comparison, "comparison_run", side_effect=AssertionError("scored twice")):
            shown = later.run_check(device="cpu", **settings)
        self.assertEqual(shown, report)
        self.assertEqual(later.test_opened, 0)
        self.assertIn("Matched windows and localization", (gpu.root / "run_overview.md").read_text(encoding="utf8"))
        later.verify_saved()
        self.assertIn("shown again here, not rescored", (later.root / "run_overview.md").read_text(encoding="utf-8"))
        status = dict(session(run="train").show_test_status())
        self.assertEqual(status["Comparison with the M3Dsynth paper (post hoc)"], f"scored once, in run {gpu.root.name}")
        self.assertIsNone(session(run="train").run_authors_comparison())


if __name__ == "__main__":
    unittest.main()
