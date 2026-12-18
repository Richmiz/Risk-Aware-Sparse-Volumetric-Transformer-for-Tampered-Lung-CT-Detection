"""Readable Colab session for M3Dsynth acquisition, diagnostics and coarse-to-fine RSVT.

Medical images stay on Colab/Drive. Every artifact is written to project Drive
and read back against a checksum before it is reported as saved.
"""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
import errno
from html import escape
from io import BytesIO
import json
import os
from pathlib import Path
import platform
import shutil
import sys

import numpy as np
import torch

from rsvt.data import m3dsynth_store as store_mod
from rsvt.data.m3dsynth_dataset import M3DStore, coarse_builder, crop_shape_for
from rsvt.data.m3dsynth_store import sha256_path, write_json
from rsvt.models.coarse_to_fine import CoarseToFineRSVT, compute_estimate
from rsvt.training import coarse_to_fine as trainer
from rsvt.training.notebook import table_html, write_profile

STORE_RELATIVE = "datasets/m3dsynth_store"
# The publisher's test patients live in a store of their own, built only by RUN = "test" (1 Dec 2026).
TEST_STORE_RELATIVE = "datasets/m3dsynth_test_store"
RUNS_RELATIVE = "outputs/rsvt_training"
METADATA_RELATIVE = "data/raw/m3dsynth/metadata"
UID_MAP_RELATIVE = "reports/supplementary/data_label_audit_20261111/metadata_review_v2/m3dsynth_source_groups.csv"
# What a GPU runtime does: train the model, run one of the checks (no training), the frozen test run, or the post hoc
# comparison with the M3Dsynth paper's detectors (16 Dec 2026).
FOLLOWUPS = ("seed_repeats", "trace_controls", "published_detector")
RUNS = ("train", "crop_check", "pretrain_check", "scan_check", "hard_negative_check", "place_training", "baselines",
        "test", "authors_comparison", *FOLLOWUPS)


class M3DNotebookSession:
    def __init__(self, project, code_root, *, epochs=30, learning_rate=2e-4, patience=8, seed=13,
                 patients_train=200, patients_validation=100, generators=("cycle", "pix2pix", "diffusion"),
                 resume_session="", configuration=None, store_root=None, cache_root=None, work_root=None,
                 lidc_root=None, metadata_dir=None, enforce_drive=True, display_enabled=True, code_commit=None, run="train",
                 recheck_dataset=True, fine_init="", scan_model="auto", crop_weights="auto", baselines=None,
                 test_store_root=None, test_cache_root=None):
        if run not in RUNS:
            raise ValueError("RUN must be one of: " + ", ".join(f'"{r}"' for r in RUNS))
        self.run, self.code_commit = run, code_commit
        if run in FOLLOWUPS and resume_session:
            raise ValueError("Follow-ups automatically resume in their own folders. Leave RESUME_SESSION on auto.")
        self.followup_report = None
        self.test_opened, self.test_report = 0, None
        # RUN = "authors_comparison": the post hoc comparison report this session produced or showed.
        self.comparison_report = None
        # RUN = "scan_check" / "hard_negative_check" / "place_training": the training run whose selected model is
        # used ("auto" = the newest that saved one). "place_training" also takes the crop network of a hard-negative
        # check of that run ("auto" = the newest).
        self.scan_model, self.crop_weights = scan_model, crop_weights
        # RUN = "baselines": which dense baselines to train (None = all of m3d_baselines.MODELS; an empty list trains
        # none and compares the finished ones again).
        self.baselines = tuple(baselines) if baselines is not None else None
        # False: skip the full read-back of a saved store that an earlier run already read back in full.
        self.recheck_dataset = recheck_dataset
        self.project, self.code_root = Path(project).resolve(), Path(code_root).resolve()
        if enforce_drive and (platform.system() != "Linux"
                              or not self.project.is_relative_to(Path("/content/drive/MyDrive").resolve())):
            raise RuntimeError("Use the Colab kernel and mount project Drive; medical images stay there.")
        if not self.project.is_dir():
            raise FileNotFoundError("Project Drive is not mounted")
        self.display_enabled, self.fixture_mode = display_enabled, not enforce_drive
        config = deepcopy(configuration) if configuration is not None else trainer.load_c2f_config(
            self.code_root / "configs/training/rsvt_m3dsynth_c2f.toml")
        config["training"].update(epochs=epochs, learning_rate=learning_rate, patience=patience, seed=seed)
        config["acquisition"].update(patients_train=patients_train, patients_validation=patients_validation, seed=seed)
        config["data"]["generators"] = list(generators)
        self.config = trainer.validate_config(config)
        self.store_root = Path(store_root) if store_root else self.project / STORE_RELATIVE
        # One local folder: acquisition's uncompressed real series are reused by training.
        self.cache_root = Path(cache_root) if cache_root else Path("/content/m3dsynth_local")
        self.work_root = Path(work_root) if work_root else self.cache_root
        self.metadata_dir = Path(metadata_dir) if metadata_dir else self.code_root / METADATA_RELATIVE
        self.lidc_root = Path(lidc_root) if lidc_root else None
        self.test_store_root = Path(test_store_root) if test_store_root else self.project / TEST_STORE_RELATIVE
        self.test_cache_root = Path(test_cache_root) if test_cache_root else Path("/content/m3dsynth_test_local")
        parent = self.project / RUNS_RELATIVE
        self.root = (Path(resume_session).resolve() if resume_session else
                     parent / ("c2f_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")))
        if not self.root.is_relative_to(parent) or self.root == parent:
            raise ValueError("Keep sessions inside project Drive outputs/rsvt_training")
        # Training only: which pretraining check's crop weights the run starts from (None = random weights).
        self.fine_init_note = ""
        self.fine_init = self._find_fine_init(fine_init, parent, resume_session) if run == "train" else None
        if self.fine_init:
            self.config["training"]["fine_init_sha256"] = self.fine_init["sha256"]
            self.config = trainer.validate_config(self.config)
        binding = {"config_sha256": store_mod.digest_json(self.config),
                   "implementation_sha256": trainer.implementation_fingerprint()}
        if resume_session:
            stored = json.loads((self.root / "notebook_session.json").read_text(encoding="utf-8"))
            if stored["binding"] != binding:
                raise ValueError("Resuming needs the same settings and code as the run being resumed. Restore the "
                                 "settings, or set RESUME_SESSION = \"\" to start a new run.")
        else:
            self.root.mkdir(parents=True, exist_ok=False)
        self.training_dir, self.assets = self.root / "training", self.root / "figures"
        self.assets.mkdir(exist_ok=True)
        write_profile(self.root / "training_config.toml", self.config)
        self.artifacts, self._handles, self._history = {}, {}, []
        self._save_json("notebook_session.json", {"binding": binding, "store": str(self.store_root),
                                                  "code_commit": code_commit, "run": run, "fine_init": self.fine_init,
                                                  "created_utc": datetime.now(timezone.utc).isoformat(),
                                                  "test_status": "frozen_test_run" if run == "test" else
                                                  "post_hoc_" + run if run in FOLLOWUPS else
                                                  "post_hoc_authors_comparison" if run == "authors_comparison" else
                                                  "not_acquired_reserved_for_final_evaluation"})
        if metadata_dir is None:
            # A GitHub checkout has no author tables: fetch them at the pinned commit (checksum-verified).
            self.metadata_report = store_mod.fetch_metadata(self.metadata_dir)
        # Without the audited UID map (kept out of the public repository) each series is found on
        # TCIA by patient and series number and its headers are checked after download.
        uid_map = self.code_root / UID_MAP_RELATIVE
        self.meta = store_mod.load_metadata(self.metadata_dir, uid_map if uid_map.exists() and not metadata_dir else None)
        acquisition = self.config["acquisition"]
        self.selection = store_mod.select_subset(
            self.meta, patients_per_split={"train": acquisition["patients_train"],
                                           "validation": acquisition["patients_validation"],
                                           "test": acquisition["patients_test"]},
            generators=self.config["data"]["generators"], seed=acquisition["seed"])
        # RUN = "test": every publisher test patient and no other, with the same generators, seed and box rule.
        self.test_selection = store_mod.select_subset(
            self.meta, patients_per_split={"train": 0, "validation": 0, "test": None},
            generators=self.config["data"]["generators"], seed=acquisition["seed"]) if run == "test" else None

    # ------------------------------------------------------------------ helpers
    def _data(self, test):
        """Store folder, local folder, selection and record-name prefix of the training store or the test store."""
        if test:
            return self.test_store_root, self.test_cache_root, self.test_selection, "test_"
        return self.store_root, self.work_root, self.selection, ""

    def _find_fine_init(self, setting, parent, resume_session):
        """The crop pretraining check a training run starts its crop network from, or None for random weights.

        A resumed run keeps what it started with. "auto" takes the newest check that passed
        (the transfer matched and the scan score responded for both operations); a named run
        folder must hold a passed check. The weights must match their own receipt.
        """
        from rsvt.experiments import m3d_pretrain_check as pretrain
        if resume_session:
            stored = json.loads((self.root / "notebook_session.json").read_text(encoding="utf-8"))
            return stored.get("fine_init")
        if not setting:
            return None
        if setting == "auto":
            candidates = sorted(parent.glob("c2f_*/pretrain_check/pretrain_check.json"), reverse=True)
        else:
            folder = Path(setting)
            candidates = [(folder / "pretrain_check" if (folder / "pretrain_check").is_dir() else folder) / "pretrain_check.json"]
        for path in candidates:
            try:
                result = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                result = {}
            if not pretrain.passed(result):
                if setting != "auto":
                    raise ValueError(f"FINE_INIT names {path.parent}, which holds no passed crop pretraining check. "
                                     'Set FINE_INIT = "auto" or "" (random start).')
                continue
            weights = path.parent / pretrain.WEIGHTS
            receipt = json.loads(weights.with_name(weights.name + ".json").read_text(encoding="utf-8"))
            digest = sha256_path(weights)
            if digest != receipt["sha256"]:
                raise OSError("Pretrained crop weights differ from their receipt: " + str(weights))
            return {"folder": str(path.parent), "run": path.parent.parent.name, "sha256": digest}
        self.fine_init_note = "no passed crop pretraining check was found in Drive"
        return None

    def _html(self, text):
        if self.display_enabled:
            from IPython.display import HTML, display
            display(HTML(text))

    def _save_json(self, name, value):
        write_json(self.root / name, value)
        self.artifacts[name] = {"sha256": sha256_path(self.root / name)}

    def _figure(self, figure, name):
        buffer = BytesIO()
        figure.savefig(buffer, format="png", dpi=130, bbox_inches="tight")
        data = buffer.getvalue()
        path = self.assets / name
        path.write_bytes(data)
        if path.read_bytes() != data:
            raise OSError("Drive figure readback failed: " + name)
        if self.display_enabled:
            from IPython.display import Image, display
            display(Image(data=data))
        return path

    def _progress_printer(self, prefix):
        def report(event):
            message = prefix + " " + json.dumps(event, default=str)
            if self.display_enabled and "status" in self._handles:
                from IPython.display import HTML
                self._handles["status"].update(HTML("<p><b>" + escape(message[:500]) + "</b></p>"))
            elif self.display_enabled:
                print(message, flush=True)
        return report

    # ------------------------------------------------------------------ runtime and data
    def show_runtime(self):
        available = torch.cuda.is_available()
        info = {"Python": platform.python_version(), "PyTorch": torch.__version__, "CUDA build": str(torch.version.cuda),
                "GPU detected": available, "GPU name": torch.cuda.get_device_name(0) if available else "No GPU detected",
                "Python executable": sys.executable, "Session folder in Drive": str(self.root),
                "Dataset store in Drive": str(self.store_root)}
        self._html(table_html(["Runtime check", "Value"], info.items()))
        self._save_json("runtime.json", info)
        return info

    def plan_data(self):
        estimate = store_mod.storage_estimate(self.selection)
        counts = self.selection["counts"]
        rows = [("Patients (train / validation / test)", " / ".join(str(counts["patients"].get(s, 0))
                                                                     for s in ("train", "validation", "test"))),
                ("LIDC-IDRI real series to download", estimate["real_series"]),
                ("Manipulated samples to keep", estimate["manipulated_samples"]),
                ("Generators", ", ".join(self.selection["generators"])),
                ("Estimated LIDC download", f"{estimate['estimated_lidc_download_gb']} GB (public TCIA API)"),
                ("Archive stream per generator", ", ".join(f"{g}: {s} GB" for g, s in estimate["archive_stream_gb"].items())),
                ("Estimated Drive storage", f"{estimate['estimated_drive_gb']} GB in {STORE_RELATIVE}"),
                ("Note", estimate["note"])]
        status = self.store_status()
        rows.append(("Dataset store now", "complete for this selection" if status["complete"] else status["reason"]))
        if not status["complete"]:
            space = self.check_storage(stop=False)
            rows += [(f"Free space: {name}", f"about {info['needed_gb']} GB needed; Colab does not show your Drive quota here, "
                      "so check it yourself" if info.get("quota_reported") is False else
                      f"{info['free_gb']} GB free, about {info['needed_gb']} GB needed")
                     for name, info in space["locations"].items()]
        self._html("<h3>M3Dsynth data plan</h3>" + table_html(["Item", "Value"], rows))
        self._save_json("data_plan.json", {"selection_counts": counts, "estimate": estimate, "store_status": status,
                                           "metadata_sha256": self.meta["sha256"]})
        return estimate

    def store_status(self, test=False):
        """Does the verified store cover the current selection? Reads the manifest only (no images)."""
        store_root, _, selection, _ = self._data(test)
        path = store_root / "manifest.json"
        if not path.exists():
            return {"exists": False, "complete": False, "reason": "no test store yet" if test else "no dataset store yet",
                    "missing_series": []}
        manifest = json.loads(path.read_text(encoding="utf-8"))
        stored = manifest.get("selection", {})
        same = all(stored.get(key) == selection[key] for key in ("counts", "generators", "seed"))
        rule_matches = manifest.get("box_rules") == [self.box_rule()]
        # Samples absent from an author archive stay excluded for good; only missing LIDC series are worth fetching again.
        missing = sorted(e["series_key"] for e in manifest.get("excluded", []) if "volume_id" not in e)
        reason = ("the selection changed (patients, generators or seed)" if not same else
                  "the edit boxes were made under an earlier rule, so the archives must be streamed again"
                  if not rule_matches else
                  f"{len(missing)} LIDC series not acquired yet" if missing else "complete")
        return {"exists": True, "complete": same and rule_matches and not missing, "reason": reason, "missing_series": missing}

    def box_rule(self):
        acquisition = self.config["acquisition"]
        return store_mod.box_rule(acquisition["half_box_mm"], acquisition.get("cube_half_mm", 0.))

    def check_storage(self, *, stop=True, margin_gb=2., test=False):
        """Compare free Drive and runtime-disk space with what the download still needs."""
        store_root, work_root, selection, prefix = self._data(test)
        estimate = store_mod.storage_estimate(selection)
        # Only what is still missing: LIDC scans without a file and samples without a box under the current folder.
        def missing(folder, names):
            return sum(not (store_root / folder / (name + ".npz")).exists() for name in names)
        scans = missing("real", [s["series_key"] for s in selection["series"]])
        boxes = sum(missing(f"{store_mod.BOX_FOLDER}/{g}", [s["img_id"] for s in selection["samples"] if s["variant"] == g])
                    for g in selection["generators"])
        left = store_mod.storage_estimate({**selection, "series": [None] * scans, "samples": [None] * boxes})
        needs = {"Google Drive": (self.project, left["estimated_drive_gb"] * 1.0737 + margin_gb),
                 # uncompressed series (~80 MB each) stay on the runtime disk while the archives stream
                 "runtime disk": (work_root, estimate["real_series"] * .08 + margin_gb)}
        locations, problems = {}, []
        for name, (path, needed) in needs.items():
            probe = Path(path)
            while not probe.exists() and probe != probe.parent:
                probe = probe.parent
            usage = shutil.disk_usage(probe)
            locations[name] = {"free_gb": round(usage.free / 1e9, 1), "total_gb": round(usage.total / 1e9, 1),
                               "needed_gb": round(needed, 1)}
            if usage.total and usage.free < needed * 1e9:  # a size of 0 means the mount does not report space
                problems.append(f"{name}: {usage.free / 1e9:.1f} GB free, about {needed:.1f} GB needed")
        # A mount that repeats the runtime disk's size is not showing the Drive quota.
        reported = locations["Google Drive"]["total_gb"] != locations["runtime disk"]["total_gb"]
        locations["Google Drive"]["quota_reported"] = reported
        report = {"locations": locations, "problems": problems}
        self._save_json(prefix + "storage_check.json", report)
        if stop and problems:
            raise RuntimeError("Not enough space, so nothing was downloaded. " + "; ".join(problems)
                               + (". Free space in Google Drive." if test else
                                  ". Free space in Google Drive or lower PATIENTS_TRAIN / PATIENTS_VALIDATION."))
        return report

    def prepare_data(self, *, download="auto", generators=None, tcia_base=store_mod.TCIA_BASE,
                     archive_sources=None, extracted_root=None, test=False):
        """Acquire (resumably) and verify the store (`test=True`: the separate test store, with the same code and rules).

        `download="auto"` downloads only when the store does not yet cover the selection;
        otherwise the saved store is read back against its checksums.
        """
        store_root, work_root, selection, prefix = self._data(test)
        name = "Test store" if test else "Dataset store"
        manifest_path = store_root / "manifest.json"
        if download == "auto":
            status = self.store_status(test)
            download = not status["complete"]
            self._html(f"<p><b>{name}:</b> {escape(status['reason'])}"
                       f"{' — downloading what is missing.' if download else ' — verifying the saved files.'}</p>")
        if not download:
            if manifest_path.exists():
                earlier = None if self.recheck_dataset else self._earlier_full_check(test)
                if earlier:
                    return self._reuse_dataset_check(earlier, test)
                self._html(f"<p><b>Existing verified {'test ' if test else ''}store found.</b> Reading it back against its "
                           f"checksums{'' if self.recheck_dataset else ' (no earlier run read this store back in full)'}.</p>")
                return self.verify_dataset(test)
            self._html("<p><b>No M3Dsynth store yet.</b> Nothing was downloaded.</p>")
            return None
        self.check_storage(test=test)
        if self.display_enabled:
            from IPython.display import HTML, display
            self._handles["status"] = display(HTML(f"<p>Preparing the M3Dsynth {'test ' if test else ''}store…</p>"),
                                              display_id=True)
        report = self._progress_printer("[test data]" if test else "[data]")
        build = coarse_builder()
        real_meta, failures = {}, []
        for i, item in enumerate(selection["series"], 1):
            try:
                real_meta[item["series_key"]] = store_mod.acquire_real_series(
                    item, store_root, work_root, lidc_root=self.lidc_root, base=tcia_base, coarse_builder=build)
            except Exception as exc:  # one bad series must not abort the rest; it is reported and excluded
                self._stop_if_drive_lost(exc, f"after {i - 1} of {len(selection['series'])} LIDC scans")
                failures.append({"series_key": item["series_key"], "reason": str(exc)})
            report({"stage": "real_series", "done": i, "of": len(selection["series"]), "failed": len(failures)})
        write_json(store_root / "real_acquisition_failures.json", failures)
        if len(failures) > .05 * len(selection["series"]):  # the archives take hours and depend on these scans
            reasons = Counter(f["reason"][:120] for f in failures).most_common(3)
            raise RuntimeError(f"{len(failures)} of {len(selection['series'])} LIDC scans failed, so the archives were "
                               "not streamed. Most common reasons: " + "; ".join(f"{n}x {text}" for text, n in reasons))
        available = [s for s in selection["samples"] if s["series_key"] in real_meta]
        streams = {}
        for generator in generators or selection["generators"]:
            source = (archive_sources or {}).get(generator)
            try:
                streams[generator] = store_mod.stream_generator(
                    generator, available, real_meta, store_root, work_root, source=source,
                    extracted_root=extracted_root, half_mm=self.config["acquisition"]["half_box_mm"],
                    cube_half_mm=self.config["acquisition"].get("cube_half_mm", 0.), progress=report)
            except OSError as exc:
                self._stop_if_drive_lost(exc, f"while streaming {generator}")
                raise
        manifest = store_mod.build_manifest(store_root, selection, self.meta)
        self._save_json(prefix + "acquisition_report.json", {"real_series_ok": len(real_meta),
                                                             "real_series_failed": failures, "streams": streams,
                                                             "manifest_counts": manifest["counts"]})
        return self.verify_dataset(test)

    def _stop_if_drive_lost(self, exc, when):
        """A dead Drive mount fails every later read too; stop now instead of blaming the data."""
        if not isinstance(exc, OSError):
            return
        lost = exc.errno in (errno.ENOTCONN, errno.ESTALE, errno.ENODEV)
        if not lost:
            try:
                os.stat(self.project)
            except OSError:
                lost = True
        if lost:
            raise RuntimeError(f"Google Drive disconnected {when}. Nothing is wrong with the data and finished samples are kept. "
                               "Use Runtime > Disconnect and delete runtime, reconnect, and Run all.") from exc

    def verify_dataset(self, test=False):
        store_root, _, _, prefix = self._data(test)
        manifest = json.loads((store_root / "manifest.json").read_text(encoding="utf-8"))
        check = store_mod.verify_store(store_root, manifest)
        self._save_json(prefix + "dataset_verification.json", {
            "manifest_sha256": sha256_path(store_root / "manifest.json"), "store_root": str(store_root),
            "full_readback": True, **check, "counts": manifest["counts"]})
        if not check["ok"]:
            raise OSError("Store readback failed for: " + ", ".join(check["failures"][:10]))
        return manifest

    def _earlier_full_check(self, test=False):
        """The latest other run that read this same store back in full without failures, or None.

        Same store folder and the same manifest checksum; records that themselves skipped the
        read-back never count, so every skip points at a real full read-back.
        """
        store_root, _, _, prefix = self._data(test)
        digest = sha256_path(store_root / "manifest.json")
        for path in sorted(self.root.parent.glob(f"c2f_*/{prefix}dataset_verification.json"), reverse=True):
            if path.parent == self.root:
                continue
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
                store = record.get("store_root") or json.loads(
                    (path.parent / "notebook_session.json").read_text(encoding="utf-8")).get("store")
            except (OSError, ValueError):
                continue
            if (store == str(store_root) and record.get("manifest_sha256") == digest
                    and record.get("full_readback", True) and record.get("ok") is True
                    and not record.get("failures") and record.get("files_checked")):
                return {"run": path.parent.name, "record_sha256": sha256_path(path), "files_checked": record["files_checked"]}
        return None

    def _reuse_dataset_check(self, earlier, test=False):
        """RECHECK_DATASET = False: rely on the earlier full read-back and on the per-file checks at load time."""
        store_root, _, _, prefix = self._data(test)
        manifest_path = store_root / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self._html(f"<p><b>Existing verified {'test ' if test else ''}store found.</b> Not reading it all back again "
                   f"(RECHECK_DATASET = False): run {escape(earlier['run'])} read all {earlier['files_checked']} files "
                   "back against this same manifest. Every file this run opens is still checked against its checksum "
                   "when it is loaded.</p>")
        self._save_json(prefix + "dataset_verification.json", {
            "manifest_sha256": sha256_path(manifest_path), "store_root": str(store_root), "full_readback": False,
            "files_checked": 0, "reused_full_readback": earlier,
            "per_file_check": "each file this run opens is compared with its manifest checksum when it is loaded",
            "counts": manifest["counts"]})
        return manifest

    def has_store(self):
        present = (self.store_root / "manifest.json").exists()
        if not present:
            self._html("<p><b>No prepared M3Dsynth store yet.</b> Section 7 prepares it. "
                       "Nothing is trained or shown on missing data.</p>")
        return present

    def _store(self):
        return M3DStore(self.store_root, self.cache_root)

    def show_dataset(self):
        store = self._store()
        rows = []
        for split in ("train", "validation", "test"):
            volumes = [v for v in store.manifest["volumes"] if v["split"] == split]
            if not volumes:
                rows.append([split, 0, 0, "—", "—", "Not in this store (separate test store)" if split == "test" else "—"])
                continue
            manipulated = Counter(f"{v['generator']}/{v['operation']}" for v in volumes if v["kind"] == "manipulated" and v["eligible"])
            rows.append([split, sum(v["kind"] == "authentic" for v in volumes), sum(manipulated.values()),
                         ", ".join(f"{k}: {n}" for k, n in sorted(manipulated.items())),
                         sum(not v["eligible"] for v in volumes), "Available"])
        self._html("<h3>Connected dataset: M3Dsynth (LIDC-IDRI sources)</h3>" + table_html(
            ["Partition", "Authentic volumes", "Manipulated (eligible)", "By generator / operation", "Ineligible", "Use"], rows))
        self._html("<p>Authentic = the LIDC-IDRI series. Removal (FB) and insertion (FM) volumes are that series with a "
                   "verified local edit. Partitions are the publisher's patient-disjoint sets.</p>")
        self._save_json("dataset_overview.json", {"rows": rows, "test_volumes_opened": 0})
        return rows

    def show_previews(self, sites=2):
        import matplotlib.pyplot as plt
        store = self._store()
        chosen = []
        for operation in ("removal", "insertion"):
            chosen += [v for v in store.manifest["volumes"] if v["split"] == "train" and v["kind"] == "manipulated"
                       and v["eligible"] and v["operation"] == operation][:max(1, sites // 2)]
        if not chosen:
            self._html("<p>No eligible training volumes to preview yet.</p>")
            return []
        figure, axes = plt.subplots(len(chosen), 3, figsize=(11, 3.8 * len(chosen)), squeeze=False)
        previews = []
        for row, volume in zip(axes, chosen):
            lo, hi = volume["mask_bbox"]
            z = (lo[0] + hi[0]) // 2
            key = volume["series_key"]
            lut = store.lut(key)
            authentic = lut[np.asarray(store.real(key)[z])]
            shape = store.series[key]["shape_zyx"]
            # centre +0.5 makes the 1-slice crop start exactly at z (no half-way rounding)
            manipulated, _, mask = store.crop(volume, (z + .5, shape[1] / 2, shape[2] / 2), (1, shape[1], shape[2]))
            panels = (("Authentic (LIDC)", authentic), (f"{volume['label']} {volume['generator']}", manipulated[0]),
                      ("Difference", manipulated[0] - authentic))
            for axis, (title, image) in zip(row, panels):
                axis.imshow(image, cmap="gray" if title != "Difference" else "coolwarm",
                            vmin=0 if title != "Difference" else -.5, vmax=1 if title != "Difference" else .5)
                axis.contour(mask[0], levels=[.5], colors="lime", linewidths=.8)
                axis.set_title(f"{title}\n{volume['volume_id']} z={z}", fontsize=9)
                axis.axis("off")
            previews.append({"volume_id": volume["volume_id"], "slice_z": int(z), "split": "train"})
        figure.suptitle("Training examples: authentic slice, manipulated slice, difference (green = changed voxels)")
        figure.tight_layout()
        self._figure(figure, "dataset_preview.png")
        plt.close(figure)
        self._save_json("dataset_previews.json", {"examples": previews, "test_volumes_opened": 0})
        return previews

    # ------------------------------------------------------------------ diagnostics
    def run_diagnostics(self, *, pairs_train=600, pairs_validation=200, epochs=6):
        """Run the data checks once per dataset store and reuse them; return blocking problems with the results.

        Results live beside the store, keyed by its manifest, the generators, the seed and the
        diagnostics code, so a CPU data session and a later GPU training session share them.
        """
        from rsvt.experiments import m3d_diagnostics
        names = ("shortcut_check.json", "resolution_check.json")
        key = store_mod.digest_json({"manifest": sha256_path(self.store_root / "manifest.json"),
                                     "generators": self.config["data"]["generators"], "seed": self.config["training"]["seed"],
                                     "settings": [pairs_train, pairs_validation, epochs],
                                     "code": sha256_path(Path(m3d_diagnostics.__file__))})[:16]
        folder = self.store_root / "diagnostics" / key
        reused = all((folder / name).exists() for name in names)
        if reused:
            shortcut, resolution = (json.loads((folder / name).read_text(encoding="utf-8")) for name in names)
        else:
            store = self._store()
            device = "cuda" if torch.cuda.is_available() else "cpu"
            report = self._progress_printer("[diagnostics]")
            shortcut = m3d_diagnostics.shortcut_check(store, self.config["data"]["generators"], folder)
            resolution = m3d_diagnostics.resolution_check(
                store, self.config["data"]["generators"], folder, device=device, pairs_train=pairs_train,
                pairs_validation=pairs_validation, epochs=epochs, seed=self.config["training"]["seed"], progress=report)
        problems = self.diagnostics_problems({"shortcut": shortcut})
        number = lambda v: "—" if v is None else f"{v:.3f}"
        identity = shortcut["archive_identity"]
        per_operation = [(f"{op.capitalize()} AUROC, native / degraded to 96³ voxels",
                          f"{number(arm['native'])} / {number(arm['coarse_equivalent'])}")
                         for op, arm in resolution["by_operation"].items()]
        self._html("<h3>Pre-training checks (train/validation only)</h3>" + table_html(["Check", "Result"], [
            ("Native-crop AUROC (manipulated vs matched authentic site)", number(resolution["native"]["validation_auroc"])),
            ("Same crops degraded to the 96³ voxel size", number(resolution["coarse_equivalent"]["validation_auroc"])),
            *per_operation,
            ("Resolution conclusion", resolution["interpretation"]),
            ("Eligible manipulated volumes / receipts", f"{identity['eligible']} / {identity['manipulated_receipts']}"),
            ("Changed voxels outside stored boxes (eligible)", identity["eligible_changed_voxels_outside_box"]),
            ("Edits extending beyond the author mask box", number(identity["edits_extending_beyond_author_mask_bbox"])),
            ("Whole-scan histogram classifier AUROC", number(shortcut["global_histogram_classifier"]["validation_auroc"])),
            ("Shortcut conclusion", shortcut["interpretation"]),
            ("Results", "reused from an earlier run on this dataset" if reused else "computed now and saved with the dataset"),
            ("Blocks training", "; ".join(problems) if problems else "no")]))
        for name in names:
            self.artifacts["diagnostics/" + name] = {"sha256": sha256_path(folder / name)}
        self._save_json("diagnostics.json", {"folder": str(folder), "key": key, "reused": reused, "problems": problems})
        return {"resolution": resolution, "shortcut": shortcut, "problems": problems, "folder": str(folder)}

    @staticmethod
    def diagnostics_problems(diagnostics):
        """Data-check results that make a training run pointless until they are understood."""
        problems = []
        identity = diagnostics["shortcut"]["archive_identity"]
        receipts, eligible = identity["manipulated_receipts"], identity["eligible"]
        if receipts and eligible / receipts < .5:
            problems.append(f"only {eligible} of {receipts} manipulated samples passed archive verification")
        auroc = diagnostics["shortcut"]["global_histogram_classifier"]["validation_auroc"]
        if auroc is not None and abs(auroc - .5) >= .1:
            problems.append(f"whole-scan intensity statistics alone separate the classes (AUROC {auroc:.2f})")
        return problems

    # ------------------------------------------------------------------ model and training
    def show_configuration(self):
        t, d, r, m = (self.config[k] for k in ("training", "data", "risk", "model"))
        rows = [("Training generators", ", ".join(d["generators"])), ("Epochs (max)", t["epochs"]),
                ("Peak learning rate / schedule", f"{t['learning_rate']} / {t['warmup_epochs']} warmup epochs then cosine"),
                ("Logical batch", f"{t['authentic_per_batch']} authentic + {t['manipulated_per_batch']} manipulated volumes"),
                ("Crops per training volume", f"{t['router_crops_training']} router + {d['forced_sites']} site + {d['random_crops']} random"),
                ("Crops at inference (compute budget)", m["crops_at_inference"]),
                ("Crop network input", "residual: image minus its 3×3×3 local mean" if m.get("fine_input", "residual") == "residual"
                 else "windowed image"),
                ("Crop network start", f"weights pretrained by the crop pretraining check of run {self.fine_init['run']} "
                                       f"(SHA-256 {self.fine_init['sha256'][:12]}…); that check's validation pairs are "
                                       "scored every epoch" if self.fine_init else
                 "random weights" + (f" ({self.fine_init_note})" if self.fine_init_note else "")),
                ("Crop extent", f"{d['crop_mm']} mm on the native voxel grid"),
                ("Augmentation", f"left-right flip p={d['flip_probability']}, crop jitter ±{d['jitter_fraction']} of crop size"),
                ("Risk stage starts", f"epoch {t['risk_start_epoch'] + 1}"),
                ("Tail risk (alpha / weight)", f"{r['alpha']} / {r['cvar_weight']}: authentic {r['authentic_weight']}, FB {r['fb_weight']}, FM {r['fm_weight']}"),
                ("Generator-variance weight", r["generator_weight"]),
                ("Checkpoint selection", "highest mean of removal and insertion AUROC against authentic validation scans "
                                         "(risk-stage epochs); must beat chance (0.5)"),
                ("Early stopping", f"{t['patience']} risk-stage epochs without a new best" if t["patience"] else "off"),
                ("Validation diagnostic", "each scan is also scored with the edit's crop added (not used for selection)"),
                ("Seed / precision", f"{t['seed']} / FP32")]
        self._html(table_html(["Setting", "Value"], rows))
        self._save_json("displayed_configuration.json", {"settings": [list(map(str, r)) for r in rows]})
        return rows

    def show_model(self):
        model = CoarseToFineRSVT(**self.config["model"])
        count = sum(p.numel() for p in model.parameters())
        store = self._store()
        example = next(v for v in store.manifest["volumes"] if v["split"] == "train")
        info = store.series[example["series_key"]]
        estimate = compute_estimate(model, (96, 96, 96), crop_shape_for(info["geometry"]["spacing_zyx"], self.config["data"]["crop_mm"]),
                                    model.crops_at_inference, info["shape_zyx"])
        self._html("<pre>96³ coarse view → router over 12³ cells → top-K native crops (1 mm-class grid)\n"
                   "→ fine CNN per crop (tamper, visible-nodule, voxel mask) → Transformer over context + crop tokens\n"
                   "→ tampered vs authentic, removal vs insertion</pre>" + table_html(["Model", "Value"], [
                       ("Parameters", f"{count:,}"), ("Example series", example["series_key"]),
                       ("Per-volume compute (GMAC)", f"{estimate['total_gmac']:.1f}"),
                       ("Same fine encoder over the whole native volume (GMAC)", f"{estimate['dense_native_fine_gmac']:.0f}"),
                       ("Dense / sparse ratio", f"{estimate['dense_over_sparse']:.1f}×"),
                       ("Native voxels read", f"{100 * estimate['native_voxels_read_fraction']:.1f}%")]))
        self._save_json("model_information.json", {"parameters": count, "model_config": self.config["model"], "compute": estimate})
        return count

    def _history_html(self, rows):
        number = lambda v, p=False: "—" if v is None else (f"{100 * v:.1f}%" if p else f"{v:.3f}")
        return table_html(["Epoch", "Stage", "LR", "Train objective", "Train crop loss", "Selection AUROC",
                           "Removal AUROC", "Insertion AUROC", "Worst-generator AUROC", "AUROC with edit crop",
                           "Router recall@K", "Removal recall @10% FPR", "Fixed pairs right (removal / insertion)"],
                          [[r["epoch"], r["stage"], f"{r['learning_rate']:.2g}", number(r["training_objective"]),
                            number(r.get("train_crop_tamper")), number(r.get("validation_selection_auroc")),
                            number(r["validation_removal_auroc"]), number(r.get("validation_insertion_auroc")),
                            number(r["validation_worst_generator_auroc"]), number(r.get("validation_tamper_auroc_with_site")),
                            number(r["validation_router_recall"], True), number(r["validation_removal_recall_fpr10"], True),
                            f"{number(r.get('validation_pairs_removal'), True)} / {number(r.get('validation_pairs_insertion'), True)}"]
                           for r in rows])

    def _curves(self, rows):
        import matplotlib.pyplot as plt
        figure, axes = plt.subplots(1, 2, figsize=(11, 3.6))
        epochs = [r["epoch"] for r in rows]
        value = lambda r, key: np.nan if r.get(key) is None else r[key]
        axes[0].plot(epochs, [r["training_objective"] for r in rows], marker="o", label="Train objective")
        axes[0].plot(epochs, [value(r, "train_crop_tamper") for r in rows], marker="o", label="Train crop loss")
        axes[0].axhline(np.log(2), color="grey", linestyle=":", label="chance (BCE)")
        for key, label in (("validation_selection_auroc", "Selection AUROC (removal & insertion)"),
                           ("validation_removal_auroc", "Removal AUROC"), ("validation_insertion_auroc", "Insertion AUROC"),
                           ("validation_tamper_auroc_with_site", "Tamper AUROC with the edit crop (diagnostic)")):
            axes[1].plot(epochs, [value(r, key) for r in rows], marker="o", label=label)
        if any(r.get("validation_pairs_removal") is not None for r in rows):
            for key, label in (("validation_pairs_removal", "Fixed pairs right, removal"),
                               ("validation_pairs_insertion", "Fixed pairs right, insertion")):
                axes[1].plot(epochs, [value(r, key) for r in rows], marker=".", linestyle="--", label=label)
        axes[1].axhline(.5, color="grey", linestyle=":")
        axes[0].set(title="Training loss", xlabel="Epoch")
        axes[1].set(title="Validation discrimination", xlabel="Epoch", ylim=(0, 1))
        for axis in axes:
            axis.grid(alpha=.2)
            axis.legend(fontsize=8)
        figure.tight_layout()
        return figure

    def _train_progress(self, event):
        if not self.display_enabled:
            return
        from IPython.display import HTML
        if event.get("event") == "epoch":
            self._history = [r for r in self._history if r["epoch"] != event["epoch"]] + [event]
            self._handles["table"].update(HTML(self._history_html(self._history)))
            import matplotlib.pyplot as plt
            figure = self._curves(self._history)
            buffer = BytesIO()
            figure.savefig(buffer, format="png", dpi=110, bbox_inches="tight")
            plt.close(figure)
            from IPython.display import Image
            self._handles["curves"].update(Image(data=buffer.getvalue()))
            message = f"Epoch {event['epoch']} finished"
        elif event.get("event") == "logical_batch":
            message = f"Epoch {event['epoch']}/{self.config['training']['epochs']} — batch {event['batch']}/{event['batches']}"
        else:
            message = json.dumps(event, default=str)[:200]
        self._handles["status"].update(HTML("<p><b>" + escape(message) + "</b></p>"))

    # ------------------------------------------------------------------ checks before training
    def run_check(self, **settings):
        """Section 12: the check that `RUN` names, or nothing when RUN = "train"."""
        if self.run in FOLLOWUPS:
            return self.run_followup(**settings)
        if self.run == "crop_check":
            return self.run_crop_check(**settings)
        if self.run == "pretrain_check":
            return self.run_pretrain_check(**settings)
        if self.run == "scan_check":
            return self.run_scan_check(**settings)
        if self.run == "hard_negative_check":
            return self.run_hard_negative_check(**settings)
        if self.run == "place_training":
            return self.run_place_training(**settings)
        if self.run == "baselines":
            return self.run_baselines(**settings)
        if self.run == "test":
            return self.run_test(**settings)
        if self.run == "authors_comparison":
            return self.run_authors_comparison(**settings)
        self._html('<p>No check in this run (RUN = "train"); training follows in the next section.</p>')
        return None

    def run_crop_check(self, *, device=None, **settings):
        """With RUN = "crop_check": train the fine crop network alone on crops that contain the edit."""
        if self.run != "crop_check":
            self._html(f'<p>Crop learning check skipped (RUN = "{self.run}").</p>')
            return None
        device = device or ("cuda" if torch.cuda.is_available() else None)
        if device is None:
            self._html("<p><b>No GPU in this runtime, so the crop learning check waits.</b> Switch to a GPU runtime "
                       "(Runtime → Change runtime type → L4) and Run all.</p>")
            return None
        from rsvt.experiments import m3d_crop_check
        if self.display_enabled:
            from IPython.display import HTML, display
            self._handles["status"] = display(HTML("<p>Cutting crop pairs…</p>"), display_id=True)
        model = self.config["model"]
        result = m3d_crop_check.crop_check(
            self._store(), self.config["data"]["generators"], self.root / "crop_check", device=device,
            seed=self.config["training"]["seed"], progress=self._progress_printer("[crop check]"),
            model_kwargs={"dimension": model["dimension"], "widths": tuple(model["fine_widths"])}, **settings)
        self.artifacts["crop_check/crop_check.json"] = {"sha256": sha256_path(self.root / "crop_check/crop_check.json")}
        self.show_crop_check(result)
        return result

    def show_crop_check(self, result):
        import matplotlib.pyplot as plt
        number = lambda v, p=False: "—" if v is None else (f"{100 * v:.0f}%" if p else f"{v:.3f}")
        accuracy = lambda metrics, group: (metrics.get(group) or {}).get("paired_accuracy")
        arms = result["arms"]
        fit = arms["fit"]["final"]["train"]["all"]
        rows = [("Pairs: train / validation (patients)",
                 f"{sum(result['pairs']['train'].values())} / {sum(result['pairs']['validation'].values())} "
                 f"({result['pairs']['train_patients']} / {result['pairs']['validation_patients']})"),
                ("Edit still visible after the HU window (median, removal / insertion)",
                 " / ".join(number(result["edit_in_crop"]["visible_after_window_median"][op], True)
                            for op in ("removal", "insertion"))),
                (f"Fit {arms['fit']['pairs']} training pairs: BCE / pairs ordered correctly",
                 f"{number(fit['bce'])} / {number(fit['paired_accuracy'], True)}")]
        for kind, label in (("image", "Windowed image (as the model sees it)"), ("residual", "Residual (image minus local mean)")):
            final = arms[kind]["final"]
            validation, seen = final["validation"], final["train_sample"]
            rows.append((f"{label}: unseen patients, pairs ordered correctly (removal / insertion)",
                         f"{number(accuracy(validation, 'removal'), True)} / "
                         f"{number(accuracy(validation, 'insertion'), True)} — {result['verdicts'][kind].replace('_', ' ')}"))
            rows.append((f"{label}: crop AUROC unseen / training pairs",
                         f"{number(validation['all']['crop_auroc'])} / {number(seen['all']['crop_auroc'])}"))
        rows.append(("Conclusion", result["interpretation"]))
        self._html("<h3>Crop learning check (train/validation only)</h3>" + table_html(["Check", "Result"], rows)
                   + "<p>50% = chance. Each pair is a manipulated crop and the same crop of its real scan; the check "
                     "removes crop selection, so it shows the most the crop stage can do.</p>")
        figure, axes = plt.subplots(1, 3, figsize=(14, 3.6))
        for kind in ("fit", "image", "residual"):
            curve = arms[kind]["curve"][1:]
            axes[0].plot([p["step"] for p in curve], [p["train_loss"] for p in curve], marker="o", label=kind)
        axes[0].axhline(np.log(2), color="grey", linestyle=":", label="chance")
        for axis, kind in zip(axes[1:], ("image", "residual")):
            curve = arms[kind]["curve"]
            for op in ("removal", "insertion"):
                axis.plot([p["step"] for p in curve], [np.nan if accuracy(p["validation"], op) is None
                                                       else accuracy(p["validation"], op) for p in curve],
                          marker="o", label=f"{op}, unseen patients")
            axis.plot([p["step"] for p in curve], [p["train_sample"]["all"]["paired_accuracy"] for p in curve],
                      linestyle="--", label="training pairs")
            axis.axhline(.5, color="grey", linestyle=":")
            axis.set(title=f"{kind}: pairs ordered correctly", xlabel="Step", ylim=(0, 1))
        axes[0].set(title="Training loss (BCE)", xlabel="Step")
        for axis in axes:
            axis.grid(alpha=.2)
            axis.legend(fontsize=8)
        figure.tight_layout()
        self._figure(figure, "crop_check.png")
        plt.close(figure)
        return rows

    def run_pretrain_check(self, *, device=None, **settings):
        """With RUN = "pretrain_check": pretrain the crop network, verify the transfer, swap-test the scan classifier."""
        if self.run != "pretrain_check":
            self._html(f'<p>Crop pretraining check skipped (RUN = "{self.run}").</p>')
            return None
        device = device or ("cuda" if torch.cuda.is_available() else None)
        if device is None:
            self._html("<p><b>No GPU in this runtime, so the crop pretraining check waits.</b> Switch to a GPU runtime "
                       "(Runtime → Change runtime type → L4) and Run all.</p>")
            return None
        from rsvt.experiments import m3d_pretrain_check
        if self.display_enabled:
            from IPython.display import HTML, display
            self._handles["status"] = display(HTML("<p>Cutting crop pairs…</p>"), display_id=True)
        folder = self.root / "pretrain_check"
        result = m3d_pretrain_check.pretrain_check(self._store(), self.config, folder, device=device,
                                                   progress=self._progress_printer("[pretrain check]"), **settings)
        for name in ("pretrain_check.json", m3d_pretrain_check.WEIGHTS, m3d_pretrain_check.WEIGHTS + ".json"):
            self.artifacts["pretrain_check/" + name] = {"sha256": sha256_path(folder / name)}
        self.show_pretrain_check(result)
        return result

    def show_pretrain_check(self, result):
        import matplotlib.pyplot as plt
        percent = lambda v: "—" if v is None else f"{100 * v:.0f}%"
        interval = lambda ci: "" if not ci else f" [{100 * ci[0]:.0f}–{100 * ci[1]:.0f}]"
        number = lambda v: "—" if v is None else f"{v:.3g}"
        operations = ("removal", "insertion")
        pre, transfer, swap = result["pretraining"], result["transfer"], result["swap_test"]
        final = pre["final"]
        rows = [("Pairs: train / validation (patients)",
                 f"{sum(result['pairs']['train'].values())} / {sum(result['pairs']['validation'].values())} "
                 f"({result['pairs']['train_patients']} / {result['pairs']['validation_patients']})"),
                ("1. Pretrained crop network, unseen patients: pairs ordered correctly (removal / insertion)",
                 " / ".join(percent((final.get(op) or {}).get("paired_accuracy")) + interval(pre["paired_accuracy_ci95"].get(op))
                            for op in operations) + " — " + pre["verdict"].replace("_", " ")),
                ("1. Crop AUROC on those pairs (removal / insertion)",
                 " / ".join(number((final.get(op) or {}).get("crop_auroc")) for op in operations)),
                ("1. Same crops scored inside the full model: largest score change",
                 f"{number(transfer['loaded_weights']['max_logit_difference'])} — "
                 + ("match" if transfer["loaded_weights"]["match"] else "MISMATCH")),
                ("1. Crops cut by the model's own data path: largest image / score change",
                 f"{number(transfer['model_data_path']['max_image_difference'])} / "
                 f"{number(transfer['model_data_path']['max_logit_difference'])} — "
                 + ("match" if transfer["model_data_path"]["match"] else "MISMATCH"))]
        if "skipped" in swap:
            rows.append(("2. Swap test", "skipped: " + swap["skipped"]))
        else:
            after, before = swap["after_training"], swap["before_training"]
            share = lambda metrics, key: " / ".join(
                percent((metrics.get(op) or {}).get(key, {}).get("paired_accuracy"))
                + interval((metrics.get(op) or {}).get(key, {}).get("paired_accuracy_ci95")) for op in operations)
            rows += [(f"2. After {swap['fusion_steps']} training steps: scan score higher with the edited crop "
                      "(removal / insertion)", share(after, "scan_logit")),
                     ("2. Yardstick without fusion: largest crop score higher (removal / insertion)",
                      share(after, "max_crop_logit")),
                     ("2. Mean change in the scan logit (removal / insertion)",
                      " / ".join(number((after.get(op) or {}).get("scan_logit", {}).get("mean_change")) for op in operations)),
                     ("2. Before that training (untrained scan classifier)", share(before, "scan_logit")),
                     ("2. Scans where another chosen crop also held the edit",
                      f"{(after.get('all') or {}).get('scans_with_edit_in_other_crops')} of {(after.get('all') or {}).get('scans')}")]
        rows.append(("Conclusion", result["interpretation"]))
        self._html("<h3>Crop pretraining and swap test (train/validation only)</h3>"
                   + table_html(["Check", "Result"], rows)
                   + "<p>50% = chance; brackets are 95% intervals that resample whole patients. Check 1 trains the crop "
                     "network alone on each edited crop and the same crop of its unedited scan, then loads it into the "
                     "full model. Check 2 freezes it, trains the rest briefly, and scores each unseen edited scan twice "
                     "with one crop swapped between edited and unedited.</p>")
        figure, axes = plt.subplots(1, 3, figsize=(14, 3.6))
        curve = pre["curve"]
        axes[0].plot([p["step"] for p in curve[1:]], [p["train_loss"] for p in curve[1:]], marker="o")
        axes[0].axhline(np.log(2), color="grey", linestyle=":", label="chance")
        axes[0].set(title="1. Pretraining loss (BCE)", xlabel="Step")
        for op in operations:
            axes[1].plot([p["step"] for p in curve], [np.nan if not p["validation"].get(op) else
                                                      p["validation"][op]["paired_accuracy"] for p in curve],
                         marker="o", label=f"{op}, unseen patients")
        axes[1].axhline(.5, color="grey", linestyle=":")
        axes[1].set(title="1. Pairs ordered correctly", xlabel="Step", ylim=(0, 1))
        if "skipped" not in swap:
            labels = [("scan_logit", "scan score"), ("max_crop_logit", "largest crop score")]
            for j, (key, label) in enumerate(labels):
                values = [(swap["after_training"].get(op) or {}).get(key, {}) for op in operations]
                means = [v.get("paired_accuracy", np.nan) for v in values]
                errors = np.array([[m - v["paired_accuracy_ci95"][0], v["paired_accuracy_ci95"][1] - m] if v else [0, 0]
                                   for m, v in zip(means, values)]).T
                axes[2].bar(np.arange(2) + (j - .5) * .35, means, .35, yerr=errors, capsize=3, label=label)
            axes[2].set_xticks(range(2), operations)
            axes[2].axhline(.5, color="grey", linestyle=":")
        axes[2].set(title="2. Higher with the edited crop", ylim=(0, 1))
        for axis in axes:
            axis.grid(alpha=.2)
            if axis.get_legend_handles_labels()[0]:
                axis.legend(fontsize=8)
        figure.tight_layout()
        self._figure(figure, "pretrain_check.png")
        plt.close(figure)
        return rows

    def run_scan_check(self, *, device=None, **settings):
        """With RUN = "scan_check": a trained model's crop network scans every validation scan and chooses the crops."""
        if self.run != "scan_check":
            self._html(f'<p>Scan check skipped (RUN = "{self.run}").</p>')
            return None
        device = device or ("cuda" if torch.cuda.is_available() else None)
        if device is None:
            self._html("<p><b>No GPU in this runtime, so the scan check waits.</b> Switch to a GPU runtime "
                       "(Runtime → Change runtime type → L4) and Run all.</p>")
            return None
        from rsvt.experiments import m3d_scan_check as scan
        trained = scan.find_trained_run(self.project / RUNS_RELATIVE, self.scan_model)
        if self.display_enabled:
            from IPython.display import HTML, display
            self._handles["status"] = display(HTML(f"<p>Loading the selected model of run {escape(trained['run'])}…</p>"),
                                              display_id=True)
        folder = self.root / "scan_check"
        result = scan.scan_check(self._store(), trained, folder, device=device,
                                 progress=self._progress_printer("[scan check]"), **settings)
        for name in (scan.RESULT, scan.VOLUMES):
            self.artifacts["scan_check/" + name] = {"sha256": sha256_path(folder / name)}
        self.show_scan_check(result)
        return result

    def show_scan_check(self, result):
        import matplotlib.pyplot as plt
        percent = lambda v: "—" if v is None else f"{100 * v:.0f}%"
        number = lambda v: "—" if v is None else f"{v:.2f}"
        operations = ("removal", "insertion")
        found, detected, cost = result["finding"], result["detection"], result["cost"]
        both = lambda value: " / ".join(value(op) for op in operations)

        def auroc(name):
            def one(op):
                entry = detected[name][op]
                ci = entry["ci95"]
                return number(entry["auroc"]) + (f" [{ci[0]:.2f}–{ci[1]:.2f}]" if ci else "")
            return both(one)
        model, scans = result["model"], result["scans"]
        rows = [("Model scanned", f"run {model['run']}, selected epoch {model['epoch']} (SHA-256 {model['weights_sha256'][:12]}…)"),
                ("Its saved validation scores reproduced",
                 f"largest difference {result['reproduction']['max_probability_difference']:.1e} — match"),
                ("Validation scans: authentic / removal / insertion (patients)",
                 f"{scans['authentic']} / {scans.get('removal', 0)} / {scans.get('insertion', 0)} ({scans['patients']})"),
                ("Crops scored per scan (median)", f"{cost['crops_per_scan_median']:.0f}, half a crop apart"
                 if result["settings"]["stride_fraction"] == .5 else f"{cost['crops_per_scan_median']:.0f}"),
                ("Edit reached: router's crops vs the crop network's top 16 places (removal / insertion)",
                 both(lambda op: f"{percent(found[op]['router_recall'])} vs {percent(found[op]['places_touch']['16'])}")
                 if all(found.values()) else "—")]
        if all(found.values()):
            for k in ("8", "16", "32", "64"):
                rows.append((f"Top {k} places hold the edit (removal / insertion)",
                             both(lambda op: percent(found[op]["places_hold"][k]))))
            rows.append(("Rank of the first crop that holds the edit, median (removal / insertion)",
                         both(lambda op: number(found[op]["first_edit_rank_median"]))))
        labels = {"router": "AUROC, the model as trained (router's crops)",
                  "crop_chosen_16": "AUROC, the same model reading the crop network's top 16 places",
                  "crop_chosen_32": "AUROC, … top 32 places",
                  "largest_crop": "AUROC, largest crop score alone (no fusion)",
                  "with_edit_crop": "AUROC, router's crops plus the edit's crop (diagnostic)"}
        rows += [(label + " (removal / insertion)", auroc(name)) for name, label in labels.items()]
        rows += [("Compute per scan: model as trained / crop scan (GMAC)",
                  f"{number(cost['model_gmac_per_scan_median'])} / {number(cost['crop_scan_gmac_per_scan_median'])} "
                  f"({number(cost['crop_scan_over_model'])}×)"),
                 ("Crop scan time per scan on this GPU (median)", f"{number(cost['crop_scan_seconds_per_scan_median'])} s"),
                 ("Conclusion", result["interpretation"])]
        self._html("<h3>Scan check: can the crop network choose the crops? (validation only, no training)</h3>"
                   + table_html(["Check", "Result"], rows)
                   + "<p>“Reached” means a chosen crop contains a changed voxel (as router recall counts it); “hold” means "
                     "it contains the share of the edit that the crop label needs in training. Places never overlap. "
                     "Brackets are 95% intervals that resample whole patients. 0.5 = chance. These validation scans also "
                     "chose the run's checkpoint, so compare the rows with each other; they are not detection results.</p>")
        figure, axes = plt.subplots(1, 2, figsize=(12, 3.8))
        ks = [8, 16, 32, 64]
        for j, op in enumerate(operations):
            if not found.get(op):
                continue
            line = axes[0].plot(ks, [found[op]["places_touch"][str(k)] for k in ks], marker="o", label=f"{op}: reached")[0]
            axes[0].plot(ks, [found[op]["places_hold"][str(k)] for k in ks], marker="s", linestyle="--",
                         color=line.get_color(), label=f"{op}: held")
            axes[0].axhline(found[op]["router_recall"], color=line.get_color(), linestyle=":",
                            label=f"{op}: router's 16 crops")
        axes[0].set(title="Edit among the crop network's top places", xlabel="Places (K)", ylim=(0, 1), xscale="log")
        axes[0].minorticks_off()
        axes[0].set_xticks(ks, [str(k) for k in ks])
        names = list(labels)
        for j, op in enumerate(operations):
            values = [detected[n][op]["auroc"] or np.nan for n in names]
            errors = np.array([[v - detected[n][op]["ci95"][0], detected[n][op]["ci95"][1] - v]
                               if detected[n][op]["ci95"] else [0, 0] for v, n in zip(values, names)]).T
            axes[1].bar(np.arange(len(names)) + (j - .5) * .38, values, .38, yerr=errors, capsize=3, label=op)
        axes[1].set_xticks(range(len(names)), ["router", "top 16", "top 32", "largest crop", "+ edit crop"], fontsize=8)
        axes[1].axhline(.5, color="grey", linestyle=":")
        axes[1].set(title="AUROC against authentic scans", ylim=(0, 1))
        for axis in axes:
            axis.grid(alpha=.2)
            axis.legend(fontsize=7)
        figure.tight_layout()
        self._figure(figure, "scan_check.png")
        plt.close(figure)
        return rows

    def run_hard_negative_check(self, *, device=None, **settings):
        """With RUN = "hard_negative_check": fine-tune a trained model's crop network on its own false alarms."""
        if self.run != "hard_negative_check":
            self._html(f'<p>Hard-negative check skipped (RUN = "{self.run}").</p>')
            return None
        device = device or ("cuda" if torch.cuda.is_available() else None)
        if device is None:
            self._html("<p><b>No GPU in this runtime, so the hard-negative check waits.</b> Switch to a GPU runtime "
                       "(Runtime → Change runtime type → L4) and Run all.</p>")
            return None
        from rsvt.experiments import m3d_hard_negative_check as check
        from rsvt.experiments import m3d_scan_check as scan
        trained = scan.find_trained_run(self.project / RUNS_RELATIVE, self.scan_model)
        if self.display_enabled:
            from IPython.display import HTML, display
            self._handles["status"] = display(HTML(f"<p>Loading the selected model of run {escape(trained['run'])}…</p>"),
                                              display_id=True)
        folder = self.root / "hard_negative_check"
        result = check.hard_negative_check(self._store(), trained, folder, device=device,
                                           progress=self._progress_printer("[hard negatives]"), **settings)
        for name in (check.RESULT, check.VOLUMES, check.WEIGHTS, check.WEIGHTS + ".json"):
            self.artifacts["hard_negative_check/" + name] = {"sha256": sha256_path(folder / name)}
        self.show_hard_negative_check(result)
        return result

    def show_hard_negative_check(self, result):
        import matplotlib.pyplot as plt
        percent = lambda v: "—" if v is None else f"{100 * v:.0f}%"
        number = lambda v: "—" if v is None else f"{v:.2f}"
        operations = ("removal", "insertion")
        before, after = result["before"], result["after"]

        def change(value):
            return " / ".join(f"{value(before, op)} → {value(after, op)}" for op in operations)

        def auroc(state, op, name="largest_crop"):
            entry = state["detection"][name][op]
            ci = entry["ci95"]
            return number(entry["auroc"]) + (f" [{ci[0]:.2f}–{ci[1]:.2f}]" if ci else "")
        finding = lambda key, k=None: (lambda state, op: percent(
            None if not state["finding"].get(op) else (state["finding"][op][key][k] if k else state["finding"][op][key])))
        pairs = lambda state, op: percent((state["fixed_pairs"].get(op) or {}).get("paired_accuracy"))
        model, data, settings = result["model"], result["data"], result["settings"]
        rows = [("Crop network fine-tuned", f"from run {model['run']}, selected epoch {model['epoch']}"),
                ("Training", f"{sum(data['positive_pairs'].values())} edited site crops with their unedited twins "
                             f"({data['positive_patients']} patients) + hard negatives from {data['mining_scans']} unedited "
                             f"training scans; {settings['rounds']} rounds × {settings['steps_per_round']} steps"),
                ("Largest crop score AUROC, before → after (removal / insertion)", change(auroc)),
                ("Top 16 places hold the edit, before → after (removal / insertion)", change(finding("places_hold", "16"))),
                ("The edit is the single top crop, before → after (removal / insertion)", change(finding("edit_is_top_crop"))),
                ("Fixed validation pairs ordered correctly, before → after (removal / insertion)", change(pairs)),
                ("Authentic scans: top crop logit, median, before → after",
                 f"{number(before['authentic_top_logit_median'])} → {number(after['authentic_top_logit_median'])}"),
                ("Run 3's scan classifier reading the top 16 places (not retrained), before → after",
                 change(lambda state, op: auroc(state, op, "crop_chosen_16")))]
        names = {"real_nodule_site": "on a real-nodule site (where removals were made)",
                 "healthy_site": "on a healthy site (where insertions were made)",
                 "partly_outside_scan": "partly outside the scan", "end_slices": "on the first or last slices"}
        for name, label in names.items():
            b, a = before["false_alarms"][name], after["false_alarms"][name]
            rows.append((f"Authentic scans' top {settings['described_top_places']} places {label}: before → after "
                         "(all crops)", f"{percent(b['top_places'])} → {percent(a['top_places'])} "
                                        f"({percent(b['all_candidates'])})"))
        for item in result["rounds"]:
            rows.append((f"Round {item['round']}: mined negatives, median logit (top crop of each unedited scan)",
                         f"{item['mining']['negatives']}, {number(item['mining']['negative_logit_median'])} "
                         f"({number(item['mining']['top_logit_median'])})"))
        rows.append(("Conclusion", result["interpretation"]))
        self._html("<h3>Hard negatives for the crop network (train/validation only)</h3>" + table_html(["Check", "Result"], rows)
                   + "<p>Hard negatives are the crops the network scores highest in unedited training scans. Brackets are "
                     "95% intervals that resample whole patients; 0.5 = chance. The run's scan classifier is not retrained "
                     "here, so its row is for reference only. Validation scans are only scored, never trained on.</p>")
        figure, axes = plt.subplots(1, 2, figsize=(12, 3.8))
        offset = 0
        for item in result["rounds"]:
            steps = [offset + p["step"] for p in item["curve"]]
            for key, style in (("edited", "-"), ("unedited", "--"), ("hard", ":")):
                axes[0].plot(steps, [p[key] for p in item["curve"]], style, color={"edited": "C3", "unedited": "C0",
                                                                                     "hard": "C2"}[key],
                             label=key if item["round"] == 1 else None)
            offset = steps[-1] if steps else offset
            axes[0].axvline(offset, color="grey", linewidth=.5)
        axes[0].set(title="Training loss (BCE) by round", xlabel="Step")
        for j, (state, label) in enumerate(((before, "before"), (after, "after"))):
            entries = [state["detection"]["largest_crop"][op] for op in operations]
            values = [e["auroc"] if e["auroc"] is not None else np.nan for e in entries]
            errors = np.array([[v - e["ci95"][0], e["ci95"][1] - v] if e["ci95"] else [0, 0]
                               for v, e in zip(values, entries)]).T
            axes[1].bar(np.arange(2) + (j - .5) * .38, values, .38, yerr=errors, capsize=3, label=label)
        axes[1].set_xticks(range(2), operations)
        axes[1].axhline(.5, color="grey", linestyle=":")
        axes[1].set(title="Largest crop score: AUROC against authentic scans", ylim=(0, 1))
        for axis in axes:
            axis.grid(alpha=.2)
            axis.legend(fontsize=8)
        figure.tight_layout()
        self._figure(figure, "hard_negative_check.png")
        plt.close(figure)
        return rows

    def _place_table(self, rows):
        number = lambda v, p=False: "—" if v is None else (f"{100 * v:.1f}%" if p else f"{v:.3f}")
        return table_html(["Epoch", "Stage", "LR", "Train objective", "Selection AUROC", "Removal AUROC", "Insertion AUROC",
                           "Worst-generator AUROC", "Recall @10% FPR (removal / insertion)"],
                          [[r["epoch"], r["stage"], f"{r['learning_rate']:.2g}", number(r["training_objective"]),
                            number(r["validation_selection_auroc"]), number(r["validation_removal_auroc"]),
                            number(r["validation_insertion_auroc"]), number(r["validation_worst_generator_auroc"]),
                            f"{number(r['validation_removal_recall_fpr10'], True)} / "
                            f"{number(r['validation_insertion_recall_fpr10'], True)}"] for r in rows])

    def run_place_training(self, *, device=None, **settings):
        """With RUN = "place_training" (run 4): train the scan classifier on the crop network's cached top places."""
        if self.run != "place_training":
            self._html(f'<p>Run 4 skipped (RUN = "{self.run}").</p>')
            return None
        device = device or ("cuda" if torch.cuda.is_available() else None)
        if device is None:
            self._html("<p><b>No GPU in this runtime, so run 4 waits.</b> Switch to a GPU runtime "
                       "(Runtime → Change runtime type → L4) and Run all.</p>")
            return None
        from rsvt.experiments import m3d_place_training as places
        from rsvt.experiments import m3d_scan_check as scan
        parent = self.project / RUNS_RELATIVE
        trained = scan.find_trained_run(parent, self.scan_model)
        crop = places.find_crop_weights(parent, self.crop_weights, base_run=trained["run"])
        rows, printer = [], self._progress_printer("[run 4]")
        if self.display_enabled:
            from IPython.display import HTML, display
            self._handles = {"status": display(HTML(f"<p>Run {escape(trained['run'])} with the crop network of "
                                                    f"{escape(crop['run'])}…</p>"), display_id=True),
                             "table": display(HTML("<p>Epoch results appear here.</p>"), display_id=True)}

        def progress(event):
            if event.get("event") == "epoch":
                rows.append(event)
                if self.display_enabled:
                    from IPython.display import HTML
                    self._handles["table"].update(HTML(self._place_table(rows)))
            elif event.get("event") == "logical_batch":
                if self.display_enabled:
                    from IPython.display import HTML
                    self._handles["status"].update(HTML(f"<p><b>Epoch {event['epoch']} — batch {event['batch']}/"
                                                        f"{event['batches']}</b></p>"))
            else:
                printer(event)
        folder = self.root / "place_training"
        result = places.place_training(self._store(), trained, crop, folder, device=device, runs_parent=parent,
                                       progress=progress, **settings)
        for name in (places.RESULT, places.HISTORY, places.CACHE, places.CACHE + ".json"):
            self.artifacts["place_training/" + name] = {"sha256": sha256_path(folder / name)}
        self.show_place_training(result)
        return result

    def show_place_training(self, result):
        import matplotlib.pyplot as plt
        number = lambda v: "—" if v is None else f"{v:.2f}"
        percent = lambda v: "—" if v is None else f"{100 * v:.0f}%"
        operations = ("removal", "insertion")
        start, selected = result["start"], result["selected"]
        m = selected["metrics"]

        def auroc(state):
            return " / ".join(number(state["intervals"][op]["auroc"]) + (
                f" [{state['intervals'][op]['ci95'][0]:.2f}–{state['intervals'][op]['ci95'][1]:.2f}]"
                if state["intervals"][op]["ci95"] else "") for op in operations)
        point = m["operating_points"].get("fpr_0.1", {})
        rows = [("Model", f"run {result['model']['run']} (epoch {result['model']['epoch']}) with the crop network of "
                          f"{result['crop_weights']['run']}, frozen"),
                ("Places per scan / scans cached", f"{result['settings']['places']} / {result['cache']['volumes']}"
                 + (" (cache reused)" if result["cache"]["reused_from"] else "")),
                ("Top places reach the edit (validation, removal / insertion)",
                 " / ".join(percent(result["cache"]["places_reach_edit"][op]) for op in operations)),
                ("Selected epoch", f"{result['best_epoch'] or 'none beat chance; last epoch shown'} of "
                                   f"{result['epochs_completed']}" + (" (stopped early)" if result["stopped_early"] else "")),
                ("AUROC after training (removal / insertion)", auroc(selected)),
                ("AUROC before training, same places (removal / insertion)", auroc(start)),
                ("AUROC of the run as it ran, router's crops (removal / insertion)",
                 f"{number(result['run_as_ran']['removal_auroc'])} / {number(result['run_as_ran']['insertion_auroc'])}"),
                ("Recall at 10% authentic FPR (removal / insertion)",
                 f"{percent(point.get('removal_recall'))} / {percent(point.get('insertion_recall'))}"),
                ("Removal vs insertion accuracy", percent(m.get("removal_vs_insertion_accuracy"))),
                ("Conclusion", result["interpretation"])]
        self._html("<h3>Run 4: scan classifier trained on the crop network's top places (validation)</h3>"
                   + table_html(["Measure", "Value"], rows)
                   + "<p>Brackets are 95% intervals that resample whole patients; 0.5 = chance. Validation chose the "
                     "checkpoint, so these scores are optimistic. Test volumes are not opened.</p>")
        self._html(table_html(["Generator", "AUROC vs authentic, after / before"],
                              [(g, f"{number(v)} / {number(start['metrics']['per_generator_auroc'].get(g))}")
                               for g, v in m["per_generator_auroc"].items()]))
        history = result["history"]
        figure, axes = plt.subplots(1, 2, figsize=(12, 3.6))
        epochs = [r["epoch"] for r in history]
        axes[0].plot(epochs, [r["training_objective"] for r in history], marker="o", label="Train objective")
        axes[0].set(title="Training objective", xlabel="Epoch")
        for key, label in (("validation_selection_auroc", "selection (mean)"), ("validation_removal_auroc", "removal"),
                           ("validation_insertion_auroc", "insertion")):
            axes[1].plot(epochs, [np.nan if r[key] is None else r[key] for r in history], marker="o", label=label)
        for op, style in zip(operations, ("--", ":")):
            axes[1].axhline(start["intervals"][op]["auroc"] or np.nan, linestyle=style, color="grey",
                            label=f"{op} before training")
        if result["best_epoch"]:
            axes[1].axvline(result["best_epoch"], color="black", linewidth=.6)
        axes[1].set(title="Validation AUROC", xlabel="Epoch", ylim=(.4, 1))
        for axis in axes:
            axis.grid(alpha=.2)
            axis.legend(fontsize=8)
        figure.tight_layout()
        self._figure(figure, "place_training.png")
        plt.close(figure)
        return rows

    def run_baselines(self, *, device=None, **settings):
        """With RUN = "baselines": dense 3D ResNet / ViT baselines on the trained run's patients, compared with runs 3 and 4."""
        if self.run != "baselines":
            self._html(f'<p>Baselines skipped (RUN = "{self.run}").</p>')
            return None
        from rsvt.experiments import m3d_baselines as dense
        from rsvt.experiments import m3d_scan_check as scan
        names = self.baselines if self.baselines is not None else tuple(settings.get("models") or dense.MODELS)
        device = device or ("cuda" if torch.cuda.is_available() else None if names else "cpu")
        if device is None:
            self._html("<p><b>No GPU in this runtime, so the baselines wait.</b> Switch to a GPU runtime "
                       "(Runtime → Change runtime type → L4) and Run all.</p>")
            return None
        parent = self.project / RUNS_RELATIVE
        trained = scan.find_trained_run(parent, self.scan_model)
        rows, printer = [], self._progress_printer("[baselines]")
        if self.display_enabled:
            from IPython.display import HTML, display
            doing = (f"training {', '.join(names)}" if names else
                     "no training (BASELINES is empty): comparing the finished baselines again")
            self._handles = {"status": display(HTML(f"<p>Baselines on the patients of run {escape(trained['run'])}: "
                                                    f"{escape(doing)}…</p>"), display_id=True),
                             "table": display(HTML("<p>Epoch results appear here.</p>"), display_id=True)}

        def progress(event):
            if event.get("event") == "epoch":
                rows.append(event)
                if self.display_enabled:
                    from IPython.display import HTML
                    number = lambda v: "—" if v is None else f"{v:.3f}"
                    self._handles["table"].update(HTML(table_html(
                        ["Model", "Epoch", "LR", "Train objective", "Selection AUROC", "Removal AUROC", "Insertion AUROC"],
                        [[r["model"], r["epoch"], f"{r['learning_rate']:.2g}", number(r["training_objective"]),
                          number(r["validation_selection_auroc"]), number(r["validation_removal_auroc"]),
                          number(r["validation_insertion_auroc"])] for r in rows])))
            elif event.get("event") == "logical_batch":
                if self.display_enabled:
                    from IPython.display import HTML
                    self._handles["status"].update(HTML(f"<p><b>{escape(event['model'])}: epoch {event['epoch']} — "
                                                        f"batch {event['batch']}/{event['batches']}</b></p>"))
            else:
                printer(event)
        folder = self.root / "baselines"
        result = dense.train_baselines(self._store(), trained, folder, names=names, device=device, runs_parent=parent,
                                       progress=progress, **settings)
        self.artifacts["baselines/" + dense.RESULT] = {"sha256": sha256_path(folder / dense.RESULT)}
        self.show_baselines(result)
        return result

    def show_baselines(self, result):
        import matplotlib.pyplot as plt
        number = lambda v: "—" if v is None else f"{v:.2f}"
        operations = ("removal", "insertion")

        def cell(entry):
            ci = entry.get("ci95")
            return number(entry.get("auroc")) + (f" [{ci[0]:.2f}–{ci[1]:.2f}]" if ci else "")
        compute = lambda v: "—" if v is None else (f"{v / 1000:.1f} TMAC" if v >= 1000 else f"{v:.0f} GMAC")
        rows = [(r["label"], cell(r["removal"]), cell(r["insertion"]), compute(r["gmac_per_scan"]),
                 ", ".join(f"{g} {number(v)}" for g, v in sorted((r.get("per_generator") or {}).items())) or "—")
                for r in result["comparison"]]
        signed = lambda d: "—" if not d else (f"{d['difference']:+.2f}" + (
            f" [{d['ci95'][0]:+.2f} to {d['ci95'][1]:+.2f}]" if d.get("ci95") else ""))
        labels_by_name = {r["name"]: r["label"] for r in result["comparison"]}
        differences = [("Run 4 minus " + labels_by_name.get(d["second"], d["second"]), signed(d.get("removal")),
                        signed(d.get("insertion"))) for d in result.get("paired_differences") or []]
        self._html("<h3>Dense baselines against RSVT (validation)</h3>"
                   + table_html(["Model", "Removal AUROC", "Insertion AUROC", "Compute per scan", "AUROC by generator"], rows)
                   + "<p>Brackets are 95% intervals that resample whole patients; 0.5 = chance. Compute is "
                     "multiply-accumulates per scan: for run 4 the crop network scanning the whole scan (the scan "
                     "check's median) plus the scan classifier; for the crop network alone the scan only.</p>"
                   + ("<h4>Paired differences on the same validation patients</h4>"
                      + table_html(["Comparison", "Removal AUROC difference", "Insertion AUROC difference"], differences)
                      + "<p>Each draw resamples whole patients once for both models; an interval above zero means run 4 "
                        "scored higher on these scans.</p>" if differences else "")
                   + "<p>Every checkpoint was chosen on these validation scans, and run 4's design was also shaped by "
                     "several looks at them, so run 4's lead here is optimistic. Test volumes are not opened.</p>"
                   + f"<p><b>Conclusion:</b> {escape(result['interpretation'])}</p>")
        figure, axis = plt.subplots(figsize=(max(6, 1.6 * len(result["comparison"])), 3.8))
        labels = [r["name"] for r in result["comparison"]]
        for j, op in enumerate(operations):
            where = np.arange(len(labels)) + (j - .5) * .38
            values = [r[op].get("auroc") or np.nan for r in result["comparison"]]
            axis.bar(where, values, .38, label=op)
            for x, v, r in zip(where, values, result["comparison"]):  # a row without an interval gets no error bar
                if r[op].get("ci95"):
                    axis.errorbar(x, v, yerr=[[v - r[op]["ci95"][0]], [r[op]["ci95"][1] - v]], fmt="none",
                                  ecolor="black", capsize=3)
        axis.set_xticks(range(len(labels)), labels, fontsize=8, rotation=15)
        axis.axhline(.5, color="grey", linestyle=":")
        axis.set(title="Validation AUROC against authentic scans", ylim=(0, 1))
        axis.grid(alpha=.2)
        axis.legend(fontsize=8)
        figure.tight_layout()
        self._figure(figure, "baselines.png")
        plt.close(figure)
        return rows

    # ------------------------------------------------------------------ the frozen test run
    def plan_test_data(self):
        """What the test store needs: patients, scans, archive passes and space (nothing is downloaded here)."""
        estimate = store_mod.storage_estimate(self.test_selection)
        counts = self.test_selection["counts"]
        status = self.store_status(test=True)
        rows = [("Publisher test patients", counts["patients"].get("test", 0)),
                ("LIDC-IDRI real series", estimate["real_series"]), ("Edited samples", estimate["manipulated_samples"]),
                ("Generators", ", ".join(self.test_selection["generators"])),
                ("Archive pass (the whole archives stream again)",
                 ", ".join(f"{g}: {s} GB" for g, s in estimate["archive_stream_gb"].items())
                 + f" (total {estimate['archive_stream_total_gb']} GB)"),
                ("Estimated Drive storage", f"{estimate['estimated_drive_gb']} GB in {TEST_STORE_RELATIVE}"),
                ("Box rule", self.box_rule() + " (the training store's)"),
                ("Test store now", "complete" if status["complete"] else status["reason"])]
        self._html("<h3>Test data plan (separate from the training store)</h3>" + table_html(["Item", "Value"], rows))
        self._save_json("test_data_plan.json", {"selection_counts": counts, "estimate": estimate, "store_status": status,
                                                "metadata_sha256": self.meta["sha256"]})
        return status

    def run_test(self, *, device=None, archive_sources=None, extracted_root=None, tcia_base=store_mod.TCIA_BASE,
                 **settings):
        """With RUN = "test": build and verify the test store, then (on a GPU) score it once with the frozen models."""
        if self.run != "test":
            self._html(f'<p>Test run skipped (RUN = "{self.run}").</p>')
            return None
        from rsvt.experiments import m3d_test_run as test
        parent = self.project / RUNS_RELATIVE
        found = test.find_scores(parent)
        if found:  # scored once already: show that result, never score again
            return self._show_saved_test(found)
        self.plan_test_data()
        manifest = self.prepare_data(test=True, archive_sources=archive_sources, extracted_root=extracted_root,
                                     tcia_base=tcia_base)
        if manifest is None:
            return None
        device = device or ("cuda" if torch.cuda.is_available() else None)
        if device is None:
            self._html("<p><b>The test data is acquired and verified; no test scan has been scored.</b> Switch to a GPU "
                       "runtime (Runtime → Change runtime type → L4) and Run all with RUN = \"test\": the frozen models "
                       "then score every test scan once (about 1–1½ hours on an L4).</p>")
            return None
        if self.display_enabled:
            from IPython.display import HTML, display
            self._handles["status"] = display(HTML("<p>Checking the frozen files…</p>"), display_id=True)
        report = test.test_run(parent, self._store(), M3DStore(self.test_store_root, self.test_cache_root),
                               self.root / test.FOLDER, device=device, code_commit=self.code_commit,
                               progress=self._progress_printer("[test run]"), **settings)
        self.test_opened, self.test_report = report["test_volumes_opened"], report
        for name in (test.ATTEMPT, test.REPRODUCTION, test.SCORES, test.REPORT):
            self.artifacts[f"{test.FOLDER}/{name}"] = {"sha256": sha256_path(self.root / test.FOLDER / name)}
        self.show_test_run(report)
        return report

    def _show_saved_test(self, found):
        from rsvt.experiments import m3d_test_run as test
        report, computed = test.saved_report(found[0])
        if computed:  # the scoring session stopped after writing its scores: finish its report from them
            self._save_json(f"{test.FOLDER}/{test.REPORT}", report)
        commit = (report.get("code_commit") or "unknown")[:12]
        self._html(f"<p><b>The test set was scored once, in run {escape(found[0].parent.parent.name)} (code {escape(commit)}"
                   "); nothing is scored again.</b>"
                   + (" Its report was computed now from the saved scores, since that session stopped after writing them."
                      if computed else "")
                   + (f" Test scores were also found in {len(found) - 1} later run(s); only the first counts."
                      if len(found) > 1 else "") + "</p>")
        self.test_report = report
        self.show_test_run(report)
        return report

    def show_test_run(self, report):
        import matplotlib.pyplot as plt
        from rsvt.experiments import m3d_test_run as test
        number = lambda v: "—" if v is None else f"{v:.2f}"
        percent = lambda v: "—" if v is None else f"{100 * v:.0f}%"

        def cell(entry):
            ci = entry.get("ci95")
            return number(entry.get("auroc")) + (f" [{ci[0]:.2f}–{ci[1]:.2f}]" if ci else "")
        compute = report["compute"]
        gmac = lambda v: "—" if v is None else (f"{v / 1000:.1f} TMAC" if v >= 1000 else f"{v:.1f} GMAC")
        seconds = lambda n: number(((compute.get("seconds_per_scan") or {}).get(n) or {}).get("median"))
        names = [n for n in test.MODEL_ORDER if n in report["models"]]
        models = report["models"]
        rows = [(report["labels"][n], cell(models[n]["removal"]), cell(models[n]["insertion"]),
                 gmac(compute["gmac_per_scan_median"].get(n)), seconds(n),
                 ", ".join(f"{g} {number(v['all'])}" for g, v in models[n]["per_generator"].items()) or "—")
                for n in names]
        signed = lambda c: "—" if c.get("difference") is None else (f"{c['difference']:+.2f}" + (
            f" [{c['ci95'][0]:+.2f} to {c['ci95'][1]:+.2f}]" if c.get("ci95") else ""))
        comparisons = [(c["role"], "Run 4 minus " + report["labels"][c["second"]], c["operation"], signed(c), c["reading"])
                       for c in report["comparisons"]]
        targets = sorted({k for n in names for k in models[n]["operating_points"]})
        points = [[report["labels"][n]] + [
            f"{percent(p.get('test_authentic_fpr'))} / {percent(p.get('removal_recall'))} / {percent(p.get('insertion_recall'))}"
            for p in (models[n]["operating_points"].get(t, {}) for t in targets)] for n in names]
        data = report["data"]
        scored = data["scored"]
        facts = [("Test patients scored (in the test store)", f"{data['patients_scored']} ({data['patients_in_store']})"),
                 ("Scans scored: authentic / removal / insertion",
                  f"{scored.get('authentic', 0)} / {scored.get('removal', 0)} / {scored.get('insertion', 0)}"),
                 ("Ineligible edited samples (not replaced), by reason",
                  f"{data['ineligible_volumes']}: " + "; ".join(f"{n}× {r}" for r, n in data["ineligible_by_reason"].items())
                  if data["ineligible_volumes"] else "0"),
                 ("Not acquired", "; ".join(f"{n}× {r}" for r, n in data["not_acquired"].items()) or "nothing"),
                 ("Validation scores given again before the test (largest difference)", "; ".join(
                     f"{report['labels'].get(n, n)} {m['max_difference']:.1e}" if m["max_difference"] is not None
                     else f"{report['labels'].get(n, n)} not compared" for n, m in report["reproduction"]["models"].items())),
                 ("Earlier attempts that stopped before scores were written",
                  "; ".join(f"{a['run']} (code {(a.get('code_commit') or '?')[:12]})" for a in report["attempts"]) or "none"),
                 ("Scored", f"in run {report['scored_in']}, code {(report.get('code_commit') or 'unknown')[:12]}, "
                            f"{report['written_utc'][:16]} UTC, on {compute.get('device')}")]
        self._html("<h3>Test run: the frozen models on the publisher's test patients (scored once)</h3>"
                   + table_html(["Model", "Removal AUROC", "Insertion AUROC", "Compute per scan", "Seconds per scan",
                                 "AUROC by generator"], rows)
                   + "<p>Brackets are 95% intervals that resample whole test patients; 0.5 = chance. Compute and time "
                     "cover the whole pipeline per scan (see the plan).</p>"
                   + "<h4>The plan's comparisons (paired on the same test patients)</h4>"
                   + table_html(["Role", "Comparison", "AUROC", "Difference [95% interval]", "Reading"], comparisons)
                   + "<p>Interval above zero: higher; including zero: no clear difference (never “equivalent”); below "
                     "zero: lower. Only the primary and key secondary comparisons support claims; everything else is "
                     "descriptive. Run 3 is a reference.</p>"
                   + "<h4>At thresholds fixed on validation</h4>"
                   + table_html(["Model"] + [f"Flagging {100 * float(t.removeprefix('fpr_')):g}% of validation authentic "
                                              "scans: test FPR / removal recall / insertion recall" for t in targets], points)
                   + table_html(["Test data and checks", "Value"], facts)
                   + f"<p><b>Result:</b> {escape(report['interpretation'])}</p>")
        figure, axes = plt.subplots(1, 2, figsize=(13, 3.9), gridspec_kw={"width_ratios": [3, 2]})
        for j, op in enumerate(("removal", "insertion")):
            where = np.arange(len(names)) + (j - .5) * .38
            values = [models[n][op]["auroc"] if models[n][op]["auroc"] is not None else np.nan for n in names]
            axes[0].bar(where, values, .38, label=op)
            for x, v, n in zip(where, values, names):
                if models[n][op].get("ci95"):
                    low, high = models[n][op]["ci95"]
                    axes[0].errorbar(x, v, yerr=[[v - low], [high - v]], fmt="none", ecolor="black", capsize=3)
        axes[0].set_xticks(range(len(names)), names, fontsize=8, rotation=15)
        axes[0].axhline(.5, color="grey", linestyle=":")
        axes[0].set(title="Test AUROC against authentic scans", ylim=(0, 1))
        axes[0].legend(fontsize=8)
        shown = [c for c in report["comparisons"] if c.get("difference") is not None]
        for i, c in enumerate(shown):
            low, high = c["ci95"] if c.get("ci95") else (c["difference"], c["difference"])
            axes[1].errorbar(c["difference"], i, xerr=[[c["difference"] - low], [high - c["difference"]]], fmt="o",
                             color="C3" if c["role"] == "primary" else "C0", capsize=3)
        axes[1].set_yticks(range(len(shown)), [f"{c['role']}: − {c['second']} ({c['operation']})" for c in shown],
                           fontsize=8)
        axes[1].axvline(0, color="grey", linestyle=":")
        axes[1].invert_yaxis()
        axes[1].set(title="Run 4 minus …, paired AUROC difference", xlabel="AUROC difference")
        for axis in axes:
            axis.grid(alpha=.2)
        figure.tight_layout()
        self._figure(figure, "test_run.png")
        plt.close(figure)
        return rows

    def _archive_comparison_source(self):
        """Keep a private run snapshot from the exact Git checkout, excluding fetched data."""
        import subprocess
        from zipfile import ZipFile
        head = subprocess.check_output(["git", "-C", str(self.code_root), "rev-parse", "HEAD"], text=True).strip()
        if head != self.code_commit:
            raise ValueError("Comparison commit differs from the notebook checkout")
        notebook = "notebooks/01_RSVT_TRAINING.ipynb"
        bundle = subprocess.check_output(["git", "-C", str(self.code_root), "archive", "--format=zip", head,
                                          "src", "configs", "requirements", "scripts/build_active_notebooks.py",
                                          "docs/protocol_decisions.md", notebook])
        with ZipFile(BytesIO(bundle)) as archive:
            snapshot = archive.read(notebook)
        for name, data in (("comparison_source.zip", bundle), (Path(notebook).name, snapshot)):
            path = self.root / name
            path.write_bytes(data)
            if path.read_bytes() != data:
                raise OSError("Comparison source readback failed")
            self.artifacts[name] = {"sha256": sha256_path(path)}

    def run_followup(self, *, device=None, pilot=False, **settings):
        if self.run not in FOLLOWUPS:
            return None
        from rsvt.experiments import m3d_followup as experiment
        parent = self.project / RUNS_RELATIVE
        folder = parent / experiment.ROOT / self.run
        device = device or ("cuda" if torch.cuda.is_available() else None)
        if device is None and not (folder / "scores.json").exists():
            raise RuntimeError("Choose a GPU runtime (preferably A100) and run all again.")
        if not self.fixture_mode:
            self._archive_comparison_source()
        print("Post hoc outputs and restart files:", folder, flush=True)
        report, self.test_opened = experiment.run_experiment(
            parent, self._store(), M3DStore(self.test_store_root, self.test_cache_root),
            self.run, device=device, code_commit=self.code_commit, pilot=pilot,
            progress=lambda msg: print(msg, flush=True), **settings)
        self.followup_report = report
        self._save_json("followup_report.json", report)
        if "pilot" in report:
            print("Training-only timing. No test inference. Set HEXMIL_PILOT_ONLY = False for the full run.")
            print(report["pilot"])
            return report
        def fmt(x):
            return f"{x['value']:.4f}" + (" [%.4f, %.4f]" % tuple(x["ci95"]) if x["ci95"] else "")
        for operation, result in report["operations"].items():
            rows = []
            for name, metric in result["models"].items():
                point = metric["validation_fixed"]["0.05"]
                rows.append((name, fmt(metric["auroc"]), fmt(metric["patient_equal"]),
                             fmt(point["fpr"]), fmt(point.get("sensitivity") or point["sham_alarm_rate"])))
            self._html(table_html([operation, "AUROC", "Patient-weighted AUROC", "FPR", "Edited or sham alert rate"], rows))
            if "outside_changed" in result:
                print(operation, "Outside-only subset:", result["outside_changed"], result.get("outside_subset_paired"))
                print("Sham alerts are on authentic tissue, not nodule edits.")
            for name, metric in result.items():
                if name.startswith("mean_repeat_minus_"):
                    print(operation, name, fmt(metric["auroc"]), "patient-weighted", fmt(metric["patient_equal"]))
            for name, metric in result["paired_differences"].items():
                if name.startswith("hexmil") or name == "logistic minus crop":
                    print(operation, name, fmt(metric["auroc"]))
            if "localization" in result:
                print(operation, "Whole-scan center hits and chance:",
                      {k: fmt(v) for k, v in result["localization"].items()})
        print("Thresholds fixed on validation at the 5% target. Full results in followup_report.json.")
        return report

    def run_authors_comparison(self, *, device=None, **settings):
        """With RUN = "authors_comparison": score the M3Dsynth authors' test images once with the frozen crop network
        (post hoc, plan of 16 Dec 2026), or show the saved result."""
        if self.run != "authors_comparison":
            self._html(f'<p>Comparison with the M3Dsynth paper skipped (RUN = "{self.run}").</p>')
            return None
        from rsvt.experiments import m3d_authors_comparison as comparison
        parent = self.project / RUNS_RELATIVE
        found = comparison.find_scores(parent)
        if found:  # run once: show that result, never score again
            report, computed = comparison.saved_report(found[0], parent)
            if computed:  # the scoring session stopped after writing its scores: finish its report from them
                self._save_json(f"{comparison.FOLDER}/{comparison.REPORT}", report)
            self._html(f"<p><b>The comparison was scored once, in run {escape(found[0].parent.parent.name)}; nothing "
                       "is scored again.</b></p>")
            self.comparison_report = report
            self.show_authors_comparison(report)
            return report
        device = device or ("cuda" if torch.cuda.is_available() else None)
        if device is None:
            self._html("<p><b>No GPU in this runtime, so the comparison waits.</b> Switch to a GPU runtime (Runtime → "
                       "Change runtime type → A100 or L4) and Run all with RUN = \"authors_comparison\".</p>")
            return None
        if self.display_enabled:
            from IPython.display import HTML, display
            self._handles["status"] = display(HTML("<p>Checking the frozen files and the test data…</p>"), display_id=True)
        if not self.fixture_mode:
            self._archive_comparison_source()
        report = comparison.comparison_run(parent, M3DStore(self.test_store_root, self.test_cache_root),
                                           self.metadata_dir / "centers.csv", self.root / comparison.FOLDER,
                                           device=device, code_commit=self.code_commit,
                                           progress=self._progress_printer("[comparison]"), **settings)
        self.comparison_report = report
        self.test_opened = report["data"]["unique_windows"] - report["compute"]["restored_windows"]
        for name in (comparison.ATTEMPT, comparison.SCORES, comparison.REPORT):
            self.artifacts[f"{comparison.FOLDER}/{name}"] = {"sha256": sha256_path(self.root / comparison.FOLDER / name)}
        self.show_authors_comparison(report)
        return report

    def show_authors_comparison(self, report):
        def cell(entry, name, percent):
            if entry is None:
                return "—"
            item = entry[name]
            show = (lambda v: f"{100 * v:.1f}") if percent else (lambda v: f"{v:.2f}")
            return show(item["value"]) + (f" [{show(item['ci95'][0])}–{show(item['ci95'][1])}]" if item["ci95"] else "")

        paper = report.get("paper", {}).get("same_generator", {})

        def rows(keys):
            out = []
            for label, key in keys:
                a, b = report["images"].get(key), report["whole_scans"].get(key)
                theirs = paper.get(key.split(":")[0]) if key.endswith(":all") else None
                out.append([label, (a or {}).get("edited", 0)] + [cell(a, m, p) for m, p in measures]
                           + [f"{theirs['accuracy']:.1f} / {theirs['pd_at_1_percent']:.1f}" if theirs else "—"]
                           + [cell(b, m, p) for m, p in measures])
            return out
        measures = (("accuracy", True), ("pd_at_false_alarm", True), ("auroc", False))
        generators = sorted({k.split(":")[0] for k in report["images"]} - {"all"})
        headers = ["Edited", "Edited images", "Images: accuracy %", "Images: Pd@1% %", "Images: AUROC",
                   "Paper, TruFor (same generator): accuracy % / Pd@1% %", "Whole scans: accuracy %",
                   "Whole scans: Pd@1% %", "Whole scans: AUROC"]
        data = report["data"]
        facts = [("Images scored: authentic / removal / insertion", " / ".join(
                     str(data["scored"].get(k, 0)) for k in ("authentic", "removal", "insertion"))),
                 ("Test patients", data["patients"]),
                 ("Left out, by reason", "; ".join(f"{n}× {r}" for r, n in data["left_out"].items()) or "none"),
                 ("Images where no crop passed the body test (every crop scored)", len(data["images_without_body_crop"])),
                 ("Crops per image (median)", report["compute"]["crops_per_image_median"]),
                 ("Scored", f"in run {report['scored_in']}, code {(report.get('code_commit') or 'unknown')[:12]}, "
                            f"{report['written_utc'][:16]} UTC, on {report['compute']['device']}")]
        self._html("<h3>Comparison with the M3Dsynth paper's detectors (post hoc, run once)</h3>"
                   + "<h4>By generator, both operations pooled (as in the paper's table)</h4>"
                   + table_html(headers, rows([("All generators", "all:all")] + [(g, f"{g}:all") for g in generators]))
                   + "<h4>By operation, all generators</h4>"
                   + table_html(headers, rows([(op, f"all:{op}") for op in ("removal", "insertion")]))
                   + "<p>Images: the authors' test images (64 slices of the full slice around each site; authentic "
                     "images from the unedited scans at the same sites). Whole scans: the frozen test's scores of the "
                     "same crop network. Accuracy: balanced, at probability 0.5. Pd@1%: edited items caught at the "
                     "threshold that flags at most 1% of authentic items. Brackets: 95% intervals resampling test "
                     "patients. Paper: its Table 3 as printed; its detectors were trained on one generator each, and it "
                     "does not say which pristine images set its 1% threshold.</p>"
                   + table_html(["Data", "Value"], facts)
                   + f"<p><b>Result:</b> {escape(report['interpretation'])}</p>")
        if "matched" in report:
            checks, localization = [], []
            for key, pairs in report["matched"].items():
                loc = report["localization"][key]
                delta = report["centered_minus_whole"][key]
                common = report["patient_balanced_common"]["centered_minus_whole"][key]
                checks.append([key, pairs["pairs"], cell(pairs, "concordance", True),
                               cell(pairs, "median_logit_difference", False), cell(delta, "auroc", False),
                               cell(common, "auroc", False)])
                localization.append([key, *[cell(loc, f"{m}_{k}", True)
                                             for k in (1, 5, 16) for m in ("hit", "chance")],
                                     cell(loc, "median_distance_mm", False), cell(loc, "mask_fraction_16", True)])
            operating = []
            for label, entry in [("Centered", report["images"]["all:all"]),
                                 ("Whole", report["whole_scans"]["all:all"])]:
                for target, metric in (("1%", "pd_at_false_alarm"), ("5%", "pd_at_5"), ("10%", "pd_at_10")):
                    op = entry["operating_points"][target]
                    operating.append([label, target, f"{op['false_positives']}/{op['authentic']}",
                                      f"{100 * op['achieved_fpr']:.2f}", cell(entry, metric, True),
                                      f"{entry['partial_auc_0_10']['value']:.4f}"])
            coverage = report["coverage"]
            audit = [[name, v["edited"], v["authentic"], cell(v["metrics"], "auroc", False)]
                     for name, v in report["padding"].items()]
            self._html("<h4>Matched authentic windows and paired differences</h4>"
                       "<p>Each edit is compared with the same unedited region. AUROC differences subtract the "
                       "whole-scan result from the centered result. The last column gives patients equal weight "
                       "within each class on shared cases.</p>"
                       + table_html(["Group", "Pairs", "Concordance %", "Median logit change", "AUROC difference",
                                     "Patient-balanced difference"], checks)
                       + "<h4>Localization within centered windows</h4>"
                       + table_html(["Group", "Top 1 %", "Chance %", "Top 5 %", "Chance %", "Top 16 %", "Chance %",
                                     "Median distance (mm)", "Top 16 mask coverage %"], localization)
                       + "<h4>Thresholds estimated on authentic test items</h4>"
                       + table_html(["Setting", "Target FPR", "False alerts", "Actual FPR %", "Detection %",
                                     "Raw partial AUC (0–0.10)"], operating)
                       + "<h4>Window coverage</h4>" + table_html(["Window", "Edited", "Authentic", "AUROC"], audit)
                       + f"<p>Of {coverage['edited']} edited windows, {coverage['center_inside']} contain the center "
                         f"and {coverage['full_mask_inside']} contain the full mask. Mean padding across windows "
                         f"was {100 * coverage['mean_padding_fraction']:.2f}%. Verified windows restored from "
                         f"checkpoints: {report['compute']['restored_windows']} of {data['unique_windows']}.</p>")
        return report

    def train_when_ready(self, diagnostics=None):
        """Train (or resume) on a GPU unless a data check blocks it; on a CPU runtime explain the next step."""
        if self.run in FOLLOWUPS:
            self._html("<p>Section 12 handled this experiment. The original training workflow is skipped.</p>")
            return None
        if self.run != "train":
            self._html(f'<p><b>No training in this run</b> (RUN = "{self.run}"). Set RUN = "train" in section 1 to '
                       "train the model.</p>")
            return None
        if self.config["training"]["device"] == "cuda" and not torch.cuda.is_available():
            self._html("<p><b>No GPU in this runtime, so training waits.</b> The dataset and its checks are saved. "
                       "Switch to a GPU runtime (Runtime → Change runtime type → L4) and Run all; training starts, "
                       "or resumes, automatically.</p>")
            return None
        problems = (diagnostics or {}).get("problems") or []
        if problems:
            self._html("<p><b>Training was not started</b> because a data check failed: " + escape("; ".join(problems))
                       + ". Look at section 9 before training on this dataset.</p>")
            return None
        return self.train()

    def train(self):
        if self.config["training"]["device"] == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("GPU not detected. Select a Colab GPU kernel; data checks are already saved.")
        if self.display_enabled:
            from IPython.display import HTML, display
            self._handles = {"status": display(HTML("<p>Preparing training…</p>"), display_id=True),
                             "table": display(HTML("<p>Epoch results appear here.</p>"), display_id=True),
                             "curves": display(HTML("<p>Learning curves appear after the first epoch.</p>"), display_id=True)}
        summary_path = self.training_dir / "summary.json"
        if summary_path.exists():
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            if summary.get("training_finished"):
                self._html("<p><b>This session already finished training; showing saved results.</b></p>")
                return summary
        summary = trainer.run_training(self.store_root, self.cache_root, self.config, self.training_dir,
                                       resume=(self.training_dir / "run_contract.json").exists(),
                                       progress=self._train_progress,
                                       pretrained=Path(self.fine_init["folder"]) if self.fine_init else None)
        return summary

    def show_history(self):
        path = self.training_dir / "history.json"
        if not path.exists():
            self._html("<p>No epoch has completed yet.</p>")
            return []
        rows = json.loads(path.read_text(encoding="utf-8"))
        self._html(self._history_html(rows))
        import matplotlib.pyplot as plt
        figure = self._curves(rows)
        self._figure(figure, "learning_curves.png")
        plt.close(figure)
        return rows

    def show_results(self):
        path = self.training_dir / "summary.json"
        if not path.exists():
            self._html("<p>Training results are not available yet. No scores are invented.</p>")
            return None
        summary = json.loads(path.read_text(encoding="utf-8"))
        m = summary["validation_metrics"]
        number = lambda v, p=False: "—" if v is None else (f"{100 * v:.1f}%" if p else f"{v:.3f}")
        site = m.get("with_site_crop") or {}
        recall = m.get("router_recall_by_operation") or {}
        rows = [("Validation volumes (authentic / manipulated)", f"{m['authentic']} / {m['manipulated']}"),
                ("Selected epoch", summary["best_epoch"] or "none beat chance; last epoch shown"),
                ("Selection AUROC (mean of removal and insertion)", number(m.get("selection_auroc"))),
                ("Tamper AUROC", number(m["tamper_auroc"])),
                ("Removal (FB) vs authentic AUROC", number(m["removal_auroc"])),
                ("Insertion (FM) vs authentic AUROC", number(m["insertion_auroc"])),
                ("Worst-generator AUROC", number(m["worst_generator_auroc"])),
                ("Removal vs insertion accuracy", number(m.get("removal_vs_insertion_accuracy"), True)),
                ("Router recall@K (an edited cell among selected crops)", number(m.get("router_recall_at_k"), True)),
                ("Router recall@K, removal / insertion",
                 f"{number(recall.get('removal'), True)} / {number(recall.get('insertion'), True)}"),
                ("Edit-mask Dice on selected crops at edited cells", number(m.get("mask_dice_on_hit_crops"))),
                ("Diagnostic: tamper AUROC with the edit's crop added (removal / insertion)",
                 f"{number(site.get('tamper_auroc'))} ({number(site.get('removal_auroc'))} / "
                 f"{number(site.get('insertion_auroc'))})"),
                ("Diagnostic: the edit's crop alone, crop-network AUROC (removal / insertion)",
                 f"{number(site.get('crop_tamper_auroc'))} ({number(site.get('crop_removal_auroc'))} / "
                 f"{number(site.get('crop_insertion_auroc'))})")]
        pairs = summary.get("fixed_pairs")
        if pairs:
            start = json.loads((self.training_dir / "fine_init.json").read_text(encoding="utf-8"))["at_start"]
            share = lambda scores, op: number((scores.get(op) or {}).get("paired_accuracy"), True)
            rows.append(("Diagnostic: fixed validation pairs, edited crop above its unedited twin (removal / insertion), "
                         "selected epoch vs pretrained start",
                         f"{share(pairs, 'removal')} / {share(pairs, 'insertion')} vs "
                         f"{share(start, 'removal')} / {share(start, 'insertion')}"))
        for name, point in m["operating_points"].items():
            rows.append((f"Removal / insertion recall at {name.replace('fpr_', '')} FPR (threshold from these authentic cases)",
                         f"{number(point['removal_recall'], True)} / {number(point['insertion_recall'], True)}"))
        self._html("<h3>Selected model — validation</h3>" + table_html(["Metric", "Value"], rows))
        self._html(table_html(["Generator", "AUROC vs authentic"], [(g, number(v)) for g, v in m["per_generator_auroc"].items()]))
        self._html("<p>Operating points are exploratory: the thresholds come from the same validation authentic volumes. "
                   "The diagnostic rows add one crop at the edit (for authentic scans, at one of their real sites); the gap "
                   "between them and the router-only rows is what crop selection loses. They are not detection results "
                   "and are not used to choose the checkpoint. Test volumes are not acquired or opened.</p>")
        labels_path = self.training_dir / "label_check.json"
        if labels_path.exists():
            groups = json.loads(labels_path.read_text(encoding="utf-8"))["groups"]
            median = lambda g, k: number((g[k] or {}).get("median"))
            self._html("<h4>Training labels: changed voxels compared with the author mask (medians)</h4>" + table_html(
                ["Operation", "Volumes", "Share of mask changed", "Share of edit inside mask", "Edit depth / mask depth",
                 "Slices changed within the edit"],
                [(op, g["volumes"], median(g, "mask_changed"), median(g, "changed_in_mask"), median(g, "depth_ratio"),
                  median(g, "changed_slice_fill")) for op, g in groups.items() if ":" not in op]))
        self._save_json("results_overview.json", {"validation": m, "best_epoch": summary["best_epoch"],
                                                  "test": {"status": "not_acquired_reserved", "volumes_opened": 0}})
        return summary

    def show_test_status(self):
        """Where the test set stands: acquired into its own store or not, scored once or not (reads records only)."""
        from rsvt.experiments import m3d_authors_comparison as compare
        from rsvt.experiments import m3d_test_run as test
        found = test.find_scores(self.project / RUNS_RELATIVE)
        compared = compare.find_scores(self.project / RUNS_RELATIVE)
        path = self.test_store_root / "manifest.json"
        if path.exists():
            manifest = json.loads(path.read_text(encoding="utf-8"))
            eligible = [v for v in manifest["volumes"] if v["eligible"]]
            acquired = (f"acquired and verified in {TEST_STORE_RELATIVE}: {len(eligible)} eligible scans "
                        f"({sum(v['kind'] == 'authentic' for v in eligible)} authentic) from "
                        f"{len({v['patient_id'] for v in manifest['volumes']})} patients")
        else:
            acquired = "not acquired"
        rows = [("Publisher test patients", sum(split == "test" for split in self.meta["split_of"].values())),
                ("Test store (separate from the training store)", acquired),
                ("Scored", f"once, in run {found[0].parent.parent.name}" if found else "not yet"),
                ("Comparison with the M3Dsynth paper (post hoc)",
                 f"scored once, in run {compared[0].parent.parent.name}" if compared else "not yet"),
                ("Test scans (or comparison images) scored in this session", self.test_opened),
                ("Rule", "Scored once by RUN = \"test\" with the frozen models, thresholds and code; nothing about the "
                         "models changes afterwards (docs/protocol_decisions.md, 1 Dec 2026)")]
        self._html(table_html(["Test set", "Status"], rows))
        return rows

    def verify_saved(self):
        summary = self.training_dir / "summary.json"
        text = f"# RSVT coarse-to-fine session\n\nOutput: `{self.root}`\n\nStore: `{self.store_root}`\n\n"
        verification = self.root / "dataset_verification.json"
        if verification.exists():
            record = json.loads(verification.read_text(encoding="utf-8"))
            text += ("Dataset: every stored file was read back against its checksum in this run.\n\n"
                     if record.get("full_readback", True) else
                     f"Dataset: full read-back skipped (RECHECK_DATASET = False); run {record['reused_full_readback']['run']} "
                     "read the same manifest back in full, and each file opened here was checked when loaded.\n\n")
        if self.fine_init:
            text += (f"Crop network started from the weights pretrained in run {self.fine_init['run']} "
                     f"(SHA-256 {self.fine_init['sha256']}).\n\n")
        if summary.exists():
            m = json.loads(summary.read_text(encoding="utf-8"))["validation_metrics"]
            text += (f"Validation tamper AUROC {m['tamper_auroc']}; removal AUROC {m['removal_auroc']}; "
                     f"insertion AUROC {m['insertion_auroc']}; worst generator {m['worst_generator_auroc']}.\n\n")
            if m.get("with_site_crop"):
                text += (f"Diagnostic with the edit's crop added: tamper AUROC {m['with_site_crop']['tamper_auroc']}; "
                         f"that crop alone {m['with_site_crop']['crop_tamper_auroc']}.\n\n")
        elif self.followup_report:
            text += f"Post hoc {self.run}. See followup_report.json. The frozen test is unchanged.\n\n"
        elif self.run == "train":
            text += "Training has not completed yet.\n\n"
        else:
            text += f'No model training in this session (RUN = "{self.run}").\n\n'
        check = self.root / "crop_check" / "crop_check.json"
        if check.exists():
            text += "Crop learning check: " + json.loads(check.read_text(encoding="utf-8"))["interpretation"] + "\n\n"
        pretrain = self.root / "pretrain_check" / "pretrain_check.json"
        if pretrain.exists():
            text += ("Crop pretraining check: " + json.loads(pretrain.read_text(encoding="utf-8"))["interpretation"]
                     + "\n\n")
        scan = self.root / "scan_check" / "scan_check.json"
        if scan.exists():
            record = json.loads(scan.read_text(encoding="utf-8"))
            text += (f"Scan check of run {record['model']['run']} (epoch {record['model']['epoch']}): "
                     + record["interpretation"] + "\n\n")
        negatives = self.root / "hard_negative_check" / "hard_negative_check.json"
        if negatives.exists():
            record = json.loads(negatives.read_text(encoding="utf-8"))
            text += (f"Hard-negative check of run {record['model']['run']} (epoch {record['model']['epoch']}): "
                     + record["interpretation"] + "\n\n")
        run4 = self.root / "place_training" / "place_training.json"
        if run4.exists():
            record = json.loads(run4.read_text(encoding="utf-8"))
            text += (f"Run 4 (run {record['model']['run']} with the crop network of {record['crop_weights']['run']}): "
                     + record["interpretation"] + "\n\n")
        dense = self.root / "baselines" / "baselines.json"
        if dense.exists():
            record = json.loads(dense.read_text(encoding="utf-8"))
            text += (f"Dense baselines ({', '.join(record['trained_here'])}) on the patients of run {record['model']['run']}: "
                     + record["interpretation"] + "\n\n")
        if self.test_report:
            text += (f"Test run (scored once, in run {self.test_report['scored_in']}"
                     + ("" if self.test_report["scored_in"] == self.root.name else "; shown again here, not rescored")
                     + "): " + self.test_report["interpretation"] + "\n\n")
        if self.comparison_report:
            text += (f"Comparison with the M3Dsynth paper (post hoc, scored once, in run "
                     f"{self.comparison_report['scored_in']}"
                     + ("" if self.comparison_report["scored_in"] == self.root.name else "; shown again here, not rescored")
                     + "): " + self.comparison_report["interpretation"] + "\n\n")
        verification = self.root / "test_dataset_verification.json"
        if verification.exists():
            counts = json.loads(verification.read_text(encoding="utf-8"))["counts"]["volumes"]
            text += ("Test store: verified in this session (" + ", ".join(f"{k} {v}" for k, v in sorted(counts.items()))
                     + ").\n\n")
        if self.comparison_report and "matched" in self.comparison_report:
            report = self.comparison_report
            text += "### Matched windows and localization\n\n"
            text += "| Group | Pairs | Concordance | Median logit change | Top 1 | Chance | Top 5 | Top 16 | Median mm |\n"
            text += "|---|---:|---:|---:|---:|---:|---:|---:|---:|\n"

            def interval(item):
                ci = item["ci95"]
                return f"{item['value']:.3f}" + (f" [{ci[0]:.3f}, {ci[1]:.3f}]" if ci else "")

            for key, matched in report["matched"].items():
                loc = report["localization"][key]
                metrics = [matched["concordance"], matched["median_logit_difference"]]
                metrics.extend(loc[m] for m in ("hit_1", "chance_1", "hit_5", "hit_16", "median_distance_mm"))
                text += f"| {key} | {matched['pairs']} | " + " | ".join(map(interval, metrics)) + " |\n"
            text += "\n### Centered and whole-scan performance\n\n"
            text += "| Group | Setting | AUROC | Balanced accuracy | Pd@1% | Pd@5% | Pd@10% | Raw partial AUC |\n"
            text += "|---|---|---:|---:|---:|---:|---:|---:|\n"
            for key in report["images"]:
                for name in ("images", "whole_scans", "centered_minus_whole", "patient_balanced_common"):
                    table = report[name]
                    entry = table["centered_minus_whole"][key] if name == "patient_balanced_common" else table[key]
                    fields = ("auroc", "accuracy", "pd_at_false_alarm", "pd_at_5", "pd_at_10", "partial_auc_0_10")
                    text += f"| {key} | {name} | " + " | ".join(interval(entry[m]) for m in fields) + " |\n"
            text += ("\nThe patient-balanced row is the centered minus whole difference on common cases. "
                     "Thresholds use authentic test scores. Brackets give 95% patient-bootstrap intervals.\n")
            text += f"\nVerified windows in the full comparison {report['data']['unique_windows']}.\n"
        else:
            text += f"Test scans scored in this session: {self.test_opened}.\n"
        (self.root / "run_overview.md").write_text(text, encoding="utf-8")
        if (self.root / "run_overview.md").read_text(encoding="utf-8") != text:
            raise OSError("Run report readback failed")
        if self.training_dir.exists() and (self.training_dir / "summary.json").exists():
            trainer.persist_receipt(self.training_dir)
        records = {}
        for path in sorted(self.root.rglob("*")):
            if path.is_file() and path.name != "notebook_receipt.json" and path.suffix in (".json", ".toml", ".md", ".png", ".pt", ".zip", ".ipynb"):
                records[path.relative_to(self.root).as_posix()] = {"sha256": sha256_path(path), "bytes": path.stat().st_size}
        write_json(self.root / "notebook_receipt.json", {"schema_version": "m3d_notebook_receipt_v1", "files": records,
                                                         "test_volumes_opened": self.test_opened})
        for name, info in records.items():
            if sha256_path(self.root / name) != info["sha256"]:
                raise OSError("Drive readback mismatch: " + name)
        self._html("<p><b>Saved and verified in Google Drive:</b><br>" + escape(str(self.root)) + "</p>")
        return records


def create_session(project, code_root, **settings):
    return M3DNotebookSession(project, code_root, **settings)
