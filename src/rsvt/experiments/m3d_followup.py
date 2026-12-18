"""Isolated, resumable post hoc analyses. Never call the frozen scoring entry point."""

from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path

import torch

from rsvt.data.m3dsynth_store import digest_json, sha256_path, write_json
from rsvt.experiments import m3d_authors_comparison as comparison
from rsvt.experiments import m3d_followup_stats as stats
from rsvt.experiments import m3d_place_training as places
from rsvt.experiments import m3d_test_run as test
from rsvt.training.checkpoint import load_checkpoint, save_checkpoint
from rsvt.utils.reproducibility import seed_everything

RUNS = ("seed_repeats", "trace_controls", "published_detector")
ROOT = "posthoc_v1"
FORMAT = "rsvt_followup_v1"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def grouped(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["series_key"]].append(row)
    return sorted(groups.items())


class Journal:
    """One stable Drive folder per experiment. Commit the checksum after writing each payload."""

    def __init__(self, parent, run, plan):
        if run not in RUNS:
            raise ValueError("Unknown follow-up")
        self.root = Path(parent) / ROOT / run
        self.plan = {**plan, "run": run, "format": FORMAT}
        self.binding = digest_json(self.plan)
        path = self.root / "plan.json"
        if path.exists():
            if digest_json(read(path)) != self.binding:
                raise ValueError(
                    "Run plan changed. Resume the pinned commit with the original inputs."
                )
        else:
            write_json(path, self.plan)

    def get(self, key):
        path = self.root / (key + ".json")
        if not path.exists():
            return None
        result = read(path)
        if (
            result["binding"] != self.binding
            or result["key"] != key
            or digest_json(result["data"]) != result["sha256"]
        ):
            raise ValueError("Follow-up receipt mismatch: " + key)
        return result["data"]

    def put(self, key, data):
        if self.get(key) is not None:
            raise FileExistsError(key)
        write_json(
            self.root / (key + ".json"),
            {"binding": self.binding, "key": key, "sha256": digest_json(data), "data": data},
        )
        return self.get(key)

    def save(self, key, epoch, **state):
        path = self.root / (key + ".pt")
        receipt = save_checkpoint(
            path,
            dict(
                format_version=FORMAT, contract_sha256=self.binding, key=key, epoch=epoch, **state
            ),
        )
        if sha256_path(path) != receipt["sha256"] or read(path.with_suffix(".pt.json")) != receipt:
            raise OSError("Checkpoint readback failed: " + key)

    def load(self, key):
        path = self.root / (key + ".pt")
        if not path.with_suffix(".pt.json").exists():
            return None
        state = load_checkpoint(path, self.binding, expected_format=FORMAT)
        if state["key"] != key:
            raise ValueError("Wrong checkpoint: " + key)
        return state

    def latest(self, prefix):
        # Alternate epoch slots. A disconnect between replacing bytes and the receipt
        # can leave the previous slot as the only valid one.
        paths = [self.root / f"{prefix}_{i}.pt.json" for i in range(2)]
        states, errors = [], []
        for i, path in enumerate(paths):
            if path.exists():
                try:
                    states.append(self.load(f"{prefix}_{i}"))
                except (ValueError, OSError) as exc:
                    errors.append(exc)
        if not states and errors:
            raise errors[0]
        return max(states, key=lambda s: s["epoch"], default=None)


def packet(original):
    names = {"rsvt": test.RUN4_NAME, "crop": test.CROP_NAME}
    return {
        "volumes": original["volumes"],
        "scores": {k: original["scores"][n] for k, n in names.items()},
        "thresholds": {
            k: stats.fixed_points(original["validation_authentic"][n]) for k, n in names.items()
        },
        "training": {},
        "localization": {},
        "outside": {},
    }


def frozen_model(record, device):
    paths = record["paths"]
    model = test.CoarseToFineRSVT(**record["config"]["model"])
    model.load_state_dict(test._weights(paths["run4_weights"], places.STATE_FORMAT)["model"])
    expected = test._weights(paths["crop_weights"], test.WEIGHTS_FORMAT)["fine"]
    if any(not torch.equal(expected[k], v) for k, v in model.fine.state_dict().items()):
        raise ValueError("Frozen crop network mismatch")
    return model.to(device).eval().requires_grad_(False)


def check_cohort(original, rows, train, val):
    unique = {v["volume_id"]: v for v in rows}
    if (
        len(unique) != len(rows)
        or len(rows) != len(original["volumes"])
        or set(unique) != {v["volume_id"] for v in original["volumes"]}
    ):
        raise ValueError("Cohort size or unique IDs changed")
    for row in original["volumes"]:
        if row["volume_id"] not in unique or any(
            unique[row["volume_id"]][k] != v for k, v in row.items()
        ):
            raise ValueError("Follow-up cohort differs from the frozen test")
    if {v["patient_id"] for v in train} & {v["patient_id"] for v in val}:
        raise ValueError("Training and validation patients overlap")


def run_experiment(
    parent,
    train_store,
    test_store,
    run,
    *,
    device,
    code_commit,
    progress=print,
    frozen=test.FROZEN,
    specs=None,
    test_scores=comparison.TEST_SCORES,
    draws=2000,
    pilot=False,
):
    parent = Path(parent)
    if not code_commit:
        raise ValueError("An exact checkout is required")
    original = comparison.check_inputs(parent, test_store, test_scores)
    record = test.verify_frozen(parent, frozen, specs)
    if sha256_path(train_store.root / "manifest.json") != record["contract"]["manifest_sha256"]:
        raise ValueError("Training manifest differs from the frozen run")
    test.check_test_store(test_store, train_store)
    config = record["config"]
    train, val = places.trainer.build_datasets(train_store, config)
    rows = test._dataset(test_store, "test", config, None).rows
    check_cohort(original, rows, train.rows, val.rows)
    journal = Journal(
        parent,
        run,
        {
            "code_commit": code_commit,
            "test_sha256": test_scores["sha256"],
            "files": record["files"],
            "training": record["contract"]["manifest_sha256"],
            "resamples": draws,
            "post_hoc": True,
        },
    )
    data = journal.get("scores")
    report = journal.get("report")
    if report is not None:
        if data is None or report["scores_sha256"] != digest_json(data):
            raise ValueError("Missing or mismatched score payload")
        return report, 0
    opened = 0
    if data is None:
        if device is None:
            raise RuntimeError("Select a GPU runtime for the first run")
        seed_everything(13, config["training"]["threads"])
        torch.use_deterministic_algorithms(True, warn_only=True)
        device = torch.device(device)
        data = packet(original)
        jobs = grouped(rows)
        if run == "seed_repeats":
            from .m3d_repeats import train_repeats

            score = train_repeats(journal, record, train_store, train, val, data, device, progress)
        elif run == "trace_controls":
            from .m3d_traces import trace_scorer

            score = trace_scorer(frozen_model(record, device), config, data, device)
        else:
            from .m3d_hexmil import train_hexmil

            if pilot and journal.get("pilot") is not None:
                return {"run": run, "pilot": journal.get("pilot")}, 0
            score = train_hexmil(
                journal, record, train_store, train, val, data, device, progress, pilot=pilot
            )
            if pilot:
                return {"run": run, "pilot": score}, 0
        # Model choices and validation thresholds are fixed before any test inference.
        lock = {"training": data["training"], "thresholds": data["thresholds"]}
        saved = journal.get("selection")
        if saved is None:
            journal.put("selection", lock)
        elif digest_json(saved) != digest_json(lock):
            raise ValueError("Selection changed since the first attempt")
        for i, (key, members) in enumerate(jobs):
            tag = f"series/{i:04d}"
            part = journal.get(tag)
            if part is None:
                part = score(test_store, key, members)
                part = journal.put(tag, part)
                opened += len(members)
            if set(part) != {v["volume_id"] for v in members}:
                raise ValueError("Series checkpoint has different volume IDs")
            for vid, entry in part.items():
                if set(entry["scores"]) != set(data["thresholds"]) - {"crop", "rsvt"}:
                    raise ValueError("Incomplete series scores")
                for name, value in entry["scores"].items():
                    data["scores"].setdefault(name, {})[vid] = value
                for field in ("localization", "outside", "reproduction"):
                    if field in entry:
                        data.setdefault(field, {})[vid] = entry[field]
            if i % 5 == 0 or i + 1 == len(jobs):
                progress(
                    f"{run}: {i + 1}/{len(jobs)} series verified, {opened} volumes scored this session"
                )
        comparison.check_inputs(parent, test_store, test_scores)
        data = journal.put("scores", data)
    report = stats.analyze(data, draws)
    if "reproduction" in data:
        report["max_absolute_reproduction_error"] = max(data["reproduction"].values())
    report.update(
        run=run,
        code_commit=code_commit,
        completed_utc=datetime.now(timezone.utc).isoformat(),
        training=data["training"],
        scores_sha256=digest_json(data),
        frozen_test_sha256=test_scores["sha256"],
    )
    return journal.put("report", report), opened
