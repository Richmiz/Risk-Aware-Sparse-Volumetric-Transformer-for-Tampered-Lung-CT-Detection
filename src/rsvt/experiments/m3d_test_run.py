"""The frozen test run: every frozen model scores the publisher's test patients once (plan of 1 December 2026).

The plan is in docs/protocol_decisions.md ("Frozen test plan", amendment of 1 December 2026); it was written before
any test patient was acquired. This module carries it out. It adds only checks and the details the plan left open,
recorded in the same file ("Test run implementation"):

1. Run once. If test scores exist in any run of the project, nothing is scored again: the saved result is shown,
   and its report is finished from the saved scores if a session stopped after writing them. A run that fails before
   scores are written may be repeated unchanged; every attempt is recorded with its code commit.
2. Frozen files. Each model's weights must match the SHA-256 in the plan. The validation predictions that fix each
   model's thresholds must match the SHA-256 in their run's receipt of 30 November 2026 (run 3 has no receipt; its
   file is held to the checksum read from Drive on 1 December). Run 4 must hold the frozen crop network unchanged, and
   run 4 and the baselines must have been trained from run 3's configuration.
3. Test data. The test store (a folder of its own, built by the notebook with the training store's code and rules)
   must hold every publisher test patient and nothing else, no patient of the training store, under the training
   store's box rule.
4. Reproduction. Before any test scan is opened, every model scores the validation scans of 10 validation patients
   again, and the largest difference from its saved validation scores is recorded and reported (within 1e-3 or
   not). It does not stop the run (changed 3 December 2026: run 3, validated on an L4, differed by 0.00106 on an RTX
   PRO 6000 and stopped the first attempt before any test scan was opened).
5. Scores, from the same code paths as on validation: run 4 = the crop network scans the whole scan (48 mm crops half
   a crop apart, the body test on the scan's own coarse view) and the scan classifier reads its top 16 distinct
   places (tamper probability); the crop network alone = the largest crop logit of that same scan; the dense baselines
   = their whole-scan views and one forward pass (tamper probability); run 3 = its router's 16 crops (reference).
   An edited scan reuses its real series' crop scores outside the changed voxels, which gives the same scores as
   scoring every crop of the edited scan (tested), as on validation.
6. Compute: multiply-accumulates per scan (median) counted as on validation, and wall time per scan on this GPU for
   the whole pipeline (whole-scan view, scan or forward pass, scan classifier), median over 20 authentic test scans
   after one warm-up scan.
7. `test_scores.json` is written and read back; from then on nothing changes. The analysis (`test_report.json`) reads
   only that file: AUROC with patient-level 95% intervals, the primary, key secondary and secondary paired differences
   with the plan's wording, AUROC by generator, and recall at the thresholds that flagged 5% and 10% of each model's
   validation authentic scans, with the observed test false-positive rate.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import copy
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import time

import numpy as np
import torch

from rsvt.data.m3dsynth_dataset import COARSE_SHAPE, AreaResampler, M3DDataset
from rsvt.data.m3dsynth_store import digest_json, sha256_path, write_json
from rsvt.experiments import m3d_baselines as dense
from rsvt.experiments import m3d_place_training as places
from rsvt.experiments import m3d_scan_check as scan
from rsvt.experiments.m3d_pretrain_check import WEIGHTS_FORMAT
from rsvt.models.coarse_to_fine import CoarseToFineRSVT, compute_estimate
from rsvt.training import coarse_to_fine as trainer
from rsvt.training.checkpoint import load_checkpoint
from rsvt.utils.reproducibility import seed_everything

SCHEMA = "m3d_test_run_v1"
FOLDER, SCORES, REPORT = "test", "test_scores.json", "test_report.json"
ATTEMPT, REPRODUCTION = "attempt.json", "validation_reproduction.json"
OPERATIONS = ("removal", "insertion")

RUN3, RUN4 = "c2f_20261127T120709_566644Z", "c2f_20261130T130007_758462Z"
CROP_RUN, DENSE_RUN = "c2f_20261130T104011_300487Z", "c2f_20261130T154034_907587Z"
RUN4_NAME, CROP_NAME, RUN3_NAME = "rsvt_run4", "crop_network_alone", "rsvt_run3_router"
DENSE = ("resnet3d_192", "vit3d_96", "resnet3d_96")
MODEL_ORDER = (RUN4_NAME, CROP_NAME, *DENSE, RUN3_NAME)
LABELS = {RUN4_NAME: "RSVT run 4 (crop network's 16 places)", CROP_NAME: "Crop network alone (largest crop score)",
          "resnet3d_192": "3D ResNet-50, 192³ view", "vit3d_96": "3D ViT, 96³ view", "resnet3d_96": "3D ResNet-50, 96³ view",
          RUN3_NAME: "RSVT run 3 (router's 16 crops; reference)"}


def _file(run, path, sha256, epoch=None):
    return {"run": run, "path": path, "sha256": sha256, **({"epoch": epoch} if epoch else {})}


# Weights: the SHA-256 values of the frozen plan. Validation predictions and results: their runs' receipts of
# 30 Nov 2026 (run 3's predictions, which have no receipt: the checksum of the file read from Drive on 1 Dec 2026).
FROZEN = {
    "run4_weights": _file(RUN4, "place_training/best.pt",
                          "b6c8cf720edc7d7d408ff753867945a0bee5838b9f76e85614d4a96c78f2ed91", 30),
    "run4_result": _file(RUN4, "place_training/place_training.json",
                         "edbb7b8c47de6dc1ebef795df04ed67cb4e482bdea7913f5e99b99d3516304f5"),
    "run4_validation": _file(RUN4, "place_training/best_validation_predictions.json",
                             "3d3f26821c61e35800345e1746776dc90e293c5ec10194a3b2b2bd9ef8eb2bec"),
    "crop_weights": _file(CROP_RUN, "hard_negative_check/crop_network.pt",
                          "53ed0aa8ebb549bd0ed5918b73459468bc2e58f0f36694b4de1aec861235849d"),
    "crop_validation": _file(CROP_RUN, "hard_negative_check/hard_negative_check_volumes.json",
                             "fc576909e317ffa90cc7e800730a8f318952f45d65ea335e4b8d74550786e6ee"),
    "run3_weights": _file(RUN3, "training/best.pt", "740aaf693baa7260d82238784c6bc9d17a2fb75ad88ad7ffc490e7e152fb7412", 12),
    "run3_validation": _file(RUN3, "training/best_validation_predictions.json",
                             "74e9ca383f958dd1c8635d95e700591ac7d27a09b9434a24dcd59609c52faa13"),
    "resnet3d_192_weights": _file(DENSE_RUN, "baselines/resnet3d_192/best.pt",
                                  "3485d3d5f97f7a976d6bbed0fc92a60c33ff9aef1d53e9ca96f4e392fe0576ed"),
    "resnet3d_192_result": _file(DENSE_RUN, "baselines/resnet3d_192/result.json",
                                 "a038ac67c6ac7428d727636dba57deb02de6c2371f9fff8e2eb7c4a6f336bb72"),
    "resnet3d_192_validation": _file(DENSE_RUN, "baselines/resnet3d_192/best_validation_predictions.json",
                                     "cd8bd6bb67fc647f6c41a336bf7df88903f00b6e9538411bfb4eb590460caddc"),
    "vit3d_96_weights": _file(DENSE_RUN, "baselines/vit3d_96/best.pt",
                              "7f49a461baeb2f310d3389bcc4f82599d752bb369b9073f43a2d170ad8e83129"),
    "vit3d_96_result": _file(DENSE_RUN, "baselines/vit3d_96/result.json",
                             "550dc4ec36fa2cf815d62e5e77e8e2297e4b534c58be9f465313af3563dd6ed2"),
    "vit3d_96_validation": _file(DENSE_RUN, "baselines/vit3d_96/best_validation_predictions.json",
                                 "b041e6d1031d2582e6bb3fc90659d0050a73b3fc18029ab92958af762d0467ee"),
    "resnet3d_96_weights": _file(DENSE_RUN, "baselines/resnet3d_96/best.pt",
                                 "babdb20c5910c3e7c443c2e96b1c43a1403f3eee755dab336163087193a0e506"),
    "resnet3d_96_result": _file(DENSE_RUN, "baselines/resnet3d_96/result.json",
                                "64ad503085c072504d68f914e36e9a69296a823048ea55e344a3b5d8f2800b9b"),
    "resnet3d_96_validation": _file(DENSE_RUN, "baselines/resnet3d_96/best_validation_predictions.json",
                                    "6e03277c956dfee6721abc78ef8c9f4dea28abc6bb3bda51ec616f54b20d2fb7"),
}

# The plan's comparisons; only the primary and key secondary ones support claims.
COMPARISONS = (
    {"name": "primary", "role": "primary", "first": RUN4_NAME, "second": "resnet3d_192", "operation": "removal"},
    {"name": "transformer_removal", "role": "key secondary", "first": RUN4_NAME, "second": CROP_NAME,
     "operation": "removal"},
    {"name": "transformer_insertion", "role": "key secondary", "first": RUN4_NAME, "second": CROP_NAME,
     "operation": "insertion"},
    {"name": "insertion_dense", "role": "secondary", "first": RUN4_NAME, "second": "vit3d_96", "operation": "insertion"},
)
SETTINGS = {"places": 16, "stride_fraction": .5, "batch": 16, "resamples": 2000, "seed": 13, "fpr_targets": (.05, .10),
            "reproduction_patients": 10, "tolerance": 1e-3, "timing_scans": 20}


class ScoresExist(RuntimeError):
    """The test set was scored already; it is never scored again."""

    def __init__(self, path):
        super().__init__(f"Test scores already exist ({path}); the test set is scored once")
        self.path = Path(path)


def find_scores(parent):
    """Every saved test score file in the project's runs, oldest run first (the first one is the one that counts)."""
    return sorted(Path(parent).glob(f"c2f_*/{FOLDER}/{SCORES}"))


# --------------------------------------------------------------------------- frozen files and models


def verify_frozen(parent, frozen=FROZEN, specs=None):
    """Check every frozen file against its SHA-256 and the models against each other (nothing is loaded yet)."""
    parent, specs = Path(parent), specs or dense.MODELS
    paths, files = {}, {}
    for name, item in frozen.items():
        path = parent / item["run"] / item["path"]
        if not path.is_file():
            raise FileNotFoundError(f"Frozen file missing: {item['run']}/{item['path']}")
        if sha256_path(path) != item["sha256"]:
            raise ValueError(f"Frozen file differs from the test plan: {item['run']}/{item['path']}")
        paths[name] = path
        files[name] = {"run": item["run"], "path": item["path"], "sha256": item["sha256"]}
        if item.get("epoch"):
            receipt = json.loads(path.with_name(path.name + ".json").read_text(encoding="utf-8"))
            if receipt["epoch"] != item["epoch"] or receipt["sha256"] != item["sha256"]:
                raise ValueError(f"Frozen checkpoint receipt differs from the test plan: {item['run']}/{item['path']}")
    training = paths["run3_weights"].parent
    contract = json.loads((training / "run_contract.json").read_text(encoding="utf-8"))
    config = trainer.validate_config(json.loads((training / "resolved_config.json").read_text(encoding="utf-8")))
    if digest_json(config) != contract["config_sha256"]:
        raise ValueError("Run 3's saved configuration differs from its run contract")
    run4 = json.loads(paths["run4_result"].read_text(encoding="utf-8"))
    if (run4["model"]["run"] != frozen["run3_weights"]["run"]
            or run4["crop_weights"]["sha256"] != frozen["crop_weights"]["sha256"]
            or ("epoch" in frozen["run4_weights"] and run4["best_epoch"] != frozen["run4_weights"]["epoch"])):
        raise ValueError("Run 4 was not trained from the frozen run 3 and crop network at the frozen epoch")
    for name in DENSE:
        result = json.loads(paths[name + "_result"].read_text(encoding="utf-8"))
        if result["name"] != name or result["spec"] != specs[name] or result["config_sha256"] != digest_json(config):
            raise ValueError(f"Baseline {name} does not match its specification or run 3's configuration")
    return {"paths": paths, "files": files, "config": config, "contract": contract,
            "run3_contract_sha256": digest_json(contract)}


def _weights(path, expected_format):
    receipt = json.loads(Path(path).with_name(Path(path).name + ".json").read_text(encoding="utf-8"))
    return load_checkpoint(path, receipt["contract_sha256"], expected_format=expected_format)


def load_models(frozen, device, specs=None):
    """Run 3, run 4 (which also gives the crop network alone) and the dense baselines, in evaluation mode."""
    specs, paths, config = specs or dense.MODELS, frozen["paths"], frozen["config"]
    run3 = CoarseToFineRSVT(**config["model"])
    run3.load_state_dict(load_checkpoint(paths["run3_weights"], frozen["run3_contract_sha256"],
                                         expected_format=trainer.FORMAT)["model"])
    run4 = CoarseToFineRSVT(**config["model"])
    run4.load_state_dict(_weights(paths["run4_weights"], places.STATE_FORMAT)["model"])
    crop, held = _weights(paths["crop_weights"], WEIGHTS_FORMAT)["fine"], run4.fine.state_dict()
    if set(crop) != set(held) or any(not torch.equal(crop[k], held[k]) for k in crop):
        raise ValueError("Run 4's crop network differs from the frozen crop network")
    models = {RUN4_NAME: run4.to(device).eval(), RUN3_NAME: run3.to(device).eval()}
    for name in DENSE:
        model = dense.build(specs[name])
        model.load_state_dict(_weights(paths[name + "_weights"], dense.STATE_FORMAT)["model"])
        models[name] = model.to(device).eval()
    return models


def validation_scores(frozen):
    """Each model's saved validation scores: volume_id -> (patient, kind, operation, score)."""
    read = lambda name: json.loads(frozen["paths"][name].read_text(encoding="utf-8"))
    out = {RUN4_NAME: dense._scores(read("run4_validation")),
           CROP_NAME: dense._scores(read("crop_validation")["records"], "largest_crop_logit_after"),
           RUN3_NAME: dense._scores(read("run3_validation"))}
    for name in DENSE:
        out[name] = dense._scores(read(name + "_validation"))
    return out


# --------------------------------------------------------------------------- data


def check_test_store(test_store, train_store):
    """The test store holds every publisher test patient and nothing else, apart from the training store."""
    manifest, training = test_store.manifest, train_store.manifest
    if manifest["selection"]["patients_per_split"] != {"train": 0, "validation": 0, "test": None}:
        raise ValueError("The test store must hold every publisher test patient and no other patient")
    if {v["split"] for v in manifest["volumes"]} != {"test"}:
        raise ValueError("The test store holds volumes outside the publisher's test partition")
    shared = {v["patient_id"] for v in manifest["volumes"]} & {v["patient_id"] for v in training["volumes"]}
    if shared:
        raise ValueError("A test patient is also in the training store: " + ", ".join(sorted(shared)[:5]))
    if manifest["box_rules"] != training["box_rules"]:
        raise ValueError("The test boxes were cut under another rule than the training and validation boxes")
    tables = ("data.csv", "LIDC.csv", "sets.csv")
    if any(manifest["metadata_sha256"].get(t) != training["metadata_sha256"].get(t) for t in tables):
        raise ValueError("The test store was built from other author metadata than the training store")


def _reason(text):
    return re.sub(r"\d+", "N", str(text))


def data_summary(store, volumes):
    """What was scored, and what was not: ineligible samples by reason (not replaced) and what was never acquired."""
    stored = [v for v in store.manifest["volumes"] if v["split"] == "test"]
    ineligible = [v for v in stored if not v["eligible"]]
    return {"manifest_sha256": sha256_path(store.root / "manifest.json"),
            "patients_in_store": len({v["patient_id"] for v in stored}),
            "patients_scored": len({v["patient_id"] for v in volumes}), "scored_volumes": len(volumes),
            "scored": dict(Counter(v["operation"] or "authentic" for v in volumes)),
            "scored_by_generator_operation": dict(Counter(f"{v['generator']}:{v['operation']}" for v in volumes
                                                          if v["kind"] == "manipulated")),
            "ineligible_volumes": len(ineligible),
            "ineligible_by_generator_operation": dict(Counter(f"{v['generator']}:{v['operation']}" for v in ineligible)),
            "ineligible_by_reason": dict(Counter(_reason(p) for v in ineligible
                                                 for p in (v.get("problems") or ["no reason recorded"]))),
            "not_acquired": dict(Counter(_reason(e["reason"]) for e in store.manifest.get("excluded", [])))}


def _dataset(store, split, config, volumes):
    d = config["data"]
    dataset = M3DDataset(store, split, train=False, seed=config["training"]["seed"], grid=d["grid"],
                         crop_mm=d["crop_mm"], generators=d["generators"])
    if volumes is not None:
        dataset.rows = list(volumes)
    return dataset


def reproduction_volumes(rows, patients, seed):
    chosen = sorted({v["patient_id"] for v in rows}, key=lambda p: digest_json([seed, "test_run_reproduction", p]))
    keep = set(chosen[:patients])
    return [v for v in rows if v["patient_id"] in keep]


# --------------------------------------------------------------------------- scoring


def score(models, store, volumes, config, device, settings, specs=None, progress=None, label="test"):
    """Every model's score of every volume, by the code paths used on validation. Returns the scores and, per volume,
    the crop shape and candidate crops of its scan (for compute)."""
    specs, k = specs or dense.MODELS, settings["places"]
    out, scans = {name: {} for name in MODEL_ORDER}, {}
    by_series = defaultdict(list)
    for volume in volumes:
        by_series[volume["series_key"]].append(volume)
    for i, (key, members) in enumerate(sorted(by_series.items()), 1):
        items, _ = scan.scan_series(models[RUN4_NAME], store, key, members, crop_mm=config["data"]["crop_mm"],
                                    stride_fraction=settings["stride_fraction"], batch=settings["batch"], device=device,
                                    ks=(k,), fuse_ks=(k,))
        for item in items:
            chosen = item["crop_chosen"][str(k)]
            if chosen is None:  # as when run 4 cached its places
                raise ValueError("A scan has no candidate crop: " + item["volume_id"])
            out[RUN4_NAME][item["volume_id"]] = chosen["tamper_probability"]
            out[CROP_NAME][item["volume_id"]] = item["largest_crop_logit"]
            scans[item["volume_id"]] = {"crop_shape_zyx": item["crop_shape_zyx"], "candidates": item["candidates"]}
        if progress and (i % 10 == 0 or i == len(by_series)):
            progress({"stage": f"{label}_scan", "series": i, "of": len(by_series)})
    views = {}
    for name in DENSE:
        spec = specs[name]
        if spec["size"] not in views:
            views[spec["size"]] = dense.Views(store, volumes, spec["size"], device, progress)
        _, rows = dense.evaluate(models[name], views[spec["size"]], volumes, config, device, spec["micro"])
        out[name] = {r["volume_id"]: r["tamper_probability"] for r in rows}
        if progress:
            progress({"stage": f"{label}_dense", "model": name})
    views.clear()
    _, rows = trainer.evaluate(models[RUN3_NAME], _dataset(store, volumes[0]["split"], config, volumes), device, config,
                               partition=label)
    out[RUN3_NAME] = {r["volume_id"]: r["tamper_probability"] for r in rows}
    return out, scans


def compare(scored, saved, tolerance):
    """Do the frozen models give their saved validation scores again?"""
    models = {}
    for name in MODEL_ORDER:
        mine, theirs = scored[name], saved[name]
        missing = sorted(set(mine) - set(theirs))
        differences = [abs(score - theirs[v][3]) for v, score in mine.items() if v in theirs]
        largest = max(differences) if differences else None
        models[name] = {"volumes": len(mine), "not_in_saved_scores": len(missing),
                        "max_difference": None if largest is None else float(largest),
                        "match": bool(mine and not missing and largest is not None and largest <= tolerance)}
    return {"tolerance": tolerance, "models": models, "match": all(m["match"] for m in models.values())}


def _sync(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def timing(models, store, volumes, config, device, settings, specs=None):
    """Wall time per scan for each model's whole pipeline on authentic test scans (one warm-up scan not counted):
    the whole-scan view built on the device, then the scan or forward pass and the scan classifier."""
    specs, k = specs or dense.MODELS, settings["places"]
    chosen = sorted((v for v in volumes if v["kind"] == "authentic"), key=lambda v: v["volume_id"])
    chosen = chosen[:settings["timing_scans"] + 1]
    if len(chosen) < 2:
        return None
    resamplers = {size: AreaResampler((size,) * 3) for size in {COARSE_SHAPE[0], *(specs[n]["size"] for n in DENSE)}}
    seconds = defaultdict(list)

    def clock(work):
        _sync(device)
        began = time.perf_counter()
        value = work()
        _sync(device)
        return value, time.perf_counter() - began
    with torch.inference_mode():
        for index, volume in enumerate(chosen):
            key = volume["series_key"]
            shape = tuple(store.series[key]["shape_zyx"])
            built = {size: clock(lambda r=r: dense.real_view(store.real(key), store.lut(key), r.matrices(shape), device))
                     for size, r in resamplers.items()}
            coarse_view = built[COARSE_SHAPE[0]][1]
            common = dict(crop_mm=config["data"]["crop_mm"], stride_fraction=settings["stride_fraction"],
                          batch=settings["batch"], device=device)
            took = {RUN4_NAME: coarse_view + clock(lambda: scan.scan_series(models[RUN4_NAME], store, key, [volume],
                                                                            ks=(k,), fuse_ks=(k,), **common))[1],
                    CROP_NAME: coarse_view + clock(lambda: scan.scan_series(models[RUN4_NAME], store, key, [volume],
                                                                            ks=(1,), fuse_ks=(), **common))[1],
                    RUN3_NAME: coarse_view + clock(lambda: trainer.evaluate(
                        models[RUN3_NAME], _dataset(store, volume["split"], config, [volume]), device, config))[1]}
            for name in DENSE:
                view, made = built[specs[name]["size"]]
                image = torch.from_numpy(np.ascontiguousarray(view, dtype=np.float32))[None, None]
                took[name] = made + clock(lambda m=models[name], x=image: m(x.to(device), torch.ones_like(x, dtype=torch.bool)
                                                                           .to(device)))[1]
            if index:  # the first scan only warms up
                for name, value in took.items():
                    seconds[name].append(value)
    return {name: {"median": float(np.median(values)), "scans": len(values)} for name, values in seconds.items()}


def macs(models, scans, specs=None):
    """Multiply-accumulates per scan (median), counted as on validation: run 4 = the crop scan plus the whole scan
    classifier (an upper bound), the crop network alone = the scan, run 3 = its model, dense = one forward pass."""
    specs = specs or dense.MODELS
    cpu = copy.deepcopy(models[RUN4_NAME]).cpu()
    estimates, per_scan = {}, defaultdict(list)
    for item in scans.values():
        shape = tuple(item["crop_shape_zyx"])
        if shape not in estimates:
            estimates[shape] = compute_estimate(cpu, COARSE_SHAPE, shape, cpu.crops_at_inference, shape)
        e = estimates[shape]
        crop_scan = e["coarse_gmac"] + item["candidates"] * e["fine_gmac_per_crop"]
        per_scan[RUN4_NAME].append(crop_scan + e["total_gmac"])
        per_scan[CROP_NAME].append(crop_scan)
        per_scan[RUN3_NAME].append(e["total_gmac"])
    out = {name: float(np.median(values)) for name, values in per_scan.items()}
    for name in DENSE:
        out[name] = dense.count_macs(models[name], specs[name]["size"])
    return out


# --------------------------------------------------------------------------- analysis (reads only the saved scores)


def reading(difference):
    """The plan's wording for a paired difference."""
    if not difference or not difference.get("ci95"):
        return "not computed"
    low, high = difference["ci95"]
    return "higher" if low > 0 else "lower" if high < 0 else "no clear difference"


def summarize(volumes, scores, validation_authentic, settings):
    """One model on the test scans: AUROC with patient-level intervals, by generator, and at validation thresholds."""
    rows = [(v, scores[v["volume_id"]]) for v in volumes]
    negative = [(v["patient_id"], s) for v, s in rows if v["kind"] == "authentic"]
    edited = [(v, s) for v, s in rows if v["kind"] == "manipulated"]
    out = {}
    for group in OPERATIONS + ("all",):
        positive = [(v["patient_id"], s) for v, s in edited if group in ("all", v["operation"])]
        point = scan._auroc([s for _, s in positive], [s for _, s in negative])
        out[group] = {"auroc": point, "scans": len(positive),
                      "ci95": scan.auroc_interval(positive, negative, settings["resamples"], settings["seed"])
                      if point is not None else None}
    authentic = [s for _, s in negative]
    out["per_generator"] = {g: {group: scan._auroc([s for v, s in edited if v["generator"] == g
                                                    and group in ("all", v["operation"])], authentic)
                                for group in OPERATIONS + ("all",)}
                            for g in sorted({v["generator"] for v, _ in edited})}
    points = {}
    for target in settings["fpr_targets"]:
        threshold = trainer._threshold(validation_authentic, target)
        above = lambda items: float(np.mean([s > threshold for s in items])) if len(items) else None
        points[f"fpr_{target:g}"] = {
            "threshold": threshold, "validation_authentic_scans": len(validation_authentic),
            "validation_authentic_fpr": above(validation_authentic), "test_authentic_fpr": above(authentic),
            **{f"{op}_recall": above([s for v, s in edited if v["operation"] == op]) for op in OPERATIONS}}
    out["operating_points"] = points
    return out


def _interval(entry):
    ci = entry.get("ci95")
    return f"{entry['auroc']:.2f}" + (f" ({ci[0]:.2f}–{ci[1]:.2f})" if ci else "") if entry.get("auroc") is not None \
        else "not computed"


def _difference(item):
    if item.get("difference") is None:
        return "not computed"
    ci = item.get("ci95")
    return (f"{item['difference']:+.2f}" + (f" (95% interval {ci[0]:+.2f} to {ci[1]:+.2f})" if ci else "")
            + f": {item['reading']}")


def interpret(models, comparisons):
    by = {c["name"]: c for c in comparisons}
    run4, primary = models[RUN4_NAME], by["primary"]
    text = (f"Primary endpoint, removal AUROC on the test patients: run 4 {_interval(run4['removal'])}, "
            f"{primary['second']} {_interval(models[primary['second']]['removal'])}; run 4 minus {primary['second']} "
            f"{_difference(primary)}.")
    text += (" Key secondary, does the transformer add accuracy over the crop network alone? Removal "
             f"{_difference(by['transformer_removal'])}; insertion {_difference(by['transformer_insertion'])}.")
    text += (f" Secondary (descriptive): insertion AUROC run 4 {_interval(run4['insertion'])}; run 4 minus "
             f"{by['insertion_dense']['second']} {_difference(by['insertion_dense'])}.")
    return text


def analyze(document):
    """The report, computed from the saved test scores alone."""
    settings, volumes = document["settings"], document["volumes"]
    names = [n for n in MODEL_ORDER if n in document["scores"]]
    models = {n: summarize(volumes, document["scores"][n], document["validation_authentic"][n], settings) for n in names}
    tuples = {n: {v["volume_id"]: (v["patient_id"], v["kind"], v["operation"], document["scores"][n][v["volume_id"]])
                  for v in volumes} for n in names}
    comparisons = []
    for item in COMPARISONS:
        difference = scan.paired_auroc_difference(tuples[item["first"]], tuples[item["second"]], item["operation"],
                                                  settings["resamples"], settings["seed"])
        comparisons.append({**item, **(difference or {"difference": None}), "reading": reading(difference)})
    return {"schema_version": SCHEMA, "scores_sha256": document["sha256"] if "sha256" in document else None,
            "scored_in": document["scored_in"], "code_commit": document["code_commit"],
            "written_utc": document["written_utc"], "labels": {n: LABELS[n] for n in names}, "models": models,
            "comparisons": comparisons, "compute": document["compute"], "data": document["data"],
            "reproduction": document["reproduction"], "attempts": document["attempts"],
            "interpretation": interpret(models, comparisons),
            "wording": ("paired 95% interval above zero: higher; including zero: no clear difference (never "
                        "'equivalent'); below zero: lower. No p-values, no multiplicity adjustment"),
            "scope": ("the frozen test plan of 1 Dec 2026: only the primary and key secondary comparisons support "
                      "claims; every other number is descriptive; run 3 is a reference, not tested"),
            "test_volumes_opened": document["data"]["scored_volumes"]}


def saved_report(scores_path):
    """The report of the run that scored the test set; if it stopped after writing the scores, computed from them now.
    Returns (report, computed_now)."""
    scores_path = Path(scores_path)
    digest = sha256_path(scores_path)
    report_path = scores_path.with_name(REPORT)
    if report_path.exists():
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if report.get("scores_sha256") != digest:
            raise ValueError("The saved test scores changed after their report was written: " + str(scores_path))
        return report, False
    document = json.loads(scores_path.read_text(encoding="utf-8"))
    return analyze({**document, "sha256": digest}), True


# --------------------------------------------------------------------------- the run


def earlier_attempts(parent, output):
    found = []
    for path in sorted(Path(parent).glob(f"c2f_*/{FOLDER}/{ATTEMPT}")):
        if path.parent != Path(output):
            record = json.loads(path.read_text(encoding="utf-8"))
            found.append({"run": path.parent.parent.name, "code_commit": record.get("code_commit"),
                          "started_utc": record.get("started_utc"),
                          "reproduction_match": (json.loads((path.parent / REPRODUCTION).read_text(encoding="utf-8"))
                                                 ["match"] if (path.parent / REPRODUCTION).exists() else None)})
    return found


def test_run(runs_parent, train_store, test_store, output_dir, *, device="cuda", frozen=FROZEN, specs=None,
             code_commit=None, settings=None, progress=None):
    """Score the test set once with the frozen models; writes test_scores.json, then test_report.json."""
    settings, specs = {**SETTINGS, **(settings or {})}, specs or dense.MODELS
    parent, output = Path(runs_parent), Path(output_dir)
    found = find_scores(parent)
    if found:
        raise ScoresExist(found[0])
    record = verify_frozen(parent, frozen, specs)
    config = record["config"]
    if sha256_path(train_store.root / "manifest.json") != record["contract"]["manifest_sha256"]:
        raise ValueError("The training store is not the one the frozen models were trained and validated on")
    check_test_store(test_store, train_store)
    output.mkdir(parents=True, exist_ok=True)
    attempts = earlier_attempts(parent, output)
    started = datetime.now(timezone.utc).isoformat()
    write_json(output / ATTEMPT, {"schema_version": SCHEMA, "code_commit": code_commit, "started_utc": started,
                                  "device": str(device), "earlier_attempts": attempts, "test_volumes_opened": 0})
    device = torch.device(device)
    seed_everything(settings["seed"], config["training"]["threads"])
    torch.use_deterministic_algorithms(True, warn_only=True)  # as the baselines were evaluated
    models = load_models(record, device, specs)
    saved = validation_scores(record)

    # Before any test scan is opened: how closely the frozen models give their saved validation scores again.
    subset = reproduction_volumes(_dataset(train_store, "validation", config, None).rows,
                                  settings["reproduction_patients"], settings["seed"])
    train_store.localize(subset, progress=progress)
    again, _ = score(models, train_store, subset, config, device, settings, specs, progress, "validation")
    reproduction = {**compare(again, saved, settings["tolerance"]), "validation_volumes": len(subset),
                    "validation_patients": len({v["patient_id"] for v in subset}), "test_volumes_opened": 0}
    write_json(output / REPRODUCTION, reproduction)
    if progress:  # recorded and reported; it does not stop the run (3 December 2026)
        progress({"stage": "reproduction", "match": reproduction["match"]})

    volumes = _dataset(test_store, "test", config, None).rows
    test_store.localize(volumes, progress=progress)
    scores, scans = score(models, test_store, volumes, config, device, settings, specs, progress, "test")
    compute = {"gmac_per_scan_median": macs(models, scans, specs),
               "seconds_per_scan": timing(models, test_store, volumes, config, device, settings, specs),
               "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
               "crops_per_scan_median": float(np.median([s["candidates"] for s in scans.values()])),
               "scope": ("multiply-accumulates: conv/linear hooks plus analytic attention, as on validation; run 4 = "
                         "crop scan plus the whole scan classifier (an upper bound). Seconds: wall time of the whole "
                         "pipeline per authentic test scan on this device (whole-scan view built on it, then the scan "
                         "or forward pass and the scan classifier), median after one warm-up scan")}
    document = {"schema_version": SCHEMA, "scored_in": output.parent.name, "code_commit": code_commit,
                "written_utc": datetime.now(timezone.utc).isoformat(), "attempt_started_utc": started,
                "attempts": attempts, "frozen": record["files"], "settings": {**settings, "crop_mm": config["data"]["crop_mm"]},
                "comparisons": list(COMPARISONS), "data": data_summary(test_store, volumes),
                "reproduction": {k: v for k, v in reproduction.items() if k != "test_volumes_opened"},
                "volumes": [{k: v[k] for k in ("volume_id", "patient_id", "series_key", "kind", "generator", "operation")}
                            for v in volumes],
                "scores": scores, "score_kinds": {RUN4_NAME: "tamper probability", CROP_NAME: "largest crop logit",
                                                  **{n: "tamper probability" for n in (*DENSE, RUN3_NAME)}},
                "validation_authentic": {n: [s for _, kind, _, s in saved[n].values() if kind == "authentic"]
                                         for n in MODEL_ORDER},
                "compute": compute}
    write_json(output / SCORES, document)  # from here on nothing changes
    report = analyze({**document, "sha256": sha256_path(output / SCORES)})
    write_json(output / REPORT, report)
    return report
