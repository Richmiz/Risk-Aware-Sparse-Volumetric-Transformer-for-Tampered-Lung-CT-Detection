"""Run 4: train the scan classifier on the crop network's top places, with the crop network frozen and its features cached.

The hard-negative check (30 Nov 2026) fine-tuned run 3's crop network on its own false alarms in unedited training
scans. On validation the largest crop score's AUROC rose from 0.59 to 0.74 for removal and stayed at 0.73 for
insertion (pix2pix insertions fell to 0.56), and run 3's scan classifier, not retrained, reading the network's top 16
places scored 0.73 for removal and 0.74 for insertion; run 3 as it ran, with its router's crops, scored 0.66 and 0.55.

Run 4 (agreed 30 Nov 2026) trains the scan classifier on those places:

1. The crop network of the newest hard-negative check of the trained run (`CROP_WEIGHTS`) replaces the run's crop
   network, after its checksum, receipt and contract are checked, and is frozen.
2. Every training and validation scan is scanned once, as the scan check does. The top K = 16 distinct places of
   each scan, with their crop-network tokens, scores and positions, are cached and saved; a later run with the same
   weights, dataset and settings reuses the cache after checking it.
3. The coarse branch, the transformer and the heads train on the cached places, starting from the run's weights,
   with its objective (class-balanced volume loss, removal loss, tail risk from `risk_start_epoch`), schedule,
   logical batches and checkpoint rule. The crop, mask and router terms are off: the crop network is frozen and the
   router no longer chooses crops. There are no flips, because the places come from unflipped scans.
4. The validation scans are scored before training (this must reproduce the hard-negative check's "top 16 places"
   row) and after every epoch; the selected epoch is reported with patient-level intervals, per generator and at
   10% authentic FPR, next to the start and to the run as it ran.

Validation chooses the checkpoint, as in every run, so its scores are optimistic. Train/validation only; no test volume
is opened. Exploratory: the rules in `interpret` describe the result; they are not pre-registered endpoints.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from rsvt.data.m3dsynth_store import digest_json, sha256_path, write_json
from rsvt.experiments import m3d_hard_negative_check as negatives
from rsvt.experiments import m3d_scan_check as scan
from rsvt.experiments.m3d_crop_check import OPERATIONS
from rsvt.experiments.m3d_pretrain_check import WEIGHTS_FORMAT
from rsvt.training import coarse_to_fine as trainer
from rsvt.training.checkpoint import load_checkpoint, save_checkpoint
from rsvt.training.optimization import build_optimizer, build_scheduler
from rsvt.utils.reproducibility import seed_everything

SCHEMA = "m3d_place_training_v1"
RESULT, HISTORY, CACHE, BEST, PREDICTIONS = ("place_training.json", "history.json", "places_cache.pt", "best.pt",
                                             "best_validation_predictions.json")
CACHE_FORMAT, STATE_FORMAT = "rsvt_places_cache_v1", "rsvt_place_training_v1"
PLACES = 16


# --------------------------------------------------------------------------- inputs


def find_crop_weights(parent, setting="auto", base_run=None):
    """The newest hard-negative check of `base_run` ("auto"), or the check in a named run folder."""
    if setting == "auto":
        candidates = sorted(Path(parent).glob("c2f_*/hard_negative_check/" + negatives.RESULT), reverse=True)
    else:
        folder = Path(setting)
        candidates = [(folder / "hard_negative_check" if (folder / "hard_negative_check").is_dir() else folder)
                      / negatives.RESULT]
    for path in candidates:
        result = json.loads(path.read_text(encoding="utf-8"))
        if base_run is not None and result["model"]["run"] != base_run:
            if setting != "auto":
                raise ValueError(f"CROP_WEIGHTS names a hard-negative check of run {result['model']['run']}, "
                                 f"not of {base_run}")
            continue
        weights = path.parent / negatives.WEIGHTS
        receipt = json.loads(weights.with_name(weights.name + ".json").read_text(encoding="utf-8"))
        if sha256_path(weights) != receipt["sha256"] or receipt["sha256"] != result["weights"]["sha256"]:
            raise OSError("Fine-tuned crop weights differ from their receipt: " + str(weights))
        return {"folder": str(path.parent), "run": path.parent.parent.name, "sha256": receipt["sha256"],
                "contract_sha256": result["weights"]["contract_sha256"], "base_run": result["model"]["run"],
                "largest_crop_after": {op: result["after"]["detection"]["largest_crop"][op]["auroc"] for op in OPERATIONS},
                "top16_after": {op: result["after"]["detection"]["crop_chosen_16"][op]["auroc"] for op in OPERATIONS}}
    raise ValueError("No hard-negative check" + (f" of run {base_run}" if base_run else "") + " was found in Drive")


def load_model(trained, crop, store, device):
    """The trained run's selected model with the hard-negative check's crop network, frozen."""
    model, config, record = scan.load_trained(trained["folder"], store, device)
    weights = Path(crop["folder"]) / negatives.WEIGHTS
    state = load_checkpoint(weights, crop["contract_sha256"], expected_format=WEIGHTS_FORMAT)
    model.fine.load_state_dict(state["fine"])  # strict: every key and shape must match
    for parameter in model.fine.parameters():
        parameter.requires_grad_(False)
    model.to(device)
    return model, config, record


# --------------------------------------------------------------------------- the place cache


def cache_key(crop, store, volumes, k, stride_fraction, crop_mm):
    return {"crop_weights_sha256": crop["sha256"], "manifest_sha256": sha256_path(store.root / "manifest.json"),
            "volumes_sha256": digest_json(sorted(v["volume_id"] for v in volumes)), "places": k,
            "stride_fraction": stride_fraction, "crop_mm": crop_mm}


def build_cache(model, store, volumes, *, crop_mm, k=PLACES, stride_fraction=.5, batch=16, device="cpu", progress=None):
    """Top k distinct places of every volume: crop-network tokens, scores and positions (normal tensors, CPU)."""
    model.eval()
    by_series = defaultdict(list)
    for volume in volumes:
        by_series[volume["series_key"]].append(volume)
    out = {}
    for i, (key, members) in enumerate(sorted(by_series.items()), 1):
        items, _ = scan.scan_series(model, store, key, members, crop_mm=crop_mm, stride_fraction=stride_fraction,
                                    batch=batch, device=device, ks=(k,), fuse_ks=(), keep_scores=True)
        for item in items:
            kept = item.pop("_scores")
            places = kept["places"][:k]
            if not places:
                raise ValueError("A scan has no candidate crop: " + item["volume_id"])
            # Cloned outside inference mode, so the cache can feed layers that keep their inputs for backward.
            out[item["volume_id"]] = {
                "tokens": kept["place_tokens"][:k].clone(), "logits": kept["logits"][places].clone(),
                "positions": kept["place_positions"][:k].clone(), "largest_logit": item["largest_crop_logit"],
                "reached": item["places"][str(k)]["touch"] if item["places"] else None,
                "held": item["places"][str(k)]["hold"] if item["places"] else None,
                "first_edit_rank": item["first_edit_rank"]}
        if progress and (i % 10 == 0 or i == len(by_series)):
            progress({"stage": "place_cache", "series": i, "of": len(by_series)})
    return out


def find_cache(parent, key):
    """A saved place cache with the same key (weights, dataset, volumes and settings), checked against its receipt."""
    for path in sorted(Path(parent).glob("c2f_*/place_training/" + CACHE), reverse=True):
        receipt = json.loads(path.with_name(path.name + ".json").read_text(encoding="utf-8"))
        try:
            state = load_checkpoint(path, receipt["contract_sha256"], expected_format=CACHE_FORMAT)
        except Exception:  # an unreadable or altered cache is skipped, never trusted
            continue
        if state["key"] == key:
            return state["volumes"], str(path)
    return None, None


# --------------------------------------------------------------------------- training


def _forward(model, store, volume, entry, device):
    view = np.ascontiguousarray(store.coarse(volume), dtype=np.float32)
    coarse = model.encode_coarse(torch.from_numpy(view)[None, None].to(device))
    return model.fuse(coarse, {"tokens": entry["tokens"].to(device), "tamper_logits": entry["logits"].to(device)},
                      entry["positions"].to(device))


def _group(volume):
    if volume["kind"] != "manipulated":
        return "authentic"
    return "FB" if volume["operation"] == "removal" else "FM"


def train_epoch(model, store, train, cache, config, optimizer, weights, device, epoch, *, risk_active, progress=None):
    """One epoch of the run's logical batches; the batch objective is the run's own (crop and router terms at zero)."""
    model.train()
    model.fine.eval()  # frozen and unused: its places are cached
    steps = []
    batches = trainer.epoch_batches(train, config, epoch)
    for number, indices in enumerate(batches, 1):
        optimizer.zero_grad(set_to_none=True)
        volume_terms, removal_terms, metas = [], [], []
        for index in indices:
            volume = train.rows[index]
            fused = _forward(model, store, volume, cache[volume["volume_id"]], device)
            tampered = volume["kind"] == "manipulated"
            volume_terms.append(F.binary_cross_entropy_with_logits(
                fused["tamper_logit"], torch.tensor(float(tampered), device=device)))
            removal_terms.append(F.binary_cross_entropy_with_logits(
                fused["removal_logit"], torch.tensor(float(volume["operation"] == "removal"), device=device))
                if tampered else fused["removal_logit"] * 0.)
            metas.append({"group": _group(volume), "generator": volume["generator"], "tampered": tampered,
                          "has_removal": tampered, "has_visible": False})
        stacked = torch.stack(volume_terms)
        probes = {"volume": stacked, "removal": torch.stack(removal_terms),
                  **{key: stacked.detach() * 0. for key in ("crop_tamper", "crop_visible", "mask", "router")}}
        total, details = trainer.objective(probes, metas, config, weights, risk_active=risk_active)
        if not torch.isfinite(total):
            raise ValueError("Non-finite logical-batch objective")
        total.backward()
        parameters = [p for p in model.parameters() if p.requires_grad and p.grad is not None]
        norm = float(torch.nn.utils.clip_grad_norm_(parameters, config["training"]["gradient_clip"], error_if_nonfinite=True))
        optimizer.step()
        steps.append({"objective": float(total.detach()), "volume": details["volume"], "removal": details["removal"],
                      "gradient_norm": norm})
        if progress:
            progress({"event": "logical_batch", "epoch": epoch + 1, "batch": number, "batches": len(batches),
                      "objective": steps[-1]["objective"]})
    return steps


def evaluate(model, store, volumes, cache, config, device):
    """Validation rows and metrics (`trainer.volume_metrics`); "router_hit" here means the top places reached the edit."""
    model.eval()
    rows = []
    with torch.inference_mode():
        for volume in volumes:
            entry = cache[volume["volume_id"]]
            fused = _forward(model, store, volume, entry, device)
            tampered = float(volume["kind"] == "manipulated")
            p = float(torch.sigmoid(fused["tamper_logit"]))
            rows.append({"volume_id": volume["volume_id"], "kind": volume["kind"], "generator": volume["generator"],
                         "operation": volume["operation"], "patient_id": volume["patient_id"],
                         "tamper_probability": p, "removal_probability": float(torch.sigmoid(fused["removal_logit"])),
                         "max_crop_probability": 1. / (1. + math.exp(-entry["largest_logit"])),
                         "router_hit": entry["reached"], "volume_loss": float(F.binary_cross_entropy_with_logits(
                             fused["tamper_logit"], torch.tensor(tampered, device=device)))})
    return trainer.volume_metrics(rows, config["evaluation"]["fpr_targets"]), rows


def intervals(rows, resamples, seed):
    """Removal and insertion AUROC against authentic scans with patient-level 95% intervals."""
    negative = [(r["patient_id"], r["tamper_probability"]) for r in rows if r["kind"] == "authentic"]
    out = {}
    for op in OPERATIONS:
        positive = [(r["patient_id"], r["tamper_probability"]) for r in rows if r["operation"] == op]
        point = scan._auroc([s for _, s in positive], [s for _, s in negative])
        out[op] = {"auroc": point, "ci95": scan.auroc_interval(positive, negative, resamples, seed) if point is not None else None}
    return out


def interpret(start, selected, run_as_ran, best_epoch):
    if selected is None or None in (selected["removal_auroc"], selected["insertion_auroc"]):
        return "Too few validation scans of each operation to judge the trained scan classifier."
    if best_epoch is None:
        return ("No risk-stage epoch beat chance on the selection AUROC; the last epoch is reported. The scan classifier "
                "did not learn to use the crop network's places.")
    rem, ins = selected["removal_auroc"], selected["insertion_auroc"]
    text = (f"Trained on the crop network's top {PLACES} places, the scan classifier reaches validation AUROC {rem:.2f} for "
            f"removal and {ins:.2f} for insertion (epoch {best_epoch}); before this training it scored "
            f"{start['removal_auroc']:.2f} and {start['insertion_auroc']:.2f}, and the run as it ran "
            f"{run_as_ran['removal_auroc']:.2f} and {run_as_ran['insertion_auroc']:.2f}.")
    generators = {g: v for g, v in selected["per_generator_auroc"].items() if v is not None}
    worst = min(generators, key=generators.get) if generators else None
    if min(rem, ins) >= .80:
        return text + (" Next: train the dense baselines on the same patients and compare accuracy and compute; the test "
                       "set stays closed until that comparison is fixed.")
    if worst and generators[worst] < .65:
        return text + (f" {worst} is the weakest generator (AUROC {generators[worst]:.2f}); its edits are what the crop "
                       "network misses, so the next step is on the crop network for that generator, not on the fusion.")
    return text + " The remaining gap is spread across generators; look at the per-generator and per-operation rows."


# --------------------------------------------------------------------------- run


def place_training(store, trained, crop, output_dir, *, device="cuda", places=PLACES, stride_fraction=.5, batch=16,
                   resamples=2000, runs_parent=None, progress=None):
    """`trained` from `m3d_scan_check.find_trained_run`, `crop` from `find_crop_weights`; writes everything to output_dir."""
    device = torch.device(device)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if crop["base_run"] != trained["run"]:
        raise ValueError(f"The crop weights were fine-tuned from run {crop['base_run']}, not {trained['run']}")
    model, config, model_record = load_model(trained, crop, store, device)
    t, d = config["training"], config["data"]
    seed = t["seed"]
    seed_everything(seed, t["threads"])
    train, validation = trainer.build_datasets(store, config)
    volumes = train.rows + validation.rows
    store.localize(volumes, progress=progress)
    key = cache_key(crop, store, volumes, places, stride_fraction, d["crop_mm"])
    began = time.perf_counter()
    cache, reused = find_cache(runs_parent, key) if runs_parent else (None, None)
    if cache is None:
        cache = build_cache(model, store, volumes, crop_mm=d["crop_mm"], k=places, stride_fraction=stride_fraction,
                            batch=batch, device=device, progress=progress)
    missing = [v["volume_id"] for v in volumes if v["volume_id"] not in cache]
    if missing:
        raise ValueError(f"{len(missing)} volumes are missing from the place cache (e.g. {missing[0]})")
    cache_seconds = time.perf_counter() - began
    cache_contract = digest_json({"schema": SCHEMA, "key": key})
    save_checkpoint(output / CACHE, {"format_version": CACHE_FORMAT, "contract_sha256": cache_contract, "epoch": 0,
                                     "key": key, "volumes": cache})
    binding = digest_json({"schema": SCHEMA, "model": model_record, "crop": crop, "cache": cache_contract,
                           "config_sha256": digest_json(config), "implementation_sha256": trainer.implementation_fingerprint()})
    start, start_rows = evaluate(model, store, validation.rows, cache, config, device)
    if progress:
        progress({"stage": "start", "removal_auroc": start["removal_auroc"], "insertion_auroc": start["insertion_auroc"]})
    optimizer = build_optimizer(model, t)
    scheduler = build_scheduler(optimizer, t)
    weights = trainer.class_weights(config)
    history, best, bad, best_epoch, selected, selected_rows = [], .5, 0, None, None, None
    for epoch in range(t["epochs"]):
        if t["patience"] and bad >= t["patience"]:
            break
        risk_active = epoch >= t["risk_start_epoch"]
        steps = train_epoch(model, store, train, cache, config, optimizer, weights, device, epoch,
                            risk_active=risk_active, progress=progress)
        metrics, rows = evaluate(model, store, validation.rows, cache, config, device)
        score = metrics["selection_auroc"]
        improved = risk_active and score is not None and score > best + t["min_delta"]
        if improved:
            best, bad, best_epoch, selected, selected_rows = score, 0, epoch + 1, metrics, rows
            save_checkpoint(output / BEST, {"format_version": STATE_FORMAT, "contract_sha256": binding, "epoch": epoch + 1,
                                            "model": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}})
            write_json(output / PREDICTIONS, rows)
        elif risk_active:
            bad += 1
        row = {"epoch": epoch + 1, "stage": "risk" if risk_active else "warmup", "checkpoint_eligible": risk_active,
               "learning_rate": optimizer.param_groups[0]["lr"], "optimizer_steps": len(steps),
               "training_objective": float(np.mean([s["objective"] for s in steps])),
               "train_volume": float(np.mean([s["volume"] for s in steps])),
               "train_removal": float(np.mean([s["removal"] for s in steps])),
               "validation_selection_auroc": score, "validation_removal_auroc": metrics["removal_auroc"],
               "validation_insertion_auroc": metrics["insertion_auroc"],
               "validation_worst_generator_auroc": metrics["worst_generator_auroc"],
               "validation_removal_recall_fpr10": metrics["operating_points"].get("fpr_0.1", {}).get("removal_recall"),
               "validation_insertion_recall_fpr10": metrics["operating_points"].get("fpr_0.1", {}).get("insertion_recall"),
               "gradient_norm_mean": float(np.mean([s["gradient_norm"] for s in steps]))}
        history.append(row)
        scheduler.step()
        write_json(output / HISTORY, history)
        if progress:
            progress({"event": "epoch", **row})
    if selected is None:  # no risk-stage epoch beat chance: report the last one
        selected, selected_rows = metrics, rows
    saved = json.loads((Path(trained["folder"]) / "training/best_validation_predictions.json").read_text(encoding="utf-8"))
    run_as_ran = trainer.volume_metrics(saved, config["evaluation"]["fpr_targets"])
    result = {
        "schema_version": SCHEMA, "model": model_record, "crop_weights": crop,
        "question": "trained on the crop network's top places, how well does the scan classifier separate edited scans?",
        "design": ("crop network from the hard-negative check, frozen; top distinct places of every training and "
                   "validation scan cached once; coarse branch, transformer and heads trained from the run's weights "
                   "with its objective, schedule, batches and checkpoint rule; crop, mask and router terms off; no flips"),
        "settings": {"places": places, "stride_fraction": stride_fraction, "crop_mm": d["crop_mm"], "seed": seed,
                     "device": str(device), "bootstrap_resamples": resamples, "epochs": t["epochs"],
                     "patience": t["patience"], "learning_rate": t["learning_rate"],
                     "risk_start_epoch": t["risk_start_epoch"], "selection_rule": trainer.SELECTION_RULE},
        "cache": {"file": CACHE, "reused_from": reused, "volumes": len(cache), "seconds": cache_seconds, "key": key,
                  "places_reach_edit": {op: scan._share(cache[v["volume_id"]]["reached"] for v in validation.rows
                                                         if v["operation"] == op) for op in OPERATIONS}},
        "validation_volumes": dict(Counter(v["operation"] or "authentic" for v in validation.rows)),
        "train_volumes": dict(Counter(v["operation"] or "authentic" for v in train.rows)),
        "start": {"metrics": start, "intervals": intervals(start_rows, resamples, seed)},
        "best_epoch": best_epoch, "epochs_completed": len(history),
        "stopped_early": bool(t["patience"] and bad >= t["patience"]),
        "selected": {"metrics": selected, "intervals": intervals(selected_rows, resamples, seed)},
        "run_as_ran": {"removal_auroc": run_as_ran["removal_auroc"], "insertion_auroc": run_as_ran["insertion_auroc"],
                       "selection_auroc": run_as_ran["selection_auroc"]},
        "history": history,
        "interpretation": interpret(start, selected, run_as_ran, best_epoch),
        "scope": ("exploratory; validation chose the checkpoint, so its scores are optimistic; the test set is not "
                  "opened"),
        "test_volumes_opened": 0}
    write_json(output / RESULT, result)
    return result
