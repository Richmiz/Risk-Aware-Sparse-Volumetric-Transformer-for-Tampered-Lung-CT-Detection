"""Dense baselines on the same patients: 3D ResNet-50 and 3D ViT reading the whole scan (30 Nov 2026).

Run 4 (30 Nov 2026) reached validation AUROC 0.76 for removal and 0.74 for insertion: run 3's model with the
hard-negative crop network choosing 16 native-resolution places per scan. Whether that is good needs the comparison
the research question names: dense 3D CNN and ViT baselines trained on the same data.

Each baseline reads the whole scan at once, resampled to a cube by exact area averaging after the same HU window:

* `resnet3d_96`: 3D ResNet-50 (bottlenecks 3/4/6/3, GroupNorm, base width 16) on the 96^3 view the model's coarse
  branch reads (3-5 mm voxels);
* `vit3d_96`: 3D ViT on the same view, 8^3 patches (1,728 tokens), 4 layers of width 128;
* `resnet3d_192`: the same ResNet on a 192^3 view (about twice as fine), so the baselines are not limited to a
  resolution at which most edits are averaged away. The 192^3 view of each real series is built once; an edited
  scan's view adds the area-averaged difference of its box, as the 96^3 view does.

All baselines use run 3's patients, logical batches (4 authentic + 12 edited scans, strata by generator and
operation), learning rate, warmup and cosine schedule, early stopping and checkpoint rule (the mean of removal and
insertion AUROC against authentic validation scans, from the epoch the run's risk stage starts). Their loss is the
standard one: class-balanced BCE for edited vs authentic plus BCE for removal vs insertion on edited scans, with the
run's weights, and no tail-risk term; left-right flips with probability 0.5. Each model is saved when it finishes, and
the comparison includes every finished baseline in project Drive, so an interrupted run can be completed with the
remaining names. Compute is counted as multiply-accumulates per scan (convolution and linear hooks plus attention).

The comparison (1 Dec 2026) also holds the crop network alone (its largest crop score over the whole-scan scan) and,
for run 4 against every other row, the paired difference in AUROC with a 95% interval that resamples whole patients
once per draw for both models. With no names to train, the finished baselines are compared again without training.

Validation chose every checkpoint here, as in every run, and run 4's design was also shaped by several looks at the
same validation scans while each baseline had one, so run 4's lead here is optimistic. Train/validation only; no
test volume is opened. Exploratory: the rules in `interpret` describe the result; the frozen test plan is in
`docs/protocol_decisions.md` (amendment of 1 Dec 2026).
"""

from __future__ import annotations

from collections import Counter
import copy
import json
import math
from pathlib import Path
import time
import warnings

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from rsvt.data.m3dsynth_dataset import COARSE_SHAPE, AreaResampler, _rng
from rsvt.data.m3dsynth_store import digest_json, sha256_path, write_json
from rsvt.experiments import m3d_hard_negative_check as negatives
from rsvt.experiments import m3d_place_training as places
from rsvt.experiments import m3d_scan_check as scan
from rsvt.experiments.m3d_crop_check import OPERATIONS
from rsvt.models.baselines import DenseViT3D, ResNet50Volume
from rsvt.training import coarse_to_fine as trainer
from rsvt.training.checkpoint import save_checkpoint
from rsvt.training.optimization import build_optimizer, build_scheduler
from rsvt.utils.reproducibility import seed_everything

SCHEMA = "m3d_baselines_v1"
RESULT, MODEL_RESULT, STATE_FORMAT = "baselines.json", "result.json", "rsvt_baseline_state_v1"
MODELS = {
    "resnet3d_96": {"arch": "resnet", "size": 96, "width": 16, "micro": 8},
    "vit3d_96": {"arch": "vit", "size": 96, "patch": 8, "dimension": 128, "layers": 4, "heads": 4, "micro": 8},
    "resnet3d_192": {"arch": "resnet", "size": 192, "width": 16, "micro": 2},
}


# --------------------------------------------------------------------------- models


def build(spec):
    """A baseline with two outputs: edited vs authentic, and removal vs insertion."""
    if spec["arch"] == "resnet":
        model = ResNet50Volume(base_width=spec["width"])
        model.classifier = nn.Linear(model.classifier.in_features, 2)
    elif spec["arch"] == "vit":
        model = DenseViT3D(input_shape=(spec["size"],) * 3, patch_size=spec["patch"], dimension=spec["dimension"],
                           layers=spec["layers"], heads=spec["heads"], dropout=spec.get("dropout", .1))
        model.head = nn.Linear(spec["dimension"], 2)
    else:
        raise ValueError("Unknown baseline architecture: " + str(spec["arch"]))
    return model


def count_macs(model, size):
    """Multiply-accumulates of one scan: convolution and linear hooks outside transformer layers, and each transformer
    layer counted analytically (q/k/v/out projections, scores and weighted sum, feed-forward), because PyTorch's fused
    inference path for those layers bypasses module hooks."""
    total = [0]

    def hook(module, inputs, output):
        if isinstance(module, nn.Conv3d):
            total[0] += output.numel() * module.in_channels * math.prod(module.kernel_size) // module.groups
        elif isinstance(module, nn.Linear):
            total[0] += output.numel() * module.in_features
    model = copy.deepcopy(model).cpu().eval()
    layers = [m for m in model.modules() if isinstance(m, nn.TransformerEncoderLayer)]
    inside = {id(m) for layer in layers for m in layer.modules()}
    handles = [m.register_forward_hook(hook) for m in model.modules()
               if isinstance(m, (nn.Conv3d, nn.Linear)) and id(m) not in inside]
    try:
        with torch.no_grad():
            model(torch.zeros(1, 1, size, size, size), torch.ones(1, 1, size, size, size, dtype=torch.bool))
    finally:
        for handle in handles:
            handle.remove()
    for layer in layers:
        tokens, d, hidden = model.token_count + 1, layer.self_attn.embed_dim, layer.linear1.out_features
        total[0] += 4 * tokens * d * d + 2 * tokens * tokens * d + 2 * tokens * d * hidden
    return total[0] / 1e9


# --------------------------------------------------------------------------- whole-scan views


def _footprint(matrix, lo, hi):
    """Rows of an area matrix that receive weight from input cells [lo, hi)."""
    rows = torch.nonzero(matrix[:, lo:hi].sum(1) > 0).flatten()
    return int(rows[0]), int(rows[-1]) + 1


def real_view(u16, lut, matrices, device, chunk=32):
    """Area-averaged view of a whole real series (the einsum of `AreaResampler.view`), on `device`."""
    az, ay, ax = (m.to(device) for m in matrices)
    table = torch.from_numpy(lut).to(device)
    partial = torch.zeros((u16.shape[0], ay.shape[0], ax.shape[0]), device=device)
    for z0 in range(0, u16.shape[0], chunk):
        block = table[torch.from_numpy(np.asarray(u16[z0:z0 + chunk]).astype(np.int64)).to(device)]
        partial[z0:z0 + chunk] = torch.einsum("zyx,ix,jy->zji", block, ax, ay)
    return torch.einsum("zji,kz->kji", partial, az).cpu().numpy()


class Views:
    """Whole-scan views at size^3. 96 is the stored coarse view; other sizes are built once per real series and an
    edited scan adds its box difference over the box's footprint only."""

    def __init__(self, store, volumes, size, device, progress=None):
        self.store, self.size = store, int(size)
        self.real, self.delta = {}, {}
        if self.size == COARSE_SHAPE[0]:
            return
        resampler = AreaResampler((self.size,) * 3)
        keys = sorted({v["series_key"] for v in volumes})
        for i, key in enumerate(keys, 1):
            info = store.series[key]
            matrices = resampler.matrices(tuple(info["shape_zyx"]))
            self.real[key] = real_view(store.real(key), store.lut(key), matrices, device).astype(np.float16)
            if progress and (i % 20 == 0 or i == len(keys)):
                progress({"stage": f"views_{self.size}", "series": i, "of": len(keys)})
        for volume in volumes:
            if volume["kind"] != "manipulated":
                continue
            key = volume["series_key"]
            az, ay, ax = resampler.matrices(tuple(store.series[key]["shape_zyx"]))
            scan_box = store.box(volume)[0]
            (z0, y0, x0), (z1, y1, x1) = volume["box_start_zyx"], volume["box_stop_zyx"]
            lut = store.lut(key)
            difference = torch.from_numpy(np.ascontiguousarray(
                lut[scan_box] - lut[np.asarray(store.real(key)[z0:z1, y0:y1, x0:x1])], dtype=np.float32))
            (k0, k1), (j0, j1), (i0, i1) = _footprint(az, z0, z1), _footprint(ay, y0, y1), _footprint(ax, x0, x1)
            block = torch.einsum("zyx,kz,jy,ix->kji", difference, az[k0:k1, z0:z1], ay[j0:j1, y0:y1], ax[i0:i1, x0:x1])
            self.delta[volume["volume_id"]] = ((slice(k0, k1), slice(j0, j1), slice(i0, i1)), block.numpy())

    def get(self, volume):
        if self.size == COARSE_SHAPE[0]:
            return np.ascontiguousarray(self.store.coarse(volume), dtype=np.float32)
        view = self.real[volume["series_key"]].astype(np.float32)
        if volume["kind"] == "manipulated":
            slices, block = self.delta[volume["volume_id"]]
            view[slices] += block
        return view


# --------------------------------------------------------------------------- training


def _batch(views, volumes, *, flips=None):
    images = [views.get(v) for v in volumes]
    if flips is not None:
        images = [np.ascontiguousarray(image[..., ::-1]) if flip else image for image, flip in zip(images, flips)]
    image = torch.from_numpy(np.stack(images))[:, None]
    return image, torch.ones_like(image, dtype=torch.bool)


def evaluate(model, views, volumes, config, device, micro):
    model.eval()
    rows = []
    with torch.inference_mode():
        for start in range(0, len(volumes), micro):
            members = volumes[start:start + micro]
            image, valid = _batch(views, members)
            logits = model(image.to(device), valid.to(device))["logits"].float().cpu()
            for volume, (tamper, removal) in zip(members, logits.tolist()):
                tampered = float(volume["kind"] == "manipulated")
                p = 1. / (1. + math.exp(-tamper))
                rows.append({"volume_id": volume["volume_id"], "kind": volume["kind"], "generator": volume["generator"],
                             "operation": volume["operation"], "patient_id": volume["patient_id"],
                             "tamper_probability": p, "removal_probability": 1. / (1. + math.exp(-removal)),
                             "max_crop_probability": p, "router_hit": None,
                             "volume_loss": float(F.binary_cross_entropy_with_logits(torch.tensor(tamper),
                                                                                     torch.tensor(tampered)))})
    return trainer.volume_metrics(rows, config["evaluation"]["fpr_targets"]), rows


def train_one(name, spec, views, train, validation, config, device, output, *, resamples=2000, progress=None):
    """Train one baseline with the run's batches, schedule and checkpoint rule; save its result and best state."""
    t, loss = config["training"], config["loss"]
    seed = t["seed"]
    seed_everything(seed, t["threads"])
    torch.use_deterministic_algorithms(True, warn_only=True)  # 3D max-pool backward has no deterministic CUDA kernel
    warnings.filterwarnings("ignore", message=".*does not have a deterministic implementation.*")
    model = build(spec).to(device)
    optimizer = build_optimizer(model, t)
    scheduler = build_scheduler(optimizer, t)
    weights = trainer.class_weights(config)
    folder = Path(output) / name
    folder.mkdir(parents=True, exist_ok=True)
    history, best, bad, best_epoch, selected, selected_rows = [], .5, 0, None, None, None
    began = time.perf_counter()
    for epoch in range(t["epochs"]):
        if t["patience"] and bad >= t["patience"]:
            break
        model.train()
        objectives = []
        batches = trainer.epoch_batches(train, config, epoch)
        for number, indices in enumerate(batches, 1):
            members = [train.rows[i] for i in indices]
            weight = [weights["manipulated" if v["kind"] == "manipulated" else "authentic"] for v in members]
            total_weight, edited = sum(weight), sum(v["kind"] == "manipulated" for v in members)
            optimizer.zero_grad(set_to_none=True)
            objective = 0.
            for start in range(0, len(members), spec["micro"]):
                part = members[start:start + spec["micro"]]
                flips = [_rng(seed, epoch, v["volume_id"], "baseline_flip").random() < .5 for v in part]
                image, valid = _batch(views, part, flips=flips)
                logits = model(image.to(device), valid.to(device))["logits"]
                tampered = torch.tensor([float(v["kind"] == "manipulated") for v in part], device=device)
                removal = torch.tensor([float(v["operation"] == "removal") for v in part], device=device)
                w = torch.tensor(weight[start:start + spec["micro"]], device=device)
                volume_loss = (w * F.binary_cross_entropy_with_logits(logits[:, 0], tampered, reduction="none")).sum()
                removal_loss = (tampered * F.binary_cross_entropy_with_logits(logits[:, 1], removal, reduction="none")).sum()
                value = loss["volume"] * volume_loss / total_weight + loss["removal"] * removal_loss / max(edited, 1)
                value.backward()  # the batch loss is a sum over scans, so micro-batches add up to it exactly
                objective += float(value.detach())
            torch.nn.utils.clip_grad_norm_(model.parameters(), t["gradient_clip"], error_if_nonfinite=True)
            optimizer.step()
            objectives.append(objective)
            if progress:
                progress({"event": "logical_batch", "model": name, "epoch": epoch + 1, "batch": number,
                          "batches": len(batches), "objective": objective})
        scheduler.step()
        metrics, rows = evaluate(model, views, validation.rows, config, device, spec["micro"])
        score = metrics["selection_auroc"]
        eligible = epoch >= t["risk_start_epoch"]
        if eligible and score is not None and score > best + t["min_delta"]:
            best, bad, best_epoch, selected, selected_rows = score, 0, epoch + 1, metrics, rows
            save_checkpoint(folder / "best.pt", {"format_version": STATE_FORMAT, "contract_sha256": digest_json(
                {"schema": SCHEMA, "model": name, "spec": spec, "config_sha256": digest_json(config)}), "epoch": epoch + 1,
                "model": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}})
            write_json(folder / "best_validation_predictions.json", rows)
        elif eligible:
            bad += 1
        history.append({"epoch": epoch + 1, "learning_rate": optimizer.param_groups[0]["lr"],
                        "training_objective": float(np.mean(objectives)), "validation_selection_auroc": score,
                        "validation_removal_auroc": metrics["removal_auroc"],
                        "validation_insertion_auroc": metrics["insertion_auroc"], "checkpoint_eligible": eligible})
        write_json(folder / "history.json", history)
        if progress:
            progress({"event": "epoch", "model": name, **history[-1]})
    if selected is None:
        selected, selected_rows = metrics, rows
    result = {"schema_version": SCHEMA, "name": name, "spec": spec, "best_epoch": best_epoch,
              "epochs_completed": len(history), "stopped_early": bool(t["patience"] and bad >= t["patience"]),
              "metrics": selected, "intervals": places.intervals(selected_rows, resamples, seed),
              "gmac_per_scan": count_macs(model, spec["size"]), "parameters": sum(p.numel() for p in model.parameters()),
              "train_seconds": time.perf_counter() - began, "history": history,
              "determinism": "deterministic algorithms where PyTorch has them; 3D max-pool backward on CUDA is not",
              "config_sha256": digest_json(config), "test_volumes_opened": 0}
    write_json(folder / MODEL_RESULT, result)
    return result


# --------------------------------------------------------------------------- comparison


def finished(parent, config_sha256):
    """The newest finished result of each baseline in project Drive trained on the same configuration."""
    found = {}
    for path in sorted(Path(parent).glob(f"c2f_*/baselines/*/{MODEL_RESULT}"), reverse=True):
        result = json.loads(path.read_text(encoding="utf-8"))
        if result.get("config_sha256") == config_sha256 and result["name"] not in found:
            found[result["name"]] = {**result, "folder": str(path.parent)}
    return found


def _newest(parent, pattern, run):
    for path in sorted(Path(parent).glob(pattern), reverse=True):
        result = json.loads(path.read_text(encoding="utf-8"))
        if result["model"]["run"] == run:
            return result, path
    return None, None


REFERENCE, CROP_ALONE = "rsvt_run4_places", "crop_network_alone"


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _scores(rows, key="tamper_probability"):
    """volume_id -> (patient, kind, operation, score) from saved per-volume rows."""
    return {r["volume_id"]: (r["patient_id"], r["kind"], r["operation"], r[key]) for r in rows if r.get(key) is not None}


def comparison(parent, trained, config, baselines, resamples=2000, seed=13):
    """Rows of the final table (run 3 as it ran, run 4, the crop network alone, every finished baseline) and each
    row's per-volume validation scores, for paired differences."""
    rows, scores = [], {}
    saved = _read(Path(trained["folder"]) / "training/best_validation_predictions.json")
    ran = trainer.volume_metrics(saved, config["evaluation"]["fpr_targets"])
    run4, run4_path = _newest(parent, "c2f_*/place_training/" + places.RESULT, trained["run"])
    check, _ = _newest(parent, "c2f_*/scan_check/" + scan.RESULT, trained["run"])
    cost = (check or {}).get("cost", {})
    crop_scan, model = cost.get("crop_scan_gmac_per_scan_median"), cost.get("model_gmac_per_scan_median")
    rows.append({"name": "rsvt_run3_router", "label": "RSVT run 3 (router's 16 crops)",
                 **places.intervals(saved, resamples, seed), "gmac_per_scan": model,
                 "per_generator": ran["per_generator_auroc"]})
    scores["rsvt_run3_router"] = _scores(saved)
    if run4:
        predictions = _read(run4_path.parent / places.PREDICTIONS)
        rows.append({"name": REFERENCE, "label": "RSVT run 4 (crop network's 16 places, trained)",
                     **{op: run4["selected"]["intervals"][op] for op in OPERATIONS},
                     "gmac_per_scan": crop_scan + (model or 0) if crop_scan is not None else None,
                     "per_generator": run4["selected"]["metrics"]["per_generator_auroc"]})
        scores[REFERENCE] = _scores(predictions)
        folder = Path(parent) / run4["crop_weights"]["run"] / "hard_negative_check"
        if (folder / negatives.VOLUMES).exists():
            detection = _read(folder / negatives.RESULT)["after"]["detection"]["largest_crop"]
            crop = _scores(_read(folder / negatives.VOLUMES)["records"], "largest_crop_logit_after")
            generator = {r["volume_id"]: r["generator"] for r in predictions if r["kind"] == "manipulated"}
            negative = [s for _, kind, _, s in crop.values() if kind == "authentic"]
            by_generator = {g: scan._auroc([s for v, (_, kind, _, s) in crop.items()
                                            if kind == "manipulated" and generator.get(v) == g], negative)
                            for g in sorted(set(generator.values()))}
            rows.append({"name": CROP_ALONE, "label": "Crop network alone (largest crop score, no transformer)",
                         **{op: {"auroc": detection[op]["auroc"], "ci95": detection[op]["ci95"]} for op in OPERATIONS},
                         "gmac_per_scan": crop_scan, "per_generator": by_generator})
            scores[CROP_ALONE] = crop
    for name, result in sorted(baselines.items()):
        rows.append({"name": name, "label": f"Baseline {name}", **{op: result["intervals"][op] for op in OPERATIONS},
                     "gmac_per_scan": result["gmac_per_scan"], "per_generator": result["metrics"]["per_generator_auroc"]})
        predictions = Path(result["folder"]) / "best_validation_predictions.json"
        if predictions.exists():  # a model without an eligible checkpoint saved none: no paired difference
            scores[name] = _scores(_read(predictions))
    return rows, scores


def paired(scores, rows, resamples=2000, seed=13):
    """Run 4 minus every other row, per operation, on the same validation patients (paired bootstrap)."""
    if REFERENCE not in scores:
        return []
    return [{"first": REFERENCE, "second": r["name"],
             **{op: scan.paired_auroc_difference(scores[REFERENCE], scores[r["name"]], op, resamples, seed)
                for op in OPERATIONS}}
            for r in rows if r["name"] != REFERENCE and r["name"] in scores]


def interpret(rows, differences=None):
    """Run 4 against the best dense baseline per operation: by the paired difference when it is known (ahead or behind
    when its 95% interval excludes zero), otherwise by whether the two intervals overlap."""
    ours = next((r for r in rows if r["name"] == REFERENCE), None)
    dense = [r for r in rows if r["name"] in MODELS]
    if ours is None or not dense:
        return "Run 4 or the baselines are missing, so there is nothing to compare yet."
    against = {d["second"]: d for d in differences or []}
    parts, behind, level = [], [], []
    for op in OPERATIONS:
        best = max(dense, key=lambda r: r[op]["auroc"] or 0)
        a, b = ours[op], best[op]
        d = (against.get(best["name"]) or {}).get(op)
        if d and d.get("ci95"):
            low, high = d["ci95"]
            relation = "ahead of" if low > 0 else "behind" if high < 0 else "level with"
            evidence = f"paired difference {d['difference']:+.2f}, 95% interval {low:+.2f} to {high:+.2f}"
        else:
            overlap = bool(a["ci95"] and b["ci95"] and a["ci95"][0] <= b["ci95"][1] and b["ci95"][0] <= a["ci95"][1])
            relation = "level with" if overlap else "ahead of" if a["auroc"] > b["auroc"] else "behind"
            evidence = "intervals " + ("overlap" if overlap else "do not overlap")
        (behind if relation == "behind" else level if relation == "level with" else []).append(op)
        parts.append(f"{op}: run 4 {a['auroc']:.2f} vs best baseline {best['name']} {b['auroc']:.2f} ({relation}; "
                     f"{evidence})")
    text = "On validation, " + "; ".join(parts) + "."
    crop = against.get(CROP_ALONE) or {}
    if all((crop.get(op) or {}).get("ci95") for op in OPERATIONS):
        text += (" Over the crop network alone, run 4 adds " + "; ".join(
            f"{crop[op]['difference']:+.2f} ({crop[op]['ci95'][0]:+.2f} to {crop[op]['ci95'][1]:+.2f}) for {op}"
            for op in OPERATIONS) + ".")
        if any(crop[op]["ci95"][0] <= 0 for op in OPERATIONS):
            text += (" That gain is not clearly above zero, so most of run 4's lead comes from the crop network scanning "
                     "the whole scan at full resolution, not from the transformer on top.")
    if behind:
        return text + (" A dense model does better for " + " and ".join(behind) + ", so the crop-network approach needs "
                       "rethinking before more tuning; compare where each succeeds by generator.")
    if level:
        return text + (" Run 4 is not clearly better than the dense baselines yet; the case for the method then rests on "
                       "what it costs and on improving the weak generators, and the test set should wait.")
    return text + " Run 4 is ahead of every dense baseline; fix the comparison before the test set is opened."


# --------------------------------------------------------------------------- run


def train_baselines(store, trained, output_dir, *, names=tuple(MODELS), device="cuda", runs_parent=None,
                    resamples=2000, models=None, progress=None):
    """Train the named baselines on the trained run's patients and settings; compare them with runs 3 and 4 and the
    crop network alone. With no names, nothing is trained or copied: the finished baselines are compared again."""
    specs = models or MODELS
    unknown = [n for n in names if n not in specs]
    if unknown:
        raise ValueError("Unknown baselines: " + ", ".join(unknown))
    device = torch.device(device)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    training = Path(trained["folder"]) / "training"
    contract = json.loads((training / "run_contract.json").read_text(encoding="utf-8"))
    if sha256_path(store.root / "manifest.json") != contract["manifest_sha256"]:
        raise ValueError("The trained run used another dataset manifest than this store")
    config = trainer.validate_config(json.loads((training / "resolved_config.json").read_text(encoding="utf-8")))
    train, validation = trainer.build_datasets(store, config)
    if names:
        store.localize(train.rows + validation.rows, progress=progress)
    results, views = {}, {}
    for name in names:
        spec = specs[name]
        if spec["size"] not in views:
            views[spec["size"]] = Views(store, train.rows + validation.rows, spec["size"], device, progress)
        results[name] = {**train_one(name, spec, views[spec["size"]], train, validation, config, device, output,
                                     resamples=resamples, progress=progress), "folder": str(output / name)}
        if progress:
            progress({"stage": "baseline_done", "model": name, "best_epoch": results[name]["best_epoch"],
                      **{op: results[name]["intervals"][op]["auroc"] for op in OPERATIONS}})
    everything = {**(finished(runs_parent, digest_json(config)) if runs_parent else {}), **results}
    seed = config["training"]["seed"]
    rows, scores = comparison(runs_parent or output.parent.parent, trained, config, everything, resamples, seed)
    differences = paired(scores, rows, resamples, seed)
    result = {"schema_version": SCHEMA, "model": {"run": trained["run"]}, "trained_here": list(names),
              "baselines": {n: {k: v for k, v in r.items() if k != "history"} for n, r in everything.items()},
              "comparison": rows, "paired_differences": differences, "interpretation": interpret(rows, differences),
              "design": ("dense whole-scan baselines on the trained run's patients, batches, schedule, early stopping "
                         "and checkpoint rule; class-balanced BCE plus removal BCE, no tail risk; left-right flips"),
              "compute_scope": ("multiply-accumulates per scan: run 4 = the crop network scanning the whole scan plus the "
                                "whole scan classifier (an upper bound); crop network alone = the scan; run 3 = the "
                                "model reading the router's crops; baselines = one forward pass"),
              "validation_volumes": dict(Counter(v["operation"] or "authentic" for v in validation.rows)),
              "scope": ("exploratory; validation chose every checkpoint, and run 4's design was also shaped by several "
                        "looks at these validation scans while each baseline had one, so run 4's lead here is "
                        "optimistic; the test set is not opened"),
              "test_volumes_opened": 0}
    write_json(output / RESULT, result)
    return result
