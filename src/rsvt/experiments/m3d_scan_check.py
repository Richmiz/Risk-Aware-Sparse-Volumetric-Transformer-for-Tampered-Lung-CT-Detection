"""Can the crop network choose the crops? A scan of every validation scan with a trained model, no training.

Run 3 (27 Nov 2026, selected epoch 12) showed where the model loses. With the edit's crop added its validation
AUROC was 0.93 for removal and 0.87 for insertion; with the router's 16 crops alone, 0.66 and 0.55. The router's
crops held the edit in 55% of removal and 35% of insertion scans, and even on those scans the score was about 0.68.
The router reads a 96^3 view, in which a small inserted nodule spans two or three voxels.

This check (30 Nov 2026) keeps the trained model as it is and lets its crop network choose the crops. For every
validation scan it cuts crops of the model's own shape on a lattice over the whole scan (half a crop apart by
default), keeps those whose coarse-view footprint passes the router's body test, and scores each with the crop
network. It reports:

1. Reproduction: the loaded model must give its saved validation scores again, or the check stops.
2. Finding the edit: how often the crop network's top K distinct places (no two crops overlapping) hold the edit,
   next to the router's recall, and the rank of the first crop that holds it.
3. Scan AUROC from the largest crop score alone (no fusion).
4. Scan AUROC of the full model when its crops are the crop network's top 16 (and 32) distinct places instead of
   the router's: same weights, same coarse context, no retraining.
5. Cost: crops and multiply-accumulates per scan, and seconds per scan on this GPU.

A manipulated scan equals its real series outside the changed voxels, and the crop network reads nothing outside
its crop (the residual is taken inside the crop and GroupNorm normalises each crop on its own). So each real
series is scanned once, and a manipulated scan scores again only the crops that overlap the box around its changed
voxels; every other score is reused. Candidate crops come from each scan's own coarse view, never from its label.

Train/validation only; no test volume is opened. Exploratory: the rules in `interpret` describe the result; they
are not pre-registered endpoints.

Result (30 Nov 2026, run 3's epoch 12): the top 16 places reached the edit in 87% of removal and 75% of insertion
scans (router 55% and 35%), but every authentic scan held crops scored about as high, so the largest crop score gave
AUROC 0.59 and 0.72 and the model reading the top 16 places 0.56 and 0.67. `interpret` now sends a result like that
to hard negatives (`m3d_hard_negative_check`) rather than to retraining the scan classifier.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import copy
import inspect
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from rsvt.data.m3dsynth_dataset import COARSE_SHAPE, VolumeCase, crop_shape_for, crop_tamper_threshold
from rsvt.data.m3dsynth_store import digest_json, sha256_path, write_json
from rsvt.evaluation.classification import binary_auroc
from rsvt.models.coarse_to_fine import CoarseToFineRSVT, compute_estimate
from rsvt.training import coarse_to_fine as trainer
from rsvt.training.checkpoint import load_checkpoint
from rsvt.utils.reproducibility import seed_everything

SCHEMA = "m3d_scan_check_v1"
RESULT, VOLUMES = "scan_check.json", "scan_check_volumes.json"
KS = (8, 16, 32, 64)
FUSE_KS = (16, 32)
OPERATIONS = ("removal", "insertion")
# The router's body test (VolumeCase): a cell is a candidate when its mean coarse value exceeds this.
BODY_THRESHOLD = inspect.signature(VolumeCase.__init__).parameters["body_threshold"].default
SCORES = {"router": "the model as trained: its router's crops",
          "with_edit_crop": "diagnostic: the router's crops plus one at the edit (authentic scans: at a real site)",
          "largest_crop": "the largest crop-network score over the whole scan, no fusion",
          "crop_chosen_16": "the model reading the crop network's top 16 distinct places instead of the router's crops",
          "crop_chosen_32": "the same with the top 32 places"}
NEEDED = ("best.pt", "best.pt.json", "run_contract.json", "resolved_config.json", "best_validation_predictions.json")


# --------------------------------------------------------------------------- the trained model


def find_trained_run(parent, setting="auto"):
    """The training run whose selected checkpoint is scanned: "auto" = the newest run that saved one, or a run folder."""
    folders = sorted(Path(parent).glob("c2f_*"), reverse=True) if setting == "auto" else [Path(setting)]
    for folder in folders:
        training = folder / "training"
        if all((training / name).exists() for name in NEEDED):
            receipt = json.loads((training / "best.pt.json").read_text(encoding="utf-8"))
            return {"folder": str(folder), "run": folder.name, "weights_sha256": receipt["sha256"],
                    "epoch": receipt["epoch"]}
        if setting != "auto":
            raise ValueError(f"SCAN_MODEL names {folder}, which holds no selected checkpoint (training/best.pt). "
                             'Set SCAN_MODEL = "auto" or name a training run.')
    raise ValueError("No training run with a selected checkpoint (training/best.pt) was found in Drive")


def load_trained(folder, store, device):
    """The selected model of a training run, checked against its receipt, run contract and this store's manifest."""
    training = Path(folder) / "training"
    contract = json.loads((training / "run_contract.json").read_text(encoding="utf-8"))
    if sha256_path(store.root / "manifest.json") != contract["manifest_sha256"]:
        raise ValueError("The trained run used another dataset manifest than this store")
    config = trainer.validate_config(json.loads((training / "resolved_config.json").read_text(encoding="utf-8")))
    if digest_json(config) != contract["config_sha256"]:
        raise ValueError("The trained run's saved configuration differs from its run contract")
    state = load_checkpoint(training / "best.pt", digest_json(contract), expected_format=trainer.FORMAT)
    model = CoarseToFineRSVT(**config["model"])
    model.load_state_dict(state["model"])
    model.to(device).eval()
    receipt = json.loads((training / "best.pt.json").read_text(encoding="utf-8"))
    return model, config, {"folder": str(folder), "run": Path(folder).name, "epoch": state["epoch"],
                           "weights_sha256": receipt["sha256"], "run_contract_sha256": digest_json(contract)}


def reproduce(rows, saved, tolerance):
    """Do the loaded model's validation scores equal the ones saved with its checkpoint?"""
    ours, theirs = {r["volume_id"]: r for r in rows}, {r["volume_id"]: r for r in saved}
    common = sorted(set(ours) & set(theirs))
    difference = max((abs(ours[v]["tamper_probability"] - theirs[v]["tamper_probability"]) for v in common), default=None)
    same = set(ours) == set(theirs)
    return {"volumes": len(ours), "saved_volumes": len(theirs), "same_volumes": same, "tolerance": tolerance,
            "max_probability_difference": None if difference is None else float(difference),
            "match": bool(same and difference is not None and difference <= tolerance)}


# --------------------------------------------------------------------------- crops on a lattice


def lattice_starts(native_shape, crop_shape, stride_fraction=.5):
    """Start voxels of overlapping crops covering the scan, `stride_fraction` of a crop apart along each axis."""
    if not 0 < stride_fraction <= 1:
        raise ValueError("stride_fraction must be in (0, 1]")
    axes = []
    for n, s in zip(native_shape, crop_shape):
        step = max(1, int(round(s * stride_fraction)))
        count = max(1, math.ceil(max(int(n) - s, 0) / step) + 1)
        axes.append(np.arange(count) * step)
    return np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)


def body_candidates(coarse, starts, crop_shape, native_shape, threshold=BODY_THRESHOLD):
    """Crops whose footprint on the coarse view has a mean above the router's body threshold."""
    c = np.asarray(coarse.shape)
    n, size = np.asarray(native_shape, dtype=float), np.asarray(crop_shape)
    lo = np.clip(np.floor(starts * c / n).astype(int), 0, c - 1)
    hi = np.clip(np.ceil((starts + size) * c / n).astype(int), lo + 1, c)
    table = np.zeros(tuple(c + 1))
    table[1:, 1:, 1:] = np.asarray(coarse, dtype=np.float64).cumsum(0).cumsum(1).cumsum(2)
    total = np.zeros(len(starts))
    for corner in range(8):  # inclusion-exclusion over the box corners
        pick = [(hi if corner >> axis & 1 else lo)[:, axis] for axis in range(3)]
        sign = (-1) ** (3 - bin(corner).count("1"))
        total += sign * table[pick[0], pick[1], pick[2]]
    return total / (hi - lo).prod(1) > threshold


def window_crop(window, start, shape):
    """The model's crop at `start` from a windowed real series: zero and invalid outside the scan (as `M3DStore.crop`)."""
    image, valid = np.zeros(shape, np.float32), np.zeros(shape, bool)
    source, target = [], []
    for a, s, n in zip(start, shape, window.shape):
        lo, hi = max(int(a), 0), min(int(a) + s, n)
        if hi <= lo:
            return image, valid
        source.append(slice(lo, hi))
        target.append(slice(lo - int(a), hi - int(a)))
    image[tuple(target)] = window[tuple(source)]
    valid[tuple(target)] = True
    return image, valid


def _score(model, cut, indices, device, batch):
    """Crop-network tokens and tamper logits of the crops `cut(i)` returns, in batches, on the CPU."""
    tokens, logits = [], []
    indices = list(indices)
    with torch.inference_mode():
        for i in range(0, len(indices), batch):
            crops = [cut(j) for j in indices[i:i + batch]]
            image = torch.from_numpy(np.stack([c[0] for c in crops]))[:, None].to(device)
            valid = torch.from_numpy(np.stack([c[1] for c in crops]))[:, None].to(device)
            out = model.encode_crops(image, valid)
            tokens.append(out["tokens"].float().cpu())
            logits.append(out["tamper_logits"].float().cpu())
    if not tokens:
        return torch.zeros(0, model.norm.normalized_shape[0]), torch.zeros(0)
    return torch.cat(tokens), torch.cat(logits)


def distinct_places(order, starts, crop_shape, k):
    """The best-scoring crops in `order`, skipping any crop that overlaps one already kept."""
    kept, size = [], np.asarray(crop_shape)
    for i in order:
        if len(kept) == k:
            break
        if kept and np.all(np.abs(starts[kept] - starts[i]) < size, axis=1).any():
            continue
        kept.append(int(i))
    return kept


def _sync(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


@torch.inference_mode()
def scan_series(model, store, key, volumes, *, crop_mm, stride_fraction=.5, batch=16, device="cpu", ks=KS,
                fuse_ks=FUSE_KS, keep_scores=False):
    """Scan one real series once, then score each of its validation volumes from those crops.

    A manipulated volume scores again only the crops overlapping the box around its changed voxels; a crop
    holds the edit when it contains at least the training label's share of the changed voxels.
    """
    info = store.series[key]
    native = np.asarray(info["shape_zyx"])
    shape = crop_shape_for(info["geometry"]["spacing_zyx"], crop_mm)
    size = np.asarray(shape)
    starts = lattice_starts(native, shape, stride_fraction)
    centers = starts + size / 2.  # `M3DStore.crop` starts a crop at round(centre - shape/2): exactly these starts
    positions = torch.from_numpy(np.clip(centers / (native - 1) * 2. - 1., -1, 1).astype(np.float32))
    window = store.lut(key)[np.asarray(store.real(key))]
    tokens = torch.zeros(len(starts), model.norm.normalized_shape[0])
    logits = torch.zeros(len(starts))
    scored = np.zeros(len(starts), bool)

    def fill(indices):
        todo = [int(i) for i in indices if not scored[i]]
        if todo:
            tokens[todo], logits[todo] = _score(model, lambda i: window_crop(window, starts[i], shape), todo, device, batch)
            scored[todo] = True

    _sync(device)
    began = time.perf_counter()
    real_candidates = np.flatnonzero(body_candidates(store.coarse_real(key), starts, shape, native))
    fill(real_candidates)
    _sync(device)
    cost = {"series_key": key, "crop_shape_zyx": list(shape), "lattice_crops": len(starts),
            "candidates": len(real_candidates), "seconds": time.perf_counter() - began}
    records = []
    for volume in volumes:
        view = store.coarse(volume)
        candidates = np.flatnonzero(body_candidates(view, starts, shape, native))
        fill(candidates)  # rare: a crop that passes the body test only with the edit in view
        v_tokens, v_logits = tokens, logits
        inside = np.zeros(len(starts), np.int64)
        threshold, total = 0., 0
        manipulated = volume["kind"] == "manipulated"
        if manipulated:
            changed = store.box(volume)[1]
            points = np.argwhere(changed)
            total = len(points)
            if total:
                box = np.asarray(volume["box_start_zyx"])
                lo, hi = points.min(0) + box, points.max(0) + 1 + box
                threshold = crop_tamper_threshold(total, hi - lo, shape)
                near = np.flatnonzero(np.all((starts < hi) & (starts + size > lo), axis=1))

                def edited(i):
                    image, valid, edit = store.crop(volume, centers[i], shape)
                    inside[i] = int(edit.sum())
                    return image, valid
                t, s = _score(model, edited, near, device, batch)
                v_tokens, v_logits = tokens.clone(), logits.clone()
                v_tokens[near.tolist()], v_logits[near.tolist()] = t, s
        touch = inside > 0
        hold = touch & (inside >= threshold)
        values = v_logits[candidates].numpy()
        order = candidates[np.argsort(-values, kind="stable")]
        places = distinct_places(order, starts, shape, max((*ks, *fuse_ks)))
        ranks = np.flatnonzero(hold[order])
        record = {"volume_id": volume["volume_id"], "kind": volume["kind"], "generator": volume["generator"],
                  "operation": volume["operation"], "patient_id": volume["patient_id"], "crop_shape_zyx": list(shape),
                  "lattice_crops": len(starts), "candidates": len(candidates),
                  "largest_crop_logit": float(values.max()) if len(values) else None,
                  "crops_holding_edit": int(hold[candidates].sum()) if manipulated else None,
                  "first_edit_rank": int(ranks[0]) + 1 if len(ranks) else None,
                  "places": ({str(k): {"hold": bool(hold[places[:k]].any()), "touch": bool(touch[places[:k]].any())}
                              for k in ks} if manipulated else None),
                  "top_crops_hold": {str(k): bool(hold[order[:k]].any()) for k in ks} if manipulated else None}
        coarse = model.encode_coarse(torch.from_numpy(np.ascontiguousarray(view, dtype=np.float32))[None, None].to(device))
        record["crop_chosen"] = {}
        for k in fuse_ks:
            pick = places[:k]
            if not pick:
                record["crop_chosen"][str(k)] = None
                continue
            fused = model.fuse(coarse, {"tokens": v_tokens[pick].to(device), "tamper_logits": v_logits[pick].to(device)},
                               positions[pick].to(device))
            record["crop_chosen"][str(k)] = {"tamper_probability": float(torch.sigmoid(fused["tamper_logit"])),
                                             "removal_probability": float(torch.sigmoid(fused["removal_logit"]))}
        if keep_scores:
            record["_scores"] = {"logits": v_logits.clone(), "candidates": candidates, "starts": starts,
                                 "centers": centers, "shape": shape, "places": places,
                                 "place_tokens": v_tokens[places].clone(), "place_positions": positions[places].clone()}
        records.append(record)
    return records, cost


# --------------------------------------------------------------------------- metrics


def _auroc(positive, negative):
    if not len(positive) or not len(negative):
        return None
    return binary_auroc(np.r_[np.zeros(len(negative)), np.ones(len(positive))].astype(int),
                        np.r_[np.asarray(negative, float), np.asarray(positive, float)])


def auroc_interval(positive, negative, resamples=2000, seed=13):
    """95% percentile interval of an AUROC, resampling whole patients; `positive`/`negative` are (patient, score)."""
    patients = sorted({p for p, _ in positive} | {p for p, _ in negative})
    groups = {}
    for name, items in (("pos", positive), ("neg", negative)):
        values = defaultdict(list)
        for patient, score in items:
            values[patient].append(score)
        groups[name] = [np.asarray(values.get(p, []), float) for p in patients]
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(resamples):
        chosen = rng.integers(0, len(patients), len(patients))
        value = _auroc(np.concatenate([groups["pos"][c] for c in chosen]), np.concatenate([groups["neg"][c] for c in chosen]))
        if value is not None:
            draws.append(value)
    return [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))] if draws else None


def paired_auroc_difference(first, second, operation, resamples=2000, seed=13):
    """AUROC of `first` minus AUROC of `second` (removal or insertion against authentic scans) on the volumes both
    scored, with a 95% percentile interval from one patient resample per draw for both models (a paired bootstrap).
    `first` / `second` map volume_id to (patient, kind, operation, score)."""
    shared = sorted(set(first) & set(second))
    rows = [v for v in shared if first[v][1] == "authentic" or (first[v][1] == "manipulated" and first[v][2] == operation)]
    patients = sorted({first[v][0] for v in rows})
    groups = defaultdict(lambda: ([], [], [], []))  # per patient: positives and negatives of each model
    for v in rows:
        slot = 0 if first[v][1] == "manipulated" else 1
        groups[first[v][0]][slot].append(first[v][3])
        groups[first[v][0]][slot + 2].append(second[v][3])
    groups = [tuple(np.asarray(x, float) for x in groups[p]) for p in patients]

    def difference(chosen):
        parts = [np.concatenate([groups[c][k] for c in chosen]) if len(chosen) else np.zeros(0) for k in range(4)]
        a, b = _auroc(parts[0], parts[1]), _auroc(parts[2], parts[3])
        return None if a is None or b is None else a - b
    point = difference(range(len(patients)))
    if point is None:
        return None
    rng = np.random.default_rng(seed)
    draws = [d for d in (difference(rng.integers(0, len(patients), len(patients))) for _ in range(resamples))
             if d is not None]
    return {"difference": float(point),
            "ci95": [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))] if draws else None,
            "share_at_or_below_zero": float(np.mean(np.asarray(draws) <= 0)) if draws else None,
            "patients": len(patients), "volumes": len(rows)}


def score_of(record, name):
    if name == "router":
        return (record.get("router") or {}).get("tamper_probability")
    if name == "with_edit_crop":
        return (record.get("router") or {}).get("tamper_probability_with_site")
    if name == "largest_crop":
        return record["largest_crop_logit"]
    fused = record["crop_chosen"].get(name.rsplit("_", 1)[1])
    return fused["tamper_probability"] if fused else None


def detection(records, resamples=2000, seed=13, names=tuple(SCORES)):
    """AUROC against authentic scans (removal, insertion, all) with patient-level intervals, for each way of scoring."""
    out = {}
    for name in names:
        negative = [(r["patient_id"], score_of(r, name)) for r in records if r["kind"] == "authentic"]
        negative = [item for item in negative if item[1] is not None]
        entry = {}
        for group in OPERATIONS + ("all",):
            positive = [(r["patient_id"], score_of(r, name)) for r in records
                        if r["kind"] == "manipulated" and group in ("all", r["operation"])]
            positive = [item for item in positive if item[1] is not None]
            point = _auroc([s for _, s in positive], [s for _, s in negative])
            entry[group] = {"auroc": point, "scans": len(positive),
                            "ci95": auroc_interval(positive, negative, resamples, seed) if point is not None else None}
        operations = [entry[op]["auroc"] for op in OPERATIONS]
        entry["selection_auroc"] = float(np.mean(operations)) if None not in operations else None
        out[name] = entry
    return out


def _share(values):
    values = list(values)
    return float(np.mean(values)) if values else None


def finding(records, ks=KS):
    """How often the edit is among the crop network's top places, next to the router's recall, per operation."""
    out = {}
    for op in OPERATIONS:
        members = [r for r in records if r["kind"] == "manipulated" and r["operation"] == op]
        if not members:
            out[op] = None
            continue
        ranks = [r["first_edit_rank"] for r in members if r["first_edit_rank"] is not None]
        routed = all(r.get("router") for r in members)
        out[op] = {"scans": len(members),
                   "router_recall": _share(bool(r["router"]["router_hit"]) for r in members) if routed else None,
                   "edit_is_top_crop": _share(r["first_edit_rank"] == 1 for r in members),
                   "places_touch": {str(k): _share(r["places"][str(k)]["touch"] for r in members) for k in ks},
                   "places_hold": {str(k): _share(r["places"][str(k)]["hold"] for r in members) for k in ks},
                   "top_crops_hold": {str(k): _share(r["top_crops_hold"][str(k)] for r in members) for k in ks},
                   "edit_in_some_candidate": _share((r["crops_holding_edit"] or 0) > 0 for r in members),
                   "first_edit_rank_median": float(np.median(ranks)) if ranks else None,
                   "first_edit_rank_p90": float(np.percentile(ranks, 90)) if ranks else None}
    return out


def chosen_rows(records, k):
    """Rows for `trainer.volume_metrics` with the model reading the crop network's top k places."""
    rows = []
    for r in records:
        fused = r["crop_chosen"].get(str(k))
        if fused is None:
            continue
        p, y = fused["tamper_probability"], float(r["kind"] == "manipulated")
        q = min(max(p, 1e-7), 1 - 1e-7)
        rows.append({"volume_id": r["volume_id"], "kind": r["kind"], "generator": r["generator"],
                     "operation": r["operation"], "patient_id": r["patient_id"], "tamper_probability": p,
                     "removal_probability": fused["removal_probability"],
                     "max_crop_probability": 1. / (1. + math.exp(-r["largest_crop_logit"])),
                     "router_hit": r["places"][str(k)]["touch"] if r["places"] else None,
                     "volume_loss": -(y * math.log(q) + (1 - y) * math.log(1 - q))})
    return rows


def cost_summary(model, records, series_costs):
    """Multiply-accumulates per scan: the model as trained, the crop scan, and the crop network over every voxel."""
    cpu = copy.deepcopy(model).cpu()
    estimates = {}
    per_scan = []
    shapes = {c["series_key"]: c for c in series_costs}
    for r in records:
        shape = tuple(r["crop_shape_zyx"])
        if shape not in estimates:
            estimates[shape] = compute_estimate(cpu, COARSE_SHAPE, shape, cpu.crops_at_inference, shape)
        e = estimates[shape]
        per_scan.append({"model": e["total_gmac"], "scan": e["coarse_gmac"] + r["candidates"] * e["fine_gmac_per_crop"]})
    seconds = [c["seconds"] for c in shapes.values()]
    median = lambda values: float(np.median(values)) if len(values) else None
    return {"crops_per_scan_median": median([r["candidates"] for r in records]),
            "lattice_crops_per_scan_median": median([r["lattice_crops"] for r in records]),
            "model_gmac_per_scan_median": median([c["model"] for c in per_scan]),
            "crop_scan_gmac_per_scan_median": median([c["scan"] for c in per_scan]),
            "crop_scan_over_model": median([c["scan"] / c["model"] for c in per_scan]),
            "crop_scan_seconds_per_scan_median": median(seconds),
            "fine_gmac_per_crop": {"x".join(map(str, s)): e["fine_gmac_per_crop"] for s, e in estimates.items()},
            "scope": ("conv/linear MACs from hooks plus analytic attention (compute_estimate); seconds are wall time of "
                      "the crop scan of one real series on this runtime, crop cutting included")}


def interpret(found, detected):
    router, chosen = detected["router"], detected["crop_chosen_16"]
    if router["selection_auroc"] is None or chosen["selection_auroc"] is None or None in found.values():
        return "Too few validation scans of each operation to compare the two ways of choosing crops."
    gain = chosen["selection_auroc"] - router["selection_auroc"]
    pairs = ", ".join(f"{op} {router[op]['auroc']:.2f} to {chosen[op]['auroc']:.2f}" for op in OPERATIONS)
    recall = ", ".join(f"{op} {100 * found[op]['places_touch']['16']:.0f}% vs {100 * found[op]['router_recall']:.0f}%"
                       for op in OPERATIONS)
    if gain >= .10:
        return (f"Letting the crop network choose the crops raises the model's validation AUROC ({pairs}) without "
                f"retraining; its top 16 places reach the edit more often than the router's crops ({recall}). Make "
                "crop-network selection the model's crop selection and retrain the scan classifier on it (run 4).")
    better = all(found[op]["places_touch"]["16"] >= found[op]["router_recall"] + .15 for op in OPERATIONS)
    largest = detected["largest_crop"]
    # 30 Nov 2026: reaching the edit is not enough when authentic scans hold crops that score as high. The largest
    # crop score needs no fusion, so a retrained scan classifier cannot be expected to get far beyond it.
    if largest["selection_auroc"] is not None and largest["selection_auroc"] < .75:
        reach = "reach the edit more often than" if better else "reach the edit no more often than"
        return (f"The crop network's top 16 places {reach} the router's crops ({recall}), but authentic scans hold crops "
                f"it scores as high: the largest crop score separates edited from authentic scans with AUROC "
                f"{largest['removal']['auroc']:.2f} (removal) and {largest['insertion']['auroc']:.2f} (insertion). Train "
                "the crop network with hard negatives from training scans before using it to choose crops.")
    if better:
        return (f"The crop network's top 16 places reach the edit more often than the router's crops ({recall}), but the "
                f"scan classifier, trained on router crops, gains only {gain:+.2f} AUROC ({pairs}). Retrain the "
                "scan classifier on crop-chosen crops (run 4) before judging the selection.")
    return (f"The crop network's top 16 places reach the edit no more often than the router's crops ({recall}). Train it "
            "with hard negatives from training scans before using it to choose crops.")


# --------------------------------------------------------------------------- run


def scan_check(store, trained, output_dir, *, device="cuda", stride_fraction=.5, batch=16, tolerance=1e-3,
               resamples=2000, progress=None):
    """`trained` is `find_trained_run(...)`; writes scan_check.json and the per-scan scan_check_volumes.json."""
    device = torch.device(device)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    model, config, model_record = load_trained(trained["folder"], store, device)
    seed = config["training"]["seed"]
    seed_everything(seed, config["training"]["threads"])
    _, validation = trainer.build_datasets(store, config)
    store.localize(validation.rows, progress=progress)
    metrics, rows = trainer.evaluate(model, validation, device, config, progress=progress)
    saved = json.loads((Path(trained["folder"]) / "training/best_validation_predictions.json").read_text(encoding="utf-8"))
    reproduction = reproduce(rows, saved, tolerance)
    if progress:
        progress({"stage": "reproduction", **reproduction})
    base = {"schema_version": SCHEMA, "model": model_record, "reproduction": reproduction, "test_volumes_opened": 0}
    if not reproduction["match"]:
        write_json(output / RESULT, {**base, "interpretation": (
            "The loaded model does not give its saved validation scores, so nothing was scanned: the weights, the code or "
            "the data differ from the training run.")})
        raise ValueError("The trained model does not reproduce its saved validation scores; nothing was scanned")
    by_series = defaultdict(list)
    for volume in validation.rows:
        by_series[volume["series_key"]].append(volume)
    router = {r["volume_id"]: r for r in rows}
    records, series_costs = [], []
    for i, (key, volumes) in enumerate(sorted(by_series.items()), 1):
        items, cost = scan_series(model, store, key, volumes, crop_mm=config["data"]["crop_mm"],
                                  stride_fraction=stride_fraction, batch=batch, device=device)
        for item in items:
            r = router[item["volume_id"]]
            item["router"] = {k: r.get(k) for k in ("tamper_probability", "removal_probability", "router_hit",
                                                     "tamper_probability_with_site", "site_crop_probability")}
        records += items
        series_costs.append(cost)
        if progress:
            progress({"stage": "scan", "series": i, "of": len(by_series), "crops": cost["candidates"],
                      "seconds": round(cost["seconds"], 2)})
    found, detected = finding(records), detection(records, resamples, seed)
    fpr = config["evaluation"]["fpr_targets"]
    result = {**base,
              "question": "can the trained model's crop network choose the crops its scan classifier reads?",
              "design": ("no training: the selected checkpoint scores crops of its own shape on a lattice over each "
                         "validation scan; candidates pass the router's body test on the scan's own coarse view; the "
                         "scan classifier then reads the crop network's top K distinct places (no two overlapping) in "
                         "place of the router's crops"),
              "settings": {"stride_fraction": stride_fraction, "crop_mm": config["data"]["crop_mm"], "ks": list(KS),
                           "fuse_ks": list(FUSE_KS), "body_threshold": BODY_THRESHOLD, "batch": batch,
                           "tolerance": tolerance, "bootstrap_resamples": resamples, "seed": seed, "device": str(device),
                           "router_crops": model.crops_at_inference},
              "scans": {"authentic": sum(r["kind"] == "authentic" for r in records),
                        **dict(Counter(r["operation"] for r in records if r["kind"] == "manipulated")),
                        "patients": len({r["patient_id"] for r in records}), "series": len(by_series)},
              "definitions": {"touch": "the crop contains at least one changed voxel (comparable to router recall)",
                              "hold": "the crop contains the training label's share of the changed voxels",
                              "places": "the crop network's best crops, skipping any that overlaps one already kept"},
              "finding": found, "detection": detected, "scores": SCORES,
              "router_metrics": metrics,
              "crop_chosen_metrics": {str(k): trainer.volume_metrics(chosen_rows(records, k), fpr) for k in FUSE_KS},
              "cost": cost_summary(model, records, series_costs),
              "interpretation": interpret(found, detected),
              "scope": ("exploratory, validation only; the same validation scans chose the run's checkpoint, so these are "
                        "comparisons between ways of choosing crops, not detection results")}
    write_json(output / VOLUMES, {"schema_version": SCHEMA, "records": records})
    write_json(output / RESULT, result)
    return result
