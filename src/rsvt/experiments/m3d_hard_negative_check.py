"""Hard negatives for the crop network: fine-tune it on its own false alarms, then scan the validation scans again.

The scan check (30 Nov 2026, run 3's selected model) showed that the crop network finds edits but also flags unedited
tissue. Its top 16 places reached the edit in 87% of removal and 75% of insertion scans, and the edit typically
ranked 6th of about 2,250 crops; but every authentic scan held crops it scored as near certain (median top logit
3.8), the edit was the single top crop in only about a third of edited scans, and the largest crop score separated
edited from authentic scans with AUROC 0.59 (removal) and 0.72 (insertion). The network had been trained on edited
crops against the same crop unedited, plus a few random body crops per scan: never on the most suspicious unedited
tissue of a whole scan.

This check (agreed 30 Nov 2026) fine-tunes the crop network of a trained run's selected model; nothing else changes.

1. Mining: each training patient's real series (unedited, so every crop is a true negative) is scanned with the
   current crop network as the scan check does, and its top N distinct places become hard negatives.
2. Training: the pretraining check's edited site crops (label 1) and their unedited twins (label 0) from training
   patients, plus hard negatives (label 0, shifted and flipped). Loss weights: edited 1/2, unedited twins 1/4, hard
   negatives 1/4, so the edits keep half the weight. Mining and training repeat for `rounds`; negatives accumulate.
3. Validation, before and after: every validation scan is scanned (largest crop score AUROC per operation with
   patient-level intervals, how often the top places hold the edit, the edit's rank), the pretraining check's fixed
   validation pairs are scored (the edits must not be lost), and the top places of authentic scans are described:
   on a real-nodule site (where removals were made), on a healthy site (where insertions were made), partly outside
   the scan, on the first or last slices; each next to its rate among all candidate crops.

The fine-tuned weights are saved with a receipt. The run's scan classifier is not retrained, so its score on the top
16 places is reported only for reference. Train/validation only; no test volume is opened. Exploratory: the rules in
`interpret` describe the result; they are not pre-registered endpoints.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from rsvt.data.m3dsynth_store import digest_json, write_json
from rsvt.experiments import m3d_scan_check as scan
from rsvt.experiments.m3d_crop_check import OPERATIONS, pair_metrics, select_pairs
from rsvt.experiments.m3d_pretrain_check import WEIGHTS_FORMAT, _core, _schedule, fine_kwargs, pair_logits, site_pairs
from rsvt.training import coarse_to_fine as trainer
from rsvt.training.checkpoint import save_checkpoint
from rsvt.utils.reproducibility import seed_everything

SCHEMA = "m3d_hard_negative_check_v1"
RESULT, VOLUMES, WEIGHTS = "hard_negative_check.json", "hard_negative_check_volumes.json", "crop_network.pt"
LOSS_WEIGHTS = {"edited": .5, "unedited": .25, "hard": .25}
FACTS = ("real_nodule_site", "healthy_site", "partly_outside_scan", "end_slices")
DESCRIBE_TOP = 8  # top places of each authentic validation scan that are described


def _share(values):
    values = list(values)
    return float(np.mean(values)) if values else None


def _median(values):
    values = [v for v in values if v is not None]
    return float(np.median(values)) if values else None


# --------------------------------------------------------------------------- where false alarms sit


def crop_facts(store, key, starts, shape, index):
    """For crops `index` of a series' lattice: on a real-nodule (TM) or healthy (TB) site, partly outside, end slices."""
    index = np.asarray(index, dtype=int)
    native, size = np.asarray(store.series[key]["shape_zyx"]), np.asarray(shape)
    chosen = starts[index].reshape(-1, 3)
    inside = np.prod(np.clip(np.minimum(chosen + size, native) - np.maximum(chosen, 0), 0, None) / size, axis=1)
    sites = {"TM": np.zeros(len(chosen), bool), "TB": np.zeros(len(chosen), bool)}
    for site in store.sites.get(key, []):
        center = np.asarray(site["center_zyx"], dtype=float)
        sites[site["site_label"]] |= np.all((chosen <= center) & (center < chosen + size), axis=1)
    return {"real_nodule_site": sites["TM"], "healthy_site": sites["TB"], "partly_outside_scan": inside < 1,
            "end_slices": (chosen[:, 0] <= 0) | (chosen[:, 0] + size[0] >= native[0])}


class _Where:
    """Running shares of each fact among described places, and per-scan shares among all candidates."""

    def __init__(self):
        self.places, self.candidates = defaultdict(list), defaultdict(list)

    def add(self, store, key, kept, places):
        for name, flags in crop_facts(store, key, kept["starts"], kept["shape"], places).items():
            self.places[name] += flags.tolist()
        for name, flags in crop_facts(store, key, kept["starts"], kept["shape"], kept["candidates"]).items():
            self.candidates[name].append(float(flags.mean()) if len(flags) else 0.)

    def summary(self, label):
        return {name: {label: _share(self.places[name]), "all_candidates": _share(self.candidates[name])} for name in FACTS}


# --------------------------------------------------------------------------- mining and training


def mine(model, store, volumes, *, crop_mm, per_scan, stride_fraction=.5, batch=16, device="cpu", progress=None, label=""):
    """The top `per_scan` distinct places of each unedited (authentic) scan: crops the network flags that hold no edit."""
    model.eval()
    negatives, top, where = [], [], _Where()
    for i, volume in enumerate(volumes, 1):
        if volume["kind"] != "authentic":
            raise ValueError("Hard negatives come from unedited scans only")
        key = volume["series_key"]
        items, _ = scan.scan_series(model, store, key, [volume], crop_mm=crop_mm, stride_fraction=stride_fraction,
                                    batch=batch, device=device, ks=(per_scan,), fuse_ks=(), keep_scores=True)
        kept = items[0].pop("_scores")
        places = kept["places"][:per_scan]
        negatives += [{"series_key": key, "center": [float(c) for c in kept["centers"][j]],
                       "shape": [int(s) for s in kept["shape"]], "logit": float(kept["logits"][j])} for j in places]
        top.append(items[0]["largest_crop_logit"])
        where.add(store, key, kept, places)
        if progress and (i % 10 == 0 or i == len(volumes)):
            progress({"stage": "mining", "round": label, "scans": i, "of": len(volumes)})
    return negatives, {"scans": len(volumes), "negatives": len(negatives), "top_logit_median": _median(top),
                       "negative_logit_median": _median(n["logit"] for n in negatives), "where": where.summary("mined")}


def _negative_batches(store, volumes, negatives, picks, rng, jitter_fraction):
    """Hard negatives cut again with a random shift and left-right flip, grouped by crop shape."""
    groups = defaultdict(lambda: ([], []))
    for j in picks:
        item = negatives[int(j)]
        shape = tuple(item["shape"])
        center = np.asarray(item["center"]) + rng.uniform(-1, 1, 3) * np.asarray(shape) * jitter_fraction
        image, valid, _ = store.crop(volumes[item["series_key"]], center, shape)
        if rng.random() < .5:
            image, valid = image[..., ::-1], valid[..., ::-1]
        groups[shape][0].append(np.ascontiguousarray(image))
        groups[shape][1].append(np.ascontiguousarray(valid))
    return [(torch.from_numpy(np.stack(i))[:, None], torch.from_numpy(np.stack(v))[:, None]) for i, v in groups.values()]


def finetune(fine, positives, negatives, store, volumes, *, steps, batch_pairs, batch_negatives, lr, seed, device,
             jitter_fraction=.125, progress=None, label=""):
    """Train the crop network on edited site crops, their unedited twins and hard negatives (weights LOSS_WEIGHTS)."""
    fine.train()
    optimizer = torch.optim.AdamW(fine.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = _schedule(optimizer, steps)
    generator, rng = torch.Generator().manual_seed(seed), np.random.default_rng(seed)
    order, curve, window = torch.empty(0, dtype=torch.long), [], []
    for step in range(1, steps + 1):
        if len(order) < batch_pairs:
            order = torch.cat((order, torch.randperm(len(positives["items"]), generator=generator)))
        index, order = order[:batch_pairs], order[batch_pairs:]
        optimizer.zero_grad(set_to_none=True)
        terms = {"edited": 0., "unedited": 0., "hard": 0.}
        for i in index.tolist():
            item = positives["items"][i]
            # Both crops of a pair get the same shift and flip, so they still differ only in the edit.
            offset = [int(torch.randint(0, 2 * m + 1, (1,), generator=generator)) for m in item["margin"]]
            flip = bool(torch.rand(1, generator=generator) < .5)
            images = torch.stack((_core(item, "fake", offset), _core(item, "real", offset)))
            valid = torch.stack((_core(item, "valid", offset),) * 2)
            if flip:
                images, valid = images.flip(-1), valid.flip(-1)
            logits = fine(images.to(device), valid.to(device))["tamper_logits"]
            losses = F.binary_cross_entropy_with_logits(logits, torch.tensor([1., 0.], device=device), reduction="none")
            ((LOSS_WEIGHTS["edited"] * losses[0] + LOSS_WEIGHTS["unedited"] * losses[1]) / len(index)).backward()
            terms["edited"] += float(losses[0].detach()) / len(index)
            terms["unedited"] += float(losses[1].detach()) / len(index)
        picks = rng.choice(len(negatives), size=batch_negatives, replace=len(negatives) < batch_negatives)
        for images, valid in _negative_batches(store, volumes, negatives, picks, rng, jitter_fraction):
            logits = fine(images.to(device), valid.to(device))["tamper_logits"]
            losses = F.binary_cross_entropy_with_logits(logits, torch.zeros_like(logits), reduction="none")
            (LOSS_WEIGHTS["hard"] * losses.sum() / batch_negatives).backward()
            terms["hard"] += float(losses.detach().sum()) / batch_negatives
        torch.nn.utils.clip_grad_norm_(fine.parameters(), 5.)
        optimizer.step()
        scheduler.step()
        window.append(terms)
        if step % 50 == 0 or step == steps:
            curve.append({"step": step, "learning_rate": optimizer.param_groups[0]["lr"],
                          **{k: float(np.mean([w[k] for w in window])) for k in terms}})
            window = []
            if progress:
                progress({"stage": "hard_negative_training", "round": label, "step": step, "of": steps,
                          **{k: round(v, 4) for k, v in curve[-1].items() if k in terms}})
    fine.eval()
    return curve


# --------------------------------------------------------------------------- validation


def scan_validation(model, store, validation, *, crop_mm, stride_fraction=.5, batch=16, device="cpu", progress=None,
                    label=""):
    """Scan every validation scan; describe where the top places of authentic scans sit."""
    model.eval()
    by_series = defaultdict(list)
    for volume in validation.rows:
        by_series[volume["series_key"]].append(volume)
    records, where = [], _Where()
    for i, (key, volumes) in enumerate(sorted(by_series.items()), 1):
        items, _ = scan.scan_series(model, store, key, volumes, crop_mm=crop_mm, stride_fraction=stride_fraction,
                                    batch=batch, device=device, keep_scores=True)
        for item in items:
            kept = item.pop("_scores")
            if item["kind"] == "authentic":
                where.add(store, key, kept, kept["places"][:DESCRIBE_TOP])
        records += items
        if progress and (i % 10 == 0 or i == len(by_series)):
            progress({"stage": "validation_scan", "when": label, "series": i, "of": len(by_series)})
    return records, where.summary("top_places")


def summarize(records, false_alarms, fixed_pairs, resamples, seed):
    found = scan.finding(records)
    for op in OPERATIONS:
        if found.get(op):
            found[op].pop("router_recall", None)
    return {"finding": found,
            "detection": scan.detection(records, resamples, seed, names=("largest_crop", "crop_chosen_16")),
            "authentic_top_logit_median": _median(r["largest_crop_logit"] for r in records if r["kind"] == "authentic"),
            "false_alarms": false_alarms, "fixed_pairs": fixed_pairs}


def interpret(before, after):
    b, a = before["detection"]["largest_crop"], after["detection"]["largest_crop"]
    if None in (b["selection_auroc"], a["selection_auroc"]):
        return "Too few validation scans of each operation to compare the crop network before and after."
    change = ", ".join(f"{op} {b[op]['auroc']:.2f} to {a[op]['auroc']:.2f}" for op in OPERATIONS)
    pair = lambda result, op: (result["fixed_pairs"].get(op) or {}).get("paired_accuracy")
    lost = [op for op in OPERATIONS if None not in (pair(before, op), pair(after, op)) and pair(after, op) < pair(before, op) - .10]
    if lost:
        return (f"Hard negatives cost the crop network its edits: on the fixed validation pairs it fell for "
                + " and ".join(f"{op} ({100 * pair(before, op):.0f}% to {100 * pair(after, op):.0f}%)" for op in lost)
                + f" (largest crop score: {change}). Give the hard negatives less weight before using these weights.")
    if min(a[op]["auroc"] for op in OPERATIONS) >= .80:
        return (f"Hard negatives make the largest crop score separate edited from authentic scans ({change}). Proceed "
                "with run 4: the scan classifier trains on the crop network's top places, starting from these weights.")
    if a["selection_auroc"] - b["selection_auroc"] >= .05:
        return (f"Hard negatives help ({change}), but authentic scans still hold crops the network scores as high as "
                "edits. Mine and train more rounds, and look at where the remaining false alarms sit, before run 4.")
    return (f"Hard negatives did not help ({change}). Look at where the false alarms sit before more training; the crop "
            "network may need context beyond its crop to tell an edit from what it flags.")


# --------------------------------------------------------------------------- run


def hard_negative_check(store, trained, output_dir, *, device="cuda", rounds=2, steps=1500, batch_pairs=8,
                        batch_negatives=16, lr=3e-4, per_scan=16, per_operation_train=384, per_operation_validation=96,
                        stride_fraction=.5, batch=16, jitter_fraction=.125, resamples=2000, progress=None):
    """`trained` is `m3d_scan_check.find_trained_run(...)`; writes the result, per-scan scores and the new weights."""
    device = torch.device(device)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    model, config, model_record = scan.load_trained(trained["folder"], store, device)
    t, d = config["training"], config["data"]
    seed = t["seed"]
    seed_everything(seed, t["threads"])
    train, validation = trainer.build_datasets(store, config)
    generators = sorted(d["generators"])
    unedited = sorted((v for v in train.rows if v["kind"] == "authentic"), key=lambda v: v["series_key"])
    train_volumes = select_pairs(store, "train", generators, per_operation_train, seed)
    validation_volumes = select_pairs(store, "validation", generators, per_operation_validation, seed)
    if ({v["patient_id"] for v in unedited + train_volumes} & {v["patient_id"] for v in validation.rows}):
        raise ValueError("A training patient appears among the validation scans")
    store.localize(unedited + train_volumes + validation.rows, progress=progress)
    positives = site_pairs(store, train_volumes, d["crop_mm"], .125, progress, "train")
    fixed = site_pairs(store, validation_volumes, d["crop_mm"], 0., progress, "fixed")
    volumes = {v["series_key"]: v for v in unedited}
    common = dict(crop_mm=d["crop_mm"], stride_fraction=stride_fraction, batch=batch, device=device, progress=progress)

    def pairs_now():
        model.eval()
        fake, real = pair_logits(model.encode_crops, fixed["items"], device)
        return pair_metrics(fake, real, fixed["records"])

    start_pairs = pairs_now()
    before_records, before_where = scan_validation(model, store, validation, label="before", **common)
    before = summarize(before_records, before_where, start_pairs, resamples, seed)
    negatives, history = [], []
    for round_ in range(1, rounds + 1):
        mined, stats = mine(model, store, unedited, per_scan=per_scan, label=str(round_), **common)
        negatives += mined
        curve = finetune(model.fine, positives, negatives, store, volumes, steps=steps, batch_pairs=batch_pairs,
                         batch_negatives=batch_negatives, lr=lr, seed=seed + round_, device=device,
                         jitter_fraction=jitter_fraction, progress=progress, label=str(round_))
        history.append({"round": round_, "mining": stats, "negatives_total": len(negatives), "curve": curve,
                        "fixed_pairs": pairs_now()})
    after_records, after_where = scan_validation(model, store, validation, label="after", **common)
    after = summarize(after_records, after_where, history[-1]["fixed_pairs"] if history else start_pairs, resamples, seed)

    kwargs = fine_kwargs(config["model"])
    contract = digest_json({"schema": SCHEMA, "base_model": model_record, "config_sha256": digest_json(config),
                            "implementation_sha256": trainer.implementation_fingerprint(),
                            "train_pairs": [r["volume_id"] for r in positives["records"]], "rounds": rounds, "steps": steps})
    receipt = save_checkpoint(output / WEIGHTS, {
        "format_version": WEIGHTS_FORMAT, "contract_sha256": contract, "epoch": rounds * steps,
        "model_kwargs": {k: list(v) if isinstance(v, tuple) else v for k, v in kwargs.items()},
        "fine": {k: v.detach().cpu().clone() for k, v in model.fine.state_dict().items()}})
    later = {r["volume_id"]: r for r in after_records}
    per_scan_rows = [{"volume_id": r["volume_id"], "kind": r["kind"], "operation": r["operation"],
                      "generator": r["generator"], "patient_id": r["patient_id"],
                      **{f"{key}_{when}": item[key] for when, item in (("before", r), ("after", later[r["volume_id"]]))
                         for key in ("largest_crop_logit", "first_edit_rank")}}
                     for r in before_records]
    result = {
        "schema_version": SCHEMA, "model": model_record,
        "question": "does training the crop network on its own false alarms make its largest score separate edited scans?",
        "design": ("hard negatives: top distinct places of each training patient's unedited scan, mined with the current "
                   "crop network, re-mined every round; positives: edited site crops and their unedited twins from "
                   "training patients; validation scanned before and after, with the fixed validation pairs"),
        "settings": {"rounds": rounds, "steps_per_round": steps, "batch_pairs": batch_pairs,
                     "batch_negatives": batch_negatives, "learning_rate": lr, "schedule": "warmup then cosine to 5%, per round",
                     "negatives_per_scan_per_round": per_scan, "loss_weights": LOSS_WEIGHTS,
                     "negative_augmentation": f"shift up to {jitter_fraction} of the crop, left-right flip",
                     "stride_fraction": stride_fraction, "crop_mm": d["crop_mm"], "seed": seed, "device": str(device),
                     "bootstrap_resamples": resamples, "described_top_places": DESCRIBE_TOP},
        "data": {"positive_pairs": dict(Counter(f"{r['generator']}:{r['operation']}" for r in positives["records"])),
                 "positive_patients": len({r["patient_id"] for r in positives["records"]}),
                 "dropped_without_edit_in_crop": positives["dropped"] + fixed["dropped"],
                 "mining_scans": len(unedited), "fixed_validation_pairs": len(fixed["records"]),
                 "validation_scans": dict(Counter(r["operation"] or "authentic" for r in before_records))},
        "before": before, "rounds": history, "after": after,
        "weights": {"file": WEIGHTS, "format": WEIGHTS_FORMAT, "contract_sha256": contract, "sha256": receipt["sha256"]},
        "interpretation": interpret(before, after),
        "scope": ("exploratory; validation scans are only scored, never trained on; the run's scan classifier is not "
                  "retrained, so its score on the top places is for reference only"),
        "test_volumes_opened": 0}
    write_json(output / VOLUMES, {"schema_version": SCHEMA, "records": per_scan_rows})
    write_json(output / RESULT, result)
    return result
