"""Patient-clustered descriptive analyses of saved comparison scores only.

Rows contain patient, kind, generator, operation, logit and (for matching) volume ID.
Each bootstrap row is a vector of patient multiplicities shared across settings.
"""
from __future__ import annotations

from collections import Counter
import numpy as np

MEASURES = ("accuracy", "pd_at_false_alarm", "auroc", "pd_at_5", "pd_at_10", "partial_auc_0_10")
RATES = (.01, .05, .10)


def groups(rows):
    for generator in ["all", *sorted({r[2] for r in rows if r[1] == "manipulated"})]:
        for op in ("all", "removal", "insertion"):
            edits = [r for r in rows if r[1] == "manipulated" and generator in ("all", r[2]) and op in ("all", r[3])]
            if edits:
                yield f"{generator}:{op}", edits


def samples(patients, settings):
    """First row is the observed sample. All other rows sample patients with replacement."""
    n = len(patients)
    rng = np.random.default_rng(settings["seed"])
    draws = rng.integers(n, size=(settings["resamples"], n))
    return np.vstack([np.ones(n), *[np.bincount(d, minlength=n) for d in draws]])


def estimate(values):
    valid = values[1:][np.isfinite(values[1:])]
    return {"value": float(values[0]), "ci95": np.percentile(valid, [2.5, 97.5]).tolist() if valid.size else None,
            "valid_draws": int(valid.size)}


def curves(edits, controls, index, draws, settings, balanced=False):
    """Compute weighted ROC curves in batches. Equal logits enter together, including at FPR boundaries."""
    rows = edits + controls
    order = np.argsort([-r[4] for r in rows], kind="stable")
    logits = np.asarray([r[4] for r in rows], float)[order]
    if not np.isfinite(logits).all():
        raise ValueError("Non-finite logit")
    ends = np.flatnonzero(np.r_[logits[1:] != logits[:-1], True])
    ids = np.asarray([index[r[0]] for r in rows])[order]
    pos = order < len(edits)
    weights = np.ones(len(rows))
    if balanced:
        for label in (pos, ~pos):
            weights[label] /= np.bincount(ids[label])[ids[label]]
    p = settings["probability"]
    above = logits > np.log(p / (1 - p))
    result = np.full((len(draws), len(MEASURES)), np.nan)
    operating = {}
    for first in range(0, len(draws), 64):
        w = draws[first:first + 64, ids] * weights
        tp = np.cumsum(w * pos, axis=1)[:, ends]
        fp = np.cumsum(w * ~pos, axis=1)[:, ends]
        valid = (tp[:, -1] > 0) & (fp[:, -1] > 0)
        if not valid.any():
            continue
        tp, fp, w = tp[valid], fp[valid], w[valid]
        tpr, fpr = tp / tp[:, -1:], fp / fp[:, -1:]
        accuracy = .5 * (1 + (w * (pos & above)).sum(1) / tp[:, -1] - (w * (~pos & above)).sum(1) / fp[:, -1])
        # Integrate straight segments between successive ROC vertices, clipping the last segment at FPR .10.
        x0, y0 = np.zeros_like(fpr), np.zeros_like(tpr)
        x0[:, 1:], y0[:, 1:] = fpr[:, :-1], tpr[:, :-1]
        dx = fpr - x0
        auc = (dx * (tpr + y0) / 2).sum(1)
        width = np.minimum(dx, np.maximum(.10 - x0, 0))
        fraction = np.divide(width, dx, out=np.zeros_like(dx), where=dx > 0)
        partial = (width * (y0 + .5 * fraction * (tpr - y0))).sum(1)
        pd = []
        for rate in RATES:
            # Exclude the first tied group that would exceed the budget (strict >).
            cut = (fpr <= rate + 1e-12).sum(1)
            pd.append(np.where(cut, tpr[np.arange(len(cut)), cut - 1], 0.))
            if first == 0:
                threshold = float(logits[ends[cut[0]]])
                flagged = int(np.sum((~pos) & (logits > threshold)))
                operating[f"{round(100 * rate)}%"] = {
                    "threshold_logit": threshold, "false_positives": flagged, "authentic": len(controls),
                    "achieved_fpr": float(fpr[0, cut[0] - 1]) if cut[0] else 0.,
                    "raw_fpr": flagged / len(controls)}
        result[first + np.flatnonzero(valid)] = np.column_stack((accuracy, pd[0], auc, pd[1], pd[2], partial))
    entry = {name: estimate(result[:, j]) for j, name in enumerate(MEASURES)}
    return {**entry, "edited": len(edits), "authentic": len(controls), "patients": len(set(ids)),
            "operating_points": operating, "threshold_logit": operating["1%"]["threshold_logit"],
            "authentic_flagged": operating["1%"]["achieved_fpr"]}, result


def compare(images, whole, settings, balanced=False):
    """When balanced, restrict to common volume IDs and weight patients equally within each class."""
    if balanced:
        common = {r[5] for r in images} & {r[5] for r in whole}
        images, whole = ([r for r in rows if r[5] in common] for rows in (images, whole))
    tables = {"images": {}, "whole_scans": {}, "centered_minus_whole": {}}
    datasets = {"images": images, "whole_scans": whole}
    edits = {k: dict(groups(rows)) for k, rows in datasets.items()}
    controls = {k: [r for r in rows if r[1] == "authentic"] for k, rows in datasets.items()}
    for key in sorted(set(edits["images"]) | set(edits["whole_scans"])):
        patients = sorted({r[0] for k in datasets for r in controls[k] + edits[k].get(key, [])})
        index = {p: j for j, p in enumerate(patients)}
        draws = samples(patients, settings)
        values = {}
        for k in datasets:
            if edits[k].get(key) and controls[k]:
                tables[k][key], values[k] = curves(edits[k][key], controls[k], index, draws, settings, balanced)
        if len(values) == 2:
            delta = values["images"] - values["whole_scans"]
            tables["centered_minus_whole"][key] = {m: estimate(delta[:, j]) for j, m in enumerate(MEASURES)}
    return tables


def diagnostics(document):
    """Matched contrasts and localization are computed only for eligible edited windows."""
    settings = document["settings"]
    scores, details = document["scores"], document["details"]
    rows = [(i["patient_id"], i["kind"], i["generator"], i["operation"], i["image_id"]) for i in document["images"]]
    paired, localization, padding = {}, {}, {}
    for key, edits in groups(rows):
        patients = sorted({r[0] for r in edits})
        index = {p: j for j, p in enumerate(patients)}
        ids = [index[r[0]] for r in edits]
        draws = samples(patients, settings)
        records = [details[r[4]] for r in edits]
        differences = np.array([scores[r[4]] - details[r[4]]["authentic_logit"] for r in edits])
        counts = {"pairs": len(edits), "patients": len(patients)}

        def mean(values):
            totals = np.bincount(ids, weights=values)
            return estimate((draws @ totals) / (draws @ np.bincount(ids)))

        def median(values):
            order = np.argsort(values)
            sorted_values = np.asarray(values)[order]
            cumulative = np.cumsum(draws[:, np.asarray(ids)[order]], axis=1)
            half = cumulative[:, -1:] / 2
            lo = np.argmax(cumulative >= half, axis=1)
            hi = np.argmax(cumulative > half, axis=1)
            return estimate((sorted_values[lo] + sorted_values[hi]) / 2)

        paired[key] = {**counts, "concordance": mean((differences > 0) + .5 * (differences == 0)),
                       "median_logit_difference": median(differences)}
        localization[key] = {**counts, "median_distance_mm": median([r["distance_mm"] for r in records]),
                             **{field: mean([r[field] for r in records]) for field in records[0]
                                if field.startswith(("hit_", "chance_", "mask_fraction_"))}}
    for label, padded in (("padded", True), ("unpadded", False)):
        selected = [r for r in rows if (details[r[4]]["padding_fraction"] > 0) == padded]
        counts = Counter(r[1] for r in selected)
        table = {"edited": counts["manipulated"], "authentic": counts["authentic"], "metrics": None}
        if table["edited"] and table["authentic"]:
            patients = sorted({r[0] for r in selected})
            index = {p: j for j, p in enumerate(patients)}
            edits, controls = [[(*r[:4], scores[r[4]]) for r in selected if r[1] == kind]
                               for kind in ("manipulated", "authentic")]
            table["metrics"], _ = curves(edits, controls, index, samples(patients, settings), settings)
        padding[label] = table
    edited = [v for v in details.values() if "center_inside" in v]
    return {"matched": paired, "localization": localization, "padding": padding,
            "coverage": {"mean_padding_fraction": float(np.mean([d["padding_fraction"] for d in details.values()])),
                         "edited": len(edited), "center_inside": sum(d["center_inside"] for d in edited),
                         "full_mask_inside": sum(d["full_mask_inside"] for d in edited)}}
