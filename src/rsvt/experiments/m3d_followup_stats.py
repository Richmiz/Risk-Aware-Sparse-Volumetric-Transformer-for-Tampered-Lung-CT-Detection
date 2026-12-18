"""Paired patient inference for the post hoc experiments. No model selection."""

import numpy as np

OPS = ("removal", "insertion")
SEEDS = (21, 22, 23, 24, 25)
REPEATS = tuple(f"seed_{i}" for i in SEEDS)


def interval(point, draws):
    finite = draws[np.isfinite(draws)]
    return {
        "value": float(point),
        "ci95": np.percentile(finite, [2.5, 97.5]).tolist() if len(finite) else None,
        "valid_draws": len(finite),
    }


def ratio(a, b):
    return np.divide(a, b, out=np.full_like(a, np.nan, dtype=float), where=b > 0)


def patient_counts(rows, draws):
    ids, index = np.unique([r["patient_id"] for r in rows], return_inverse=True)
    rng = np.random.default_rng(13)
    counts = rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=draws)
    return index, np.vstack([np.ones(len(ids)), counts])


def auc_samples(pos, neg, p, q, counts, balanced=False):
    """One win matrix per pair of patient clusters, including half credit for ties."""
    wp = 1 / np.bincount(p)[p] if balanced else np.ones(len(p))
    wq = 1 / np.bincount(q)[q] if balanced else np.ones(len(q))
    n = counts.shape[1]
    wins = (np.sign(pos[:, None] - neg) + 1) / 2
    matrix = np.zeros((n, n))
    np.add.at(matrix, (p[:, None], q), wins * wp[:, None] * wq)
    denom = (counts @ np.bincount(p, wp, n)) * (counts @ np.bincount(q, wq, n))
    return ratio(((counts @ matrix) * counts).sum(1), denom)


def fixed_points(authentic):
    x = np.sort(np.asarray(authentic, float))
    if not len(x) or not np.isfinite(x).all():
        raise ValueError("Missing or invalid authentic validation scores")
    return {str(q): float(x[len(x) - int(q * len(x)) - 1]) for q in (0.05, 0.10)}


def describe(a):
    return interval(a[0], a[1:])


def rate(samples, index, counts):
    n = counts.shape[1]
    return describe(
        ratio(
            counts @ np.bincount(index, samples, minlength=n),
            counts @ np.bincount(index, minlength=n),
        )
    )


def analyze(data, draws=2000):
    rows = data["volumes"]
    ids = [r["volume_id"] for r in rows]
    patient, counts = patient_counts(rows, draws)
    auth = np.array([r["kind"] == "authentic" for r in rows])
    scores = {}
    for name, mapping in data["scores"].items():
        if len(ids) != len(set(ids)) or set(mapping) != set(ids):
            raise ValueError("Missing, extra or duplicate volume scores: " + name)
        scores[name] = np.array([mapping[i] for i in ids], float)
        if not np.isfinite(scores[name]).all():
            raise ValueError("Non-finite scores: " + name)
    out = {
        "operations": {},
        "patients": counts.shape[1],
        "volumes": len(ids),
        "bootstrap": {"unit": "patient", "draws": draws, "seed": 13},
        "scope": "Post hoc. Test false-alarm budgets are descriptive; fixed thresholds use validation only.",
    }
    for op in OPS:
        edited = np.array([r["operation"] == op for r in rows])
        p, q = patient[edited], patient[auth]
        result = out["operations"][op] = {"models": {}, "edited": len(p), "authentic": len(q)}
        estimates = {}
        for name, x in scores.items():
            pos, neg = x[edited], x[auth]
            a = np.array([auc_samples(pos, neg, p, q, counts, b) for b in (False, True)])
            estimates[name] = a
            budgets = {
                str(k): float(np.mean(pos > np.sort(neg)[::-1][k]))
                for k in (0, 3, 7, 15)
                if k < len(neg)
            }
            fixed = {
                k: {
                    "threshold": t,
                    "fpr": rate(neg > t, q, counts),
                    "sensitivity": rate(pos > t, p, counts),
                }
                for k, t in data["thresholds"][name].items()
            }
            if name in ("sham", "crop_sham"):
                # These are pseudo-edits to the authentic source at the same site.
                # Never call their alert rate sensitivity to a nodule change.
                ref = "crop" if name == "crop_sham" else "rsvt"
                sources = {
                    v["series_key"]: s
                    for v, s in zip(rows, scores[ref])
                    if v["kind"] == "authentic"
                }
                matched = np.array(
                    [sources[v["series_key"]] for v, keep in zip(rows, edited) if keep]
                )
                for point in fixed.values():
                    t = point["threshold"]
                    point["sham_alarm_rate"] = point.pop("sensitivity")
                    point["matched_original_rate"] = rate(matched > t, p, counts)
                    point["paired_increase"] = rate(
                        (pos > t).astype(float) - (matched > t), p, counts
                    )
            result["models"][name] = {
                "auroc": describe(a[0]),
                "patient_equal": describe(a[1]),
                "test_budget_positive_rate": budgets,
                "validation_fixed": fixed,
            }
        comparisons = result["paired_differences"] = {}
        for name, a in estimates.items():
            refs = ["crop", "rsvt"]
            if name.startswith("seed_"):
                refs.append("logistic")
            if name.startswith("crop_"):
                refs = ["crop"]
            elif name not in ("crop", "rsvt") and "crop_" + name in estimates:
                refs = ["rsvt", "crop_" + name]
            for ref in refs:
                if name == ref or (name == "crop" and ref == "rsvt"):
                    continue
                diff = a - estimates[ref]
                comparisons[name + " minus " + ref] = {
                    "auroc": describe(diff[0]),
                    "patient_equal": describe(diff[1]),
                }
        if REPEATS[0] in estimates:
            # Share the patient draws within a seed draw; exclude the original selected run.
            pick = np.random.default_rng(21).integers(len(SEEDS), size=(draws, len(SEEDS)))
            for ref in ("crop", "logistic"):
                delta = np.stack([estimates[k] - estimates[ref] for k in REPEATS])
                summary = result["mean_repeat_minus_" + ref] = {}
                for j, label in enumerate(("auroc", "patient_equal")):
                    points = delta[:, j, 0]
                    boots = delta[pick, j, np.arange(1, draws + 1)[:, None]].mean(1)
                    summary[label] = {
                        **interval(points.mean(), boots),
                        "range": [float(points.min()), float(points.max())],
                    }
        if data.get("localization"):
            entries = [data["localization"][i] for i, keep in zip(ids, edited) if keep]
            result["localization"] = {
                k: rate([r[k] for r in entries], p, counts) for k in entries[0]
            }
        if data.get("outside"):
            subset = np.array([data["outside"].get(i, False) for i in ids]) & edited
            result["outside_changed"] = int(subset.sum())
            if subset.any():
                result["outside_subset_auroc"] = {
                    k: describe(auc_samples(s[subset], s[auth], patient[subset], q, counts))
                    for k, s in scores.items()
                    if k.removeprefix("crop_")
                    in ("inside", "outside", "rsvt", "crop", "soft_inside", "soft_outside")
                }
                result["outside_subset_paired"] = {}
                for name, ref in (("outside", "rsvt"), ("crop_outside", "crop")):

                    def subset_auc(k):
                        return auc_samples(
                            scores[k][subset], scores[k][auth], patient[subset], q, counts
                        )

                    result["outside_subset_paired"][name + " minus " + ref] = describe(
                        subset_auc(name) - subset_auc(ref)
                    )
    return out
