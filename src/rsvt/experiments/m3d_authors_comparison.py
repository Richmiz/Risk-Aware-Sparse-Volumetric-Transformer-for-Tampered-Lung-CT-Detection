"""Comparison with the M3Dsynth paper's detectors, after the frozen test (plan of 16 December 2026).

The plan is in docs/protocol_decisions.md ("Planned: comparison with the M3Dsynth paper's detectors"), written before
this was run. It is post hoc: it opens the test scans again after the frozen test, is run once, and changes nothing in
the test result.

1. Images: the test images of the authors' release. `data/centers.csv` gives one centre per test image and
   `data/dataset.py` cuts the image around it, zero beyond the scan. Our image is 64 slices of the full 512 x 512 slice.
   Edited images are cut from the edited scan, authentic images from the real series at the same sites. Images whose
   sample is ineligible (box rule) or not in the test store are counted and left out.
2. Inputs: the test store must be the one the frozen test scored (its manifest checksum is in the saved test scores),
   the saved test scores must match their checksum, and the crop network must match the frozen plan.
3. Score: the frozen crop network alone (held by run 4, as in the test) on the image treated as the whole scan: 48 mm
   crops half a crop apart, voxels beyond the scan zero and invalid, the body test on the image's own coarse view. The
   image score is the largest crop logit. If no crop passes the body test, every crop is scored (counted).
4. Measures, from the saved scores alone: per generator with both operations pooled (as in the paper's table) and per
   operation, the balanced accuracy at probability 0.5, Pd@1% (share of edited images above the threshold that flags at
   most 1% of the authentic test images) and AUROC, with 95% intervals that resample test patients. The same measures
   for the crop network on the whole test scans, from the saved test scores.
"""

from __future__ import annotations

from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from rsvt.data.m3dsynth_dataset import COARSE_SHAPE, AreaResampler, crop_shape_for
from rsvt.data.m3dsynth_store import METADATA_FILES, sha256_path, write_json
from rsvt.experiments import m3d_place_training as places
from rsvt.experiments import m3d_scan_check as scan
from rsvt.experiments import m3d_test_run as test
from rsvt.experiments.m3d_pretrain_check import WEIGHTS_FORMAT
from rsvt.models.coarse_to_fine import CoarseToFineRSVT
from rsvt.experiments import m3d_comparison_stats as stats
from rsvt.utils.reproducibility import seed_everything

SCHEMA = "m3d_authors_comparison_v2"
FOLDER, SCORES, REPORT, ATTEMPT = "authors_comparison", "comparison_scores.json", "comparison_report.json", "attempt.json"
CENTERS_SHA256 = METADATA_FILES["centers.csv"][1]
# The frozen test's scores (run of 3 Dec 2026): checked before anything is opened, and the whole-scan context.
TEST_SCORES = {"run": "c2f_20261203T114711_601767Z", "path": f"{test.FOLDER}/{test.SCORES}",
               "sha256": "b8c320cbabd516a77c0c2f99bcc3d1c7f762a3cfaf175354a017a1ef232bce45"}
SETTINGS = {"image_shape": (64, 512, 512), "stride_fraction": .5, "batch": 16, "resamples": 2000, "seed": 13,
            "probability": .5, "false_alarm": .01, "checkpoint_every": 32}
MEASURES = stats.MEASURES
# The paper's Table 3 (detection block, "Acc / Pd@1%" in percent), TruFor trained and tested on the same generator, as
# printed. Read on 16 Dec 2026 from the arXiv HTML table (v2), whose header puts the test set above the training set.
PAPER = {"detector": "TruFor", "source": "Zingarini et al., ICASSP 2024 (arXiv 2309.07973v2), Table 3",
         "same_generator": {"pix2pix": {"accuracy": 95.0, "pd_at_1_percent": 100.0},
                            "cycle": {"accuracy": 96.0, "pd_at_1_percent": 99.4},
                            "diffusion": {"accuracy": 94.9, "pd_at_1_percent": 99.6}}}
OPERATION_GROUPS = ("all", *test.OPERATIONS)


class ScoresExist(RuntimeError):
    """The comparison was scored already; it is run once."""

    def __init__(self, path):
        super().__init__(f"Comparison scores already exist ({path}); it is run once")
        self.path = Path(path)


def find_scores(parent):
    """Every saved comparison score file in the project's runs, oldest run first (the first one is the one that counts)."""
    return sorted(Path(parent).glob(f"c2f_*/{FOLDER}/{SCORES}"))


# --------------------------------------------------------------------------- inputs


def read_centers(path, sha256=CENTERS_SHA256):
    """The authors' test centres (`data/centers.csv` at the pinned commit)."""
    if sha256_path(path) != sha256:
        raise ValueError("centers.csv differs from the authors' copy at the pinned commit")
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def check_inputs(parent, test_store, test_scores=TEST_SCORES):
    """The saved test scores match their checksum and were computed on this test store; returns them."""
    path = Path(parent) / test_scores["run"] / test_scores["path"]
    if not path.is_file():
        raise FileNotFoundError(f"The frozen test scores are missing: {test_scores['run']}/{test_scores['path']}")
    if sha256_path(path) != test_scores["sha256"]:
        raise ValueError("The saved test scores differ from those of the frozen test")
    document = json.loads(path.read_text(encoding="utf-8"))
    if sha256_path(test_store.root / "manifest.json") != document["data"]["manifest_sha256"]:
        raise ValueError("The test store is not the one the frozen test scored")
    return document


def test_images(test_store, centers):
    """The authors' test images that can be cut from the test store, and those left out, by reason."""
    volumes = {v["volume_id"]: v for v in test_store.manifest["volumes"]}
    sites = {s["img_id"]: s for s in test_store.manifest["sites"]}
    images, left_out = [], Counter()
    for row in centers:
        if row["mod"] == "real":
            site = sites.get(row["img_id"])
            volume = volumes.get("real:" + site["series_key"]) if site else None
            if volume is None:
                left_out["authentic site not in the test store"] += 1
                continue
        else:
            volume = volumes.get(f"{row['mod']}:{row['img_id']}")
            if volume is None:
                left_out["edited sample not in the test store"] += 1
                continue
            if not volume["eligible"]:
                left_out["edited sample ineligible (box rule)"] += 1
                continue
        images.append({"image_id": f"{row['mod']}:{row['img_id']}", "volume_id": volume["volume_id"],
                       "kind": volume["kind"], "generator": volume["generator"], "operation": volume["operation"],
                       "patient_id": volume["patient_id"], "series_key": volume["series_key"],
                       "center_zyx": [int(float(row[k])) for k in ("center_test_z", "center_test_y", "center_test_x")]})
    return images, dict(left_out)


def load_crop_network(record, device):
    """Run 4's model, whose crop network must be the frozen one (the test's crop network alone)."""
    model = CoarseToFineRSVT(**record["config"]["model"])
    model.load_state_dict(test._weights(record["paths"]["run4_weights"], places.STATE_FORMAT)["model"])
    crop, held = test._weights(record["paths"]["crop_weights"], WEIGHTS_FORMAT)["fine"], model.fine.state_dict()
    if set(crop) != set(held) or any(not torch.equal(crop[k], held[k]) for k in crop):
        raise ValueError("Run 4's crop network differs from the frozen crop network")
    return model.to(device).eval()


# --------------------------------------------------------------------------- scoring


def coarse_view(image, resampler, device):
    """The image's own coarse view: an exact area average, as each scan's coarse view was built."""
    az, ay, ax = (m.to(device) for m in resampler.matrices(image.shape))
    partial = torch.einsum("zyx,ix,jy->zji", torch.from_numpy(image).to(device), ax, ay)
    return torch.einsum("zji,kz->kji", partial, az).cpu().numpy()


def cut(image, valid, start, shape):
    """A crop of the image at `start`: zero and invalid beyond it, and where the image is beyond the scan."""
    out, inside = np.zeros(shape, np.float32), np.zeros(shape, bool)
    source, target = [], []
    for a, s, n in zip(start, shape, image.shape):
        lo, hi = max(int(a), 0), min(int(a) + s, n)
        if hi <= lo:
            return out, inside
        source.append(slice(lo, hi))
        target.append(slice(lo - int(a), hi - int(a)))
    out[tuple(target)] = image[tuple(source)]
    inside[tuple(target)] = valid[tuple(source)]
    return out, inside


@torch.inference_mode()
def score_image(model, store, volume, center, image_shape, *, crop_mm, stride_fraction, batch, device, resampler, details=None):
    """The largest crop logit of one image, the crops scored, and whether no crop passed the body test."""
    image, valid, _ = store.crop(volume, center, image_shape)  # starts at centre - size / 2, as `dataset.py`
    shape = crop_shape_for(store.series[volume["series_key"]]["geometry"]["spacing_zyx"], crop_mm)
    starts = scan.lattice_starts(image_shape, shape, stride_fraction)
    candidates = np.flatnonzero(scan.body_candidates(coarse_view(image, resampler, device), starts, shape, image_shape))
    no_body = not len(candidates)
    if no_body:
        candidates = np.arange(len(starts))
    _, logits = scan._score(model, lambda i: cut(image, valid, starts[i], shape), candidates, device, batch)
    values = logits.flatten().numpy()
    if len(values) != len(candidates) or not np.isfinite(values).all():
        raise ValueError("Invalid crop logits")
    if details is not None:
        origin = np.asarray(center) - np.asarray(image_shape) // 2
        details.update(padding_fraction=float(1 - valid.mean()), crops=len(values), no_body=no_body,
                       crop_shape_zyx=list(map(int, shape)))
        spacing = store.series[volume["series_key"]]["geometry"]["spacing_zyx"]
        ranked = np.argsort(-values, kind="stable")[:16]
        native = starts[candidates] + origin
        details["top_crops"] = [{"start_zyx": native[j].tolist(), "logit": float(values[j])} for j in ranked]
        if volume["kind"] == "manipulated":
            mask = store.box(volume)[2]
            details.update(localize_edit(native, ranked, shape, origin, image_shape, spacing, volume, mask))
    return float(logits.max()), len(candidates), no_body


def localize_edit(starts, ranked, shape, origin, window, spacing, volume, mask):
    """Native [start, stop) footprints clipped to the visible window. Labels never select candidates."""
    center = np.asarray(volume["center_zyx"])
    end = origin + window
    inside = bool(np.all((origin <= center) & (center < end)))
    hits = np.all((starts <= center) & (center < starts + shape), axis=1) & inside
    n, good = len(starts), int(hits.sum())
    box = np.asarray(volume["box_start_zyx"])
    total = int(mask.sum())
    if not total or total != volume["mask_voxels"]:
        raise ValueError("Invalid author mask size")
    top_center = starts[ranked[0]] + (np.asarray(shape) - 1) / 2
    out = {"center_inside": inside, "distance_mm": float(np.linalg.norm((top_center - center) * spacing)),
           "full_mask_inside": bool(np.all(volume["mask_bbox"][0] >= origin) and np.all(volume["mask_bbox"][1] <= end)),
           "eligible_center_crops": good, "edit_center_zyx": center.tolist()}
    covered = np.zeros_like(mask, dtype=bool)
    for rank, j in enumerate(ranked, 1):
        lo = np.maximum(starts[j] - box, 0)
        hi = np.minimum(np.minimum(starts[j] + shape, end) - box, mask.shape)
        if np.all(lo < hi):
            sl = tuple(slice(a, b) for a, b in zip(lo, hi))
            covered[sl] = mask[sl]
        for k in (1, 5, 16):
            if rank == min(k, n):
                out[f"hit_{k}"] = bool(hits[ranked[:rank]].any())
                out[f"chance_{k}"] = 1 - math.comb(n - good, rank) / math.comb(n, rank)
                out[f"mask_fraction_{k}"] = float(covered.sum() / total)
    return out


# --------------------------------------------------------------------------- analysis (reads only the saved scores)


def measure(positive, negative, settings):
    if not len(positive) or not len(negative):
        return None
    rows = [[(0, kind, "", "", v) for v in values]
            for kind, values in (("manipulated", positive), ("authentic", negative))]
    entry, _ = stats.curves(*rows, {0: 0}, np.ones((1, 1)), settings)
    return {k: v["value"] if k in MEASURES else v for k, v in entry.items()}


def summarize(rows, settings):
    return stats.compare(rows, [], settings)["images"]


def _cell(entry, name, percent):
    item = entry[name]
    show = (lambda v: f"{100 * v:.1f}%") if percent else (lambda v: f"{v:.2f}")
    ci = item["ci95"]
    return show(item["value"]) + (f" ({show(ci[0])}–{show(ci[1])})" if ci else "")


def interpret(images, whole):
    a, b = images["all:all"], whole["all:all"]
    return ("Post hoc, descriptive. On the M3Dsynth authors' test images (64 slices of the full slice around each edited "
            f"or unedited site), the crop network alone reached a balanced accuracy of {_cell(a, 'accuracy', True)} at "
            f"probability 0.5, caught {_cell(a, 'pd_at_false_alarm', True)} of edited images at the threshold that "
            f"flagged at most 1% of authentic images, and an AUROC of {_cell(a, 'auroc', False)} (all generators, both "
            f"operations). On whole test scans: {_cell(b, 'accuracy', True)}, {_cell(b, 'pd_at_false_alarm', True)} "
            f"and {_cell(b, 'auroc', False)}. The paper trained and tested each detector on one generator and does not "
            "say which pristine images set its Pd@1% threshold; here it is set on the authentic test images.")


def analyze(document, test_document):
    """The report, computed from the saved comparison scores and the saved test scores alone."""
    settings = document["settings"]
    def rows(items, scores, field):
        return [(i["patient_id"], i["kind"], i["generator"], i["operation"], scores[i[field]], i["volume_id"])
                for i in items]

    centered = rows(document["images"], document["scores"], "image_id")
    scans = rows(test_document["volumes"], test_document["scores"][test.CROP_NAME], "volume_id")
    standard = stats.compare(centered, scans, settings)
    balanced = stats.compare(centered, scans, settings, balanced=True)
    images, whole = standard["images"], standard["whole_scans"]
    return {"schema_version": SCHEMA, "scores_sha256": document.get("sha256"), "scored_in": document["scored_in"],
            "code_commit": document["code_commit"], "written_utc": document["written_utc"],
            **standard, "patient_balanced_common": balanced, **stats.diagnostics(document),
            "settings": settings, "data": document["data"], "compute": document["compute"],
            "test_scores": document["test_scores"], "paper": PAPER, "interpretation": interpret(images, whole),
            "scope": ("post hoc and descriptive (plan of 16 Dec 2026): the frozen test result is unchanged; the "
                      "comparison with the paper's table is not a test of the frozen plan"),
            "test_images_opened": document["data"]["images_scored"]}


def saved_report(scores_path, runs_parent):
    """The report of the run that scored the comparison; if it stopped after writing the scores, computed from them now.
    Returns (report, computed_now)."""
    scores_path = Path(scores_path)
    digest = sha256_path(scores_path)
    report_path = scores_path.with_name(REPORT)
    if report_path.exists():
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if report.get("scores_sha256") != digest:
            raise ValueError("The saved comparison scores changed after their report was written: " + str(scores_path))
        return report, False
    document = json.loads(scores_path.read_text(encoding="utf-8"))
    reference = document["test_scores"]
    path = Path(runs_parent) / reference["run"] / reference["path"]
    if sha256_path(path) != reference["sha256"]:
        raise ValueError("The saved test scores differ from those the comparison used")
    report = analyze({**document, "sha256": digest}, json.loads(path.read_text(encoding="utf-8")))
    write_json(report_path, report)
    return report, True


# --------------------------------------------------------------------------- the run


def comparison_run(runs_parent, test_store, centers_path, output_dir, *, device="cuda", frozen=test.FROZEN, specs=None,
                   test_scores=TEST_SCORES, centers_sha256=CENTERS_SHA256, code_commit=None, settings=None,
                   progress=None):
    """Score the authors' test images once with the frozen crop network; writes the scores, then the report."""
    settings = {**SETTINGS, **(settings or {})}
    shape = tuple(int(n) for n in settings["image_shape"])
    if len(shape) != 3 or any(n <= 0 or n % 2 for n in shape):  # an even size starts the image at centre - size // 2, as `dataset.py` does
        raise ValueError("The image size must be even along every axis")
    parent, output = Path(runs_parent), Path(output_dir)
    found = find_scores(parent)
    if found:
        raise ScoresExist(found[0])
    test_document = check_inputs(parent, test_store, test_scores)
    centers = read_centers(centers_path, centers_sha256)
    record = test.verify_frozen(parent, frozen, specs)
    images, left_out = test_images(test_store, centers)
    volumes = {v["volume_id"]: v for v in test_store.manifest["volumes"]}
    verify_cohort(images, left_out, centers, volumes, test_document)
    output.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc).isoformat()
    device = torch.device(device)
    gpu = torch.cuda.get_device_name(device) if device.type == "cuda" else str(device)
    seed_everything(settings["seed"], record["config"]["training"]["threads"])
    torch.use_deterministic_algorithms(True, warn_only=True)
    model = load_crop_network(record, device)
    resampler, crop_mm = AreaResampler(COARSE_SHAPE), record["config"]["data"]["crop_mm"]
    frozen_files = {k: record["files"][k] for k in ("run4_weights", "crop_weights")}
    binding = {"schema_version": SCHEMA, "code_commit": code_commit, "settings": settings,
               "test_scores": test_scores, "centers_sha256": centers_sha256, "frozen": frozen_files,
               "manifest": test_document["data"]["manifest_sha256"], "crop_mm": crop_mm}
    fingerprint = digest(binding)
    write_json(output / ATTEMPT, {**binding, "fingerprint": fingerprint, "started_utc": started, "device": gpu})

    def key(image, authentic=False):
        volume_id = "real:" + image["series_key"] if authentic else image["volume_id"]
        return volume_id, tuple(image["center_zyx"])

    # Score each distinct volume/window once. Matching never replaces a published control.
    tasks = sorted({key(i, real) for i in images for real in (False, True)}, key=lambda t: (volumes[t[0]]["series_key"], t))
    completed, receipts = restore(parent, fingerprint, tasks)
    resumed = len(completed)
    pending = [j for j in range(len(tasks)) if j not in completed]
    if progress:
        progress({"stage": "comparison_windows", "restored": resumed, "of": len(tasks)})
    if pending:
        test_store.localize([volumes[v] for v in sorted({tasks[j][0] for j in pending})], progress=progress)
    every = int(settings["checkpoint_every"])
    for start in range(0, len(pending), every):
        chunk = {}
        began = time.perf_counter()
        for j in pending[start:start + every]:
            vid, center = tasks[j]
            detail = {}
            value, _, _ = score_image(model, test_store, volumes[vid], center, shape, crop_mm=crop_mm,
                                      stride_fraction=settings["stride_fraction"], batch=settings["batch"],
                                      device=device, resampler=resampler, details=detail)
            chunk[str(j)] = {"task": [vid, list(center)], "score": value, "detail": detail}
        payload = {"fingerprint": fingerprint, "records": chunk, "device": gpu, "seconds": time.perf_counter() - began}
        path = output / "checkpoints" / (digest(payload) + ".json")
        write_json(path, payload)
        accept(path, fingerprint, tasks, completed, receipts)
        if progress:
            progress({"stage": "comparison_windows", "verified": len(completed), "of": len(tasks)})
    if set(completed) != set(range(len(tasks))):
        raise ValueError("Comparison coverage incomplete")
    by_task = {tasks[j]: item for j, item in completed.items()}
    scores, details = {}, {}
    for image in images:
        item = by_task[key(image)]
        name = image["image_id"]
        scores[name] = item["score"]
        details[name] = item["detail"].copy()
        if image["kind"] == "manipulated":
            details[name]["authentic_logit"] = by_task[key(image, True)]["score"]
    if len(scores) != len(images) or not np.isfinite(list(scores.values())).all():
        raise ValueError("Missing, duplicate or non-finite image scores")
    seconds = sum(r["seconds"] for r in receipts)
    data = {"test_store_manifest_sha256": binding["manifest"], "centers_sha256": centers_sha256,
            "centers_rows": len(centers), "images_scored": len(images), "unique_windows": len(tasks),
            "additional_authentic_windows": len(tasks) - len({key(i) for i in images}),
            "scored": dict(Counter(i["operation"] or "authentic" for i in images)),
            "scored_by_generator_operation": dict(Counter(f"{i['generator']}:{i['operation']}" for i in images
                                                          if i["kind"] == "manipulated")),
            "patients": len({i["patient_id"] for i in images}), "left_out": left_out,
            "images_without_body_crop": [k for k, v in details.items() if v["no_body"]]}
    document = {"schema_version": SCHEMA, "scored_in": output.parent.name, "code_commit": code_commit,
                "written_utc": datetime.now(timezone.utc).isoformat(), "attempt_started_utc": started,
                "settings": {**settings, "image_shape": list(shape), "crop_mm": crop_mm},
                "frozen": frozen_files, "test_scores": test_scores, "checkpoints": receipts,
                "data": data, "images": images, "scores": scores, "details": details, "score_kind": "largest crop logit",
                "compute": {"device": ", ".join(sorted({r["device"] for r in receipts})), "restored_windows": resumed,
                            "crops_per_image_median": float(np.median([v["crops"] for v in details.values()])),
                            "seconds": seconds, "seconds_per_window": seconds / len(tasks)}}
    if find_scores(parent):
        raise ScoresExist(find_scores(parent)[0])
    write_json(output / SCORES, document)
    if progress:
        progress({"stage": "scores_verified", "patient_resamples": settings["resamples"]})
    return saved_report(output / SCORES, parent)[0]


def verify_cohort(images, excluded, centers, volumes, test_document):
    """Require coverage of the frozen eligible volumes, with no accidental changes of patient or class."""
    expected = {v["volume_id"]: v for v in test_document["volumes"]}
    if (not images or len(images) + sum(excluded.values()) != len(centers)
            or len({(r["mod"], r["img_id"]) for r in centers}) != len(centers)
            or len({i["image_id"] for i in images}) != len(images)
            or {i["volume_id"] for i in images} != set(expected)
            or len(expected) != len(test_document["volumes"])
            or set(expected) != set(test_document["scores"][test.CROP_NAME])):
        raise ValueError("Missing or duplicate comparison cases")
    for image in images:
        original = expected[image["volume_id"]]
        real = volumes.get("real:" + image["series_key"])
        if (not real or real["kind"] != "authentic" or real["patient_id"] != image["patient_id"]
                or any(original[k] != image[k] for k in ("patient_id", "series_key", "kind", "generator", "operation"))
                or not math.isfinite(test_document["scores"][test.CROP_NAME][image["volume_id"]])):
            raise ValueError("Invalid frozen case or matched series")


def digest(obj):
    raw = json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def accept(path, fingerprint, tasks, completed, receipts):
    payload = json.loads(path.read_text(encoding="utf-8"))
    if digest(payload) != path.stem or payload["fingerprint"] != fingerprint:
        raise ValueError("Comparison checkpoint checksum or inputs changed")
    for name, item in payload["records"].items():
        j = int(name)
        if (j in completed or not 0 <= j < len(tasks) or not math.isfinite(item["score"])
                or item["task"] != [tasks[j][0], list(tasks[j][1])]
                or item["score"] != item["detail"]["top_crops"][0]["logit"]):
            raise ValueError("Invalid or duplicate checkpoint record")
        completed[j] = item
    receipts.append({"run": path.parents[2].name, "payload_sha256": path.stem, "file_sha256": sha256_path(path),
                     "windows": len(payload["records"]), "seconds": payload["seconds"], "device": payload["device"]})


def restore(parent, fingerprint, tasks):
    completed, receipts = {}, []
    for path in sorted(parent.glob(f"c2f_*/{FOLDER}/checkpoints/*.json")):
        accept(path, fingerprint, tasks, completed, receipts)
    return completed, receipts
