"""HexMIL adaptation: official layers, M3Dsynth box-backed data and full-scan inference."""

import math
import time

import numpy as np
import torch
from torch.nn import functional as F
from sklearn.metrics import roc_auc_score

from .hexmil_layers import HexMIL, build_slicemil
from .m3d_followup import grouped
from .m3d_followup_stats import fixed_points
from rsvt.utils.reproducibility import seed_everything

K = 32
SLICE_BATCH = 4
EPOCHS = 100
PATIENCE = 15


def bounds(hist):
    """Exact linearly interpolated 1st and 99th percentiles of nonzero uint16 intensities."""
    cumulative = np.cumsum(hist[1:])
    if cumulative[-1] == 0:
        raise ValueError("Empty intensity histogram")
    ranks = (cumulative[-1] - 1) * np.array([0.01, 0.99])
    low, high = [
        np.searchsorted(cumulative, f(ranks), side="right") + 1 for f in (np.floor, np.ceil)
    ]
    return tuple(low + (high - low) * (ranks - np.floor(ranks)))


def histograms(store, key, members):
    real = store.real(key)

    def histogram(array):
        counts = np.zeros(65536, np.int64)
        for z in range(0, len(array), 16):
            counts += np.bincount(array[z : z + 16].ravel(), minlength=65536)
        return counts

    raw = histogram(real)
    limits = {}
    for v in members:
        h = raw
        if v["kind"] == "manipulated":
            region = tuple(map(slice, v["box_start_zyx"], v["box_stop_zyx"]))
            h = raw - histogram(real[region]) + histogram(store.box(v)[0])
        limits[v["volume_id"]] = bounds(h)
    return bounds(raw), limits


def plane(store, v, z):
    a = store.real(v["series_key"])[z].copy()
    if v["kind"] == "manipulated":
        start, y, x = v["box_start_zyx"]
        end, b, c = v["box_stop_zyx"]
        if start <= z < end:
            a[y:b, x:c] = store.box(v)[0][z - start]
    return a


def patches(images, limits, device, augment=False):
    a = torch.as_tensor(np.stack(images).astype(np.float32), device=device)
    b = torch.as_tensor(np.asarray(limits), dtype=torch.float32, device=device)
    a = ((a - b[:, 0, None, None]) / (b[:, 1] - b[:, 0]).clamp_min(1e-6)[:, None, None]).clamp(0, 1)
    if augment:
        for dim in (1, 2):
            a = torch.where(torch.rand(len(a), 1, 1, device=device) < 0.5, a.flip(dim), a)
    if any(n < 64 or (n - 64) % 32 for n in a.shape[1:]):
        raise ValueError("HexMIL expects full 512x512 planes or equivalent complete 64/32 grids")
    return a.unfold(1, 64, 32).unfold(2, 64, 32).contiguous().view(len(a), -1, 1, 64, 64)


def slice_set(store, rows, rng):
    samples = []
    for key, members in grouped(rows):
        _, limits = histograms(store, key, members)
        depth = store.series[key]["shape_zyx"][0]
        for v in members:
            if v["kind"] == "authentic":
                zs = rng.choice(depth, min(depth, 15), replace=False)
            else:
                center = int(v["center_zyx"][0])
                pool = [z for z in range(max(0, center - 5), min(center + 6, depth)) if z != center]
                zs = [center, *rng.choice(pool, min(4, len(pool)), replace=False)]
            samples.extend((v, int(z), limits[v["volume_id"]]) for z in zs)
    return samples


def balanced(samples, rng, is_edited):
    y = np.array([is_edited(v) for v in samples])
    weight = np.where(y, 0.5 / y.sum(), 0.5 / (~y).sum())
    return rng.choice(len(samples), size=len(samples), replace=True, p=weight)


def slice_epoch(model, store, samples, device, optimizer, rng, limit=None):
    training = optimizer is not None
    model.train(training)
    order = (
        balanced(samples, rng, lambda item: item[0]["kind"] == "manipulated")
        if training
        else np.arange(len(samples))
    )
    if limit:
        order = order[: limit * SLICE_BATCH]
    predictions, labels = [], []
    loss_sum = 0.0
    for start in range(0, len(order), SLICE_BATCH):
        batch = [samples[i] for i in order[start : start + SLICE_BATCH]]
        x = patches(
            [item[3] if len(item) == 4 else plane(store, item[0], item[1]) for item in batch],
            [item[2] for item in batch],
            device,
            training,
        )
        y = torch.tensor([float(v["kind"] == "manipulated") for v, *_ in batch], device=device)
        with torch.set_grad_enabled(training):
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp(device)):
                scores = model(x).flatten()
            loss = F.binary_cross_entropy_with_logits(scores.float(), y)
            if training:
                step(model, optimizer, loss)
        loss_sum += float(loss.detach()) * len(batch)
        predictions.extend(scores.detach().float().cpu().tolist())
        labels.extend(y.cpu().tolist())
    return loss_sum / len(order), float(roc_auc_score(labels, predictions)) if len(
        set(labels)
    ) == 2 else None


def use_amp(device):
    return device.type == "cuda" and torch.cuda.is_bf16_supported()


def step(model, optimizer, loss):
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()


@torch.no_grad()
def encode_series(enc, store, key, members, device):
    """An unchanged plane is reusable only when the volume-specific percentiles also agree."""
    enc.eval()
    original, limits = histograms(store, key, members)
    depth = store.series[key]["shape_zyx"][0]

    def encode(v, zs):
        blocks = []
        for a in range(0, len(zs), SLICE_BATCH):
            group = zs[a : a + SLICE_BATCH]
            images = [plane(store, v, z) for z in group]
            x = patches(images, [limits[v["volume_id"]]] * len(images), device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp(device)):
                h = enc.projector(enc.encode_patches(x))
                vec, _ = enc.aggregator(h)
            blocks.append(vec.float().cpu())
        return torch.cat(blocks)

    real = next(v for v in members if v["kind"] == "authentic")
    base = encode(real, range(depth))
    result = {real["volume_id"]: base}
    for v in members:
        if v["kind"] == "authentic":
            continue
        vid = v["volume_id"]
        if limits[vid] != original:
            result[vid] = encode(v, range(depth))
        else:
            lo, hi = v["diff_bbox"]
            result[vid] = base.clone()
            result[vid][lo[0] : hi[0]] = encode(v, range(lo[0], hi[0]))
    return result


def blocks(head, vectors, starts, device):
    """Batched equivalent of HexMIL.forward after the frozen slice encoder, including tail padding."""
    x, zs = [], []
    for features, start in zip(vectors, starts, strict=True):
        part = features[start : start + K]
        x.append(F.pad(part, (0, 0, 0, K - len(part))))
        zs.append(F.pad(torch.arange(start, start + len(part)), (0, K - len(part)), value=0))
    h = torch.stack(x).to(device) + head.pos_enc(torch.stack(zs).to(device))
    pooled, _ = head.z_aggregator(h)
    return head.head(pooled).flatten()


@torch.no_grad()
def whole_volume(head, features, device):
    head.eval()
    offsets = range(0, len(features), K)
    return float(torch.sigmoid(blocks(head, [features] * len(offsets), offsets, device).max()))


def feature_cache(journal, enc, store, volumes, device, progress):
    entries = {}
    for i, (key, members) in enumerate(grouped(volumes)):
        tag = f"features/{i:04d}"
        saved = journal.load(tag)
        if saved is None:
            journal.save(tag, 0, vectors=encode_series(enc, store, key, members, device))
            saved = journal.load(tag)
        if set(saved["vectors"]) != {v["volume_id"] for v in members}:
            raise ValueError("HexMIL cache cohort mismatch")
        entries.update(saved["vectors"])
        if i % 10 == 0:
            progress(f"HexMIL: verified slice features for {i + 1} training/validation series")
    return entries


def volume_epoch(model, cache, train, val, device, optimizer, rng):
    model.train()
    order = balanced(train, rng, lambda v: v["kind"] == "manipulated")
    losses = []
    for i in range(0, len(order), 16):
        rows = [train[j] for j in order[i : i + 16]]
        vectors = [cache[v["volume_id"]] for v in rows]
        starts = []
        for v, vec in zip(rows, vectors):
            last = max(0, len(vec) - K)
            start = (
                int(v["center_zyx"][0]) - int(rng.integers(K))
                if v["kind"] == "manipulated"
                else int(rng.integers(last + 1))
            )
            starts.append(max(0, min(last, start)))
        logits = blocks(model, vectors, starts, device)
        y = torch.tensor([float(v["kind"] == "manipulated") for v in rows], device=device)
        loss = F.binary_cross_entropy_with_logits(logits, y)
        step(model, optimizer, loss)
        losses.append(float(loss.detach()))
    scores = np.array([whole_volume(model, cache[v["volume_id"]], device) for v in val])
    real = np.array([v["kind"] == "authentic" for v in val])
    auc = {
        op: float(roc_auc_score(~real[use], scores[use]))
        for op in ("removal", "insertion")
        for use in [real | np.array([v["operation"] == op for v in val])]
    }
    return {
        "loss": float(np.mean(losses)),
        "auroc": auc,
        "selection": float(np.mean(list(auc.values()))),
        "thresholds": fixed_points(scores[real]),
    }


def fit(journal, label, model, epoch_fn, progress):
    """Two-slot optimizer recovery. Only trainable modules and their buffers need storing."""
    done = journal.load(label)

    def restore(weights):
        missing, extra = model.load_state_dict(weights, strict=False)
        if extra or any(not k.startswith("slice_encoder.") for k in missing):
            raise ValueError("HexMIL layer mismatch")

    def snapshot():
        return {
            k: v.detach().cpu().clone()
            for k, v in model.state_dict().items()
            if not k.startswith("slice_encoder.")
        }

    if done is None:
        optimizer = torch.optim.AdamW(
            (p for p in model.parameters() if p.requires_grad), lr=1e-4, weight_decay=1e-5
        )
        last = journal.latest(label + "/epoch")
        best, best_epoch, history = None, 0, []
        if last:
            restore(last["weights"])
            optimizer.load_state_dict(last["optimizer"])
            best, best_epoch, history = last["best"], last["best_epoch"], last["history"]
            del last
        for epoch in range(len(history) + 1, EPOCHS + 1):
            if len(history) - best_epoch >= PATIENCE:
                break
            torch.manual_seed(42 + epoch)
            metrics = epoch_fn(optimizer, np.random.default_rng(42 + epoch))
            if best is None or metrics["selection"] > history[best_epoch - 1]["selection"]:
                best, best_epoch = snapshot(), epoch
            history.append(metrics)
            journal.save(
                label + f"/epoch_{epoch % 2}",
                epoch,
                weights=snapshot(),
                optimizer=optimizer.state_dict(),
                best=best,
                best_epoch=best_epoch,
                history=history,
            )
            progress(
                f"{label} epoch {epoch}, validation AUROC {metrics['selection']:.4f}, best epoch {best_epoch}"
            )
        journal.save(label, best_epoch, weights=best, history=history)
        done = journal.load(label)
    restore(done["weights"])
    model.eval()
    return {"selected_epoch": done["epoch"], "history": done["history"]}


def train_hexmil(journal, record, store, train, val, data, device, progress, pilot=False):
    seed_everything(42, record["config"]["training"]["threads"])
    torch.use_deterministic_algorithms(True, warn_only=True)
    resumed = any(
        (journal.root / k).exists()
        for k in ("slice.pt.json", "slice/epoch_0.pt.json", "slice/epoch_1.pt.json")
    )
    enc = build_slicemil(pretrained=not resumed).to(device)
    if not (journal.root / "volume.pt.json").exists():
        progress("Preparing the training and validation series for HexMIL")
        store.localize(train.rows + val.rows)
    if not (journal.root / "slice.pt.json").exists():
        train_set = slice_set(store, train.rows, np.random.default_rng(42))
        val_set = slice_set(store, val.rows, np.random.default_rng(43))
        timing = journal.get("pilot")
        if timing is None:
            from copy import deepcopy

            probe = deepcopy(enc)
            optimizer = torch.optim.AdamW(probe.parameters(), lr=1e-4, weight_decay=1e-5)
            started = time.perf_counter()
            slice_epoch(
                probe, store, train_set, device, optimizer, np.random.default_rng(42), limit=200
            )
            elapsed = time.perf_counter() - started
            steps = math.ceil(len(train_set) / SLICE_BATCH)
            timing = journal.put(
                "pilot",
                {
                    "batches": min(steps, 200),
                    "seconds": elapsed,
                    "projected_train_hours_100_epochs": elapsed
                    * steps
                    / min(steps, 200)
                    * EPOCHS
                    / 3600,
                    "excludes": "validation, feature extraction, volume training, test inference and Drive saves",
                },
            )
            del probe, optimizer
        progress(f"HexMIL training-only timing: {timing}")
        if pilot:
            return timing

        # Reuse the same planes across epochs. The compressed edit boxes would
        # otherwise be decompressed at every random draw. Keep pixels in RAM only.
        def prepare(samples):
            return [(v, z, limits, plane(store, v, z)) for v, z, limits in samples]

        import os

        required = 2 * 512 * 512 * (len(train_set) + len(val_set))
        if hasattr(os, "sysconf") and "SC_AVPHYS_PAGES" in os.sysconf_names:
            free = os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
            if free > required + 6 * 1024**3:
                progress("Caching training slices in runtime memory")
                train_set, val_set = prepare(train_set), prepare(val_set)

    def first(optimizer, rng):
        loss, auc = slice_epoch(enc, store, train_set, device, optimizer, rng)
        val_loss, selection = slice_epoch(enc, store, val_set, device, None, rng)
        return {
            "loss": loss,
            "training_auc": auc,
            "validation_loss": val_loss,
            "selection": selection,
        }

    data["training"]["slice"] = fit(journal, "slice", enc, first, progress)
    train_set = val_set = None
    torch.manual_seed(42)
    head = HexMIL(enc, enc.feat_dim, K).to(device)
    if not (journal.root / "volume.pt.json").exists():
        cache = feature_cache(journal, enc, store, train.rows + val.rows, device, progress)

    def second(optimizer, rng):
        return volume_epoch(head, cache, train.rows, val.rows, device, optimizer, rng)

    result = fit(journal, "volume", head, second, progress)
    data["training"]["volume"] = result
    data["thresholds"]["hexmil"] = result["history"][result["selected_epoch"] - 1]["thresholds"]

    def score(store, key, members):
        vectors = encode_series(enc, store, key, members, device)
        return {
            vid: {"scores": {"hexmil": whole_volume(head, x, device)}} for vid, x in vectors.items()
        }

    return score
