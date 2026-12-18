"""Repeat only the final training stage and compare with rank-wise logistic aggregation."""

from copy import deepcopy

import numpy as np
import torch

from rsvt.experiments import m3d_place_training as stage
from rsvt.experiments import m3d_scan_check as scan
from rsvt.experiments import m3d_test_run as test
from rsvt.utils.reproducibility import restore_rng, rng_state, seed_everything
from .m3d_followup import frozen_model
from .m3d_followup_stats import SEEDS, fixed_points


def features(logits):
    # Last-rank padding is fixed in advance for short lists.
    x = np.asarray(logits, float)
    if not 1 <= len(x) <= 16 or not np.isfinite(x).all():
        raise ValueError("Invalid ranked crop logits")
    return np.pad(x, (0, 16 - len(x)), mode="edge")


def fit_logistic(train, cache):
    from sklearn.linear_model import LogisticRegression

    x = np.stack([features(cache[v["volume_id"]]["logits"]) for v in train])
    center, scale = x.mean(0), x.std(0)
    scale[scale < 1e-8] = 1.0
    clf = LogisticRegression(C=1.0, max_iter=2000, solver="lbfgs")
    clf.fit((x - center) / scale, [v["kind"] == "manipulated" for v in train])
    if clf.n_iter_[0] == clf.max_iter:
        raise RuntimeError("Logistic fit did not converge")
    coef = clf.coef_[0] / scale
    return {"weights": coef.tolist(), "intercept": float(clf.intercept_[0] - center @ coef)}


def aggregate(fit, logits):
    return float(features(logits) @ fit["weights"] + fit["intercept"])


def localization(kept, center, rng, trials=128):
    """Rank actual distinct places and use a random greedy ordering of the same body candidates."""
    starts = kept["starts"]
    shape = np.asarray(kept["shape"])
    hits = np.all((starts <= center) & (center < starts + shape), axis=1)
    ids = kept["places"]
    eligible = kept["candidates"]
    # Random permutation without replacement, greedily excluding overlaps just as at inference.
    # Simulate many runs in parallel, drawing from the remaining admissible candidates.
    chance = {1: float(hits[eligible].mean())}
    if hits[eligible].any():
        picks = np.zeros((trials, len(eligible)), bool)
        reached = np.zeros(trials, bool)
        lattice = starts[eligible]
        for j in range(16):
            remaining = (~picks).sum(1)
            rank = (rng.random(trials) * remaining).astype(int)
            idx = ((~picks).cumsum(1, dtype=np.int32) > rank[:, None]).argmax(1)
            reached |= hits[eligible[idx]] & (remaining > 0)
            a = lattice[idx]
            overlap = np.abs(lattice[:, 0] - a[:, :1]) < shape[0]
            for dim in (1, 2):
                overlap &= np.abs(lattice[:, dim] - a[:, dim : dim + 1]) < shape[dim]
            picks |= overlap
            if j + 1 in (5, 16):
                chance[j + 1] = float(reached.mean())
    return {
        **{f"hit_{k}": bool(hits[ids[:k]].any()) for k in (1, 5, 16)},
        **{f"chance_{k}": chance.get(k, 0.0) for k in (1, 5, 16)},
    }


def repeat_seed(journal, seed, record, store, train, val, cache, device, progress):
    name = f"seed_{seed}"
    model = frozen_model(record, device)
    done = journal.load(name)
    if done is None:
        config = deepcopy(record["config"])
        t = config["training"]
        t["seed"] = seed
        # Identical starting state to stage 4: original router model plus verified frozen fine branch.
        seed_everything(seed, t["threads"])
        state = test.load_checkpoint(
            record["paths"]["run3_weights"],
            record["run3_contract_sha256"],
            expected_format=stage.trainer.FORMAT,
        )
        fine = deepcopy(model.fine.state_dict())
        model.load_state_dict(state["model"])
        model.requires_grad_(True)
        model.fine.load_state_dict(fine)
        model.fine.requires_grad_(False)
        optimizer = stage.build_optimizer(model, t)
        scheduler = stage.build_scheduler(optimizer, t)
        weights = stage.trainer.class_weights(config)
        history, best, bad, chosen = [], 0.5, 0, None
        last = journal.latest(name + "/epoch")
        if last:
            model.load_state_dict(last["model"])
            optimizer.load_state_dict(last["optimizer"])
            scheduler.load_state_dict(last["scheduler"])
            history, best, bad, chosen = [last[k] for k in ("history", "best", "bad", "chosen")]
            restore_rng(last["rng"])
        for epoch in range(len(history), t["epochs"]):
            if t["patience"] and bad >= t["patience"]:
                break
            risk = epoch >= t["risk_start_epoch"]
            steps = stage.train_epoch(
                model,
                store,
                train,
                cache,
                config,
                optimizer,
                weights,
                device,
                epoch,
                risk_active=risk,
            )
            metrics, rows = stage.evaluate(model, store, val.rows, cache, config, device)
            value = metrics["selection_auroc"]
            history.append(
                dict(
                    epoch=epoch + 1,
                    selection=value,
                    removal=metrics["removal_auroc"],
                    insertion=metrics["insertion_auroc"],
                    loss=float(np.mean([s["objective"] for s in steps])),
                )
            )
            if risk and value is not None and value > best + t["min_delta"]:
                best, bad = value, 0
                chosen = snapshot(model, epoch + 1, rows)
            elif risk:
                bad += 1
            scheduler.step()
            journal.save(
                name + f"/epoch_{(epoch + 1) % 2}",
                epoch + 1,
                history=history,
                model=model.state_dict(),
                optimizer=optimizer.state_dict(),
                scheduler=scheduler.state_dict(),
                rng=rng_state(),
                chosen=chosen,
                best=best,
                bad=bad,
            )
            progress(f"{name}: {history[-1]}")
        fallback = chosen is None
        if fallback:
            _, rows = stage.evaluate(model, store, val.rows, cache, config, device)
            chosen = snapshot(model, len(history), rows)
        if any(not torch.equal(fine[k], v) for k, v in model.fine.state_dict().items()):
            raise ValueError("Crop network changed during final-stage training")
        journal.save(name, history=history, last_epoch_fallback=fallback, **chosen)
        done = journal.load(name)
    model.load_state_dict(done["model"])
    return model.eval().requires_grad_(False), done


def snapshot(model, epoch, rows):
    return dict(
        epoch=epoch,
        model={k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
        thresholds=fixed_points(
            [v["tamper_probability"] for v in rows if v["kind"] == "authentic"]
        ),
    )


def train_repeats(journal, record, store, train, val, data, device, progress):
    cfg = record["config"]
    crop_mm = cfg["data"]["crop_mm"]
    volumes = train.rows + val.rows
    crop = record["files"]["crop_weights"]
    key = stage.cache_key(crop, store, volumes, 16, 0.5, crop_mm)
    model = frozen_model(record, device)
    cached, _ = stage.find_cache(journal.root.parents[1], key)
    if cached is None:
        restored = journal.load("cache")
        if restored is None:
            progress("Rebuilding training and validation places from the frozen crop network")
            store.localize(volumes)
            journal.save(
                "cache",
                0,
                entries=stage.build_cache(model, store, volumes, crop_mm=crop_mm, device=device),
            )
            restored = journal.load("cache")
        cached = restored["entries"]
    if set(cached) != {v["volume_id"] for v in volumes}:
        raise ValueError("Training cache cohort mismatch")
    fit = journal.get("logistic")
    if fit is None:
        fit = fit_logistic(train.rows, cached)
        fit["thresholds"] = fixed_points(
            [
                aggregate(fit, cached[v["volume_id"]]["logits"])
                for v in val.rows
                if v["kind"] == "authentic"
            ]
        )
        fit = journal.put("logistic", fit)
    data["training"]["logistic"] = fit
    data["thresholds"]["logistic"] = fit["thresholds"]
    models = {}
    for seed in SEEDS:
        name = f"seed_{seed}"
        models[name], result = repeat_seed(
            journal, seed, record, store, train, val, cached, device, progress
        )
        data["training"][name] = {
            "selected_epoch": result["epoch"],
            "last_epoch_fallback": result["last_epoch_fallback"],
            "history": result["history"],
        }
        data["thresholds"][name] = result["thresholds"]
    torch.use_deterministic_algorithms(True, warn_only=True)

    @torch.inference_mode()
    def score(store, key, members):
        items, _ = scan.scan_series(
            model,
            store,
            key,
            members,
            crop_mm=crop_mm,
            device=device,
            ks=(16,),
            fuse_ks=(16,),
            keep_scores=True,
        )
        out = {}
        for item, v in zip(items, members, strict=True):
            vid, kept = v["volume_id"], item["_scores"]
            logits = kept["logits"][kept["places"]]
            entry = dict(
                logits=logits, tokens=kept["place_tokens"], positions=kept["place_positions"]
            )
            scores = {"logistic": aggregate(fit, logits)}
            for name, network in models.items():
                fused = stage._forward(network, store, v, entry, device)
                scores[name] = float(torch.sigmoid(fused["tamper_logit"]))
            out[vid] = {"scores": scores, "reproduction": check_reference(item, data)}
            if v["kind"] == "manipulated":
                from hashlib import sha256

                rng = np.random.default_rng(
                    int(sha256(("13:" + vid).encode()).hexdigest()[:16], 16)
                )
                out[vid]["localization"] = localization(kept, np.asarray(v["center_zyx"]), rng)
        return out

    return score


def check_reference(item, data):
    vid = item["volume_id"]
    error = max(
        abs(item["crop_chosen"]["16"]["tamper_probability"] - data["scores"]["rsvt"][vid]),
        abs(item["largest_crop_logit"] - data["scores"]["crop"][vid]),
    )
    if not np.isfinite(error) or error > 0.001:
        raise ValueError(f"Unchanged scan failed frozen reproduction check ({error})")
    return error
