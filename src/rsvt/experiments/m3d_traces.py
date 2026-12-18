"""Paired spatial interventions and processing challenges on the verified M3Dsynth store."""

from io import BytesIO
import numpy as np
from scipy import ndimage
from PIL import Image, features

from rsvt.data.m3dsynth_dataset import M3DStore, changed_bbox
from rsvt.experiments import m3d_scan_check as scan
from .m3d_repeats import check_reference

LOCAL = ("inside", "outside", "soft_inside", "soft_outside", "sham")
GLOBAL = ("resampled", "smoothed", "jpeg2000")


def region(low, high):
    return tuple(slice(int(a), int(b)) for a, b in zip(low, high))


def u16(x):
    return np.clip(np.rint(x), 0, 65535).astype(np.uint16)


def interventions(real, edited, mask):
    """The sham uses authentic values only. A smooth control on each side checks seam effects."""
    mask = mask.astype(bool)
    a = real.astype(np.float32)
    signed = ndimage.distance_transform_edt(mask) - ndimage.distance_transform_edt(~mask)
    alpha = np.clip(0.5 + signed / 4, 0, 1).astype(np.float32)
    delta = edited.astype(np.float32) - a
    half = ndimage.shift(a, (0, 0, 0.5), order=1, mode="nearest")
    back = ndimage.shift(half, (0, 0, -0.5), order=1, mode="nearest")
    return {
        "inside": np.where(mask, edited, real),
        "outside": np.where(mask, real, edited),
        "soft_inside": u16(a + alpha * delta),
        "soft_outside": u16(a + (1 - alpha) * delta),
        "sham": np.where(mask, u16(back), real),
    }


def jpeg(slice_):
    buffer = BytesIO()
    Image.fromarray(slice_).save(
        buffer, format="JPEG2000", irreversible=True, quality_mode="rates", quality_layers=[10]
    )
    buffer.seek(0)
    with Image.open(buffer) as restored:
        result = np.asarray(restored)
    if result.dtype != np.uint16 or result.shape != slice_.shape:
        raise ValueError("JPEG 2000 did not preserve the 16-bit grid")
    return result


def transform(stack, kind, spacing):
    if kind == "smoothed":
        return (
            ndimage.gaussian_filter(stack, (0, 0.5, 0.5), output=np.float32)
            .round()
            .astype(np.uint16)
        )
    if kind == "jpeg2000":
        return np.stack([jpeg(s) for s in stack])
    if kind != "resampled":
        raise ValueError(kind)
    shape = np.maximum(1, np.rint((np.array(stack.shape) - 1) * spacing).astype(int) + 1)
    return ndimage.affine_transform(
        stack, np.diag(1 / spacing), output_shape=tuple(shape), order=1, mode="nearest"
    )


def processed_box(original, v, box, kind, spacing):
    """Repeat only affected planes (in-plane transforms) or the trilinear interpolation footprint."""
    lo, hi = np.array(v["box_start_zyx"]), np.array(v["box_stop_zyx"])
    if kind == "resampled":
        first = np.maximum(0, np.floor((lo - 1) * spacing).astype(int))
        end = np.minimum(
            np.rint((np.array(original.shape) - 1) * spacing).astype(int) + 1,
            np.ceil(hi * spacing).astype(int) + 1,
        )
        origin = np.maximum(lo - 3, 0)
        patch = original[region(origin, hi + 3)].copy()
        patch[region(lo - origin, hi - origin)] = box
        # Use global output indices to keep the same sample centres as the authentic grid.
        out = ndimage.affine_transform(
            patch,
            np.diag(1 / spacing),
            offset=first / spacing - origin,
            output_shape=tuple(end - first),
            order=1,
            mode="nearest",
        )
        return first, out
    # Both in-plane transforms are independent across slices. The store has
    # verified these bounds against the actual voxel differences in the box.
    if v.get("diff_bbox") is not None:
        z0, z1 = (corner[0] for corner in v["diff_bbox"])
        box = box[z0 - lo[0] : z1 - lo[0]]
        lo[0], hi[0] = z0, z1
    slab = original[lo[0] : hi[0]].copy()
    slab[:, lo[1] : hi[1], lo[2] : hi[2]] = box
    return np.array([lo[0], 0, 0]), transform(slab, kind, spacing)


class VariantStore:
    """Read-only view for scan_series. Both the coarse delta and crop path see identical voxels."""

    crop = M3DStore.crop
    coarse = M3DStore.coarse

    def __init__(self, source, key, image=None, spacing=None):
        self.image = image if image is not None else source.real(key)
        self.lut = source.lut
        self.resampler = source.resampler
        step = source.series[key]["geometry"]["spacing_zyx"] if spacing is None else spacing
        self.series = {
            key: {"shape_zyx": list(self.image.shape), "geometry": {"spacing_zyx": step}}
        }
        self.view = (
            source.coarse_real(key)
            if image is None
            else self.resampler.view(self.image, self.lut(key))
        )
        self.boxes = {}

    def real(self, key):
        return self.image

    def coarse_real(self, key):
        return self.view

    def box(self, v):
        return self.boxes[v["volume_id"]]

    def replace(self, v, first, edited, name):
        end = np.asarray(first) + edited.shape
        changed = edited != self.image[region(first, end)]
        # Drop unchanged margins, especially for the JPEG 2000 slice control.
        bounds = changed_bbox(changed, first) if changed.any() else None
        if bounds is not None:
            lo, hi = np.asarray(bounds)
            keep = region(lo - first, hi - first)
            edited, changed, first, end = edited[keep].copy(), changed[keep].copy(), lo, hi
        else:
            edited, changed = edited[:1, :1, :1].copy(), changed[:1, :1, :1].copy()
            end = np.asarray(first) + 1
        tag = name + "|" + v["volume_id"]
        self.boxes[tag] = edited, changed, None
        return dict(v, volume_id=tag, box_start_zyx=list(first), box_stop_zyx=list(end))


def trace_scorer(model, config, data, device):
    if not features.check("jpg_2000"):
        raise RuntimeError("Pillow with JPEG 2000 support is required")
    for kind in (*LOCAL, *GLOBAL):
        for prefix, ref in (("", "rsvt"), ("crop_", "crop")):
            data["thresholds"][prefix + kind] = data["thresholds"][ref]

    def evaluate(store, key, members):
        return scan.scan_series(
            model,
            store,
            key,
            members,
            crop_mm=config["data"]["crop_mm"],
            device=device,
            ks=(16,),
            fuse_ks=(16,),
        )[0]

    def put(out, vid, kind, row):
        out[vid]["scores"][kind] = row["crop_chosen"]["16"]["tamper_probability"]
        out[vid]["scores"]["crop_" + kind] = row["largest_crop_logit"]

    def score(store, key, members):
        out = {}
        source = store.real(key)
        spacing = np.asarray(store.series[key]["geometry"]["spacing_zyx"], float)
        native = VariantStore(store, key)
        variants = []
        for v, base in zip(members, evaluate(store, key, members), strict=True):
            vid = v["volume_id"]
            out[vid] = {"scores": {}, "reproduction": check_reference(base, data)}
            if v["kind"] == "authentic":
                for name in LOCAL:
                    put(out, vid, name, base)
                continue
            box, change, mask = store.box(v)
            out[vid]["outside"] = bool((change & ~mask.astype(bool)).any())
            first = np.array(v["box_start_zyx"])
            real = source[region(first, v["box_stop_zyx"])]
            for name, edited in interventions(real, box, mask).items():
                variants.append(native.replace(v, first, edited, name))
        if variants:
            for row in evaluate(native, key, variants):
                kind, vid = row["volume_id"].split("|", 1)
                put(out, vid, kind, row)
        del native
        for kind in GLOBAL:
            view = VariantStore(
                store,
                key,
                transform(source, kind, spacing),
                [1.0, 1.0, 1.0] if kind == "resampled" else spacing,
            )
            batch = []
            for v in members:
                if v["kind"] == "authentic":
                    batch.append(v)
                else:
                    low, edited = processed_box(source, v, store.box(v)[0], kind, spacing)
                    batch.append(view.replace(v, low, edited, kind))
            for v, row in zip(members, evaluate(view, key, batch), strict=True):
                put(out, v["volume_id"], kind, row)
            del view
        return out

    return score
