# Coarse-to-fine RSVT on M3Dsynth

Updated 26 November 2026. This document describes the model and data path used
by `notebooks/01_RSVT_TRAINING.ipynb`. It replaces the 96³-token RSVT as the
proposed model; that design remains available as a negative control
(`configs/training/rsvt_real_ct.toml`, see [rsvt_theory.md](rsvt_theory.md)).
The store was built on 25–26 Nov 2026. One model has been trained on it, and it did
not learn to detect tampering (see [First training run](#first-training-run-26-november-2026)).
The [crop learning check](#crop-learning-check) then showed that the crop network learns
the edit from residual crops but not from the windowed image, so the model now reads
residual crops and checkpoints are chosen by AUROC.

## Why the design changed

The architecture review of 17 November found three blocking issues and four
bugs in the 96³ RSVT:

| Issue | Evidence | Resolution |
|---|---|---|
| 96³ full-FOV input (≈3.1–4.6 mm voxels) averages away small edits | CNN/ViT baselines at chance on the same views; ViT memorized train | Evidence is read from **native-grid crops**; the 96³ view only gives context and proposes where to look |
| Sparse routing saved ~14–22% because the dense stem dominated | F06 profile 502→430 ms; ~8.8 vs ~6.9 GMAC | The expensive encoder runs only on **K selected crops**; ≈20–40× fewer MACs than the same encoder over the whole native volume |
| Objective misaligned with the endpoint (four-class CE incl. TB vs TM; CVaR ignored the authentic tail) | — | **Factorized heads** (tampered; removal vs insertion) and a **tail risk on both sides of the threshold** |
| Router started at ~8× the token budget | init gates ≈0.5 | Router bias initialized at the budget/prior (both models) |
| Soft-train/hard-inference attention mismatch | gate bias dropped at inference | `hard_gate_bias=true` (96³ model); fixed top-K crops (coarse-to-fine) |
| Mean pooling diluted one-voxel traces | 1/512 per 16³ patch | max+mean pooling (`token_pooling="max_mean"`; crop tokens use mean+max) |
| No augmentation | — | Left-right flips and crop jitter (training only) |

## Data: M3Dsynth store

M3Dsynth (Zingarini et al., ICASSP 2024) injects (FM) or removes (FB) lung nodules
in LIDC-IDRI scans with three generators: `cycle`, `pix2pix`, `diffusion`
(8,577 manipulated samples, 744 source series, 738 patients). The publisher's
patient-disjoint partitions are used: train 488 / validation 100 / test 150 patients.

`src/rsvt/data/m3dsynth_store.py` builds a verified store in
`MyDrive/Research/LUNG-CT-SCAN/datasets/m3dsynth_store/`:

1. **Real series** for the selected patients are downloaded from the public TCIA
   API by the exact SeriesInstanceUID recorded in the 11 Nov metadata audit, or
   read from an existing LIDC-IDRI folder (`LIDC_ROOT`). Conversion reproduces the
   authors' `convert_real_to_tiff.py`: `.dcm` files sorted by descending
   ImagePositionPatient z, raw stored pixels, `scan_to_uint16` offset rule.
   Headers are checked (PatientID, SeriesNumber, UID, CT, constant rescale).
2. **Author archives** (`cycle.tgz` 171 GB, `pix2pix.tgz` 142 GB, `diffusion.tgz`
   161 GB) are streamed once; they are not seekable, so the full archive is
   transferred even for a subset. For each selected sample only a box of
   ±48 mm around the author manipulation centre and the author voxel mask are kept.
   Every axis also covers 24 mm of in-plane pixels: in 26 receipts of the first run the
   changed voxels filled a cube of about 41 mm in plane with as many voxels along z, which
   on 1.8–3 mm slices is 99–228 mm deep. Label slices numbered past the scan depth are
   never read by the authors' loader; their content is counted, an empty one is accepted
   and recorded, and one holding mask voxels makes the sample ineligible.
   After a network error the download reconnects with an HTTP Range request at
   the byte where it stopped, but only if the server resumes the same file (same
   size and ETag/Last-Modified); otherwise it stops rather than splice data. A
   runtime restart reads the current archive again; finished samples are skipped.
3. **Verification while streaming**: every manipulated slice is compared with the
   real slice. A sample is eligible only if all changed voxels lie inside the box,
   the mask lies inside the box, slice counts and shapes match and the mask is not
   empty. This also proves that manipulated and authentic volumes are identical
   outside the edit (no global shortcut). The archive comparison is the only proof
   that the real-series conversion matches the authors' files.
4. `manifest.json` lists authentic volumes, manipulated volumes (eligible or not,
   with reasons) and authentic sites (TB/TM locations). Every file has a checksum
   receipt; `verify_store` reads them back.

Default caps: 200 train + 100 validation patients → 303 series and 3,594 manipulated
samples, of which 3,493 were eligible in the store of 26 Nov 2026 (785 removals,
2,708 insertions). Test patients are not acquired. Change `PATIENTS_TRAIN` /
`PATIENTS_VALIDATION` in the notebook.

`src/rsvt/data/m3dsynth_dataset.py` serves volumes:

* **Coarse view**: exact area-average resampling of the whole scan to 96³ after a
  −1000…400 HU window. Because it is linear, a manipulated volume's view is the
  stored real view plus the resampled box difference (tested to be exact).
* **Native crops**: ≈48 mm on the native voxel grid (z 16–64, y/x 32–96 voxels,
  multiples of 8), the box pasted in, no resampling.
* **Cells**: a 12³ grid over the coarse view (≈25–37 mm cells). Cells holding a
  changed voxel are router targets. Router candidates are the cells that pass a
  body-intensity test on the image alone; the label adds supervised positives but
  never candidates, in training or validation.
* **Edit labels**: the changed voxels (manipulated ≠ real), not the author mask. On
  removals the authors' mask is a ~33 mm cube, while the changed voxels span a cube
  with as many slices as pixels: median 126 mm deep, and 784 of 785 eligible removals
  change voxels outside the mask box; 2,466 of 2,708 insertions stay inside it. A label's
  bounding box must equal the one measured while streaming. Each training run saves
  `label_check.json`, comparing the changed voxels with the mask by operation and generator.

## Model

`src/rsvt/models/coarse_to_fine.py` (`CoarseToFineRSVT`, ~3.6 M parameters):

```text
96³ coarse view ─ CNN ─► 12³ cell features ─► router logits (top-K cells)
                                └──────────► 6³ context tokens
K native crops ─ residual ─ CNN (full-res stem) ─► crop token, crop tamper logit,
                                                   visible-nodule logit, half-res mask
[CLS] + context tokens + crop tokens ─ Transformer (3 layers) ─►
        tampered vs authentic  ·  removal vs insertion
```

The crop network reads each crop minus its 3×3×3 local mean (`fine_input =
"residual"`, from 26 Nov 2026), which removes anatomy and keeps the generator's
texture and seams; see [Crop learning check](#crop-learning-check).

Training crops per volume: 8 router top-K + 1 site crop (author mask centre for
manipulated volumes; a TB/TM site for authentic ones) + 4 random body cells, all
with jitter. Inference uses router top-K only (`crops_at_inference = 16`).
All pooling is reshape/amax-based and the mask decoder uses transposed
convolutions, so CUDA backward stays deterministic.

## Objective

Per volume: volume tamper BCE (weighted so that the 4 authentic and 12 manipulated
volumes of a batch carry equal total weight), removal-vs-insertion BCE
(manipulated only), crop tamper BCE (a crop is tampered when it holds at least a
quarter of the changed voxels a crop of its shape can hold), visible-nodule BCE
(site crops), mask BCE+Dice on the changed voxels and router BCE (positive weight 50). From epoch 4 a **tail-risk term**
adds the empirical CVaR (α = 0.5) of the volume tamper loss within three groups:
authentic (weight 1), removal/FB (2) and insertion/FM (1), plus the variance of
per-generator mean loss within FB and FM (weight 0.1). Logical batches are 4
authentic + 12 manipulated volumes, stratified by generator × operation; the
batch objective is differentiated in scalar space and each volume is replayed
with its recorded RNG and crop selection (tested equal to direct backprop).

Checkpoint selection (from 26 Nov 2026): the highest mean of removal-vs-authentic
and insertion-vs-authentic validation AUROC among risk-stage epochs, using hard
top-K inference. Selection starts at chance: an epoch is kept only if it beats 0.5
by `min_delta`, and early stopping counts epochs without a new best. A model that
gives every scan the same score therefore cannot be selected; if no epoch beats
chance, the last epoch is reported and the summary says so. (The earlier rule,
group-balanced validation BCE, let a constant model win: see
[First training run](#first-training-run-26-november-2026).)

Validation metrics: tamper AUROC, removal and insertion AUROC, per-generator and
worst-generator AUROC, removal/insertion recall at 5% and 10% authentic FPR
(exploratory thresholds), removal-vs-insertion accuracy, router recall@K (overall
and per operation) and mask Dice on crops containing the site.

**Site-crop diagnostic.** Each validation scan is scored a second time with one
extra crop: at the author manipulation centre for a manipulated scan, and at one
of the series' real TB/TM sites (chosen once per scan) for an authentic scan. It
reports the scan AUROC with that crop added and the crop network's AUROC on that
crop alone. The gap to the router-only scores is what crop selection loses. It is
never used for selection or training, and the router-only scores are unchanged by
it (tested).

## Diagnostics before training

`src/rsvt/experiments/m3d_diagnostics.py`, train/validation only:

* **Resolution check**: each manipulated crop (at its declared site centre) is
  paired with an authentic site of the same appearance: removals with TB sites (no
  nodule in either crop), insertions with TM sites (a nodule in both), from the same
  series when available. One small CNN is trained at native resolution and one on
  the same crops degraded to the 96³ voxel size. Reports both validation AUROCs and
  the gap, overall, per operation and per generator × operation. It tests whether
  the evidence at a known site survives coarse voxels, not whether the router can
  find the site.
* **Shortcut check**: archive identity outside boxes, whether edits extend beyond
  the author mask box, and a whole-scan histogram classifier (expected ≈0.5).

On the store of 26 Nov the resolution check gave native-crop AUROC 0.615 (removal
0.448, insertion 0.662) and 0.633 for the degraded crops: the small CNN barely
separated manipulated crops from matched authentic sites at either resolution.

## First training run (26 November 2026)

L4 GPU, commit `a732b1f`, default settings: 200 authentic and 2,024 manipulated
training volumes; 103 authentic and 1,469 manipulated validation volumes (309
removals, 1,160 insertions). Early stopping ended it after epoch 12 (1 h 45 min);
the selected checkpoint is epoch 4. No test volume was opened.

| Measure | Epoch 1 | Epoch 4 (selected) | Epoch 12 (last) |
|---|---|---|---|
| Validation tamper AUROC | 0.572 | 0.427 | 0.530 |
| Validation removal AUROC | 0.616 | 0.524 | 0.623 |
| Validation worst-generator AUROC | 0.551 | 0.380 | 0.526 |
| Router recall@16 | 8% | 38% | 37% |
| Training volume tamper loss (chance 0.693) | 0.698 | 0.706 | 0.698 |
| Training visible-nodule loss | 0.684 | 0.680 | 0.576 |

* The volume tamper, removal and crop tamper losses stayed at chance on the
  training volumes for all 600 optimizer steps. The edit-mask head predicted no
  voxel (Dice ≈ 0). Only the router (loss 2.85 → 0.60) and, from epoch 10, the
  visible-nodule head learned; both describe anatomy, not the edit.
* The selected model gives every validation scan about the same score (≈0.58–0.60),
  so its AUROCs below 0.5 are noise around a constant, not an inverted signal.
* The selection score (validation BCE averaged over authentic, removal and insertion)
  is 0.637 for the best constant prediction. Epoch 4 won by being a better constant,
  and early stopping counted from it. The rule was replaced the same day by an AUROC
  rule that a constant cannot win (see [Objective](#objective)).
* `label_check.json`: removals change 96% of the author mask box (median; 91% at the
  10th percentile) and reach 3.8× its depth, changing every slice in between;
  insertions stay inside their mask box.

## Crop learning check

`src/rsvt/experiments/m3d_crop_check.py` asks whether the model's fine crop network,
alone and with fresh weights, can learn the edit when every crop contains it. Each
pair is a manipulated crop at the author manipulation centre and the same crop of its
real series; the two are checked to differ only in the changed voxels. Removals and
insertions are balanced, so nodule presence cannot separate the classes (the real
crop of a removal holds a nodule, that of an insertion does not); per-operation
results expose that shortcut. Crops are 24×64×64 voxels, cut with a 4/8/8-voxel
margin for shifts. Three arms:

* **fit**: 32 training pairs, no augmentation, 600 steps: can it fit them at all?
* **image**: up to 384 training pairs (192 per operation; shift and flip shared by
  both crops of a pair), 2,000 steps, tested on up to 192 pairs from unseen
  validation patients, on the windowed image the model sees.
* **residual**: the same on the image minus its 3×3×3 local mean, which suppresses
  anatomy and keeps fine texture and seams.

It reports pairs ordered correctly (manipulated above its own real crop) per
operation and generator, crop AUROC, how much of the edit the HU window still shows,
and a one-line conclusion. Its thresholds (≥80% for both operations = learned)
describe the result; they are not pre-registered endpoints. It removes crop
selection, so it bounds what the crop stage can do and says nothing about routing.

**Result (26 Nov 2026, L4, commit `2884b66`).** 384 training pairs (144 patients)
and 192 validation pairs (64 patients), 64 per generator and operation in training
and 32 in validation; no pair was dropped and no test volume was opened. At least
97% of the changed voxels stayed visible after the HU window in 9 of 10 crops.

| Arm (unseen patients) | Pairs ordered correctly, removal / insertion | Crop AUROC, removal / insertion / all |
|---|---|---|
| fit (32 training pairs) | 100% / 100% (training pairs) | — |
| image | 67% / 81% | 0.69 / 0.69 / 0.69 |
| residual | 96% / 84% | 0.94 / 0.75 / 0.86 |

* On the windowed image the network fitted the training pairs (87.5%, crop AUROC 0.91)
  but did not transfer: removal on unseen patients peaked at 86% at step 200 and fell
  to 67%. It memorised anatomy.
* On the residual it learned the edit: every cycle and diffusion removal was ordered
  correctly, and pix2pix removals at 88%. Pix2pix insertion was weakest (crop AUROC
  0.64). Insertion was still improving at step 2,000.
* Early in training both arms ranked insertions below chance: they first learned
  "no nodule = manipulated". The residual arm outgrew it, but part of the remaining
  removal/insertion gap may be that bias; the rest is edit size (median changed
  voxels per crop: 47% of the crop for removals, 14% for insertions).
* Wilson 95% intervals for residual pairs ordered correctly: removal 90–98%,
  insertion 76–90%. They ignore that a patient contributes up to 19 pairs.

The first training run fed the crop network the windowed image, which explains much
of why its crop loss stayed at chance. The model now reads residual crops
(`fine_input = "residual"`).

## Second training run (26 November 2026)

L4 GPU, commit `4b585c8` (residual crops, AUROC checkpoint selection, the site-crop
diagnostic), same data as the first run. Early stopping ended it after epoch 25
(about 3½ hours of training); the selected checkpoint is epoch 17. No test volume
was opened. Intervals resample whole patients (100 validation patients).

| Measure (validation unless stated) | Value |
|---|---|
| Removal AUROC (95% interval) | 0.626 (0.554–0.692) |
| Insertion AUROC (95% interval) | 0.506 (0.432–0.580) |
| Tamper AUROC / selection AUROC | 0.531 / 0.566 |
| Router recall@16, removal / insertion | 53% / 25% |
| Scan AUROC with the edit's crop added, removal / insertion | 0.628 / 0.507 |
| That crop alone, crop AUROC, removal / insertion | 0.448 / 0.354 |
| Training volume tamper loss, every epoch | 0.69–0.70 |

* The model did not fit its own training scans: the volume tamper loss stayed at
  chance for all 1,250 optimizer steps, and every validation scan got a tamper
  probability between 0.53 and 0.57.
* The crop tamper loss rose from 0.25 to 0.41. That is the entropy of the crop label
  mix: about 6% of training crops held an edit at the start and about 14% at the end,
  as the router found more edits. A crop network that ignores its input scores
  exactly this, so 0.69 was the wrong yardstick for this loss. Its crop scores ranked
  inserted nodules below real ones and stayed at crop AUROC 0.37–0.39 from epoch 1
  to epoch 25.
* Adding the edit's crop changed no scan score by more than 0.0007, for either
  operation, including the 146 removals the router missed. Routing was not what
  limited this run.
* The removal AUROC above chance was already 0.61 after epoch 1; which branch
  produces it is unknown.
* The selection AUROC swung between 0.46 and 0.57 from epoch to epoch without a
  trend; epoch 17 is the highest of those swings.
* The router fitted the training scans (loss 2.85 → 0.39) while its validation recall
  fell (removal 68% at epoch 8 → 40%, insertion 34% → 20%).
* Why the crop network learned in the crop check but not here: the check gave it
  2,000 steps at a peak learning rate of 1e-3, balanced pairs of edited and unedited
  crops from the same place, and only the crop loss. This run gave it 1,250 steps at
  2e-4, one of six loss terms, 6–14% edited crops, and unedited crops from other
  places and scans. Even in the check, the loss did not move for 400 steps and crop
  AUROC passed 0.7 only around step 1,000.

## Crop pretraining check

`src/rsvt/experiments/m3d_pretrain_check.py` (`RUN = "pretrain_check"`) runs two
short checks before a third training run, agreed after review of the second run:

1. **Pretrain and verify the transfer.** The model's crop network is trained alone
   with the crop check's recipe (2,000 steps, 8 pairs per step, peak learning rate
   1e-3 with warmup then cosine, shift and flip shared by both crops of a pair, up to
   192 pairs per operation from training patients, round-robin over generators). The
   crops are the ones the full model cuts: each scan's own ~48 mm shape, centred on
   the author mask box like the model's site crop, with the residual computed inside
   the network. Shift margins are even, so the larger crop rounds like the model's.
   Up to 96 validation pairs per operation from unseen patients are scored every 200
   steps. The weights are saved (`fine_branch.pt` with a checksum receipt) and loaded
   into a fresh full model, and the same validation crops are scored again before any
   optimizer step. The crops are then cut again through the model's data path
   (`VolumeCase.crops`) and compared voxel for voxel. Scores must agree within 1e-3;
   a mismatch, such as a residual applied twice, is an implementation error.
2. **Swap test of the scan classifier.** If the transfer matches and pretraining
   learned the edit, the crop network is frozen and the rest of the model (coarse
   branch and router, fusion, heads) trains for 300 logical batches on training
   patients, with the full model's data and objective and without tail risk. Each
   validation edit is then scored twice with the edited scan's coarse view and the
   same 16 crops: 15 from the router, excluding cells that hold changed voxels, and
   one slot holding either the edited crop or the same crop of the unedited scan.
   The result is the paired change in the scan logit, per operation, with 95%
   intervals that resample whole patients. The largest crop logit among the 16 is a
   yardstick that needs no fusion, and the same test before that training is a
   reference. The unedited crop is used only in this test, never in training.

The conclusion follows the agreed decision rule. A transfer mismatch means fixing
the implementation first; no learning in pretraining means revisiting the crop
recipe. If the scan score responds for both operations, run 3 changes only the crop
network's starting weights (router and checkpoint rule unchanged) and should track
the same validation pairs every epoch. If the crops carry the edit but the scan
score does not respond, how the model combines crop evidence comes before another
full run.

### Result (27 November 2026)

Run `c2f_20261127T100922_820082Z` (commit `8d1fca3`, L4, 1 h 33 min) passed both
checks. Validation figures come from 192 pairs (32 per generator and operation) of 64
patients the crop network never saw; intervals resample whole patients.

| | Removal | Insertion |
|---|---|---|
| Pretraining: edited crop scored above its unedited twin | 96.9% (93–100%) | 92.7% (88–98%) |
| Pretraining: crop AUROC | 0.96 | 0.88 |
| Swap test before brief training: scan score higher with the edited crop | 5% (mean logit change −0.005) | 17% (−0.003) |
| **Swap test after 300 steps, crop network frozen** | **86% (75–95%)**, mean +1.80 | **83% (72–92%)**, mean +1.68 |
| Yardstick after training: largest crop logit higher | 89% | 82% |

- The crop network learned as in the crop learning check: flat for about 200 steps,
  then rising. By generator, diffusion was easiest (crop AUROC 0.996 removal, 0.969
  insertion) and pix2pix hardest (0.94, 0.79).
- The transfer was exact: identical scores after loading into a fresh full model,
  and identical crops through the model's data path.
- Before the brief training the scan score ignored the crop, as in run 2. After it,
  the scan classifier used the crop about as well as the largest crop score does,
  and the scan-level training loss fell from 0.70 to 0.52 within 300 steps (run 2:
  0.69–0.70 for all 1,250 steps). By generator the scan score rose for 97% of
  diffusion edits (both operations), 84% / 81% of cycle removals / insertions and
  78% / 72% of pix2pix.
- Both checks give the model the edit's location, so they say nothing about routing.
  In run 2 the router's crops held the edit in 31% of validation scans (53% of
  removals, 25% of insertions).

## Third training run

Run 3 (`RUN = "train"`, the notebook default again from the evening of 27 Nov)
changes only the crop network's starting weights; the router, objective, schedule,
learning rate and checkpoint rule are those of run 2.

- `FINE_INIT = "auto"` takes the newest crop pretraining check in project Drive that
  passed (transfer matched and the scan score responded for both operations). The
  weights must match their receipt and the checksum the run's configuration records
  (`training.fine_init_sha256`), and must have been built with the model's crop
  network settings. They are loaded before the first step. Before training starts,
  the loaded network must reproduce the check's own validation scores on its 192
  pairs (within 0.01); otherwise the run stops. A resumed run keeps the weights it
  saved and the check it started from.
- Every epoch also scores those 192 fixed validation pairs (the edited crop against
  the same crop of its unedited scan, cut as the model cuts its site crop). The
  epoch table shows the share ordered correctly per operation. If it falls, joint
  training is eroding what the crop network learned; the deferred paired crop loss
  is the response to that. The pairs are diagnostic only and never choose the
  checkpoint.
- What to read: removal and insertion AUROC against authentic scans; the AUROC with
  the edit's crop added; and router recall. With a working crop network, the gap
  between the score with the edit's crop added and the router-only score is what
  routing loses. If that gap is large, the router is the next thing to fix.

### Result (27 November 2026)

L4 GPU, commit `2a2fdf4`, run `c2f_20261127T120709_566644Z`, crop network started
from the passed pretraining check; same data as runs 1 and 2. Early stopping ended
it after epoch 20 (about 8 minutes per epoch); the selected checkpoint is epoch 12
(selection AUROC 0.603). No test volume was opened.

The notebook finished, but its last files (the summary, report, receipts and the
selected model's final evaluation) never reached Drive: section 18 released the
runtime before Drive had uploaded them. The values below come from `epoch_012.json`
and `best_validation_predictions.json`, saved at that epoch; the intervals were
computed afterwards from those predictions, resampling whole patients (100
validation patients) 1,000 times.

| Measure (validation, epoch 12) | Removal | Insertion |
|---|---|---|
| AUROC, the model as it runs (router's 16 crops) | 0.660 (0.595–0.717) | 0.547 (0.467–0.622) |
| AUROC with the edit's crop added (diagnostic) | 0.932 (0.891–0.964) | 0.872 (0.840–0.896) |
| The edit's crop alone, crop AUROC | 0.967 | 0.900 |
| Router recall@16 | 55% | 35% |
| AUROC on scans whose router crops reached the edit / missed it | 0.680 / 0.635 | 0.683 / 0.475 |
| Recall at 10% authentic FPR (exploratory threshold) | 27% | 23% |
| Fixed pairs ordered correctly, epoch 12 (start) | 100% (96.9%) | 91.7% (92.7%) |

* The crop network now carries the edit inside the full model: with its crop added the
  scan AUROC rose from run 2's 0.63 / 0.51 to 0.93 / 0.87, and joint training did not
  erode it (the fixed pairs stayed at 98–100% / 91–94% in every epoch). The deferred
  paired crop loss is not needed.
* The model as it runs barely moved (run 2: 0.626 / 0.506; the intervals overlap). Two
  things lose the evidence: the router reached the edit in only 55% of removal and 35%
  of insertion scans (its recall has stayed at 31–39% in every run), and even when it
  did, the scan scored about 0.68 rather than 0.87–0.93 with a crop centred on the edit.
* Tamper AUROC 0.571; per generator cycle 0.598, diffusion 0.577, pix2pix 0.521;
  removal-vs-insertion accuracy 53% (chance); edit-mask Dice ≈ 0.

## Scan check

`src/rsvt/experiments/m3d_scan_check.py` (`RUN = "scan_check"`, the notebook default
from 30 Nov) trains nothing. It asks whether the crop network can choose the crops
the scan classifier reads. It loads the selected model of the newest training run
(`SCAN_MODEL = "auto"`; a run folder names another) and first checks that it gives
the validation scores saved with that checkpoint again (largest difference in tamper
probability ≤ 0.001); otherwise it stops. Then, for every validation scan:

- it cuts crops of the model's own shape on a lattice over the scan, half a crop apart
  along each axis, and keeps those whose footprint on the scan's own coarse view passes
  the router's body test (no label is used);
- it scores each with the crop network. Each real series is scanned once; a manipulated
  scan scores again only the crops that overlap the box around its changed voxels,
  because the crop network reads nothing outside its crop (residual and GroupNorm are
  computed per crop);
- it ranks the crops by score and keeps the top K distinct places (no two overlapping);
- the trained fusion reads the top 16 (and 32) places in place of the router's crops,
  with the same coarse context and weights.

It reports, per operation: how often those places reach the edit (a changed voxel in
the crop, as router recall counts it) and hold it (the share the training crop label
needs), next to router recall, for K = 8, 16, 32 and 64; the rank of the first crop
that holds the edit; AUROC with patient-level intervals for the router's crops, the
top 16 and 32 places, the largest crop score alone and the router's crops plus the
edit's crop; and multiply-accumulates and seconds per scan. Its conclusion rules
describe the result and are not pre-registered:

- the top 16 places raise the mean of removal and insertion AUROC by 0.10 or more:
  crop-network selection becomes the model's crop selection and the scan classifier is
  retrained on it (run 4);
- they reach the edit at least 15 points more often than the router for both
  operations but the AUROC gains less: retrain the scan classifier on crop-chosen crops
  before judging the selection;
- otherwise the crop network's highest scores fall on unedited tissue: train it with
  hard negatives from scanned scans first.

The same validation scans chose run 3's checkpoint, so the check compares ways of
choosing crops; it is not a detection result. Scanning the whole scan is not sparse:
its cost per scan is reported next to the model's, for the comparison with dense
baselines.

### Result (30 November 2026)

L4 GPU, commit `6d54eef`, run `c2f_20261130T090742_510047Z`, run 3's epoch 12: 24
minutes including the copy of the 103 validation series. The loaded model gave its
saved validation scores exactly (largest difference 0.0). Median 2,276 candidate crops
per scan. No test volume was opened.

| Measure (validation; 95% intervals resample patients) | Removal | Insertion |
|---|---|---|
| Chosen crops reach the edit: router's 16 / crop network's top 16 / top 64 | 55% / 87% / 100% | 35% / 75% / 97% |
| Top 16 places hold the edit (the training label's share) | 80% | 67% |
| The edit is the single highest-scoring crop | 34% | 36% |
| Rank of the first crop that holds the edit, median | 6 | 6 |
| AUROC, router's crops (run 3 as it runs) | 0.66 (0.60–0.72) | 0.55 (0.46–0.62) |
| AUROC, run 3's model reading the top 16 places | 0.56 (0.48–0.64) | 0.67 (0.62–0.72) |
| AUROC, largest crop score alone | 0.59 (0.51–0.66) | 0.72 (0.67–0.76) |
| AUROC, router's crops plus the edit's crop (diagnostic) | 0.93 | 0.87 |

* The crop network finds the edits: it ranks the edit near the top of about 2,250 crops.
  But every authentic scan holds crops it scores as near certain (median top logit 3.8,
  probability about 0.98; 90th percentile 7.7). Even on scans where the edit is the top
  crop, its score beats the top crops of authentic scans with AUROC only 0.67 for
  removal and 0.86 for insertion. Pix2pix edits are rarely the top crop (4% of removals,
  10% of insertions); diffusion insertions most often (64%).
* The 0.93 / 0.87 with the edit's crop added compared the edit with one crop of each
  authentic scan; a detector must beat the most suspicious of about 2,250.
* The check's saved conclusion ("retrain the scan classifier on crop-chosen crops") was
  wrong: its rule looked only at whether the chosen crops reached the edit. The largest
  crop score needs no fusion, so a retrained scan classifier cannot be expected to get
  far beyond 0.59 / 0.72. The rule now sends such a result to hard negatives first.
* Cost: about 7.7 TMAC per scan, 106 times the model's 64 GMAC, and 2.9 s per scan on
  the L4. If whole-scan crop scoring becomes the method, the claim of lower compute than
  dense baselines does not hold without a cheaper first pass.

## Hard-negative check

`src/rsvt/experiments/m3d_hard_negative_check.py` (`RUN = "hard_negative_check"`, the
notebook default from the evening of 30 Nov) fine-tunes only the crop network of a
trained run's selected model (`SCAN_MODEL`); the router, fusion and heads are untouched
and nothing is trained on validation scans.

- Mining: each training patient's unedited (authentic) scan is scanned as in the scan
  check, and its 16 highest-scoring distinct places become hard negatives. Every crop of
  an unedited scan is a true negative.
- Training: the pretraining check's edited site crops from training patients (label 1,
  384 per operation) and their unedited twins (label 0), plus hard negatives (label 0,
  shifted by up to an eighth of the crop and flipped). Loss weights: edited 1/2, unedited
  twins 1/4, hard negatives 1/4, so the edits keep half the weight. Two rounds of mining
  and 1,500 steps each (learning rate 3e-4, warmup then cosine); negatives accumulate
  and the second round mines with the updated network.
- Validation, before and after: every validation scan is scanned (largest crop score
  AUROC per operation with patient-level intervals, top places holding the edit, the
  edit's rank); the pretraining check's fixed validation pairs are scored, so a network
  that buys specificity by losing the edits shows it; and the top 8 places of each
  authentic scan are described: on a real-nodule site (where removals were made), on a
  healthy site (where insertions were made), partly outside the scan, on the first or
  last slices, each next to its rate among all candidate crops.
- The fine-tuned weights are saved with a receipt. Run 3's scan classifier is not
  retrained, so its score on the top places is reported for reference only.

Conclusion rules (exploratory): the fixed pairs fall by more than 10 points for an
operation → the negatives cost the edits, weight them less; the largest crop score
reaches AUROC 0.80 for both operations → run 4 trains the scan classifier on the crop
network's top places, starting from these weights; it rises by 0.05 or more → more
rounds and a look at the remaining false alarms; otherwise → look at what the false
alarms are before more training.

### Result (30 November 2026)

L4 GPU, commit `26eed71`, run `c2f_20261130T104011_300487Z`, 32 minutes. 768 edited
site crops from 169 training patients, 3,200 hard negatives per round from 200
unedited training scans, two rounds of 1,500 steps. The "before" scan reproduced the
scan check exactly.

| Measure (validation; 95% intervals resample patients) | Removal | Insertion |
|---|---|---|
| Largest crop score, AUROC, before → after | 0.59 → 0.74 (0.67–0.81) | 0.72 → 0.73 (0.69–0.77) |
| Run 3's scan classifier reading the top 16 places (not retrained) | 0.56 → 0.73 (0.65–0.80) | 0.67 → 0.74 (0.70–0.79) |
| Top 16 places hold the edit | 80% → 94% | 67% → 82% |
| The edit is the single highest-scoring crop | 34% → 57% | 36% → 50% |
| Median rank of the first crop holding the edit | 6 → 1 | 6 → 1.5 |
| Fixed validation pairs ordered correctly | 100% → 98% | 92% → 99% |

* The negatives did not cost the edits: the fixed pairs held or improved for every
  generator but diffusion removal (100% → 94%). The median top-crop logit of an
  authentic scan fell from 3.8 to 2.1 (probability about 0.89).
* Largest crop score AUROC after, by generator (removal / insertion): cycle 0.76 / 0.78
  (from 0.58 / 0.68), diffusion 0.80 / 0.82 (0.65 / 0.84), pix2pix 0.61 / 0.56 (0.53 /
  0.64). Pix2pix insertion got worse: the negatives pushed subtle pix2pix edits down
  with the normal tissue they resemble. On scans where the edit is the top crop the
  AUROC is 0.84 (removal) and 0.86 (insertion).
* Where authentic false alarms sit: almost never partly outside the scan (0.4% of top
  places against 15% of all crops) and less often on the end slices than chance (8%
  against 14%). After training they sit more often than chance on listed real-nodule
  sites (1.5% against 0.3%) and healthy insertion sites (4.4% against 1.2%), but about
  94% sit on neither, so what they are is not known.
* The rule chose "more rounds". Run 4 was chosen instead (30 Nov), because more of the
  same negatives would likely push pix2pix further down and because the model reading
  the new top places already beat run 3 as it ran (0.66 / 0.55) for both operations.

## Run 4: training on the crop network's places

`src/rsvt/experiments/m3d_place_training.py` (`RUN = "place_training"`, the notebook
default from the night of 30 Nov):

- The crop network of the newest hard-negative check of the trained run
  (`CROP_WEIGHTS = "auto"`) replaces the run's crop network, after its checksum,
  receipt and contract are checked, and is frozen.
- Every training and validation scan is scanned once as in the scan check; the top 16
  distinct places of each scan, with their crop-network tokens, scores and positions,
  are cached and saved (`places_cache.pt`). A later run with the same weights, dataset,
  volumes and settings reuses a saved cache after checking it; an altered cache is
  rebuilt.
- The coarse branch, the transformer and the heads train on the cached places from run
  3's weights, with its objective (class-balanced volume loss, removal loss, tail risk
  and generator variance from epoch 4), schedule, logical batches, early stopping and
  checkpoint rule. The crop, mask and router terms are off: the crop network is frozen
  and the router no longer chooses crops. No flips, because the places come from
  unflipped scans. Because the crops are not encoded again, an epoch costs a coarse
  view and the transformer per scan.
- The validation scans are scored before training (this reproduces the hard-negative
  check's "top 16 places" row) and after every epoch. The selected epoch is reported
  with patient-level intervals, per generator and at 10% authentic FPR, next to the
  start and to run 3 as it ran.

Conclusion rules (exploratory): both operations at AUROC 0.80 or more → train the dense
baselines on the same patients and compare accuracy and compute before the test set is
opened; otherwise, a generator below 0.65 → the crop network for that generator is the
next step, not the fusion.

### Result (30 November 2026)

L4 GPU, commit `ecd2bb8`, run `c2f_20261130T130007_758462Z`, 66 minutes: the place cache
of all 3,796 training and validation scans took 11½ minutes, 30 epochs about 42. Before
training the model gave the hard-negative check's top-16 scores exactly (0.728 / 0.741).
The two large files (`best.pt`, 14.5 MB; `places_cache.pt`, 35 MB) exceed the Drive
connector's 10 MB download limit, so they were checked by size against both receipts;
every other file was checked by SHA-256.

| Measure (validation; 95% intervals resample patients) | Removal | Insertion |
|---|---|---|
| Run 3 as it ran (router's 16 crops) | 0.66 (0.60–0.72) | 0.55 (0.47–0.62) |
| Run 4 before training (same places) | 0.73 (0.65–0.80) | 0.74 (0.70–0.79) |
| Run 4 selected (epoch 30 of 30) | 0.76 (0.70–0.82) | 0.74 (0.70–0.79) |
| Recall at 10% authentic FPR, run 3 → run 4 | 27% → 42% | 23% → 46% |
| AUROC by generator, run 4: cycle / diffusion / pix2pix | 0.76 / 0.83 / 0.68 | 0.80 / 0.83 / 0.58 |

* Insertion improved beyond run 3's interval; removal improved with overlapping
  intervals. Removal vs insertion is now told apart in 75% of edited scans (run 3: 53%).
  The top 16 places reach the edit in 99% of removal and 88% of insertion scans.
* Training changed little: the training volume loss fell from 0.64 to 0.46, while
  validation rose only from 0.73 to 0.76 (removal) and stayed at 0.74 (insertion), close
  to the largest crop score alone (0.74 / 0.73). The limit is the crop network's
  evidence, above all for pix2pix insertions (350 of the 1,160 insertion scans).
* The rule pointed to pix2pix; the dense baselines were run first (user decision, 30
  Nov), because whether 0.76 / 0.74 is good depends on them.
* Correction (1 Dec): this result was first written as 0.77 for removal. Every saved
  file gives 0.7650, which rounds to 0.76.

## Dense baselines

`src/rsvt/experiments/m3d_baselines.py` (`RUN = "baselines"`, the notebook default from
the late evening of 30 Nov) trains dense models that read the whole scan at once,
resampled to a cube by exact area averaging after the same HU window:

| Name | Model | Input |
|---|---|---|
| `resnet3d_96` | 3D ResNet-50 (bottlenecks 3/4/6/3, GroupNorm, base width 16) | the 96³ view the coarse branch reads |
| `vit3d_96` | 3D ViT, 8³ patches (1,728 tokens), 4 layers of width 128 | the same 96³ view |
| `resnet3d_192` | the same ResNet | a 192³ view, about twice as fine |

The 192³ view of each real series is built once; an edited scan adds the area-averaged
difference of its box over the box's footprint, as the 96³ view does. All three use run
3's patients, logical batches, learning rate, warmup and cosine schedule, early stopping
and checkpoint rule, with the standard loss (class-balanced BCE for edited vs authentic
plus BCE for removal vs insertion, no tail-risk term) and left-right flips. Each model is
saved when it finishes, and the comparison takes every finished baseline in project
Drive trained on the same configuration, so after a disconnect only the missing names
need `BASELINES`. Compute is counted as multiply-accumulates per scan (convolution and
linear hooks; transformer layers analytically). One table shows run 3, run 4 and each
baseline with intervals, compute and AUROC by generator; for run 4 the compute is the
scan check's median for scoring the whole scan. The conclusion says, per operation,
whether run 4 is ahead of, level with (intervals overlap) or behind the best baseline.

Since 1 Dec the table also holds the crop network alone (the largest crop score of the
hard-negative crop network over the whole scan, no transformer), run 3's intervals and
compute, and run 4's compute as the scan plus the whole scan classifier (an upper
bound). Below it, run 4's paired difference against every other row: each bootstrap
draw resamples whole validation patients once for both models
(`m3d_scan_check.paired_auroc_difference`). When the paired difference is known it
decides "ahead / level / behind" (its 95% interval above, around or below zero).
`BASELINES = []` (the default since 1 Dec) trains nothing and needs no GPU.

### Result (30 November 2026)

L4 GPU, commit `cc8838e`, run `c2f_20261130T154034_907587Z`, 1 h 51 min (training 30,
32 and 28 minutes). Every file matched the run's receipt (the three `best.pt` files, over
the connector's 10 MB limit, by size).

| Model (validation; 95% intervals resample patients) | Removal | Insertion | Compute per scan |
|---|---|---|---|
| Run 4 (crop network's 16 places, trained) | 0.76 (0.70–0.82) | 0.74 (0.70–0.79) | ≈ 7.8 TMAC (2.9 s on an L4) |
| Crop network alone (largest crop score) | 0.74 (0.67–0.81) | 0.73 (0.69–0.77) | 7.7 TMAC |
| Run 3 as it ran (router's 16 crops) | 0.66 (0.59–0.72) | 0.55 (0.46–0.62) | 64 GMAC |
| `resnet3d_192` (best epoch 4 of 12) | 0.63 (0.56–0.70) | 0.58 (0.52–0.64) | 12 GMAC |
| `vit3d_96` (best epoch 6 of 14) | 0.61 (0.54–0.67) | 0.59 (0.51–0.65) | 4.5 GMAC |
| `resnet3d_96` (best epoch 5 of 13) | 0.60 (0.54–0.66) | 0.57 (0.48–0.65) | 1.5 GMAC |

Run 4's paired difference on the same 100 validation patients (2,000 draws, seed 13):

| Run 4 minus | Removal | Insertion |
|---|---|---|
| `resnet3d_192` | +0.13 (+0.03 to +0.23) | +0.16 (+0.08 to +0.24) |
| `vit3d_96` | +0.16 (+0.07 to +0.24) | +0.15 (+0.07 to +0.24) |
| `resnet3d_96` | +0.16 (+0.08 to +0.24) | +0.17 (+0.08 to +0.28) |
| Run 3 as it ran | +0.11 (+0.02 to +0.18) | +0.19 (+0.10 to +0.30) |
| Crop network alone | +0.02 (−0.00 to +0.04) | +0.01 (−0.00 to +0.03) |

* Run 4 is ahead of every dense baseline for both operations. Its lead comes from the
  crop network scanning the whole scan at native resolution: over the crop network
  alone, the transformer and scan classifier add about 0.02, not clearly above zero.
* By generator, run 4 leads on cycle (removal 0.76 vs at most 0.58) and diffusion
  (0.83 vs at most 0.69) but not on pix2pix (removal 0.68 vs 0.73 for `resnet3d_192`;
  insertion 0.58 vs 0.62 for `vit3d_96`).
* The baselines hardly learned: the training objective fell only from about 1.04 to
  0.98–1.01 (0.91 for `resnet3d_96`, whose validation fell as it did) and the best
  epochs were 4–6. They had the same budget and checkpoint rule as the model.
* Compute: run 4 costs about 640 times `resnet3d_192`. Even run 3's model, reading only
  16 crops, costs five times as much; a dense ResNet of this width on the full-resolution
  scan would cost roughly 100–150 GMAC (cost grows with the voxel count). So reading
  native-resolution crops everywhere is not cheaper than these dense models, and the
  claim of lower compute is dropped (amendment of 1 Dec 2026).
* Validation reuse: run 4's design was shaped by several looks at these scans, each
  baseline by one, so the lead is optimistic. The frozen test plan decides the claim.

## Test run (scored once, 3 December 2026)

`rsvt.experiments.m3d_test_run`, `RUN = "test"` in the notebook (the default since
1 Dec), carries out the frozen test plan of 1 Dec (protocol decisions). It adds only
checks and details the plan left open, listed under "Test run implementation" there.

1. **Test data, on a CPU runtime.** Every publisher test patient (150), the three
   generators, both operations and their LIDC-IDRI series go into a store of their own
   (`datasets/m3dsynth_test_store` in project Drive), acquired by the same code under
   the training store's box rule: series from TCIA, one more pass over the three
   author archives (about 474 GB streamed), every edited slice compared with its real
   slice, boxes and masks checked, checksums read back. Ineligible samples are counted
   by reason and not replaced. Nothing is scored on a CPU.
2. **Run once.** If test scores exist in any run (`c2f_*/test/test_scores.json`),
   nothing is scored again; later sessions show the saved report. A run that stops
   before scores are written may be repeated unchanged; every attempt is recorded with
   its code commit, and the report lists them.
3. **Frozen files.** Every weight file must match the plan's SHA-256; the validation
   predictions that fix the thresholds must match their runs' receipts of 30 Nov (run
   3's, which has no receipt, the checksum read from Drive on 1 Dec). Run 4 must hold
   the frozen crop network tensor for tensor; run 4 and the baselines must come from
   run 3's configuration. The test store must hold every test patient and nothing
   else, and share no patient with the training store.
4. **Reproduction before the test.** Every model scores the validation scans of 10
   validation patients again; the largest difference from its saved validation scores
   is recorded and reported. Since 3 December it no longer stops the run (the first
   attempt stopped when run 3, validated on an L4, differed by 0.00106 on another GPU;
   no test scan was opened).
5. **Scoring, by the validation code paths.** Run 4: the crop network scans each test
   scan (48 mm crops half a crop apart, the body test on the scan's own coarse view)
   and the scan classifier reads its top 16 distinct places. The crop network alone:
   the largest crop logit of the same scan. The dense baselines: their whole-scan views
   and one forward pass. Run 3 (reference): its router's 16 crops. The scores are
   written and read back before anything is computed from them.
6. **Report, from the saved scores alone.** AUROC per model and operation with 95%
   intervals that resample test patients; the primary comparison (removal, run 4 minus
   `resnet3d_192`), the key secondary ones (run 4 minus the crop network alone, removal
   then insertion) and the secondary one (insertion, run 4 minus `vit3d_96`) as paired
   bootstraps (2,000 draws, seed 13) with the plan's wording; AUROC by generator; recall
   at the thresholds that flagged 5% and 10% of each model's validation authentic scans,
   with the observed test false-positive rate; multiply-accumulates per scan (median)
   and wall time per scan for the whole pipeline (median of 20 authentic test scans
   after a warm-up scan).

It took about 9½ hours to acquire and verify the test store (on 2 Dec) and about 50
minutes to score it on an A100 (on 3 Dec).

**Result** (`c2f_20261203T114711_601767Z`; full tables in the protocol decisions).
On 150 test patients (2,161 scans), run 4 detected removal with AUROC 0.88 (0.84–0.91)
against 0.55 (0.49–0.59) for `resnet3d_192`, a paired difference of +0.33 (+0.27 to
+0.40): higher (primary endpoint). For insertion, 0.83 (0.80–0.86) against 0.55
(0.49–0.61) for `vit3d_96`, +0.28 (+0.22 to +0.35): higher. Over the crop network
alone the scan classifier adds +0.01 (+0.00 to +0.02) for each operation: higher, but
small. At the thresholds that flagged 5% of validation authentic scans, run 4 flagged
4.6% of test authentic scans and caught 57% of removals and 48% of insertions. It
costs about 9.8 TMAC and 2.05 s per scan on an A100 (`resnet3d_192`: 12 GMAC, 0.15 s).

**After the test (post hoc).** Run 4's test AUROCs are higher than on validation (0.76
/ 0.74). About a third of that gap comes from slice thickness: 43% of the publisher's
validation series have 3 mm slices against 16% of its test series, and run 4 is much
better on thin slices (test removal 0.93 at 1.5 mm or less, 0.67 at 3 mm). The data
code and the scan reading were the same for both. Details in the protocol decisions.

## Running it

Open `notebooks/01_RSVT_TRAINING.ipynb` in Colab from GitHub and use Run all.
`RUN = "authors_comparison"` (the default since 16 Dec) scores the M3Dsynth authors'
test images once with the frozen crop network, in section 12, on a GPU (post hoc; plan in
the protocol decisions); once scored, later runs show the result.
   The comparison also scores matched authentic windows and reports localization, low-FPR performance,
   padding, paired differences and patient-balanced estimates. After a disconnect, keep
   `RUN = "authors_comparison"` and Run all again in one runtime. The notebook restores verified
   Drive checkpoints at the original commit. See [the analysis plan](protocol_decisions.md).

`RUN = "test"` (the default from 1 to 16 Dec) runs the frozen test in section 12: on a CPU
runtime it builds and verifies the test store, on a GPU it scores the test set once, and
once scores exist it only shows them. Otherwise, on a
GPU, `RUN` chooses what the run does: `"baselines"` (the default from the late evening
of 30 Nov to 1 Dec) trains the dense baselines that `BASELINES` lists and compares them with runs 3
and 4 and the crop network alone, in section 12 (with `BASELINES = []`, the default since
1 Dec, it trains nothing and also runs on a CPU runtime); `"place_training"` (run 4) trains the rest of the model on the
cached places of the crop network that `CROP_WEIGHTS` names, in section 12; `"hard_negative_check"` and `"scan_check"`
run those checks in section 12 on the model `SCAN_MODEL` names; `"train"` trains the
full model in section 13, its crop network starting from the latest passed pretraining
check (`FINE_INIT = "auto"`; `""` starts from random weights); `"pretrain_check"` and
`"crop_check"` run the earlier checks in section 12.
With `RUN = "train"`, section 3 continues the latest unfinished training
run when there is one (`RESUME_SESSION = "auto"`), checking out the commit that
run started with; otherwise it clones the public repository at `CODE_REF`. Section
4 fetches the M3Dsynth metadata tables at a pinned commit of the authors'
repository and checks their SHA-256. Without the audited UID map, which stays out
of the repository, each LIDC series is found on TCIA by patient and series number;
on a sample of 30 series this gave the audited UID every time.

Section 7 downloads only what the saved store is missing for the current
selection, after checking free space in Google Drive and on the runtime disk;
otherwise it reads the store back against its checksums. With `RECHECK_DATASET =
False` (the default since 27 Nov) it skips that full read-back, about an hour on an
L4, when an earlier run already read the same store (same folder and manifest
checksum) back without failures; the run's `dataset_verification.json` names that
run. Every real series, coarse view and edit box is still compared with its
manifest checksum when a run first loads it. A run copies the series and edit boxes
it needs from Drive to the runtime disk with eight threads (since 30 Nov; one at a
time, run 3 spent about 70 minutes on it). Section 9 runs the data
checks once per store (saved beside it) and holds training back if most samples
failed archive verification or whole-scan statistics separate the classes.
Sections 12 and 13 run only on a GPU; on a CPU runtime they stop with a message, so
the cheap first run prepares and checks the data and a later GPU run does the rest
(`RUN = "test"` builds its test store on either runtime and scores only on a GPU).
Section 16 shows where the test set stands: test store acquired or not, scored once or
not, and how many test scans the session scored.
Section 17 reads every saved file back through the Drive mount, which serves the
runtime's local copies while Drive uploads them in the background. Section 18 therefore
waits for every pending upload (`google.colab.drive.flush_and_unmount`) before it
releases the Colab runtime (`google.colab.runtime.unassign`); run 3's last files were
lost on 27 Nov because the runtime was released first. If an earlier cell fails, the
runtime is kept.

## Limits

* Exploratory engineering pilot: hyperparameters are starting values, operating
  thresholds come from the same validation authentic volumes. The test set was scored
  once, on 3 Dec 2026; every analysis after it is post hoc and descriptive.
* Thick slices: run 4 is weakest on 3 mm slices (test removal AUROC 0.67), which are
  rare in the training partition (7% of series).
* CT-GAN also derives from LIDC-IDRI and its source identities are unresolved, so
  CT-GAN is not an independent external test until identities are reconciled.
* The real-series conversion is a re-implementation; archive verification marks
  any mismatching sample ineligible rather than assuming equality.
* The crop checks place a crop on the edit. The router's 16 crops reached the edit
  for 37% of manipulated validation scans in the first run, 31% in the second and 39%
  in the third. In run 3 the crop network carried the edit (AUROC 0.93 / 0.87 with the
  edit's crop added) while the model as it runs scored 0.66 / 0.55, so crop selection,
  not the crop stage, now limits the model.
* Author masks do not cover the removal edits, so localization labels use the changed
  voxels. Why the removal edits are a voxel cube (as many slices as pixels) is not
  documented by the authors; `label_check.json` reports how much of each mask changed.
