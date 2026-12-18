# Risk-Aware Sparse Volumetric Transformer for Tampered Lung CT Detection

This repository contains the code for a study of detecting nodule injection and nodule removal in 3D chest CT scans (medical deepfakes).

**Research question.** Does reading native-resolution crops chosen over the whole scan detect nodule removal and insertion in 3D chest CT more accurately than dense 3D CNN and ViT models reading the whole scan, and at what compute? Removal of nodules is the endpoint of main interest. (Changed on 1 December 2026: the earlier question also asked for lower compute, which the validation results ruled out.)

**Status.** The evaluation plan was frozen on 1 December 2026 and carried out once on 3 December 2026, on the publisher's 150 test patients ([protocol decisions](docs/protocol_decisions.md)). Run 4 detected nodule removal with AUROC 0.88 (0.84–0.91), against 0.55 (0.49–0.59) for the 3D ResNet-50 on the 192³ whole-scan view (paired difference +0.33, 95% interval +0.27 to +0.40), and insertion with 0.83 (0.80–0.86), against 0.55 (0.49–0.61) for the 3D ViT, at about 800 times the compute of the ResNet. Validation results and every analysis after the test are exploratory.

## Method

The proposed model is a coarse-to-fine RSVT (Risk-Aware Sparse Volumetric Transformer):

1. A 96³ view of the whole scan provides anatomical context.
2. A crop network scores overlapping crops over the whole scan on the native voxel grid, so small edits are not averaged away, and the 16 most suspicious distinct places are kept. It reads each crop minus its local mean, which removes anatomy and keeps the generator's texture. (The first design let a router on the 96³ view choose the crops; it found the edit too rarely and is kept as run 3 for comparison.)
3. A Transformer combines context tokens and crop tokens into two outputs: tampered versus authentic, and removal versus insertion.
4. Training adds a tail-risk (CVaR) term over authentic, removal, and insertion volumes and a penalty on the spread of per-generator losses.

Dense 3D ResNet and 3D ViT models serve as baselines. The earlier 96³-token RSVT is kept as a negative control. See [the model description](docs/rsvt_c2f_m3dsynth.md), [the design rationale](docs/rsvt_theory.md), and [the protocol decisions](docs/protocol_decisions.md).

## Repository structure

```
configs/          Dataset, model, training, evaluation, and ablation settings
data/             Dataset instructions (datasets are not distributed)
docs/             Method and protocol documentation
notebooks/        The notebook that prepares data and trains on Google Colab
requirements/     Pinned environments for data inventory and preprocessing
scripts/          Command-line tools for data acquisition, audits, and notebook builds
src/rsvt/         The experiment package
tests/            Unit tests on synthetic and procedural data
```

## Setup

Python 3.11 or newer is required.

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -e ".[inventory,preprocessing,annotation_review,training]" matplotlib pillow
```

On Linux or macOS, use `.venv/bin/python`. Training runs on Google Colab; the local environment is used for development and tests.

## Development

```bash
python -m unittest discover -s tests -p "test_*.py"
```

The tests use synthetic and procedural fixtures only. A few tests also check locally audited dataset metadata and are skipped when it is absent.

## Data

The study trains and validates on M3Dsynth, which edits LIDC-IDRI scans with three generators. CT-GAN is kept for comparison. Datasets are not included in this repository; see [`data/README.md`](data/README.md).

## Running the study

[Open `notebooks/01_RSVT_TRAINING.ipynb` in Colab](https://colab.research.google.com/github/Richmiz/Risk-Aware-Sparse-Volumetric-Transformer-for-Tampered-Lung-CT-Detection/blob/main/notebooks/01_RSVT_TRAINING.ipynb) and choose a single experiment in section 1. Keep `CODE_REF = "main"` and `RESUME_SESSION = "auto"`. Run all on a GPU, preferably an A100. Follow-ups require the original training and test stores and frozen runs. They do not acquire a fresh dataset.

| RUN | Work performed |
| --- | --- |
| `seed_repeats` (default) | Five repeats of stage 4, logistic aggregation and whole-scan center localization with chance references |
| `trace_controls` | Frozen-model spatial controls, sham alerts, smoothing, resampling and JPEG 2000 |
| `published_detector` | HexMIL adaptation. Run the timing pilot first, then set `HEXMIL_PILOT_ONLY = False` and run all for full training and evaluation |

Use one runtime at a time. After a disconnect reopen the notebook with the same option. It restores the original commit and verified work. Each session saves `followup_report.json`. The complete private checkpoints, scores and reports are in `outputs/rsvt_training/posthoc_v1/<RUN>/` in the project Drive folder. The [analysis plan](docs/protocol_decisions.md) distinguishes these post hoc results from the frozen test. The pilot does not score any test scans.

### Earlier run options

1. On a CPU runtime it checks free space, downloads and verifies the selected M3Dsynth samples and their LIDC-IDRI source series, runs the resolution and shortcut checks, and stops before training.
2. `RUN = "authors_comparison"` compares the model with the detectors of the M3Dsynth paper after the test (post hoc). On a GPU runtime the frozen crop network scores the authors' test images once (64 slices of the full slice around each edited or unedited site, as the authors' code cuts them) and reports balanced accuracy, the share of edited images caught at 1% false alarms and AUROC, beside the same measures on whole test scans. `RUN = "test"` is the frozen test run, scored once on 3 December 2026. On a CPU runtime it downloads the publisher's 150 test patients into a separate test store with the same code and checks (one more pass over the three author archives, about 474 GB streamed) and stops. On a GPU runtime it checks every frozen model file against its checksum, has each model score 10 validation patients again and records how closely it gives its saved scores, then scores every test scan once with run 4, the crop network alone, the dense baselines and run 3, saves the scores, and reports the plan's comparisons. Once test scores exist, later runs show them and never score again.
   The comparison also scores matched authentic windows and reports localization, low-FPR performance,
   padding, paired differences and patient-balanced estimates. After a disconnect, keep
   `RUN = "authors_comparison"` and Run all again in one runtime. The notebook restores verified
   Drive checkpoints at the original commit. See [the analysis plan](docs/protocol_decisions.md).

3. On a GPU runtime (an L4 is the best value), other values of `RUN` open the saved dataset, reuse the checks, and do what they say. `RUN = "baselines"` with `BASELINES = []` trains nothing: it compares the finished dense comparison models (a 3D ResNet-50 on 96³ and 192³ whole-scan views and a 3D ViT on the 96³ view, trained on the same patients and settings) with the model and with its crop network alone, including paired differences on the same patients; listing names in `BASELINES` trains those models first. `RUN = "place_training"` (run 4) takes the newest trained model (`SCAN_MODEL = "auto"`) with the crop network of its newest hard-negative check (`CROP_WEIGHTS = "auto"`), freezes that crop network, caches its 16 most suspicious places in every training and validation scan, and trains the rest of the model on them. `RUN = "hard_negative_check"` fine-tunes only the crop network on the crops it wrongly flags in unedited training scans, then scans every validation scan before and after. `RUN = "scan_check"` trains nothing: it lets the crop network score overlapping crops over every validation scan and compares the model reading the crop network's top places with the model reading its router's crops. `RUN = "train"` trains the model, with the crop network starting from the weights of the latest crop pretraining check that passed (`FINE_INIT = "auto"`). `RUN = "pretrain_check"` pretrains the crop network, checks that its scores survive loading into the full model, and tests whether a briefly trained scan classifier uses it; it does not train the full model. `RUN = "crop_check"` only checks whether the crop network can learn the edit from crops that contain it. The whole dataset is read back against its checksums (about an hour) only when no earlier run has done so for the same store, or with `RECHECK_DATASET = True`; every file a run opens is checked against its checksum when it is loaded.
4. After a disconnect, Run all again (with `RUN = "train"`) continues the unfinished training run with the code commit it started with.

When a run finishes and every saved file has been read back, the last cell waits for Google Drive to finish uploading and then releases the Colab runtime so it stops using compute units (`SHUTDOWN_WHEN_DONE`).

The notebook clones this repository at `CODE_REF` (default `main`) and saves the exact commit with each run. The M3Dsynth metadata tables are fetched from the authors' repository at a pinned commit and checked against recorded checksums.

Test patients from the publisher's partition are not downloaded or opened by data preparation, diagnostics, training, or model selection. Only `RUN = "test"` downloads them, into their own store, and scores them once with the frozen models; `RUN = "authors_comparison"` reads this store for the window comparison. Whole-scan follow-ups use this store under their own protocol.
