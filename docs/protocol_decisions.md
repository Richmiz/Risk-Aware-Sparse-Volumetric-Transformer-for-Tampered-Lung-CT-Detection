# Keputusan Protokol RSVT

Diperbarui: **13 November 2026**. Status keputusan mengikuti bukti saat ini.

| Keputusan | Status | Ketetapan atau pekerjaan tersisa |
|---|---|---|
| Runtime utama | Ditetapkan pengguna | Google Colab melalui VS Code; pengguna menjalankan notebook sendiri |
| Lokasi dataset | Ditetapkan pengguna | Colab atau Google Drive; tidak ada unduhan dataset lokal selanjutnya |
| Persistensi artefak | Ditetapkan pengguna 12 November | Semua hasil run, receipt, laporan, notebook, dan paket kode disimpan otomatis di Google Drive proyek dan dibaca ulang untuk verifikasi. Tidak meminta transfer manual sebagai langkah wajib; menggantikan pilihan lokal sebelumnya |
| Transfer kode | Terverifikasi | ZIP kode pada folder Drive Research/LUNG-CT-SCAN berhasil dijalankan pada Colab |
| Sumber CT-GAN | Dipilih | UCI ID 520, mempertahankan dokumentasi dan tabel label penulis |
| Sumber M3Dsynth | Dipilih | Repository dan arsip resmi penulis; metadata tersedia, citra belum tersedia |
| Sumber anatomi | Dipilih | LIDC-IDRI; perlu audit sumber bersama M3Dsynth |
| Label volume | Label penerbit diverifikasi; kesiapan penuh PENDING | Audit 11 November: target 100/100 cocok dengan definisi scan dan distribusi README; 6 duplikat hanya TB-zero, 148 titik nonnol. Verifikasi piksel, identitas dan koordinat belum ditutup; manifest F03 tetap draft |
| Koordinat nol CT-GAN | PENDING | Dikeluarkan dari target point terverifikasi sampai maknanya diperiksa |
| Duplikasi baris label | PENDING | Dipertahankan sebagai bukti; tetapkan kebijakan deduplikasi unit analisis |
| Canonical patient/source IDs | PENDING | Rekonsiliasi lintas dataset; pasangan exp1/exp2 untuk scan 6031 dan 7507 perlu berada dalam grup sumber yang sama |
| Pemilihan subset M3Dsynth | PENDING | Tetapkan sampel dan storage remote yang mendukung protokol serta generator holdout |
| Partisi final | PENDING | Draft 72/14/14 terverifikasi pada bukti sumber yang diketahui; finalisasi tetap memerlukan identitas canonical dan validasi target |
| Skor endpoint FB dan FPR | PENDING | Tetapkan skor, FPR, serta threshold rule menggunakan source validation |
| Geometri dan ukuran token | Pilot disiapkan | F02 memakai LPS, preset 1 mm dan window -1000/400 untuk QA; parameter final, token, dan agregasi volume tetap PENDING |
| Verifikasi pilot F02 | Run diverifikasi | Geometri 100/100 dan pilot 4/4 berhasil; pemeriksaan header/rescale lanjutan tercatat pada F02b |
| QA intensitas F02b | Run diverifikasi | 100 seri memenuhi kondisi HU CT Image Module; 300 slice/1.228.800 sampel cocok dengan pydicom, bukan bukti kalibrasi fisik |
| Resume F02b | Run diverifikasi | 74 cache lolos SHA/header, 26 volume baru selesai; 100/100 file-set hash cocok dengan F01; nol penolakan/penundaan |
| Pemulihan sumber F02b | Run diverifikasi | Arsip CT-GAN 6,40 GB tersimpan di Drive; ekstraksi dilakukan pada Colab dan kesesuaian sumber diperiksa pada manifest akhir |
| Penutupan QA F02 | PENDING | Cakupan teknis 100/100 selesai; semantik anotasi, dampak preprocessing, dan rekonsiliasi sumber tetap terbuka; training_ready=false |
| Draft engineering F03 | Run diverifikasi | Target 70/15/15 menghasilkan 72/14/14, seed 13, 98 grup; nol konflik bukti sumber, semua kelas terwakili; bukan partisi penelitian final |
| Target kandidat F03 | Pilot eksplisit | Unanimous location label per scan; mapping TB=0/TM=1/FB=2/FM=3; label_verified dan classification_eligible tetap false |
| Kontrak loader F03 | Run diverifikasi | DataLoader PyTorch 2.14.1+cpu, float32 B/C/Z/Y/X, dua volume train lolos; validitas/padding terpisah, augmentasi nonaktif |
| Ukuran holdout F03 | Keterbatasan dicatat | Validation/test masing-masing 4 autentik kandidat dan 5 FB/5 FM; satu FP memberi perubahan FPR empiris 25 poin persentase |
| LOGO CT-GAN F03 | Tidak berlaku | Satu generator manipulasi; utility LOGO diuji sintetis, eksekusi multi-generator menunggu citra dan rekonsiliasi sumber |
| Training engineering F04 | Pilot, diagnosis, full direview | Pilot 3 epoch dan kontrol diagnosis 8/4 dilanjutkan full 72/14 pada CPU; early stop CNN/ViT epoch 17/7, 306/126 update; flag QA F03 tetap dan test tidak dibuka |
| Representasi F04 | Pilot eksplisit | Full-FOV 64³ pada pilot / 96³ full draft; preservasi jejak manipulasi kecil belum diverifikasi |
| Baseline F04 | Pilot direview | CNN/ViT masing-masing accuracy 25% pada 4 validation; macro-F1 0,100/0,125. CNN AUROC 1,0 hanya dari 2 autentik/2 manipulasi; tidak menjadi konfirmasi performa |
| Diagnosis pembelajaran F04 | Kontrol fitting lolos | Run f04_20261110T060853_936069Z: train accuracy epoch 40 kedua model 100%; kriteria >=95% dan CE <=0,2 pertama lolos CNN epoch 13, ViT epoch 18. Best-validation checkpoint epoch 13 memberi accuracy CNN/ViT 25%/75% pada empat kasus; recall klasifikasi FB keduanya 0/1. Fitting bukan bukti generalisasi; diagnosis tanpa dropout/weight decay/early stopping tidak mengisolasi penyebab pilot lama |
| Training full F04 | Eksekusi direview; kualitas terbuka | Run f04_20261110T103203_692532Z: best epoch CNN/ViT 12/2, accuracy keduanya 35,7% (5/14), macro-F1 0,1389/0,1316 dan AUROC 0,525/0,550; prediksi FB 13/14 dan 14/14. Recall klasifikasi FB 100% disertai FPR argmax tampering 100%; pada threshold nol FP validation recall tampering FB hanya 0/5 dan 1/5. Diagnosa bias kelas/optimisasi/representasi diperlukan. Partisi tetap, REQUIRE_GPU_FOR_FULL=False, QA tetap draft |
| Kontrol arsitektur full F04 | Direview; ViT lolos/CNN parsial | Run f04_20261111T023415_243484Z: ViT lolos epoch 16–17, train 100%/CE 0,08342; CNN sampai 30 epoch, 87,5%/CE 0,47013, kasus exp1:2244 TM→TB. Input numerik lolos, sampled module gradients finite; clipping 221/240 CNN dan 125/136 ViT. Validation best CNN/ViT 25%/75% dari empat kasus, tetap eksploratori |
| Kelanjutan F05 | Engineering diperbolehkan | Implementasi komponen RSVT dengan fixture sintetis dapat dimulai berdasarkan kontrak F03/F04. F04 tidak ditutup; optimisasi CNN, QA, baseline/protokol untuk perbandingan, dan endpoint penelitian tetap terbuka. Test dipertahankan |
| Fondasi F05 | Dense/sintetis lolos Colab CPU | Run f05_20261111T082858_565780Z: 139 tes OK, semua checks integrasi lolos; source/config cocok. Coarse wajib patch 32 dan kandidat 8/16/32, dim 64, Transformer 2 layer/4 head, posisi LPS relatif FOV, empat logit kelas. Encoder acak; konfigurasi prototipe belum dipilih dari source validation. F06 sintetis dapat dimulai |
| Lokalisasi F05 | Gate eksplisit | Peta piecewise constant per fine patch; Dice/Focal hanya voxel mask biner terverifikasi. Points/boxes ditolak dan tidak dikonversi ke segmentasi; anotasi proyek belum menjadi mask eligible |
| Biaya F05 | Struktur dense dicatat | 96³ menghasilkan 27 coarse + 1.971 kandidat + CLS, sequence 1.999. Slot attention dan padded stem grids dicatat; saving=0, bukan FLOPs/latency. Sparse routing/profiling tetap F06 |
| Routing F06 | Implementasi engineering sintetis | Sigmoid log-gate attention untuk training dense; hard stable top-k dan gather saat inference. Seluruh coarse valid wajib; cap termasuk CLS. Relaksasi soft bukan estimator tak-bias untuk hard top-k; CE→router diuji tanpa budget penalty |
| B3 F06 | Sintetis; medis terbuka | Classification/routing-only, tanpa localization/CVaR/generator loss. Enam fresh process memakai bobot awal/fixture identik; kontrol dense dan all-valid memisahkan packing invalid dari seleksi adaptif |
| Budget F06 | Trial caps dan kalibrasi eksploratori | Cap 64/128/256, floor coarse+CLS; target 0,5/0,75/1,0×dense p95. Target tanpa profil feasible dilaporkan. Ini bukan jaminan constraint latency; budget final menunggu source validation dan profiling Colab |
| Profiling F06 | CPU lokal direkam | FP32, batch1 64³, 2 warmup/10 sampel; p50 dense 238,301 ms, cap64 224,006 ms. Kandidat/stem dominan; target 0,5/0,75×dense p95 infeasible. FLOPs Conv/Linear/attention merupakan estimasi dengan daftar operator yang dikecualikan; CUDA belum diuji |
| Review F06 Colab | Engineering diterima | Run f06_20261111T090630_527193Z pada CPU: 156 tes OK, semua checks dan 17 verifikasi review lolos. P50 dense/cap128 501,822/429,920 ms; p95 dense 1.332,522 ms memberi target kalibrasi yang sensitif terhadap variasi tail. Budget final belum dikunci |
| CVaR F07 | Prototipe sintetis | Fractional empirical upper tail per FB/FM; alpha confidence0,9, bobot2/1 merupakan engineering defaults. N=2/kelas memberi max-only/low-support; kelas hilang nol dengan denominator bobot tetap. Source-validation selection masih PENDING |
| Generator-risk F07 | Gate terverifikasi | Population variance mean CE generator di dalam FB/FM, >=2 verified training groups dengan allowlist. Valid/test ID tidak menjadi input model. Fixture dua grup prosedural saja; proyek CT-GAN satu generator belum eligible |
| Budget/stages F07 | Engineering diuji | Projected dual pada max expected-token surrogate; training tetap dense, hard inference cap64. B4 3 step dense, B5 4 step baseline/warmup/risk; freeze dan gradien risiko ke router diuji. Konvergensi proxy belum dibuktikan; tidak menjadi klaim biaya total atau perbandingan performa |
| Review F07 Colab | Engineering diterima | Run100301: 179 tes/13 checks/16 verifikasi review lolos; history/inference identik dengan run095111 pada CPU torch2.14.1. Alpha0,9 dan N2 per kelas tetap max-only/low-support; actual multi-generator dan QA belum selesai |
| Katalog F08 | Deklarasi dan adapter sintetis | B0/B1/B3/B4/B5 tersedia; B2 cascade serta E1-E7 paired executors belum tersedia. B4 katalog memakai CVaR tanpa generator variance, B5 menambah routing/generator variance; prototipe F07 dipertahankan |
| Snapshot F08 | Engineering draft saja | Config/catalog/source/runtime/F03 metadata/fixture fingerprints mengikat plan. Final protocol lock tidak dibuat dan dispatcher medis/final test tidak tersedia |
| Seleksi/kalibrasi F08 | Demo interface | Minimum unweighted source-validation CE dan strict score pFB+pFM, target demo0,05. Empirical FPR pada empat authentic volume bukan population guarantee; target FPR penelitian tetap PENDING |
| Resume F08 | Completed-job boundary | Completed artifacts diverifikasi checksum lalu skip; partial job diulang dari seed pada attempt baru. Lock lokal satu runtime, satu VM aktif per Drive run; bukan distributed lock |
| Evaluator F09 | Engineering saja | Membaca prediksi sintetis F08 dan checksum checkpoint sebagai byte; tidak mendeserialisasi checkpoint lama dengan source baru; final test tidak tersedia |
| Metrik F09 | Keputusan demo tetap | Brier sum empat kelas, NLL epsilon1e-12, ECE10 bin, strict frozen threshold; missing-class macro/worst-group undefined menjadi null; tidak menetapkan protokol medis |
| LOGO/lokalisasi F09 | Fixture kontrak | Dua rotasi probabilitas buatan, tidak ada model LOGO dilatih. Titik verified dalam LPS mm/radius demo5mm; Dice/IoU hanya verified voxel masks pada grid/cakupan penuh. Tidak ada point/box-to-mask |
| Efisiensi F09 | Profil terlatih belum tersedia | Bukti random-weight routing F06 tidak digunakan sebagai profil trained B0/B1/B3/B4/B5; matched hardware/input/checkpoint/timing scope masih diperlukan |
| E3/E4/E5 F10 | Synthetic paired controls | FULL versus CVaR removal, generator variance removal dan trained caps64/128/256; input/initial weights sama per seed. E1/E2/E6/E7 tetap terbuka, bukan catalog F08 execution |
| Bootstrap F10 | Deskriptif conditional | Whole-source paired draws1000, seed113, percentile95%; frozen thresholds; setiap undefined replicate membuat CI endpoint null. Tidak ada p-value/multiplicity adjustment/claim konfirmatori |
| Profil F10 | Trained synthetic checkpoints | Fresh workers, batch1/32 cubed, warmup2/samples10/stages3, hardware/input/policy signature sama per seed. CPU RSS mencakup imports/load/fixture; CUDA peaks reset setelah warmup; FLOP exclusions tetap eksplisit |
| Seed/noninferiority F10 | Keputusan penelitian belum selesai | Seed13/37 juga mengubah fixture, tidak dipool menjadi pasien independen atau E7 optimizer-seed-only. Margin tetap PENDING dan noninferiority tidak dinilai |
| Pemilihan checkpoint F04 | Eksplisit | best.pt tetap minimum unweighted source-validation CE; kontrol fitting dilaporkan pada last.pt secara terpisah. Bobot kelas dari selected train saja; threshold max-authentic strict > bersifat eksploratori |
| CVaR dan loss generator | PENDING | Alpha, bobot kelas, estimator batch, dan formulasi penalty dipilih dari source validation |
| Budget dan profiling | PENDING | Ukur hardware runtime aktual dan biaya seluruh komponen |
| Statistik dan lokalisasi | PENDING | Margin noninferiority, radius lokasi, dan unit bootstrap dikunci sebelum final testing |
| Audit data/label lanjutan | ZIP lengkap diverifikasi dan disimpan ke Drive | Run audit_20261111T144921_416065Z: 109 anggota ZIP, 100 laporan kasus, serta 22.753 path/ukuran cocok. Shared slice 6031/7507 dihitung ulang 56/272, tetap satu split. ZIP Drive dibaca ulang dan SHA cocok. UID publik 0/100, selisih README 484 slice dan koordinat tetap terbuka. Lihat reports/data_label_colab_review_20261112.md |

## Amendment 17 November 2026 — M3Dsynth training and coarse-to-fine RSVT

| Decision | Status | Rule |
|---|---|---|
| Training dataset | Set by user, 17 Nov | M3Dsynth is the training/validation dataset for RSVT. This lifts the earlier no-new-dataset-download constraint for M3Dsynth archives and their LIDC-IDRI source series only; downloads run in Colab and only when `PREPARE_DATA=True` |
| Partitions | Adopted explicitly | Publisher patient-disjoint sets (train 488 / validation 100 / test 150 patients). Patient caps select a seeded subset; every generator and site of a selected patient stays together |
| Test data | Reserved | Test patients are not acquired or opened by training, diagnostics or model selection |
| Supervision | Training only | Author voxel masks and manipulation centres supervise router, crop and mask heads during training. Inference uses router top-K crops only; masks are used in validation metrics (router recall, mask Dice), never for selection inputs |
| CT-GAN annotation points | Not used | The CT-GAN point review continues independently; its points are not used to train RSVT. The user stated no preference on point use (17 Nov) |
| Real-series conversion | Verified, not assumed | Re-implements the authors' conversion; any manipulated sample whose archive slices differ from the converted series outside the stored box is ineligible |
| CT-GAN as external test | Pending | CT-GAN derives from LIDC-IDRI with unresolved identities; it is not an independent test until reconciled with M3Dsynth/LIDC patients |
| Proposed model | Changed | Coarse-to-fine RSVT (`docs/rsvt_c2f_m3dsynth.md`). The 96³-token RSVT is kept as a negative control with router-budget initialization, inference gate bias and max+mean pooling enabled in `rsvt_real_ct.toml`; code defaults stay legacy for F05–F10 reproducibility |
| Endpoint objective | Changed | Factorized tampered / removal-vs-insertion heads; tail risk on authentic, FB and FM volume losses; generator-variance regularizer now eligible (three training generators) |
| Checkpoint selection | Set | Lowest validation balanced volume BCE among risk-stage epochs (hard top-K inference) |
| Operating points | Exploratory | Thresholds at 5%/10% FPR are set on the same validation authentic volumes; a frozen endpoint protocol remains PENDING |

## Amendment 24 November 2026 — pre-run review fixes

Made before any M3Dsynth image was downloaded or any model trained.

| Decision | Status | Rule |
|---|---|---|
| Volume-loss class weights | Corrected | Weights follow the logical-batch composition (4 authentic + 12 manipulated carry equal total weight). Dataset-level weights applied on top of the fixed batch composition had given the authentic class 78% of the volume loss |
| Router candidate cells | Corrected | Candidates come from the body-intensity test on the image only. True cells are still router-loss positives but are never added as candidates; validation previously added them from the mask |
| Checkpoint selection | Changed (supersedes 17 Nov) | Lowest validation volume BCE averaged over three equal groups (authentic, removal, insertion) among risk-stage epochs (hard top-K inference). The two-class balanced BCE is still reported |
| Resolution check | Changed | Manipulated crops at declared site centres vs authentic sites of the same appearance (removal vs TB, insertion vs TM); results per operation. Pairing with the same location compared nodule vs no nodule |

## Amendment 25 November 2026 — after the first acquisition

The first acquisition (24–25 Nov) accepted 160 of 3,594 manipulated samples and no model was trained.

| Decision | Status | Rule |
|---|---|---|
| Stored box | Changed | ±48 mm and at least 24 mm of in-plane pixels on every axis. "Cube taller than the old box" matched 448 of 453 removals that had changed voxels outside it; 26 of 26 receipts read fit the new box |
| Label slices past the scan depth | Changed | Content is counted during streaming. Empty: accepted and recorded. With mask voxels: ineligible. The first run did not record their content, so its samples are streamed again rather than relabelled |
| Whole-scan mismatches | Excluded, cause open | 98 samples (39 sites) differ from the LIDC series over more than 1 M voxels. All lie where the edit cube runs off the start of the scan; 172 other samples there do not mismatch |
| Earlier boxes and manifest | Preserved | New boxes go to `boxes_v2`; every earlier manifest is kept in `manifest_history` |

## Amendment 26 November 2026 — labels from the changed voxels

The second acquisition (25–26 Nov, CPU, no training) accepted 3,493 of 3,594 manipulated samples:
785 removals and 2,708 insertions. All 3,344 label slices past the scan depth were empty.

| Decision | Status | Rule |
|---|---|---|
| Where a volume was edited | Changed (supersedes 17 Nov) | Router targets, crop tamper labels and mask targets come from the changed voxels (manipulated ≠ real) instead of the author mask. 784 of 785 removals change voxels outside the author mask box: the mask is a ~33 mm cube, the changes span a cube with as many slices as pixels (median 126 mm deep, 3.9× the mask on 2.5 mm slices). 2,466 of 2,708 insertions stay inside their mask box. Each label's bounding box must equal the one measured while streaming |
| Router target cells | Changed | Every 12³ cell holding a changed voxel (formerly: cells overlapping the author mask box) |
| Crop tamper label | Changed | A crop is tampered when it holds at least a quarter of the changed voxels a crop of its shape can hold. Equal to the earlier 25% rule when the edit fits in a crop |
| Site crop and visible-nodule label | Unchanged | Centred on the author mask box, which lay within a voxel of the centre of the changed voxels; removal 0, insertion 1 |
| Label check | Added | Each training run saves `label_check.json`: share of the mask changed, share of the edit inside the mask, edit depth / mask depth and the share of slices changed within the edit, by operation and generator |

## Amendment 26 November 2026 (later) — first training run and the crop learning check

The first L4 training run (commit `a732b1f`) stopped after epoch 12. The volume tamper, removal and crop tamper
losses stayed at chance on the training volumes for all 600 optimizer steps, and the selected epoch 4 gives every
validation scan about the same score (tamper AUROC 0.427). Details in [rsvt_c2f_m3dsynth.md](rsvt_c2f_m3dsynth.md).

| Decision | Status | Rule |
|---|---|---|
| Next GPU run | Changed | `RUN = "crop_check"` (notebook default for now): train the fine crop network alone on paired crops that always contain the edit, and do not train the full model. `RUN = "train"` trains as before |
| Crop learning check design | Added | Manipulated crop vs the same crop of its real series (differ only in the changed voxels, checked per pair); removals and insertions balanced; arms fit (32 pairs), image and residual (up to 384 training pairs and 192 validation pairs from unseen patients); train/validation only |
| Auto-resume | Narrowed | Only `RUN = "train"` continues an unfinished training run; a crop-check run starts its own folder |
| Checkpoint selection | Open | The group-balanced validation BCE is 0.637 for the best constant prediction, so a constant model can be selected and early stopping can count from it. To be replaced before the next training run |

## Amendment 26 November 2026 (evening) — after the crop learning check

The crop learning check (L4, commit `2884b66`, 192 validation pairs from 64 unseen patients) found that a fresh
crop network learns the edit from the residual (crop AUROC removal 0.94, insertion 0.75) but not from the windowed
image (0.69 for both), which it fitted by memorising anatomy. Details in [rsvt_c2f_m3dsynth.md](rsvt_c2f_m3dsynth.md).

| Decision | Status | Rule |
|---|---|---|
| Crop network input | Changed | `fine_input = "residual"`: each crop minus its 3×3×3 local mean (the filter tested in the check) |
| Checkpoint selection | Changed (closes the open item above) | Highest mean of removal-vs-authentic and insertion-vs-authentic validation AUROC among risk-stage epochs; starts at chance (0.5) and needs a gain of `min_delta`, so a constant model is never selected; early stopping counts epochs without a new best. If no epoch beats chance, the last epoch is reported and labelled so. Checkpoint format `rsvt_c2f_state_v2` |
| Site-crop diagnostic | Added | Each validation scan is also scored with one extra crop at the author manipulation centre (manipulated) or one of its series' real TB/TM sites (authentic); reports scan AUROC with that crop and crop AUROC on it alone. Diagnostic only: never used for selection or training; router-only scores unchanged |
| Next GPU run | Changed | `RUN = "train"` is the notebook default again |

## Amendment 27 November 2026 — second training run and the crop pretraining check

The second L4 run (commit `4b585c8`, residual crops, AUROC selection) learned nothing. The volume tamper loss stayed
at chance on the training scans for all 25 epochs, the crop network matched a constant prediction, and adding the
edit's crop changed no validation scan score by more than 0.0007. Validation removal AUROC 0.626 (95% interval
0.554–0.692, resampling patients), insertion 0.506 (0.432–0.580). Details in [rsvt_c2f_m3dsynth.md](rsvt_c2f_m3dsynth.md).

| Decision | Status | Rule |
|---|---|---|
| Next GPU run | Changed | `RUN = "pretrain_check"` (notebook default): two short checks, no full training |
| Crop pretraining | Added | The crop check's recipe on the crops the full model cuts; weights saved with a checksum receipt; transfer into a fresh full model verified on the same validation crops and through the model's data path (tolerance 1e-3) |
| Scan-classifier swap test | Added | Crop network frozen; the rest trained for 300 logical batches without tail risk; each validation edit scored with one slot swapped between the edited crop and the same crop of the unedited scan (identical context, 16 crops, other edited cells excluded); paired change per operation with patient-level intervals. The unedited crop is a diagnostic reference only |
| Run 3 | Conditional | Only if both checks pass: change only the crop network's starting weights; keep the router and the checkpoint rule; track the same validation pairs and scan AUROC per operation every epoch |
| Checkpoint rule | Unchanged | A proposed 0.05 margin above chance was dropped: run 2's selected score (0.566) would have passed it, and `min_delta` also sets the improvement step between epochs. Whether a run is useful is judged separately, from effect sizes with patient-level intervals |
| Paired crop loss in joint training | Deferred | Tested only if the fixed validation pairs degrade during run 3 |
| Dataset read-back | Narrowed | `RECHECK_DATASET = False` (default, user request): section 7 skips the full read-back (58 min in run 2) when an earlier run read the same store back in full without failures; files are still checked against their manifest checksums when loaded, and the run records which full read-back it relied on |

## Amendment 27 November 2026 (evening) — pretraining check result and run 3

The crop pretraining check (run `c2f_20261127T100922_820082Z`, commit `8d1fca3`) passed both parts. On 192 pairs from
64 unseen patients the pretrained crop network scored the edited crop above its unedited twin for 96.9% of removals
and 92.7% of insertions; the transfer into a fresh full model was exact. After 300 steps with the crop network frozen,
the scan score rose with the edited crop for 86% of removals (95% interval 75–95%) and 83% of insertions (72–92%);
before that training it did not respond at all. Both checks give the edit's location, so routing is untested.

| Decision | Status | Rule |
|---|---|---|
| Next GPU run | Changed | Run 3: `RUN = "train"` (notebook default again) |
| Crop network start | Changed | The weights of the newest passed pretraining check (`FINE_INIT = "auto"`), named by checksum in the run's configuration, checked against their receipt and the model's crop settings, and required to reproduce the check's validation scores on its 192 pairs (within 0.01) before the first step. A resumed run keeps its own weights |
| Fixed validation pairs | Added | The check's 192 pairs scored every epoch (share ordered correctly per operation, crop AUROC); diagnostic only, never used for selection |
| Router, objective, schedule, learning rate, checkpoint rule | Unchanged | As in run 2 |
| Paired crop loss in joint training | Deferred | Unchanged: tested only if the fixed pairs degrade during run 3 |

## Amendment 30 November 2026 — run 3 result and the scan check

Run 3 (`c2f_20261127T120709_566644Z`, commit `2a2fdf4`) stopped after epoch 20 and selected epoch 12. On validation
the model as it runs scored AUROC 0.660 for removal (95% interval 0.595–0.717) and 0.547 for insertion (0.467–0.622);
with the edit's crop added, 0.932 and 0.872. The router's 16 crops reached the edit in 55% of removal and 35% of
insertion scans, and scans whose crops reached it still scored only about 0.68. The fixed pairs stayed at 98–100% /
91–94% in every epoch. The run's final summary, report and receipts were lost when section 18 released the runtime
before Drive had uploaded them; the values come from the epoch-12 files that were saved.

| Decision | Status | Rule |
|---|---|---|
| Paired crop loss in joint training | Dropped | The fixed pairs did not degrade in run 3 |
| Next GPU run | Changed | `RUN = "scan_check"` (notebook default): no training. The selected model of the newest training run (`SCAN_MODEL = "auto"`) must reproduce its saved validation scores (≤ 0.001), then its crop network scores crops on a half-crop lattice over each validation scan (body test on the scan's own coarse view) and the trained fusion reads the top 16 / 32 distinct places instead of the router's crops |
| What decides run 4 | Added (exploratory) | Top 16 places raise the mean of removal and insertion AUROC by ≥ 0.10: crop-network selection replaces the router and the scan classifier is retrained on it. They reach the edit ≥ 15 points more often than the router but gain less: retrain the scan classifier on them before judging. Otherwise: hard negatives for the crop network first |
| Releasing the runtime | Changed | Section 18 waits for `drive.flush_and_unmount()` before `runtime.unassign()`; section 17's read-back goes through the Drive mount's local copies and cannot see the upload |
| Local copy of the data | Changed | Series and box files are fetched from Drive with eight threads; every file is still checked against its checksum |
| Compute claim | Open | Whole-scan crop scoring is not sparse; the scan check reports its multiply-accumulates per scan next to the model's, for the comparison with dense baselines |

## Amendment 30 November 2026 (evening) — scan check result and hard negatives

The scan check (`c2f_20261130T090742_510047Z`, commit `6d54eef`) reproduced run 3's validation scores exactly. The crop
network's top 16 places reached the edit in 87% of removal and 75% of insertion scans (router 55% and 35%), and the
edit's median rank was 6 of about 2,250 crops. But every authentic scan held crops scored as near certain: the largest
crop score gave AUROC 0.59 (0.51–0.66) for removal and 0.72 (0.67–0.76) for insertion, and run 3's scan classifier
reading the top 16 places 0.56 and 0.67. The whole-scan scan cost 7.7 TMAC per scan, 106 times the model's.

| Decision | Status | Rule |
|---|---|---|
| Scan check conclusion | Corrected | Its saved conclusion ("retrain the scan classifier on crop-chosen crops") ignored the largest crop score. A largest-crop selection AUROC below 0.75 now leads to hard negatives first |
| Next GPU run | Changed | `RUN = "hard_negative_check"` (notebook default): only the crop network of the selected model is fine-tuned, on edited site crops and their unedited twins from training patients (weights 1/2, 1/4) and the top 16 places of each unedited training scan (weight 1/4), mined twice with the current network; validation is only scanned, before and after |
| What decides run 4 | Changed (exploratory) | Largest crop score AUROC ≥ 0.80 for both operations with the fixed validation pairs within 10 points of their start: run 4 trains the scan classifier on the crop network's top places from these weights. A rise of ≥ 0.05: more rounds first. Fixed pairs down by more than 10 points: lower the negative weight |
| Compute claim | Open | Unchanged; a cheaper first pass is needed if whole-scan crop scoring stays |

## Amendment 30 November 2026 (night) — hard-negative result and run 4

The hard-negative check (`c2f_20261130T104011_300487Z`, commit `26eed71`) raised the largest crop score's validation
AUROC from 0.59 to 0.74 (0.67–0.81) for removal and left insertion at 0.73 (0.69–0.77); run 3's scan classifier, not
retrained, reading the new top 16 places scored 0.73 and 0.74 (run 3 as it ran: 0.66 and 0.55). The fixed validation
pairs held (removal 98%, insertion 99%). Pix2pix stayed weak (0.61 / 0.56; insertion fell from 0.64).

| Decision | Status | Rule |
|---|---|---|
| Hard-negative rule ("more rounds") | Overridden (user decision) | Run 4 first: more of the same negatives would likely push pix2pix further down, and the model on the new places already beat run 3 for both operations |
| Next GPU run | Changed | Run 4, `RUN = "place_training"` (notebook default): the hard-negative crop network (`CROP_WEIGHTS = "auto"`, checked against its receipt and contract) frozen in run 3's model; top 16 distinct places of every training and validation scan cached once (reused only when weights, dataset, volumes and settings match and the file matches its receipt); coarse branch, transformer and heads trained from run 3's weights with run 3's objective, schedule, batches, early stopping and checkpoint rule; crop, mask and router terms off; no flips |
| What run 4 decides | Added (exploratory) | Both operations at AUROC ≥ 0.80: dense baselines on the same patients next, test set still closed. A generator below 0.65: the crop network for that generator next |
| Validation reuse | Noted | The validation scans have now guided several choices (checkpoint, checks, run 4's design); claims need the untouched test set |

## Amendment 30 November 2026 (late) — run 4 result and the dense baselines

Run 4 (`c2f_20261130T130007_758462Z`, commit `ecd2bb8`) reached validation AUROC 0.76 (0.70–0.82) for removal and 0.74
(0.70–0.79) for insertion at epoch 30 of 30 (run 3 as it ran: 0.66 / 0.55), from 0.73 / 0.74 before training. By
generator: cycle 0.76 / 0.80, diffusion 0.83 / 0.83, pix2pix 0.68 / 0.58.

| Decision | Status | Rule |
|---|---|---|
| Run 4's rule ("crop network for pix2pix next") | Deferred (user decision) | The dense baselines first: whether 0.76 / 0.74 is good depends on them |
| Next GPU run | Changed | `RUN = "baselines"` (notebook default): 3D ResNet-50 on the 96³ and 192³ whole-scan views and a 3D ViT on the 96³ view, on run 3's patients, batches, schedule, early stopping and checkpoint rule; class-balanced BCE plus removal BCE, no tail risk; left-right flips |
| Comparison | Added (exploratory) | One table of run 3, run 4 and every finished baseline trained on the same configuration, with patient-level intervals, compute per scan and AUROC by generator; per operation run 4 is called ahead, level (intervals overlap) or behind the best baseline |
| Large files | Noted | Files over the Drive connector's 10 MB download limit are checked by size against their receipts; the rest by SHA-256 |

## Amendment 1 December 2026 — dense baseline result and the frozen test plan

The dense baselines (`c2f_20261130T154034_907587Z`, commit `cc8838e`) reached validation AUROC 0.63 (0.56–0.70) for
removal and 0.58 (0.52–0.64) for insertion at best (`resnet3d_192`; `vit3d_96` 0.61 / 0.59, `resnet3d_96` 0.60 /
0.57), at 1.5–12 GMAC per scan. On the same 100 validation patients run 4 is ahead of `resnet3d_192` by +0.13 (95%
interval +0.03 to +0.23) for removal and +0.16 (+0.08 to +0.24) for insertion (paired patient bootstrap), and ahead
of the other two by similar margins. Over the crop network alone (its largest crop score) run 4 adds +0.02 (−0.00 to
+0.04) and +0.01 (−0.00 to +0.03). Run 4 costs about 7.8 TMAC per scan (2.9 s on an L4), about 640 times
`resnet3d_192`. Run 4 does not lead on pix2pix. Details in [rsvt_c2f_m3dsynth.md](rsvt_c2f_m3dsynth.md).

Correction: the amendment of 30 November (late) first gave run 4's removal AUROC as 0.77; every saved file gives
0.7650 (0.76). The rounding slip is corrected above, in the method description, the notebook and a docstring.

| Decision | Status | Rule |
|---|---|---|
| Research question | Changed (user decision, 1 Dec) | Does reading native-resolution crops chosen over the whole scan (run 4) detect nodule removal and insertion in chest CT more accurately than dense 3D CNN and ViT models reading the whole scan, and at what compute? Removal remains the endpoint of main interest |
| Compute claim | Dropped | Lower compute than the dense baselines is no longer claimed: run 3's model alone (16 crops) already costs five times `resnet3d_192`, and a scan without overlap would still cost about 1 TMAC. Compute is reported beside accuracy instead |
| More training before the test | None | No model, setting or threshold changes before the test run. A cheaper scan may still be explored on validation for an accuracy-against-cost curve, but only as a secondary, separately labelled analysis |
| Comparison report | Changed | `baselines.json` also holds the crop network alone, run 3's intervals and compute, and run 4's paired differences with every row; the paired difference decides "ahead / level / behind". `BASELINES = []` (notebook default) trains nothing |
| Test set | Frozen plan below | Written before any test patient was acquired or opened (`test_volumes_opened: 0` in every run so far) |

### Frozen test plan

Nothing in this plan changes once it is pushed. Anything changed after test scores exist is reported separately as
post hoc (see the note at the end of this file).

| Item | Rule |
|---|---|
| Test data | Every patient of the publisher's test partition (150), the three generators (CycleGAN, pix2pix, diffusion), both operations, and the LIDC-IDRI source series of those patients as authentic scans. Acquired and verified with the same rules as training and validation (archive comparison while streaming, box and mask checks, checksums), into a test store kept apart from the training store. Ineligible samples are counted by reason and not replaced. This needs another pass over the three author archives (about 474 GB streamed) |
| Run once | One test run scores every model below from the frozen files, after checking each file's SHA-256. If it fails before scores are written it may be repeated unchanged; once scores are written, no model, setting, threshold or scoring code changes |
| Run 4 (primary model) | `c2f_20261130T130007_758462Z/place_training/best.pt` (epoch 30), SHA-256 `b6c8cf720edc7d7d408ff753867945a0bee5838b9f76e85614d4a96c78f2ed91`, with the crop network `c2f_20261130T104011_300487Z/hard_negative_check/crop_network.pt`, SHA-256 `53ed0aa8ebb549bd0ed5918b73459468bc2e58f0f36694b4de1aec861235849d`. 48 mm crops on a half-crop lattice over the whole scan (stride fraction 0.5), the body test on the scan's own coarse view, top 16 distinct places, hard top-K. Score: tamper probability |
| Crop network alone | The same crop network and scan. Score: the largest crop logit |
| Dense baselines | `c2f_20261130T154034_907587Z/baselines/`: `resnet3d_192/best.pt` `3485d3d5f97f7a976d6bbed0fc92a60c33ff9aef1d53e9ca96f4e392fe0576ed`, `vit3d_96/best.pt` `7f49a461baeb2f310d3389bcc4f82599d752bb369b9073f43a2d170ad8e83129`, `resnet3d_96/best.pt` `babdb20c5910c3e7c443c2e96b1c43a1403f3eee755dab336163087193a0e506`. Whole-scan views built as in training. Score: tamper probability |
| Run 3 as it ran (reference) | `c2f_20261127T120709_566644Z`, epoch 12, weights SHA-256 `740aaf693baa7260d82238784c6bc9d17a2fb75ad88ad7ffc490e7e152fb7412`, the router's 16 crops. Reported, not tested |
| Primary endpoint | Removal AUROC against authentic test scans |
| Primary comparison | Run 4 minus `resnet3d_192` (the dense baseline with the highest validation removal AUROC, fixed now), removal AUROC. Paired bootstrap over test patients (each draw resamples patients once for both models), 2,000 draws, seed 13, percentile 95% interval (`m3d_scan_check.paired_auroc_difference`) |
| Key secondary comparison | Run 4 minus the crop network alone, removal then insertion: does the transformer add accuracy? |
| Secondary | Insertion AUROC, run 4 minus `vit3d_96` (the best dense baseline for insertion on validation); every model's AUROC with patient-level intervals; AUROC by generator; recall at the thresholds that flagged 5% and 10% of validation authentic scans, each fixed from that model's saved validation predictions, with the observed test false-positive rate |
| Wording | Interval above zero: "higher". Including zero: "no clear difference" (never "equivalent"). Below zero: "lower". No p-values and no multiplicity adjustment; only the primary and key secondary comparisons support claims, the rest is descriptive |
| Compute | For every model on the test scans: multiply-accumulates per scan (median; hooks plus analytic attention, as on validation) and wall time per scan on the test run's GPU (median, after warm-up) for the whole pipeline: run 4 = scan plus scan classifier, crop network alone = scan, dense = whole-scan view plus forward pass |
| Stated in advance | Pix2pix is run 4's weakest generator on validation and is not expected to improve. Validation results stay exploratory. CT-GAN stays out until its identities are reconciled |

### Test run implementation (1 December 2026, before any test patient was acquired)

`rsvt.experiments.m3d_test_run`, run with `RUN = "test"`. It changes no model, endpoint, comparison, threshold
rule or wording of the plan above. It adds checks and fixes details the plan left open:

| Item | Implementation |
|---|---|
| Test store | `datasets/m3dsynth_test_store` in project Drive, apart from the training store, built by the notebook's acquisition code with the same generators, seed and box rule; selection: no training or validation patient, every test patient. The run stops if the store holds any other patient, shares a patient with the training store, or used another box rule or other author tables |
| Run once | Scores go to `outputs/rsvt_training/c2f_*/test/test_scores.json`. If such a file exists in any run, nothing is scored again; later sessions show the saved report (and finish it from the saved scores if a session stopped after writing them). Every attempt writes `attempt.json` with its code commit; the report lists earlier attempts |
| Frozen files | Weights by the SHA-256 above, with their receipts' epochs. The files that fix the thresholds and link the runs by the SHA-256 in their runs' receipts of 30 Nov: `place_training.json` and run 4's validation predictions, `hard_negative_check_volumes.json`, each baseline's `result.json` and validation predictions; run 3's validation predictions, which have no receipt, by the checksum of the file read from Drive on 1 Dec (`74e9ca38…`). Run 4 must hold the frozen crop network tensor for tensor; run 4 and the baselines must come from run 3's configuration; the training store must be the one in run 3's run contract |
| Reproduction | Before any test scan is opened, every model scores the validation scans of 10 validation patients (chosen by a seeded hash) and the largest difference from its saved validation scores (probability, or logit for the crop network alone) is recorded and reported, with whether it is within 1e-3. Until 3 December a difference above 1e-3 stopped the run; see the change below |
| Scoring | The validation code paths: run 4 and the crop network alone from one scan of each test scan (an edited scan reuses its real series' crop scores outside the changed voxels, which gives the same scores), the dense models from their whole-scan views, run 3 with its router. A test scan without any candidate crop stops the run before scores are written, as run 4's place cache did |
| Thresholds | Each model's threshold for a target false-positive rate is the training code's operating-point rule (strict `>`, at most the target share of that model's validation authentic scans above it) |
| Wall time | Median of the first 20 authentic test scans (sorted by volume id) after one warm-up scan; each pipeline from the stored series: the whole-scan view built on the GPU, then the scan or forward pass and the scan classifier |
| Analysis | `test_report.json` is computed from `test_scores.json` alone, which holds every test score and each model's validation authentic scores |

### Change of 3 December 2026, after a test attempt that opened no test scan

The first attempt (`c2f_20261202T115825_413289Z`, commit `1c9f9e6`, NVIDIA RTX PRO 6000) acquired and verified the
test store (150 patients; 152 authentic and 2,030 edited scans; full read-back of 2,182 files passed), then stopped at
the reproduction check: run 3 differed from its saved validation scores by 0.00106 (limit 1e-3). Run 4 and the crop
network alone, validated on the same GPU type, differed by 0; the dense baselines, validated on an A100, by at most
8e-5. Run 3 was validated on an L4, where it had reproduced its scores exactly on 30 November, so the difference is
GPU arithmetic, not a code or file change. The attempt's record shows 0 test scans opened.

| Item | Decision |
|---|---|
| Reproduction check | Recorded and reported, no longer a stop (user decision): it was a precaution added on 1 December, not part of the frozen plan. Frozen files are still checked by SHA-256 and still stop the run |
| Everything else | Unchanged: models, endpoints, comparisons, threshold rule, wording |

## Test result (3 December 2026)

The test set was scored once, in `c2f_20261203T114711_601767Z` (commit `cca1789`, NVIDIA A100-SXM4-40GB), with the
frozen models on the publisher's 150 test patients: 2,161 scans (152 authentic, 671 removal, 1,338 insertion); 21
edited samples were ineligible under the training store's box rule (changed voxels outside the stored box) and were
not replaced. All 19 files of the run match its receipt, and the report's `scores_sha256` matches `test_scores.json`.
The earlier attempt (`c2f_20261202T115825_413289Z`) opened no test scan.

Plan comparisons (paired patient bootstrap, 2,000 draws, seed 13), as the report prints them:

| Comparison | Operation | Difference (95% interval) | Reading |
|---|---|---|---|
| Primary: run 4 minus `resnet3d_192` | Removal | +0.33 (+0.27 to +0.40) | Higher |
| Key secondary: run 4 minus the crop network alone | Removal | +0.01 (+0.00 to +0.02) | Higher |
| Key secondary: run 4 minus the crop network alone | Insertion | +0.01 (+0.00 to +0.02) | Higher |
| Secondary: run 4 minus `vit3d_96` | Insertion | +0.28 (+0.22 to +0.35) | Higher |

Per model (descriptive). AUROC with patient-level 95% intervals; by generator removal / insertion; recall of removal /
insertion at the thresholds that flagged 5% and 10% of each model's validation authentic scans, with the false-positive
rate those thresholds gave on the test authentic scans; median multiply-accumulates and seconds per scan on the A100:

| Model | Removal | Insertion | By generator | At 5% | At 10% | GMAC | Seconds |
|---|---|---|---|---|---|---|---|
| Run 4 | 0.88 (0.84–0.91) | 0.83 (0.80–0.86) | cycle 0.86/0.87, diffusion 0.93/0.93, pix2pix 0.79/0.71 | 4.6% FP; 57% / 48% | 9.9% FP; 66% / 59% | 9,764 | 2.05 |
| Crop network alone | 0.86 (0.82–0.90) | 0.82 (0.79–0.85) | cycle 0.86/0.85, diffusion 0.93/0.93, pix2pix 0.76/0.69 | 2.0% FP; 47% / 39% | 5.9% FP; 58% / 50% | 9,664 | 2.06 |
| `resnet3d_192` | 0.55 (0.49–0.59) | 0.53 (0.47–0.60) | cycle 0.53/0.53, diffusion 0.54/0.54, pix2pix 0.57/0.54 | 3.3% FP; 4% / 7% | 3.3% FP; 4% / 7% | 12.2 | 0.15 |
| `vit3d_96` | 0.58 (0.52–0.63) | 0.55 (0.49–0.61) | cycle 0.56/0.55, diffusion 0.57/0.55, pix2pix 0.61/0.55 | 2.6% FP; 6% / 5% | 3.3% FP; 6% / 6% | 4.5 | 0.12 |
| `resnet3d_96` | 0.57 (0.50–0.62) | 0.54 (0.48–0.59) | cycle 0.55/0.54, diffusion 0.56/0.54, pix2pix 0.60/0.54 | 5.3% FP; 11% / 10% | 7.2% FP; 13% / 12% | 1.5 | 0.13 |
| Run 3 (reference) | 0.60 (0.55–0.66) | 0.58 (0.52–0.63) | cycle 0.62/0.61, diffusion 0.59/0.59, pix2pix 0.59/0.53 | 5.9% FP; 18% / 11% | 9.2% FP; 20% / 19% | 96.5 | 0.15 |

Run 3 is not a faithful copy of run 3 as validated: on the A100 its validation scores differed from the saved ones by
up to 0.29 (its router's crop choice is sensitive to GPU arithmetic), against at most 9e-5 for run 4, 6e-4 (logit)
for the crop network alone and 3e-5 for the dense models. Its row is reported for completeness only.

Reading, within the plan's scope: run 4 detects nodule removal on the test patients more accurately than the 3D
ResNet-50 on the 192³ whole-scan view (primary endpoint), and insertion more accurately than the 3D ViT (secondary).
The scan classifier adds a small amount over the crop network alone (+0.01 for each operation, intervals just above
zero); most of the accuracy comes from the crop network's scan of native-resolution crops. Run 4 costs about 800 times
the multiply-accumulates of `resnet3d_192` and about 14 times its wall time on the A100.

## Analysis after the test (16 December 2026, post hoc, descriptive)

Test AUROCs of run 4 were higher than on validation (removal 0.88 against 0.76, insertion 0.83 against 0.74), for every
generator, while the dense models were lower (`resnet3d_192` 0.55 against 0.63 for removal). Checked from saved files
only; no model was run and no test scan was opened again:

| Question | Finding |
|---|---|
| Were the test scans prepared differently? | No. The store code last changed on 25 Nov (`74599e4`); the training store and the test store were both built with it, under the same box rule and author tables (checked by the test run). Before the test, run 4 gave its saved validation scores again within 9e-5, so it read scans as on validation |
| Where does the gap show? | On both sides: run 4 scored test authentic scans lower (median 0.36 against 0.45) and test edited scans higher (removal median 0.98 against 0.71). The upper tail of authentic scores was alike, so the validation thresholds kept their false-positive rate (4.6% and 9.9%) |
| Slice thickness | The publisher's partitions differ: 3 mm slices make up 7% of training series, 43% of validation series and 16% of test series; slices of 1.5 mm or less 47%, 29% and 58%. Run 4's AUROC (removal, insertion) by slice thickness, validation → test: 1.5 mm or less 0.90 → 0.93, 0.81 → 0.87; 2–2.5 mm 0.64 → 0.81, 0.68 → 0.79; 3 mm 0.72 → 0.67, 0.76 → 0.77 |
| Thickness-matched | Within-thickness validation AUROCs weighted to the test's mix give 0.80 for removal and 0.77 for insertion. The test is still higher by +0.075 (95% interval +0.006 to +0.148) and +0.066 (+0.011 to +0.116) (independent patient bootstraps of the two groups, 1,000 draws, seed 13): thickness explains about a third of the gap; the rest is just outside chance and unexplained |
| Generators | The M3Dsynth paper does not state which patients its generators were trained on, so whether test edits are easier cannot be checked; that would not explain the lower authentic scores |
| Dense models | Lower on test, consistent with each baseline's checkpoint having been chosen on validation |

Consequences: the plan's comparisons stand, since every model scored the same test scans, and run 4 leads
`resnet3d_192` in every thickness group (closest at 3 mm: removal 0.67 against 0.54). Absolute test AUROCs depend on the
slice-thickness mix and should be reported with the by-thickness rows; thick (3 mm) slices are a weakness of run 4.

## Planned: comparison with the M3Dsynth paper's detectors (written 16 December 2026, not run yet)

Post hoc, like the analysis above: it opens the test scans again, is run once, and does not change the test result.
Purpose: score our model on the test images that the M3Dsynth authors' release defines, with their measures, so that
the paper's detection table can be set beside our numbers. On whole scans no published detector is available to us.

What the authors' release fixes (`data/dataset.py` and `data/centers.csv` at the pinned commit):

* 2,827 test images, each cut from a scan around a centre given in `centers.csv`: 2,033 edited (cycle 794, diffusion
  673, pix2pix 566) and 794 authentic, cut from the 152 test real series (150 patients) at the same sites as the edits.
* Every centre lies in the middle of the slice in-plane (256, 256) and up to 16 slices above or below the edited site
  (median 8). Parts of an image beyond the scan are zero.
* The paper scores an image by the largest detector score over its slices. Its accuracy is the balanced accuracy at a
  fixed threshold of 0.5; Pd@1% is the share of edited images caught at the threshold that flags 1% of pristine images.

What it leaves open, and our choice:

| Open point | Choice |
|---|---|
| Image size | 64 slices of the full 512 × 512 slice. The full slice fits the in-plane centres of 256. 64 slices is the depth whose training shift in `dataset.py` (4 + (64 − 40) / 2 = 16 slices) equals the largest offset of the test centres; with it the edited site is always at least 16 slices from the image's ends |
| Pristine images for the Pd@1% threshold | The 794 authentic test images, the only pristine images the release defines for its test; labelled as set on test |
| Training | The paper trains and tests each detector on one generator; our crop network was trained once on all three. We compare with the paper's same-generator results, its most favourable ones |

Our model on an image: the frozen crop network (`c2f_20261130T104011_300487Z`) alone, on the image treated as the
whole scan: 48 mm crops half a crop apart, voxels beyond the image zero and invalid as at a scan's border, the body
test on the image's own coarse view, and the image score is the sigmoid of the largest crop logit. This is the
counterpart of the paper's rule (a local detector, then the maximum). Run 4's scan classifier is not used, because it
reads a coarse view of the whole scan; on whole scans it added +0.01.

Images: every one whose sample is in the test store; images of ineligible samples (box rule) or without a row in
`data.csv` are counted and left out.

Reported, per generator with both operations pooled (as in the paper's table) and per operation: accuracy at 0.5,
Pd@1% and AUROC, with 95% intervals that resample test patients (2,000 draws, seed 13). The same measures are given
for the crop network on the whole test scans, from the saved test scores, to show what knowing the place is worth.
The paper's numbers (TruFor, its best detector, same generator) are copied from its table as printed, after checking
the table's layout in the PDF.

The matched controls below increase inference time. Scores are written and read back before analysis.

### Comparison implementation (16 December 2026, before it was run)

`rsvt.experiments.m3d_authors_comparison`, `RUN = "authors_comparison"` in the notebook. Details the plan left open:

| Item | Choice |
|---|---|
| Run once | If comparison scores exist in any run (`c2f_*/authors_comparison/comparison_scores.json`), nothing is scored again; later sessions show the saved report |
| Inputs checked first | The saved test scores match their SHA-256; the test store is the one they were computed on (manifest checksum); `centers.csv` matches the authors' copy at the pinned commit; the crop network inside run 4 is the frozen one, as in the test |
| Cutting an image | The store's crop at the centre, starting at centre − size / 2, which for even sizes is the authors' `c − od // 2`; the edit box is pasted for edited images |
| Body test | On the image's own coarse view (exact area average to 96³, as every scan's coarse view). An image where no crop passes it has every crop scored, and is counted |
| Pd@1% threshold | The rule used for the test's operating points: the lowest observed authentic score with at most 1% of authentic images strictly above it |
| Intervals | 2,000 resamples of test patients, seed 13, percentile 95% intervals, for all three measures |
| Check of the scoring | In the tests, an image the size of the whole scan and centred on it gives the frozen test's crop-network score |
| The paper's numbers | Table 3 of arXiv 2309.07973v2, read from its HTML table, whose header puts the test generator above the training generator. TruFor trained and tested on the same generator, accuracy / Pd@1% (percent) as printed: pix2pix 95.0 / 100., CycleGAN 96.0 / 99.4, diffusion 94.9 / 99.6 |

### Additional descriptive analyses fixed before the comparison (16 December 2026)

All additions are post hoc with respect to the 3 December test. That test, its weights, thresholds,
scores and primary comparison stay frozen. No model selection uses these results. The comparison
uses the crop network alone. The 64-slice depth is our reconstruction choice. The published table
provides context only because training, image selection and threshold calibration differ.

1. Save the 16 highest logits and native crop starts per centered window, breaking ties by lattice
   order. For each edit, report whether the declared data.csv center is in the union of the top
   1, 5 and 16 visible crops, the fraction of the full author mask covered by each union, and the
   median distance from the top crop's geometric center to the declared center in mm. The chance
   hit probability is one minus C(N-H,k)/C(N,k), where H of N scored candidates contain the visible
   center and k is capped at N. This measures localization within the window, before any transformer
   or distinct-place suppression. It cannot establish full-scan localization.
2. For each eligible edit, score the authentic series at exactly the same coordinates and window size.
   Reuse identical windows. Report the median edited minus authentic logit and concordance (half credit
   for ties). These additional controls never enter the authors' window benchmark. Report localization
   and matched results overall, by generator, by operation and by their combination.
3. Report centered minus whole differences for each metric using the same 2,000 patient resamples
   (seed 13) for both settings and recalculating thresholds within each draw. All intervals are
   percentile 95% intervals. Omit one-class draws and record valid draw counts. Differences include
   control sampling and window construction effects, so they do not isolate search area.
4. Report detection at empirical test false-positive budgets of 1%, 5% and 10% with strict greater-than
   decisions, realized rates and false-positive counts. Include raw partial AUROC from 0 to 0.10
   (maximum 0.10), using linear interpolation including at the boundary. These thresholds are separate
   from the frozen validation operating points.
5. Repeat the paired benchmark on common eligible volume IDs. Within each class and subgroup, divide
   each patient's weight equally among their observations. Each sampled copy of a patient contributes
   one unit per represented class. Report weighted false-positive rates alongside raw counts.
6. Record each published window's out-of-scan voxel fraction, center inclusion and full author-mask
   containment for edits. Report performance separately with and without padding when both classes exist.
   Keep incomplete masks in the analysis. The mask is an annotation and can differ from changed voxels.
7. Check unique published IDs, exclusions, frozen case coverage, matched identity and finite logits.
   Save atomic, hashed chunks of 32 distinct windows on Drive. Resume only with matching commit, frozen
   files, data and settings. Reject corruption or duplicates. Final scores block all further inference.
   Only a partial uncommitted chunk may need repeating. Use a single runtime. The private score file
   holds coordinates, identifiers and per-window details. Keep it and the checkpoints off GitHub.

Kelanjutan QA 13 November: run `qa_20261113T005049_219029Z` telah direview dari
Drive. Semua 103 file metadata cocok checksum; 300 hash header sampel cocok F01;
123 preview tercatat (110 train/13 validation), 25 titik test dikecualikan.
Identitas publik masih 0/100 dan semua keputusan visual masih pending.
`training_ready=false`; lihat `reports/source_annotation_qa_colab_review_20261113.md`.

Perubahan sesudah final test dibuka harus dicatat terpisah dari protokol konfirmatori.
Tahap inventaris tidak menetapkan target model atau mengklaim independensi pasien
berdasarkan jumlah baris metadata saja.

## Post hoc whole-scan experiments (17 December 2026)

The 3 December scores, eligibility rules, partitions and model selection for the original test stay frozen. These analyses were designed after those results were known. They are exploratory. Each run verifies the original test scores and manifests, the selected models and the absence of patient overlap. All models use the same eligible whole scans. No test performance determines a setting, model, fallback or stopping rule. Report the results regardless of direction. Inference on the test volumes for the new analyses does not update the original test results.

### Final-stage repeats, simple aggregation and localization

- `RUN = "seed_repeats"`. Hold the earlier stages fixed. Start at the same stage 2 checkpoint and insert the same frozen hard-negative crop network. Repeat stage 4 with training seeds 21-25. Use the original optimizer, schedule, risk activation, patience and validation selection. Retain the last epoch as a labelled fallback if none passes the original improvement criterion. Compare all five against the frozen maximum crop logit. Show the original seed separately. This only measures variability in the last stage.
- Fit L2 logistic regression (C = 1, intercept, unweighted, LBFGS) to the 16 descending logits of greedily selected, non-overlapping crops. Repeat the lowest selected logit if fewer than 16 are available. Fit scaling and coefficients on training volumes only. Compare the logistic score with the maximum, the original complete model and the new repeats. No position, site, patient, generator, mask, operation or coarse-view information enters the regression.
- On each edited test scan count whether the annotated center lies in the first 1, 5 or 16 distinct crops, using half-open voxel bounds. At rank one the random reference is the fraction of body candidates containing the center. At ranks 5 and 16 use 128 random greedy selections per volume with the same exclusions and a deterministic per-volume seed. Unlike the earlier window analysis, the search covers the entire series. Crop ranking receives no location labels. The annotation is used only to evaluate the selected crops.
- Compare the unchanged original network and maximum logit to their saved values (absolute tolerance 0.001). Halt on a larger discrepancy. Cache recovery reuses only matching training and validation crops.

### Paired editing-trace and processing controls

- `RUN = "trace_controls"`. No training. Check both unchanged predictions against frozen scores as above. Use original validation thresholds for each frozen network throughout. Apply every transformation in memory. Do not write reconstructed scans.
- Retain only differences inside the published mask, then only differences outside. Repeat both with a linear transition over the two adjacent voxels on each side of the boundary. Compare to the unaltered source and full edit. For the outside-only analysis prioritize the subset with actual changes outside the mask, compared with the full edit on exactly those cases against the same authentic scans. The all-case result includes null interventions. The published mask is a region, not a nodule segmentation. Changes in scores measure sensitivity to location and possible seams, without proving a particular tissue mechanism.
- At each edited site, shift authentic intensities by half a voxel along x and back by linear interpolation within the box, retaining the result only inside the mask. Report these as sham alarms, including the difference from the corresponding original authentic alert rate. There is no generator pass or genuine nodule edit here.
- Independently resample to a 1 mm grid by trilinear interpolation, apply Gaussian smoothing (in-plane sigma 0.5 pixel), and apply irreversible JPEG 2000 to 16-bit slices (target compression ratio 10:1). Process both classes, each transformation separately. These are stress tests without clinical acceptability assumptions. Use the original validation cutoffs and report observed authentic alert rates and edited sensitivities. The processed authentic scan is shared across edits. Only planes or interpolation footprints affected by the edit need recomputing.

### Independent forensic comparator

- `RUN = "published_detector"`. Adapt [HexMIL](https://arxiv.org/abs/2608.05101) from the [authors' MIT-licensed model code](https://github.com/opontorno/hexmil/tree/87715f37b30b5be8dbc9ab881b652dc16ed00678). The layers are included under their MIT notice. Use the same 200 training, 100 validation and 150 test patients as RSVT, pooling training generators. This differs from the published single-generator transfer protocol.
- Use an ImageNet-initialized timm ResNet-50, single-channel 64 x 64 patches at stride 32, nonzero 1st/99th percentile normalization per volume, 512-dimensional slice features, gated patch and slice attention, and 32-slice blocks. Slice training samples the edit center plus up to four neighbors within five axial indices, or up to 15 random slices per authentic series. Use horizontal and vertical flips and select by validation slice AUROC. Freeze this encoder. Use one random block per training draw, covering the center for edited scans, unrestricted for authentic scans. Use all consecutive non-overlapping blocks for validation of the volume stage and for test inference. Pad the final block as in the released model. Use the maximum probability. No test coordinate selects a slice or block. Unchanged planes can share features only at identical normalization bounds.
- Adaptations include balanced draws with replacement, seed 42, batches of 4 slices and 16 volumes, binary cross-entropy, AdamW with learning rate 0.0001 and weight decay 0.00001, up to 100 epochs per stage with patience 15 and no test-time selection. Use bfloat16 for slice encoding on supported CUDA devices. Select the volume model by mean validation AUROC for the two operations. Report HexMIL minus RSVT and HexMIL minus the crop network.
- The default timing pilot trains a disposable copy for up to 200 slice batches. This is a partial estimate of training cost only. Complete training requires `HEXMIL_PILOT_ONLY = False`. If cost precludes training, document that outcome. Do not replace a completed test evaluation based on its score.

### Reporting and recovery

For each operation, report AUROC and paired differences, both volume-weighted and with equal weight per contributing patient within each class. Use 2,000 shared patient bootstrap draws (seed 13), percentile limits, and half credit for ties. For the mean of the five new final-stage gains, also resample the five seeds with replacement (seed 21), sharing the patient draw within each replicate. Report the range across seeds. Distinguish fixed operating points (5% and 10% targets, strict comparison to the ordered authentic validation scores) from descriptive test ROC sensitivities at budgets of 0, 3, 7 and 15 false alarms. Interpret intervals as exploratory without adjustment for multiple comparisons.

Each experiment has a separate plan bound to the checkout and verified inputs. After interruption use the same option and one runtime. Restore completed epochs, training feature caches where available and verified test series. Save scores before statistics. Completed runs read back scores and reports without fresh inference. The notebook archives its source and writes the summary and file receipt in the session directory. Private reports, weights, scores, caches and manifests stay outside Git.
