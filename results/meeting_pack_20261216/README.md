# Supervision meeting pack — 16 December 2026

Five items requested in the "For your next supervision meeting" section of Dr Asad's
research guide (December 2026), plus the data and scripts behind them.
All pages carry the same header: `Item k of 5 · 16 December 2026 · Yihan Zhang (20616645)`.

Print-ready combined file: **`00_meeting_pack_all_5_items.pdf`** (5 pages, A4; page 2 is landscape).

## The five items

| # | File | What it is | Headline answer |
|---|------|-----------|-----------------|
| 1 | `01_gap_statement.pdf` | One-page gap statement | Confidence is informative but not an error bar (Spearman −0.10, AUROC 0.75; 4.2% of conf ≥ 0.9 joint-frames deviate > 0.5 sw); the baseline drops to 0.799 (RF) / 0.517 (LSTM) macro-F1 on a 1 s whole-side dropout → Idea 1 has both preconditions. Asks for a decision on Idea 1 / Penn Action / Gate A. |
| 2 | `02_literature_comparison_matrix.pdf` | Landscape comparison matrix: problem, method, data, corruption, metrics, reported result, limitations (9 works + this project) | Gap box at the bottom: calibrated joint-level reliability from cues a frozen real-time 2D pipeline already produces. |
| 3 | `03_dataset_split.pdf` | Current dataset and split details | 300 self-recorded clips, 6 classes; 225/75 stratified split (seed 42); augmentation on the training fold only; 12-10 recording is evaluation-only; planned move to Penn Action with GT + official split. |
| 4 | `04_clean_vs_corrupted_macro_f1.pdf` | Clean vs corrupted macro-F1 plot + protocol | Frozen models, 75 test clips: whole-side 1 s dropout → RF 1.000→0.799, LSTM 0.977→0.517; noise σ=0.3 → RF 0.798 (standing recall collapses), LSTM 0.952; isolated outliers barely matter. |
| 5 | `05_joint_confidence_vs_error.pdf` | Joint confidence vs joint error (Gate A pilot) | 28,050 joint-frames, two error proxies; 81.5% of joint-frames have conf ≥ 0.9, yet 4.2% of them deviate > 0.5 sw from RTMPose-S (49% of all deviations); confidence–error curve is non-monotonic. |

## Suggested order in the meeting (≈10 min)

1. **Item 1** (30 s): state the gap and what you are asking for.
2. **Item 2**: show that the gap is not covered by recent work (BATL / STGAIN / Skeleton-Prompt / CRR / CCNet).
3. **Item 5**: the pilot evidence that high-confidence wrong joints exist (Gate A, first half).
4. **Item 4**: the frozen baseline degrades mainly under structured dropout (Gate A, second half).
5. **Item 3**: what data exists today, what it can and cannot support, and the proposed move to Penn Action.

Decisions to ask for: (i) Idea 1 as the primary direction before expanding the model;
(ii) Penn Action as primary dataset, with the 300 clips as real-time/complementary evidence;
(iii) confirm the week-4 Gate A criterion (if confidence alone separates erroneous joints well —
AUROC ≥ 0.9 with few high-confidence errors — the premise fails and we pivot to Idea 4/5).

## Numbers at a glance

Clean test fold (75 clips): RF 1.000 macro-F1, LSTM 0.977, RF+LSTM 0.989.

| condition (mean over regions / seeds) | RF | LSTM | RF+LSTM |
|---|---|---|---|
| dropout 2 frames (~0.2 s) | 0.999 | 0.955 | 0.982 |
| dropout 5 frames (~0.5 s) | 0.997 | 0.843 | 0.898 |
| dropout 10 frames (~1.0 s) | 0.943 | 0.746 | 0.800 |
| noise σ = 0.2 | 0.926 | 0.973 | 0.978 |
| noise σ = 0.3 | 0.798 | 0.952 | 0.953 |
| outliers p = 0.2 (per joint-frame) | 0.988 | 0.956 | 0.959 |

Pilot (item 5): n = 28,050 joint-frames; median confidence 0.985; P(e_cross > 0.5 sw) = 6.8%;
Spearman ρ = −0.10; AUROC 0.75 (τ=0.5), 0.69 (τ=0.25), 0.78 (τ=1.0); conf ≥ 0.9: 22,862
joint-frames (81.5%), 4.2% above τ, 49.4% of all deviations; e_kin: ρ = −0.08, AUROC 0.69,
1.3% above τ.

## Caveats (state these before they are asked)

- **No landmark ground truth** on the self-recorded clips: `e_cross` is disagreement with an
  independent estimator (RTMPose-S, COCO-17, different architecture/training data), not error
  against annotations; `e_kin` is a temporal linear-interpolation residual confounded by genuine
  acceleration. Absolute PCK / joint-error AUROC must be measured on Penn Action.
- **Corruptions are synthetic and applied in feature space** (24×36), with frozen models. They
  follow the guide's protocol (contiguous 0.2/0.5/1 s gaps per body region; body-scale-normalised
  noise; occasional large errors with confidence unchanged) but are not real occlusions.
- **Single subject, single room, single session** for the 300 clips; the test fold is clip-level,
  not subject-level, so 1.000/0.973 are optimistic for a new person. Stated in item 3 and the
  interim report.
- Threshold τ = 0.5 shoulder widths is the PCK_sw@0.5 convention from the backend benchmark;
  sensitivity at 0.25 / 1.0 is in `data/conf_error_summary.json`.
- Numbers in item 2 for other papers are as reported by their authors (no re-implementation).

## Reproduce

```bash
# from FYP_Confidence_Pose/
.venv/bin/python activity_demo/eval_corruption.py          # item 4: ~10 s
.venv/bin/python activity_demo/eval_conf_error.py          # item 5: extract ~8 min (cache), analyze instant
# figures / data are written into results/meeting_pack_20261216/{figures,data}
# rebuild PDFs (tectonic 0.17 in /tmp/tect on this machine):
cd results/meeting_pack_20261216/source
/tmp/tect/tectonic 01_gap_statement.tex   # ... 02 ... 03 ... 04 ... 05, then 00_meeting_pack.tex
```

## File map

```
00_meeting_pack_all_5_items.pdf    combined, print-ready
01_gap_statement.pdf               item 1
02_literature_comparison_matrix.pdf item 2 (landscape)
03_dataset_split.pdf               item 3
04_clean_vs_corrupted_macro_f1.pdf item 4
05_joint_confidence_vs_error.pdf   item 5
figures/
  fig4_clean_vs_corrupted_macro_f1.pdf/.png
  fig5_joint_confidence_vs_error.pdf/.png
data/
  dataset_facts.json               counts, split, augmentation numbers (item 3)
  split_seed42.csv                 per-clip split (train/test, 300 rows)
  corruption_eval.json             all runs incl. per-class recall (item 4)
  corruption_eval_table.csv        long table (family, condition, group, model, metrics)
  conf_error_joint_frames.csv      28,050 rows: clip, frame, joint, conf, e_cross, e_kin, sw
  conf_error_summary.json          bins, AUROCs, high-confidence errors, per-joint table
  conf_error_cache.npz             cached YOLO / RTMPose resampled keypoints (test fold)
source/                            LaTeX sources, generated pilot_numbers.tex, copies of the two scripts
```

Notes:
- `eval_conf_error.py` re-runs YOLO on the 300 raw clips **in the original sorted order with a
  shared tracker** and checks each of the 75 test clips against `pose_keypoints.csv`
  (max abs diff 5e-5; 0 mismatches on the other 225) — this matters because the BoT-SORT tracker
  state affects whether low-confidence frames are kept, so a per-clip reset does not reproduce the CSV.
- `pilot_numbers.tex` is generated from `data/conf_error_summary.json` by
  `source/make_pilot_numbers.py`; re-run it after changing the analysis, otherwise items 1 and 5
  can drift from the data.
