# -*- coding: utf-8 -*-
"""
build_A2_1_baseline.py —— A2.1：把现有"缺失/退化"评测整理成一张冻结 baseline 表。

只读两个既有结果文件，不重跑任何模型、不改任何结果：
  results/meeting_pack_20261216/data/corruption_eval.json       （特征空间退化，item 4）
  results/image_degradation_20261216/data/image_degradation_eval.json （图像级退化）

输出（默认 results/fyp_A2_20261217/）：
  A2_1_missing_robustness_baseline.md / .html   人读 baseline 表 + 协议 + 后续对比口径
  baseline_summary.json                          全部汇总数字
  baseline_tables_long.csv                       长表（suite/family/condition/group/model/...）

运行：
  .venv/bin/python activity_demo/build_A2_1_baseline.py
"""
import argparse
import csv
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CORR_JSON = os.path.join(ROOT, "results", "meeting_pack_20261216", "data",
                         "corruption_eval.json")
IMG_JSON = os.path.join(ROOT, "results", "image_degradation_20261216", "data",
                        "image_degradation_eval.json")
OUT_DIR = os.path.join(ROOT, "results", "fyp_A2_20261217")

MODELS = ["RF", "LSTM", "RF+LSTM"]
MODEL_LABEL = {"RF": "RF", "LSTM": "LSTM", "RF+LSTM": "ENS"}
GAP_SEC = {"2": "0.21 s", "5": "0.53 s", "10": "1.06 s"}


def mean_f1(entries, model):
    return round(float(np.mean([e[model]["macro_f1"] for e in entries])), 4)


def mean_acc(entries, model):
    return round(float(np.mean([e[model]["accuracy"] for e in entries])), 4)


def build_summary():
    corr = json.load(open(CORR_JSON))
    img = json.load(open(IMG_JSON))
    S = {"meta": {}, "clean": {}, "dropout": {}, "noise": {}, "outlier": {},
         "image": {}}

    S["meta"] = {
        "corruption_src": os.path.relpath(CORR_JSON, ROOT),
        "image_src": os.path.relpath(IMG_JSON, ROOT),
        "n_clips": corr["meta"]["n_clips"],
        "n_train": corr["meta"]["n_train"],
        "n_test": corr["meta"]["n_test"],
        "classes": corr["meta"]["classes"],
        "test_per_class": corr["meta"]["test_per_class"],
        "gap_frames": corr["meta"]["gap_frames"],
        "gap_seconds_note": corr["meta"]["gap_seconds_note"],
        "n_gap_positions": corr["meta"]["n_gap_positions"],
        "sigmas": corr["meta"]["sigmas"],
        "outlier_rates": corr["meta"]["outlier_rates"],
        "image_clean_note": img["meta"]["clean_paired_vs_original_csv"],
        "image_caveats": img["meta"]["caveats"],
        "image_conditions_desc": img["meta"]["conditions"],
    }

    # ---- clean ----
    S["clean"] = {
        "feature_space": {
            "accuracy": {m: round(corr["clean"][m]["accuracy"], 4) for m in MODELS},
            "macro_f1": {m: round(corr["clean"][m]["macro_f1"], 4) for m in MODELS},
        },
        "image_clean_paired": {
            "accuracy": {m: round(img["conditions"]["clean"]["models"][m]["accuracy"], 4)
                         for m in MODELS},
            "macro_f1": {m: round(img["conditions"]["clean"]["models"][m]["macro_f1"], 4)
                         for m in MODELS},
            "answer_rate": round(img["conditions"]["clean"]["answer_rate"], 4),
            "frame_coverage": round(img["conditions"]["clean"]["frame_coverage"], 4),
            "n_verdict": img["conditions"]["clean"]["n_verdict"],
        },
    }

    # ---- dropout: group x L, mean over 5 start positions ----
    groups = list(corr["dropout"].keys())
    Ls = ["2", "5", "10"]
    dp = {"groups": groups, "L": Ls, "cell": {}, "agg": {}}
    for g in groups:
        for L in Ls:
            runs = corr["dropout"][g][L]
            dp["cell"][f"{g}|{L}"] = {
                m: {"macro_f1": mean_f1(runs, m), "accuracy": mean_acc(runs, m),
                    "min_macro_f1": round(float(np.min(
                        [r[m]["macro_f1"] for r in runs])), 4)}
                for m in MODELS
            }
    for L in Ls:
        for m in MODELS:
            vals = [dp["cell"][f"{g}|{L}"][m]["macro_f1"] for g in groups]
            dp["agg"][f"{L}|{m}"] = {
                "mean": round(float(np.mean(vals)), 4),
                "min": round(float(np.min(vals)), 4),
                "worst_group": groups[int(np.argmin(vals))],
            }
    S["dropout"] = dp

    # ---- noise / outlier ----
    for fam, keys in (("noise", corr["meta"]["sigmas"]),
                      ("outlier", corr["meta"]["outlier_rates"])):
        rows = {}
        for k in keys:
            sk = str(k)
            runs = corr[fam][sk]
            rows[sk] = {m: {"macro_f1": mean_f1(runs, m),
                            "accuracy": mean_acc(runs, m)} for m in MODELS}
        S[fam] = rows

    # ---- image-level degradation ----
    for cond, e in img["conditions"].items():
        sh = e["shift_vs_clean"]
        S["image"][cond] = {
            "macro_f1": {m: round(e["models"][m]["macro_f1"], 4) for m in MODELS},
            "accuracy": {m: round(e["models"][m]["accuracy"], 4) for m in MODELS},
            "unanswered_as_error_macro_f1": {
                m: round(e["models"][m]["macro_f1_unanswered_as_error"], 4)
                for m in MODELS},
            "answer_rate": round(e["answer_rate"], 4),
            "frame_coverage": round(e["frame_coverage"], 4),
            "n_verdict": e["n_verdict"],
            "kp_conf_mean": round(e["kp_conf_mean"], 4),
            "shift_median_sw": round(sh.get("joint_frame_median_sw", 0.0), 4),
            "shift_p90_sw": round(sh.get("joint_frame_p90_sw", 0.0), 4),
            "frac_gt_0.5sw": round(sh.get("frac_joint_frames_gt_0.5sw", 0.0), 4),
            "high_conf_frac_gt_0.5sw": round(
                sh.get("high_conf_frac_gt_0.5sw", 0.0), 4),
        }
    return S, corr, img


# ----------------------------------------------------------------------------
# markdown / html helpers
# ----------------------------------------------------------------------------
def md_table(headers, rows):
    out = ["| " + " | ".join(headers) + " |",
           "|" + "|".join(["---"] * len(headers)) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def fmt3(x):
    return f"{x:.3f}"


def html_table(headers, rows, highlight=True):
    def cell_style(v):
        if not highlight:
            return ""
        try:
            f = float(v)
        except (TypeError, ValueError):
            return ""
        if f < 0.80:
            return ' class="bad"'
        if f < 0.90:
            return ' class="warn"'
        return ""

    h = ["<table><thead><tr>"]
    h += [f"<th>{c}</th>" for c in headers]
    h += ["</tr></thead><tbody>"]
    for r in rows:
        h.append("<tr>")
        for i, c in enumerate(r):
            if i == 0:
                h.append(f"<td class='rowh'>{c}</td>")
            else:
                h.append(f"<td{cell_style(c)}>{c}</td>")
        h.append("</tr>")
    h.append("</tbody></table>")
    return "".join(h)


def build_markdown(S):
    d = S["dropout"]
    L = ["# A2.1 — Missing-keypoint robustness baseline (frozen)",
         "",
         "**FYP Track A · Work package A2 · 2026-12-17**  ",
         "Sources: `results/meeting_pack_20261216/data/corruption_eval.json` "
         "(feature-space degradation) and "
         "`results/image_degradation_20261216/data/image_degradation_eval.json` "
         "(image-level degradation). No model was retrained; numbers are frozen "
         "from v8.11.",
         "",
         "## 0. Why this table exists",
         "",
         "Asad's steer for the FYP track: *add some method(s) good for action "
         "detection even if some pose points are missing*. Before adding anything, "
         "this page fixes the **baseline we must beat** on the held-out 75 clips, "
         "under two complementary views of missing keypoints:",
         "",
         "- **S1 feature-space structured dropout** — joints are set to zero "
         "(= invisible, identical to `features.compute_features` treating "
         "`conf < 0.25` as missing) for a contiguous gap; isolates the classifier.",
         "- **S2 image-level occlusion / degradation** — pixels are degraded "
         "before YOLO and the detector is re-run; includes detector miss / drift "
         "and lower confidence, not only zeroed features.",
         "",
         "## 1. Fixed protocol (unchanged for A2.2 / A2.3)",
         "",
         f"- Data: `activity_demo/data/sequences/activity_data.npz`, "
         f"{S['meta']['n_clips']} self-recorded clips, 24 frames x 36-d features, "
         f"6 classes; train/test = {S['meta']['n_train']}/{S['meta']['n_test']} "
         f"(stratified random, seed 42; same split as `train.py` / `train_lstm.py`).",
         f"- Test per class: " + ", ".join(
             f"{k} {v}" for k, v in S["meta"]["test_per_class"].items()) + ".",
         "- Models: frozen `rf_model.joblib`, `lstm_model.pt`; ensemble = mean of "
         "the two probability vectors (same as live `both`).",
         "- Metrics: accuracy, macro-F1 (6 classes, sklearn macro), per-class recall.",
         f"- Gap duration: 1 resampled frame ~ 0.106 s -> 2 / 5 / 10 frames = "
         f"{GAP_SEC['2']} / {GAP_SEC['5']} / {GAP_SEC['10']}.",
         f"- Randomness: {S['meta']['n_gap_positions']} fixed start positions per "
         "(clip, body part, gap length) for dropout; 5 fixed seeds for noise / "
         "outlier; paired across models.",
         "",
         "## 2. Clean baselines (the ceiling)",
         "",
         md_table(
             ["Evaluation protocol", "RF F1", "LSTM F1", "ENS F1",
              "Answer rate", "Frame coverage"],
             [
                 ["S1 feature-space clean",
                  fmt3(S["clean"]["feature_space"]["macro_f1"]["RF"]),
                  fmt3(S["clean"]["feature_space"]["macro_f1"]["LSTM"]),
                  fmt3(S["clean"]["feature_space"]["macro_f1"]["RF+LSTM"]),
                  "1.00", "–"],
                 ["S2 image clean_paired (YOLO re-run)",
                  fmt3(S["clean"]["image_clean_paired"]["macro_f1"]["RF"]),
                  fmt3(S["clean"]["image_clean_paired"]["macro_f1"]["LSTM"]),
                  fmt3(S["clean"]["image_clean_paired"]["macro_f1"]["RF+LSTM"]),
                  f"{S['clean']['image_clean_paired']['answer_rate']:.2f}",
                  f"{S['clean']['image_clean_paired']['frame_coverage'] * 100:.1f}%"],
             ]),
         "",
         "Note: the small RF difference between the two clean rows (1.000 vs 0.989) "
         "is the known snapshot difference described in "
         "`image_degradation_eval.json` meta (`clean_paired` re-runs YOLO on the 75 "
         "test clips only; 14/75 clips differ slightly because the stored CSV was "
         "extracted over all 300 clips with a persistent tracker). "
         "All S2 contrasts are paired against `clean_paired`.",
         "",
         "## 3. S1 — feature-space structured dropout (macro-F1, mean over 5 "
         "start positions)",
         "",
         "Cells: RF / LSTM / ENS. Groups: head = nose+eyes+ears; arms = "
         "elbow+wrist; legs = knee+ankle; side = arm+leg of that side.",
         "",
     ]
    rows = []
    for g in d["groups"]:
        row = [g]
        for gap in d["L"]:
            c = d["cell"][f"{g}|{gap}"]
            row.append(" / ".join(fmt3(c[m]["macro_f1"]) for m in MODELS))
        rows.append(row)
    for gap in d["L"]:
        row = [f"**mean over 7 groups (gap {gap} f = {GAP_SEC[gap]})**"]
        for gap2 in d["L"]:
            if gap2 == gap:
                row.append(" / ".join(
                    fmt3(d["agg"][f"{gap2}|{m}"]["mean"]) for m in MODELS))
            else:
                row.append("")
        rows.append(row)
    rows.append(["**worst group per gap (macro-F1)**",
                 " / ".join(f"{fmt3(d['agg'][f'2|{m}']['min'])} ({d['agg'][f'2|{m}']['worst_group']})" for m in MODELS),
                 " / ".join(f"{fmt3(d['agg'][f'5|{m}']['min'])} ({d['agg'][f'5|{m}']['worst_group']})" for m in MODELS),
                 " / ".join(f"{fmt3(d['agg'][f'10|{m}']['min'])} ({d['agg'][f'10|{m}']['worst_group']})" for m in MODELS)])
    L.append(md_table(
        ["Body part", "gap 2 f (0.21 s) RF / LSTM / ENS",
         "gap 5 f (0.53 s)", "gap 10 f (1.06 s)"], rows))
    L += ["",
          "## 4. S1b — coordinate corruption (macro-F1)",
          "",
          "Wrong coordinates rather than missing ones: Gaussian noise (sigma in "
          "shoulder-width units) and outlier jumps (per joint-frame probability p, "
          "0.5–1.5 shoulder widths). Kept because the same missing-aware model "
          "should not get worse here.",
          "",
          md_table(["sigma (noise)", "RF", "LSTM", "ENS"],
                   [[k, fmt3(v["RF"]["macro_f1"]), fmt3(v["LSTM"]["macro_f1"]),
                     fmt3(v["RF+LSTM"]["macro_f1"])]
                    for k, v in S["noise"].items()]),
          "",
          md_table(["p (outlier)", "RF", "LSTM", "ENS"],
                   [[k, fmt3(v["RF"]["macro_f1"]), fmt3(v["LSTM"]["macro_f1"]),
                     fmt3(v["RF+LSTM"]["macro_f1"])]
                    for k, v in S["outlier"].items()]),
          "",
          "## 5. S2 — image-level degradation (75 test clips, YOLO re-run on "
          "degraded pixels)",
          "",
          md_table(["Condition", "RF F1", "LSTM F1", "ENS F1", "Answer rate",
                    "Frame cov.", "Shift p90 (sw)", "Frac > 0.5 sw"],
                   [[k, fmt3(v["macro_f1"]["RF"]), fmt3(v["macro_f1"]["LSTM"]),
                     fmt3(v["macro_f1"]["RF+LSTM"]), f"{v['answer_rate']:.2f}",
                     f"{v['frame_coverage'] * 100:.1f}%",
                     fmt3(v["shift_p90_sw"]), fmt3(v["frac_gt_0.5sw"])]
                    for k, v in S["image"].items()]),
          "",
          "Conditions: brightness = pixel gain 0.70/0.40/0.25; blur = Gaussian "
          "sigma 1.5/3.0/5.0 px; patch_torso = 0.28H grey square on torso; "
          "patch_lower = 0.30H grey square on lower body; jpeg_15 = JPEG quality "
          "15. `Shift` = keypoint displacement vs clean on paired frames, in "
          "shoulder widths (proxy, not ground-truth error).",
          "",
          "## 6. What breaks (the targets for A2)",
          "",
          "1. **Whole-side missing for ~0.5–1 s is the failure mode.** gap 1.06 s: "
          "ENS 0.566 on left_side (LSTM 0.517, RF 0.799) and ENS 0.690 on "
          "right_side (LSTM 0.620, RF 0.949). Even at 0.53 s: ENS 0.918 / 0.847.",
          "2. **Single-arm missing at 0.53–1.06 s**: right_arm ENS 0.773 → 0.593 "
          "(LSTM 0.685 → 0.547), left_arm ENS 0.800 → 0.792.",
          "3. **Legs and head are almost free**: legs gap 1.06 s RF 1.000, LSTM "
          "0.808/0.976, ENS 0.984–0.986; head gap 1.06 s ENS 0.989. Missingness "
          "is strongly asymmetric — not a single global drop.",
          "4. **Ensemble does not rescue the failures.** Plain probability "
          "averaging is *below RF alone* on left_side 1.06 s (0.566 vs 0.799): "
          "LSTM's confidently wrong probabilities outvote a correct RF. "
          "Missingness-aware fusion is needed, not just averaging.",
          "5. **RF is fragile to distributed coordinate noise** (sigma 0.3 → RF "
          "0.798, standing recall 0.125) while LSTM holds 0.952; outlier p=0.2 "
          "costs little (RF 0.988, LSTM 0.956).",
          "6. **Image-level patch on torso is the worst realistic case** "
          "(ENS 0.934, LSTM 0.902, coverage 90.0% because 1/75 clip has 0 valid "
          "frames, arms_raised recall LSTM 0.50 / ENS 0.67); blur sigma 5 and "
          "JPEG q15 cost only ~0.015–0.02; brightness costs ~0.",
          "",
          "## 7. Evaluation contract for A2.2 / A2.3 (same test set, same grid)",
          "",
          "New candidates must be compared on exactly the same 75 clips and the "
          "same conditions:",
          "",
          "- **S1 grid (21 cells)**: 7 body-part groups x gaps {2, 5, 10} x 5 "
          "start positions, paired — mean and worst-group macro-F1; plus full "
          "per-class recall table where a candidate fails.",
          "- **S1b**: noise sigma {0.02 … 0.3}, outlier p {0.02 … 0.2} (regression "
          "guard: new model must not be worse than baseline on these).",
          "- **S2 grid (10 conditions)**: reuse the existing cached feature arrays "
          "`results/image_degradation_20261216/data/cache_<cond>.npz` (clean, "
          "bright_0.70/0.40/0.25, blur_1.5/3.0/5.0, patch_torso, patch_lower, "
          "jpeg_15) — no YOLO rerun needed to compare classifiers; report macro-F1, "
          "answer rate, frame coverage.",
          "- **New S3 (to be added in A2.2)**: random per-joint missing (each "
          "joint-frame independently missing with probability p = 0.10 / 0.25 / "
          "0.50, fixed seeds) + contiguous whole-side gaps with a real visibility "
          "mask; this is the training-distribution view the current baseline was "
          "never tested on.",
          "- **Rule**: frozen baseline = the numbers in this file; new models are "
          "trained on the 225-clip train fold only (no test leakage); same split, "
          "same metrics; report accuracy, macro-F1, worst-group macro-F1, and "
          "frame coverage. Unanswered verdicts are counted as errors in the "
          "`*_unanswered_as_error` column of the JSON.",
          "",
          "## 8. Caveats (kept explicit)",
          "",
          "- No ground-truth keypoints in `activity_data.npz`: S2 `shift` is "
          "displacement vs clean YOLO output, not true error.",
          "- Same subject(s), same room and clothing; synthetic degradation is not "
          "real environmental shift.",
          "- Self-recorded clips are easy (clean macro-F1 0.989–1.000); the "
          "headroom for improvement is in missingness, not clean accuracy. "
          "Penn Action / GT-based joint evaluation belongs to Track B (paper).",
          "- Baseline is frozen at v8.11; UI / demo work (A1, A3) does not change "
          "these numbers.",
          ""]
    return "\n".join(L)


def build_html(S):
    d = S["dropout"]
    body = []
    body.append(
        "<h1>A2.1 — Missing-keypoint robustness baseline <span class='tag'>frozen v8.11</span></h1>"
        "<p class='sub'>FYP Track A · Work package A2 · 2026-12-17 · sources: "
        "<code>results/meeting_pack_20261216/data/corruption_eval.json</code> · "
        "<code>results/image_degradation_20261216/data/image_degradation_eval.json</code>"
        " · no retraining, numbers frozen.</p>")

    body.append(
        "<div class='callout'><b>What this is.</b> Asad: <i>add method(s) good for "
        "action detection even if some pose points are missing</i>. Before adding "
        "anything, this page fixes the baseline to beat on the held-out 75 clips, "
        "under two views of missing keypoints: <b>S1 feature-space structured "
        "dropout</b> (joints zeroed = invisible, exactly what "
        "<code>compute_features</code> does for conf &lt; 0.25 — isolates the "
        "classifier) and <b>S2 image-level degradation</b> (pixels degraded before "
        "YOLO and the detector re-run — includes detector miss / drift).</div>")

    # protocol
    body.append(
        "<h2>1 · Fixed protocol (unchanged for A2.2 / A2.3)</h2>"
        f"<ul class='tight'>"
        f"<li><b>Data</b> — 300 self-recorded clips, 24 frames × 36-d features, 6 classes; "
        f"split {S['meta']['n_train']}/{S['meta']['n_test']} (stratified random, seed 42; "
        f"same as <code>train.py</code>/<code>train_lstm.py</code>). Test per class: "
        + ", ".join(f"{k} {v}" for k, v in S["meta"]["test_per_class"].items()) +
        ".</li>"
        "<li><b>Models</b> — frozen <code>rf_model.joblib</code>, "
        "<code>lstm_model.pt</code>; ensemble = mean of the two probability vectors.</li>"
        "<li><b>Metrics</b> — accuracy, macro-F1 (6-class sklearn macro), per-class recall; "
        "for image-level also answer rate and frame coverage.</li>"
        "<li><b>Time scale</b> — 1 resampled frame ≈ 0.106 s; 2 / 5 / 10 frames = "
        "0.21 / 0.53 / 1.06 s.</li>"
        "<li><b>Randomness</b> — 5 fixed start positions per (clip, body part, gap) "
        "and 5 fixed seeds per noise/outlier level, paired across models.</li>"
        "</ul>")

    # Table 1 clean
    t1 = html_table(
        ["Evaluation protocol", "RF F1", "LSTM F1", "ENS F1", "Answer rate",
         "Frame cov."],
        [["S1 feature-space clean",
          fmt3(S["clean"]["feature_space"]["macro_f1"]["RF"]),
          fmt3(S["clean"]["feature_space"]["macro_f1"]["LSTM"]),
          fmt3(S["clean"]["feature_space"]["macro_f1"]["RF+LSTM"]),
          "1.00", "–"],
         ["S2 image clean_paired",
          fmt3(S["clean"]["image_clean_paired"]["macro_f1"]["RF"]),
          fmt3(S["clean"]["image_clean_paired"]["macro_f1"]["LSTM"]),
          fmt3(S["clean"]["image_clean_paired"]["macro_f1"]["RF+LSTM"]),
          f"{S['clean']['image_clean_paired']['answer_rate']:.2f}",
          f"{S['clean']['image_clean_paired']['frame_coverage'] * 100:.1f}%"]],
        highlight=True)
    body.append("<h2>2 · Clean baselines (the ceiling)</h2>" + t1 +
                "<p class='note'>The RF gap between rows (1.000 vs 0.989) is the known "
                "snapshot difference: <code>clean_paired</code> re-runs YOLO on the 75 "
                "test clips only, while the stored CSV was extracted over all 300 clips "
                "with a persistent tracker (14/75 clips differ slightly). All S2 "
                "contrasts are paired against <code>clean_paired</code>.</p>")

    # Table 2 dropout
    rows2 = []
    for g in d["groups"]:
        row = [g]
        for gap in d["L"]:
            c = d["cell"][f"{g}|{gap}"]
            row.append(" / ".join(fmt3(c[m]["macro_f1"]) for m in MODELS))
        rows2.append(row)
    for gap in d["L"]:
        row = [f"mean over 7 groups (gap {gap} f)"]
        for gap2 in d["L"]:
            if gap2 == gap:
                row.append(" / ".join(
                    fmt3(d["agg"][f"{gap2}|{m}"]["mean"]) for m in MODELS))
            else:
                row.append("–")
        rows2.append(row)
    worst_row = ["worst group (macro-F1)"]
    for gap in d["L"]:
        worst_row.append(" / ".join(
            f"{fmt3(d['agg'][f'{gap}|{m}']['min'])} ({d['agg'][f'{gap}|{m}']['worst_group']})"
            for m in MODELS))
    rows2.append(worst_row)
    t2 = _highlight_combo_table(
        ["Body part", "gap 2 f · 0.21 s", "gap 5 f · 0.53 s", "gap 10 f · 1.06 s"],
        [[g] + [" / ".join(fmt3(d["cell"][f"{g}|{gap}"][m]["macro_f1"])
                           for m in MODELS) for gap in d["L"]]
         for g in d["groups"]] +
        [["mean over 7 groups"] + [" / ".join(
            fmt3(d["agg"][f"{gap}|{m}"]["mean"]) for m in MODELS)
            for gap in d["L"]]] +
        [["worst group"] + [" / ".join(
            f"{fmt3(d['agg'][f'{gap}|{m}']['min'])} ({d['agg'][f'{gap}|{m}']['worst_group']})"
            for m in MODELS) for gap in d["L"]]])
    body.append(
        "<h2>3 · S1 — structured feature-space dropout <span class='hsub'>macro-F1, mean over 5 start positions; cells: RF / LSTM / ENS</span></h2>"
        + t2 +
        "<p class='note'>Groups: head = nose+eyes+ears; arm = elbow+wrist; leg = "
        "knee+ankle; side = arm+leg of that side. Each cell is the mean over 5 "
        "random gap start positions.</p>")

    # Table 3 noise/outlier
    t3a = html_table(
        ["sigma (noise)", "RF", "LSTM", "ENS"],
        [[k, fmt3(v["RF"]["macro_f1"]), fmt3(v["LSTM"]["macro_f1"]),
          fmt3(v["RF+LSTM"]["macro_f1"])] for k, v in S["noise"].items()])
    t3b = html_table(
        ["p (outlier)", "RF", "LSTM", "ENS"],
        [[k, fmt3(v["RF"]["macro_f1"]), fmt3(v["LSTM"]["macro_f1"]),
          fmt3(v["RF+LSTM"]["macro_f1"])] for k, v in S["outlier"].items()])
    body.append(
        "<h2>4 · S1b — coordinate corruption <span class='hsub'>macro-F1</span></h2>"
        "<div class='two'>" + t3a + t3b + "</div>"
        "<p class='note'>Noise sigma in shoulder-width units; outlier p = per "
        "joint-frame probability of a 0.5–1.5 sw random jump. Kept because a "
        "missing-aware model should not get worse here.</p>")

    # Table 4 image level
    rows4 = [[k, fmt3(v["macro_f1"]["RF"]), fmt3(v["macro_f1"]["LSTM"]),
              fmt3(v["macro_f1"]["RF+LSTM"]), f"{v['answer_rate']:.2f}",
              f"{v['frame_coverage'] * 100:.1f}%", fmt3(v["shift_p90_sw"]),
              fmt3(v["frac_gt_0.5sw"])] for k, v in S["image"].items()]
    t4 = html_table(
        ["Condition", "RF F1", "LSTM F1", "ENS F1", "Answer rate",
         "Frame cov.", "Shift p90 (sw)", "Frac &gt; 0.5 sw"], rows4)
    body.append(
        "<h2>5 · S2 — image-level degradation <span class='hsub'>75 test clips, YOLO re-run on degraded pixels</span></h2>"
        + t4 +
        "<p class='note'>brightness = pixel gain; blur = Gaussian sigma px; "
        "patch_torso / patch_lower = grey square 0.28H / 0.30H; jpeg_15 = JPEG "
        "quality 15. Shift = keypoint displacement vs clean on paired frames in "
        "shoulder widths (proxy, not ground-truth error).</p>")

    body.append(
        "<div class='figs'>"
        "<figure><img src='figures/fig4_clean_vs_corrupted_macro_f1.png'>"
        "<figcaption>fig4 — clean vs corrupted macro-F1 (S1 feature-space).</figcaption></figure>"
        "<figure><img src='figures/fig6_image_degradation.png'>"
        "<figcaption>fig6 — image-level degradation (S2).</figcaption></figure>"
        "</div>")

    body.append(
        "<h2>6 · What breaks — targets for A2</h2><ol class='tight'>"
        "<li><b>Whole-side missing for ~0.5–1 s is the failure mode.</b> gap 1.06 s: "
        "ENS <b>0.566</b> on left_side (LSTM 0.517, RF 0.799) and <b>0.690</b> on "
        "right_side (LSTM 0.620, RF 0.949); at 0.53 s ENS 0.918 / 0.847.</li>"
        "<li><b>Single-arm missing at 0.53–1.06 s:</b> right_arm ENS 0.773 → 0.593 "
        "(LSTM 0.685 → 0.547); left_arm ENS 0.800 → 0.792.</li>"
        "<li><b>Legs and head are almost free:</b> leg gap 1.06 s RF 1.000, LSTM "
        "0.808/0.976, ENS 0.984–0.986; head gap 1.06 s ENS 0.989. Missingness is "
        "strongly asymmetric, not one global drop.</li>"
        "<li><b>Ensemble does not rescue the failures.</b> Plain probability averaging "
        "is <i>below RF alone</i> on left_side 1.06 s (0.566 vs 0.799) — LSTM's "
        "confidently wrong probabilities outvote a correct RF. Missingness-aware "
        "fusion is needed, not just averaging.</li>"
        "<li><b>RF vs coordinate noise:</b> sigma 0.3 → RF 0.798 (standing recall "
        "0.125) while LSTM holds 0.952; outlier p=0.2 costs little (RF 0.988, "
        "LSTM 0.956).</li>"
        "<li><b>Image-level torso patch is the worst realistic case:</b> ENS 0.934, "
        "LSTM 0.902, coverage 90.0% (1/75 clip has 0 valid frames), arms_raised "
        "recall LSTM 0.50 / ENS 0.67; blur sigma 5 and JPEG q15 cost ~0.015–0.02, "
        "brightness ~0.</li></ol>")

    body.append(
        "<h2>7 · Evaluation contract for A2.2 / A2.3 <span class='hsub'>same 75 clips, same grid</span></h2>"
        "<ul class='tight'>"
        "<li><b>S1 grid (21 cells)</b> — 7 body-part groups × gaps {2, 5, 10} × 5 start "
        "positions, paired; report mean and worst-group macro-F1 + per-class recall "
        "where a candidate fails.</li>"
        "<li><b>S1b</b> — noise sigma {0.02 … 0.3}, outlier p {0.02 … 0.2}: regression "
        "guard, new model must not be worse than baseline.</li>"
        "<li><b>S2 grid (10 conditions)</b> — reuse <code>results/image_degradation_20261216/"
        "data/cache_&lt;cond&gt;.npz</code> (clean, bright_0.70/0.40/0.25, "
        "blur_1.5/3.0/5.0, patch_torso, patch_lower, jpeg_15): no YOLO rerun needed to "
        "compare classifiers; report macro-F1, answer rate, frame coverage.</li>"
        "<li><b>New S3 (added in A2.2)</b> — random per-joint missing (each joint-frame "
        "independently missing with p = 0.10 / 0.25 / 0.50, fixed seeds) + contiguous "
        "whole-side gaps with a real visibility mask.</li>"
        "<li><b>Rule</b> — frozen baseline = this file; new models trained on the "
        "225-clip train fold only; same split, same metrics; report accuracy, macro-F1, "
        "worst-group macro-F1, frame coverage. Unanswered verdicts count as errors in "
        "<code>*_unanswered_as_error</code>.</li></ul>")

    body.append(
        "<h2>8 · Caveats (kept explicit)</h2><ul class='tight'>"
        "<li>No ground-truth keypoints in <code>activity_data.npz</code>: S2 shift is "
        "displacement vs clean YOLO output, not true error.</li>"
        "<li>Same subject(s), same room and clothing; synthetic degradation is not real "
        "environmental shift.</li>"
        "<li>Self-recorded clips are easy (clean macro-F1 0.989–1.000); headroom is in "
        "missingness, not clean accuracy. Penn Action / GT joint evaluation belongs to "
        "Track B (paper).</li>"
        "<li>Baseline frozen at v8.11; A1/A3 UI work does not change these numbers.</li>"
        "</ul>")

    css = """
:root{--bg:#f7f8fa;--card:#ffffff;--ink:#1c2430;--muted:#5b6b7f;--line:#dfe5ec;
      --accent:#1f5fbf;--warn:#fff4d6;--bad:#ffe1e1;--good:#e9f7ee;}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);
     font:14px/1.55 -apple-system,"PingFang SC","Helvetica Neue",Arial,sans-serif;}
.wrap{max-width:1180px;margin:0 auto;padding:28px 26px 60px;}
h1{font-size:24px;margin:0 0 4px;letter-spacing:.1px}
h2{font-size:16px;margin:26px 0 8px;padding-bottom:5px;border-bottom:1px solid var(--line)}
h2 .hsub{font-weight:400;color:var(--muted);font-size:12px;margin-left:8px}
.tag{display:inline-block;vertical-align:middle;font-size:11px;font-weight:600;
     color:#0b6b3a;background:var(--good);border:1px solid #bfe6cd;border-radius:999px;
     padding:2px 9px;margin-left:6px}
.sub{color:var(--muted);font-size:12.5px;margin:2px 0 12px}
code{font:12px/1.4 ui-monospace,SFMono-Regular,Menlo,monospace;color:#24435e}
.callout{background:var(--card);border:1px solid var(--line);border-left:3px solid var(--accent);
         border-radius:8px;padding:10px 14px;margin:12px 0 18px;font-size:13px}
ul.tight{margin:4px 0 0 18px;padding:0} ul.tight li,ol.tight li{margin:4px 0}
ol.tight{margin:4px 0 0 20px;padding:0}
table{border-collapse:collapse;width:100%;background:var(--card);font-size:12.5px;
      border:1px solid var(--line);border-radius:8px;overflow:hidden;margin:6px 0 4px}
th{background:#eef2f7;text-align:left;font-weight:600;padding:7px 9px;border-bottom:1px solid var(--line);
   white-space:nowrap}
td{padding:6px 9px;border-bottom:1px solid #edf1f5;white-space:nowrap;
   font-variant-numeric:tabular-nums}
tr:last-child td{border-bottom:none}
td.rowh{font-weight:600}
td.warn{background:var(--warn)} td.bad{background:var(--bad);font-weight:600}
.cmb{padding:1px 3px;border-radius:3px}
.cmb.warn{background:var(--warn)} .cmb.bad{background:var(--bad);font-weight:600}
.note{color:var(--muted);font-size:12px;margin:2px 0 10px}
.two{display:grid;grid-template-columns:1fr 1fr;gap:14px}
.figs{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin:16px 0 4px}
figure{margin:0;background:var(--card);border:1px solid var(--line);border-radius:8px;padding:8px}
figure img{width:100%;display:block;border-radius:4px}
figcaption{font-size:11.5px;color:var(--muted);margin-top:5px}
@media(max-width:860px){.two,.figs{grid-template-columns:1fr}}
"""
    return ("<!DOCTYPE html><html lang='zh'><head><meta charset='utf-8'>"
            "<meta name='viewport' content='width=device-width,initial-scale=1'>"
            "<title>A2.1 Missing-keypoint robustness baseline</title>"
            f"<style>{css}</style></head><body><div class='wrap'>"
            + "\n".join(body) + "</div></body></html>")


def _highlight_combo_table(headers, rows):
    """'a / b / c' 单元格按数值分段上色（<0.80 红、<0.90 黄）。"""
    h = ["<table><thead><tr>"] + [f"<th>{c}</th>" for c in headers] + \
        ["</tr></thead><tbody>"]
    for r in rows:
        h.append("<tr>")
        for i, c in enumerate(r):
            if i == 0:
                h.append(f"<td class='rowh'>{c}</td>")
                continue
            parts = str(c).split(" / ")
            cells = []
            for p in parts:
                head = p.split(" ")[0]
                try:
                    v = float(head)
                except ValueError:
                    cells.append(p)
                    continue
                cls = "bad" if v < 0.80 else ("warn" if v < 0.90 else "")
                cells.append(f"<span class='{cls} cmb'>{p}</span>")
            h.append("<td>" + " / ".join(cells) + "</td>")
        h.append("</tr>")
    h.append("</tbody></table>")
    return "".join(h)


def write_csv(S):
    path = os.path.join(OUT_DIR, "baseline_tables_long.csv")
    rows = []
    d = S["dropout"]
    for g in d["groups"]:
        for L in d["L"]:
            for m in MODELS:
                c = d["cell"][f"{g}|{L}"][m]
                rows.append(dict(suite="S1_dropout", family="dropout",
                                 condition=f"gap_{L}f", group=g, model=m,
                                 accuracy=c["accuracy"], macro_f1=c["macro_f1"],
                                 min_macro_f1=c["min_macro_f1"],
                                 answer_rate="", frame_coverage=""))
    for fam in ("noise", "outlier"):
        for k, v in S[fam].items():
            for m in MODELS:
                rows.append(dict(suite="S1b_" + fam, family=fam, condition=k,
                                 group="", model=m, accuracy=v[m]["accuracy"],
                                 macro_f1=v[m]["macro_f1"], min_macro_f1="",
                                 answer_rate="", frame_coverage=""))
    for k, v in S["image"].items():
        sh = v["shift_p90_sw"]
        for m in MODELS:
            rows.append(dict(suite="S2_image", family="image", condition=k,
                             group="", model=m, accuracy=v["accuracy"][m],
                             macro_f1=v["macro_f1"][m], min_macro_f1="",
                             answer_rate=v["answer_rate"],
                             frame_coverage=v["frame_coverage"]))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["suite", "family", "condition",
                                          "group", "model", "accuracy",
                                          "macro_f1", "min_macro_f1",
                                          "answer_rate", "frame_coverage"])
        w.writeheader()
        w.writerows(rows)
    return path


def main():
    global OUT_DIR
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT_DIR)
    args = ap.parse_args()
    OUT_DIR = args.out
    os.makedirs(OUT_DIR, exist_ok=True)

    S, _, _ = build_summary()
    with open(os.path.join(OUT_DIR, "baseline_summary.json"), "w") as f:
        json.dump(S, f, indent=2, ensure_ascii=False)
    write_csv(S)
    with open(os.path.join(OUT_DIR,
                           "A2_1_missing_robustness_baseline.md"), "w") as f:
        f.write(build_markdown(S))
    with open(os.path.join(OUT_DIR,
                           "A2_1_missing_robustness_baseline.html"), "w") as f:
        f.write(build_html(S))
    print("wrote:", OUT_DIR)


if __name__ == "__main__":
    main()
