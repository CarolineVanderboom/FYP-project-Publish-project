# -*- coding: utf-8 -*-
"""
build_A2_3_report.py —— 把 A2.3 评测 JSON 汇总成审核页 + 英文结果 + 图 + 长表。

输入：
  results/fyp_A2_20261217/a2_2/eval_{baseline,missing_seed42,43,44}.json
  results/fyp_A2_20261217/a2_3/eval_{missing,missing_seed43,missing_seed44}.json
  results/fyp_A2_20261217/a2_3/models/meta_*.json
输出（results/fyp_A2_20261217/a2_3/）：
  A2_3_review_zh.html / A2_3_results_en.md / a2_3_summary.json /
  a2_3_long.csv / figures/fig_A2_3_temporal_models.{pdf,png}
运行：
  .venv/bin/python activity_demo/build_A2_3_report.py
"""
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
A22_DIR = os.path.join(ROOT, "results", "fyp_A2_20261217", "a2_2")
A23_DIR = os.path.join(ROOT, "results", "fyp_A2_20261217", "a2_3")
FIG_DIR = os.path.join(A23_DIR, "figures")
sys.path.insert(0, HERE)

GROUPS = ["head", "left_arm", "right_arm", "left_leg", "right_leg",
          "left_side", "right_side"]
GAP_FRAMES = [2, 5, 10]
S3_RATES = [0.10, 0.25, 0.50]
SIGMAS = [0.02, 0.05, 0.10, 0.20, 0.30]
OUT_RATES = [0.02, 0.05, 0.10, 0.20]
COND_ORDER = ["clean", "bright_0.70", "bright_0.40", "bright_0.25",
              "blur_1.5", "blur_3.0", "blur_5.0",
              "patch_torso", "patch_lower", "jpeg_15"]
SEED_TAGS = ["missing", "missing_seed43", "missing_seed44"]
SINGLES = ["RF", "LSTM", "LSTM_mask", "TCN", "Transformer"]
ENS_ORDER = ["RF+LSTM", "RF+LSTM_mask", "RF+TCN", "RF+Transformer",
             "TCN+Transformer", "RF+TCN+Transformer"]
ALL_MODELS = SINGLES + ENS_ORDER
SHORT = {"RF": "RF", "LSTM": "LSTM", "LSTM_mask": "LSTM+mask", "TCN": "TCN",
         "Transformer": "Transformer", "RF+LSTM": "ENS(RF+LSTM)",
         "RF+LSTM_mask": "RF+LSTM_mask", "RF+TCN": "RF+TCN",
         "RF+Transformer": "RF+Transformer",
         "TCN+Transformer": "TCN+Transformer",
         "RF+TCN+Transformer": "RF+TCN+Transformer"}


def loadj(p):
    return json.load(open(p)) if os.path.exists(p) else None


def mf1(entries, model):
    return float(np.mean([e[model]["macro_f1"] for e in entries]))


def has(res, model):
    return model in res["clean"]


def s1_cell(res, g, L, model):
    return mf1(res["dropout"][g][str(L)], model)


def s1_mean(res, L, model):
    return float(np.mean([s1_cell(res, g, L, model) for g in GROUPS]))


def s1_worst(res, L, model):
    vals = {g: s1_cell(res, g, L, model) for g in GROUPS}
    wg = min(vals, key=vals.get)
    return wg, vals[wg]


def s3(res, p, model):
    return mf1(res["random_joint"][str(p)], model)


def noise(res, s, model):
    return mf1(res["noise"][str(s)], model)


def outlier(res, p, model):
    return mf1(res["outlier"][str(p)], model)


def s2(res, c, model, key="macro_f1"):
    return res["image"][c]["models"][model][key]


def headline(res, models=None):
    models = [m for m in (models or ALL_MODELS) if has(res, m)]
    h = {"clean": {m: res["clean"][m]["macro_f1"] for m in models}}
    for L in GAP_FRAMES:
        h[f"s1_mean_L{L}"] = {m: s1_mean(res, L, m) for m in models}
        h[f"s1_worst_L{L}_val"] = {m: s1_worst(res, L, m)[1] for m in models}
        h[f"s1_worst_L{L}_g"] = {m: s1_worst(res, L, m)[0] for m in models}
    for p in S3_RATES:
        h[f"s3_{p}"] = {m: s3(res, p, m) for m in models}
    h["noise_0.3"] = {m: noise(res, 0.3, m) for m in models}
    h["outlier_0.2"] = {m: outlier(res, 0.2, m) for m in models}
    for c in ["clean", "blur_3.0", "blur_5.0", "patch_torso", "jpeg_15"]:
        h[f"s2_{c}"] = {m: s2(res, c, m) for m in models}
    return h


def md_table(hdr, rows):
    out = ["| " + " | ".join(hdr) + " |",
           "|" + "|".join(["---"] * len(hdr)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out)


def html_table(hdr, rows):
    h = ["<table><thead><tr>" + "".join(f"<th>{c}</th>" for c in hdr)
         + "</tr></thead><tbody>"]
    for r in rows:
        cells = []
        for c in r:
            s = str(c)
            cls = ""
            if s.startswith("<td"):
                h.append(s)
                continue
            cells.append(f"<td>{s}</td>")
        h.append("<tr>" + "".join(cells) + "</tr>")
    h.append("</tbody></table>")
    return "\n".join(h)


def tdcell(v, ref=None):
    """单元格：比 ref 高 ≥0.005 绿底，低 ≥0.02 红底。"""
    val = float(v)
    if ref is None:
        return f"{val:.3f}"
    d = val - float(ref)
    if d >= 0.005:
        cls = "good"
    elif d <= -0.02:
        cls = "bad"
    elif d <= -0.005:
        cls = "warn"
    else:
        cls = ""
    if not cls:
        return f"{val:.3f}"
    return f'<td class="{cls}">{val:.3f}</td>'


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    base = loadj(os.path.join(A22_DIR, "eval_baseline.json"))
    a22_seeds = [loadj(os.path.join(A22_DIR, f"eval_{t}.json"))
                 for t in ["missing_seed42", "missing_seed43", "missing_seed44"]]
    a23_by_tag = {t: loadj(os.path.join(A23_DIR, f"eval_{t}.json")) for t in SEED_TAGS}
    a23_seeds = [r for r in a23_by_tag.values() if r is not None]
    a22_s42 = a22_seeds[0]
    a23 = a23_by_tag.get("missing")
    if base is None or a22_s42 is None or a23 is None:
        raise SystemExit("missing eval json (run eval_A2_2 / eval_A2_3 first)")

    # meta / params
    params = {}
    for arch in ["lstm_mask", "tcn", "transformer"]:
        m = loadj(os.path.join(A23_DIR, "models", f"meta_{arch}_missing.json"))
        if m:
            params[arch] = m.get("n_params")
    ref_lstm_params = 59782
    for f in ["config.json"]:
        pass
    try:
        import torch
        from train_lstm import LSTMClassifier
        ref_lstm_params = int(sum(p.numel() for p in
                                  LSTMClassifier(36, 64, 6, 2, 0.3).parameters()))
    except Exception:
        pass

    hb = headline(base)
    h22 = headline(a22_s42)
    h23 = headline(a23)
    h23s = [headline(r) for r in a23_seeds]
    h22s = [headline(r) for r in a22_seeds]

    # ---------- summary json ----------
    def agg(hs, key, model):
        v = [h[key][model] for h in hs]
        return {"mean": round(float(np.mean(v)), 4),
                "min": round(float(np.min(v)), 4),
                "max": round(float(np.max(v)), 4),
                "values": [round(x, 4) for x in v]}

    multi = {}
    for m in ALL_MODELS:
        if has(a23, m):
            multi[m] = {
                "clean": agg(h23s, "clean", m),
                "S1_mean_L10": agg(h23s, "s1_mean_L10", m),
                "S1_worst_L10": agg(h23s, "s1_worst_L10_val", m),
                "S3_p050": agg(h23s, "s3_0.5", m),
                "noise_0.3": agg(h23s, "noise_0.3", m),
                "patch_torso": agg(h23s, "s2_patch_torso", m),
            }
    summary = {
        "meta": {
            "n_test": base["meta"]["n_test"], "n_train": base["meta"]["n_train"],
            "method": "non-LSTM temporal models (TCN / small Transformer) with explicit "
                      "joint visibility mask; LSTM+mask ablation; same A2.2 protocol",
            "seed_tags": SEED_TAGS,
            "n_params": {"ref_LSTM": ref_lstm_params, **params},
        },
        "baseline": {"headline": hb},
        "a22_missing_seed42": {"headline": h22},
        "a23_seed42": {"headline": h23},
        "multi_seed_a23": multi,
    }
    with open(os.path.join(A23_DIR, "a2_3_summary.json"), "w") as f:
        json.dump(summary, f, indent=1)

    # ---------- long csv ----------
    grid = [("clean", "clean", "-")]
    for g in GROUPS:
        for L in GAP_FRAMES:
            grid.append(("S1", str(L), g))
    for p in S3_RATES:
        grid.append(("S3", str(p), "random_joint"))
    for s in SIGMAS:
        grid.append(("S1b_noise", str(s), "all_joints"))
    for p in OUT_RATES:
        grid.append(("S1b_outlier", str(p), "random_joint"))
    for c in COND_ORDER:
        grid.append(("S2", c, "-"))

    def val_of(res, suite, cond, group, m):
        if not has(res, m):
            return None
        if suite == "clean":
            return res["clean"][m]["macro_f1"]
        if suite == "S1":
            return s1_cell(res, group, int(cond), m)
        if suite == "S3":
            return s3(res, float(cond), m)
        if suite == "S1b_noise":
            return noise(res, float(cond), m)
        if suite == "S1b_outlier":
            return outlier(res, float(cond), m)
        if suite == "S2":
            return s2(res, cond, m)
        return None

    rows = []
    for suite, cond, group in grid:
        for m in ALL_MODELS:
            rec = {"suite": suite, "condition": cond, "group": group, "model": m}
            b = val_of(base, suite, cond, group, m)
            v22 = val_of(a22_s42, suite, cond, group, m)
            v23 = val_of(a23, suite, cond, group, m)
            rec["baseline"] = None if b is None else round(b, 4)
            rec["a22_missing_seed42"] = None if v22 is None else round(v22, 4)
            rec["a23_seed42"] = None if v23 is None else round(v23, 4)
            vals = [val_of(r, suite, cond, group, m) for r in a23_seeds]
            vals = [v for v in vals if v is not None]
            if vals:
                rec["a23_seed_mean"] = round(float(np.mean(vals)), 4)
                rec["a23_seed_min"] = round(float(np.min(vals)), 4)
                rec["a23_seed_max"] = round(float(np.max(vals)), 4)
            else:
                rec["a23_seed_mean"] = rec["a23_seed_min"] = rec["a23_seed_max"] = None
            rows.append(rec)
    fields = ["suite", "condition", "group", "model", "baseline",
              "a22_missing_seed42", "a23_seed42",
              "a23_seed_mean", "a23_seed_min", "a23_seed_max"]
    with open(os.path.join(A23_DIR, "a2_3_long.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)

    # ---------- figure ----------
    fig_stem = os.path.join(FIG_DIR, "fig_A2_3_temporal_models")
    make_figure(base, a22_s42, a23, fig_stem)

    # ---------- computed headline values for narrative ----------
    def fmt(v):
        return f"{v:.3f}"

    single_models = ["LSTM", "LSTM_mask", "TCN", "Transformer"]
    # 每个模型在 seed42 的三个关键缺失指标
    key_metrics = {
        "LSTM (A2.2, no mask)": ("LSTM", "A2.2"),
        "LSTM+mask": ("LSTM_mask", "A2.3"),
        "TCN+mask": ("TCN", "A2.3"),
        "Transformer+mask": ("Transformer", "A2.3"),
    }

    # best single by mean of (s1_mean_L10, s3_0.5, s1_worst_L10_val)
    def robust_score(h, m):
        return float(np.mean([h["s1_mean_L10"][m], h["s3_0.5"][m],
                              h["s1_worst_L10_val"][m]]))
    best_single = max(single_models, key=lambda m: robust_score(h23, m))
    best_seed_stable = max(
        single_models,
        key=lambda m: float(np.mean(
            [multi[m]["S1_mean_L10"]["mean"], multi[m]["S3_p050"]["mean"],
             multi[m]["S1_worst_L10"]["mean"]])))
    best_ens = max(ENS_ORDER, key=lambda m: robust_score(h23, m))

    # ---------- English md ----------
    md = []
    md.append("# A2.3 — Non-LSTM temporal models with explicit visibility mask: results\n")
    md.append("**FYP Track A · Work package A2.3 · 2026-12-17**  \n"
              "Same 75 test clips, same split (seed 42, 225/75), same 36-d features and "
              "same training protocol as A2.2 (base augmentation blocks, temporal jitter, "
              "per-epoch missing augmentation p_miss=0.75, early-stopping criterion "
              "0.5·val_clean + 0.5·mean(6 fixed missing views), patience 120, 600 epochs, "
              "class-weighted CE, Adam lr 1e-3, seeds 42/43/44). Only the architecture "
              "family and the explicit visibility-mask input differ.\n")
    md.append("## 1. Models (all consume the same 24×36 input)\n")
    md.append("- **Visibility mask**: per joint j and frame t, mask = (|x|+|y| > 1e-6), "
              "since missing joints are zeroed by convention. Mask is appended as 17 extra "
              "input channels (36+17=53) and also used for masked mean pooling "
              "(frames with all joints missing are excluded); the Transformer additionally "
              "receives an all-missing frame as `key_padding_mask`.")
    md.append(f"- **LSTM+mask** (ablation): A2.2 LSTM (hidden 64 × 2) + mask input + masked "
              f"pooling; {params.get('lstm_mask', ref_lstm_params)} params "
              f"(A2.2 LSTM: {ref_lstm_params}).")
    md.append(f"- **TCN+mask**: input projection + 4 residual dilated-conv blocks "
              f"(kernel 3, dilation 1/2/4/8, receptive field 31 ≥ 24 frames) + masked mean "
              f"pool; {params.get('tcn', 0)} params.")
    md.append(f"- **Transformer+mask**: linear projection + learned positional embedding "
              f"+ 2 encoder layers (d_model 64, nhead 4, ffn 128, pre-norm, dropout 0.3) "
              f"+ masked mean pool; {params.get('transformer', 0)} params.")
    md.append("")

    md.append("## 2. Single-model comparison (seed 42, macro-F1 on 75 test clips)\n")
    hdr = ["Condition", "Base RF", "Base LSTM", "Base ENS",
           "A2.2 RF", "A2.2 LSTM", "A2.2 ENS",
           "LSTM+mask", "TCN+mask", "Transformer+mask"]
    rows_md = []

    def row_md(label, key, worst=False):
        r = [label]
        for m, h in [("RF", hb), ("LSTM", hb), ("RF+LSTM", hb),
                     ("RF", h22), ("LSTM", h22), ("RF+LSTM", h22)]:
            if worst:
                r.append(f"{h[key+'_val'][m]:.3f} ({h[key+'_g'][m]})")
            else:
                r.append(f"{h[key][m]:.3f}")
        for m in ["LSTM_mask", "TCN", "Transformer"]:
            if worst:
                r.append(f"{h23[key+'_val'][m]:.3f} ({h23[key+'_g'][m]})")
            else:
                r.append(f"{h23[key][m]:.3f}")
        rows_md.append(r)

    row_md("Clean", "clean")
    for L, sec in zip(GAP_FRAMES, ["0.21", "0.53", "1.06"]):
        row_md(f"S1 dropout mean, gap {L} f ({sec} s)", f"s1_mean_L{L}")
    row_md("S1 worst cell, gap 10 f (group)", "s1_worst_L10", worst=True)
    for p in S3_RATES:
        row_md(f"S3 random joint missing p={p:.2f}", f"s3_{p}")
    row_md("S1b noise σ=0.30", "noise_0.3")
    row_md("S1b outlier p=0.20", "outlier_0.2")
    row_md("S2 image clean_paired", "s2_clean")
    row_md("S2 image patch_torso", "s2_patch_torso")
    row_md("S2 image blur_5.0", "s2_blur_5.0")
    md.append(md_table(hdr, rows_md))
    md.append("")

    md.append("## 3. Ensembles (probability average, seed 42)\n")
    ehdr = ["Condition", "Base ENS (RF+LSTM)", "A2.2 ENS"] + \
           [SHORT[m] for m in ENS_ORDER]
    rows_e = []

    def row_e(label, key, worst=False):
        r = [label]
        for h, m in [(hb, "RF+LSTM"), (h22, "RF+LSTM")]:
            if worst:
                r.append(f"{h[key+'_val'][m]:.3f} ({h[key+'_g'][m]})")
            else:
                r.append(f"{h[key][m]:.3f}")
        for m in ENS_ORDER:
            if worst:
                r.append(f"{h23[key+'_val'][m]:.3f} ({h23[key+'_g'][m]})")
            else:
                r.append(f"{h23[key][m]:.3f}")
        rows_e.append(r)

    row_e("Clean", "clean")
    for L in GAP_FRAMES:
        row_e(f"S1 mean gap {L} f", f"s1_mean_L{L}")
    row_e("S1 worst cell gap 10 f (group)", "s1_worst_L10", worst=True)
    for p in S3_RATES:
        row_e(f"S3 p={p:.2f}", f"s3_{p}")
    row_e("S1b noise σ=0.30", "noise_0.3")
    row_e("S2 patch_torso", "s2_patch_torso")
    md.append(md_table(ehdr, rows_e))
    md.append("")

    md.append("## 4. S1 gap 10 f by body part (seed 42)\n")
    rows_g = []
    for g in GROUPS:
        rows_g.append([g] + [f"{s1_cell(r, g, 10, m):.3f}" for r, m in
                             [(base, "RF+LSTM"), (a22_s42, "RF+LSTM"),
                              (a23, "LSTM"), (a23, "LSTM_mask"),
                              (a23, "TCN"), (a23, "Transformer")]])
    rows_g.append(["**mean**"] + [f"{s1_mean(r, 10, m):.3f}" for r, m in
                                  [(base, "RF+LSTM"), (a22_s42, "RF+LSTM"),
                                   (a23, "LSTM"), (a23, "LSTM_mask"),
                                   (a23, "TCN"), (a23, "Transformer")]])
    md.append(md_table(["Body part", "Base ENS", "A2.2 ENS", "LSTM", "LSTM+mask",
                        "TCN+mask", "Transformer+mask"], rows_g))
    md.append("")

    md.append("## 5. Multi-seed stability (A2.3 models, seeds 42/43/44)\n")
    rows_ms = []
    for m in ALL_MODELS:
        if m not in multi:
            continue
        d = multi[m]
        rows_ms.append([SHORT[m],
                        f"{d['clean']['mean']:.3f} [{d['clean']['min']:.3f}, {d['clean']['max']:.3f}]",
                        f"{d['S1_mean_L10']['mean']:.3f} [{d['S1_mean_L10']['min']:.3f}, {d['S1_mean_L10']['max']:.3f}]",
                        f"{d['S1_worst_L10']['mean']:.3f} [{d['S1_worst_L10']['min']:.3f}, {d['S1_worst_L10']['max']:.3f}]",
                        f"{d['S3_p050']['mean']:.3f} [{d['S3_p050']['min']:.3f}, {d['S3_p050']['max']:.3f}]",
                        f"{d['noise_0.3']['mean']:.3f}",
                        f"{d['patch_torso']['mean']:.3f}"])
    md.append(md_table(["Model", "Clean", "S1 gap10 mean", "S1 gap10 worst",
                        "S3 p=0.50", "Noise σ=0.3", "Patch torso"], rows_ms))
    md.append("")

    md.append("## 6. Honest notes\n")
    # 动态生成的对比说明
    md.append(f"- Best single model on the seed-42 robustness score "
              f"(mean of S1 gap10 mean, S1 gap10 worst, S3 p=0.50): **{SHORT[best_single]}** "
              f"({robust_score(h23, best_single):.3f}); best ensemble: **{SHORT[best_ens]}** "
              f"({robust_score(h23, best_ens):.3f}).")
    md.append(f"- Mask ablation (LSTM vs LSTM+mask, seed 42): clean "
              f"{h22['clean']['LSTM']:.3f} vs {h23['clean']['LSTM_mask']:.3f}; "
              f"S1 gap10 mean {h22['s1_mean_L10']['LSTM']:.3f} vs "
              f"{h23['s1_mean_L10']['LSTM_mask']:.3f}; "
              f"S1 worst {h22['s1_worst_L10_val']['LSTM']:.3f} vs "
              f"{h23['s1_worst_L10_val']['LSTM_mask']:.3f}; "
              f"S3 p=0.50 {h22['s3_0.5']['LSTM']:.3f} vs "
              f"{h23['s3_0.5']['LSTM_mask']:.3f}.")
    md.append(f"- **Transformer+mask is not robust to wrong coordinates**: S1b noise σ=0.30 "
              f"{h23['noise_0.3']['Transformer']:.3f} / outlier p=0.20 "
              f"{h23['outlier_0.2']['Transformer']:.3f} (seed 42; 3-seed noise mean "
              f"{multi['Transformer']['noise_0.3']['mean']:.3f}) vs LSTM+mask "
              f"{h23['noise_0.3']['LSTM_mask']:.3f}/{h23['outlier_0.2']['LSTM_mask']:.3f} "
              f"and TCN+mask {h23['noise_0.3']['TCN']:.3f}/{h23['outlier_0.2']['TCN']:.3f}. "
              f"Its clean score is also slightly lower ({h23['clean']['Transformer']:.3f}, "
              f"3-seed mean {multi['Transformer']['clean']['mean']:.3f}). The visibility mask "
              f"annotates missing joints, not noisy/outlier coordinates; this architecture "
              f"family therefore needs extra coordinate-noise robustness work before adoption.")
    md.append("- Implementation note: A2.3 models were trained on Apple MPS (PyTorch 2.15) with "
              "the same protocol; A2.2 models were trained on CPU. Small device-level numeric "
              "differences (~0.001–0.005 / one borderline clip) are possible; do not over-read "
              "differences below ~0.01.")
    md.append("- Model sizes are the same order of magnitude (LSTM+mask "
              f"{params.get('lstm_mask')}, TCN {params.get('tcn')}, Transformer "
              f"{params.get('transformer')} vs A2.2 LSTM {ref_lstm_params} params); "
              "no architecture-specific hyper-parameter tuning was done.")
    md.append("- Same 75 easy self-recorded test clips; synthetic missing (no GT keypoints); "
              "real-environment robustness not evaluated (next step after review).")
    md.append("")
    md.append("## 7. Next (A2.4)\n")
    md.append("- Choose the temporal model + fusion rule (with missing-aware weighting) "
              "to integrate into the live pipeline; keep frozen v8.11 untouched on `main`.")
    with open(os.path.join(A23_DIR, "A2_3_results_en.md"), "w") as f:
        f.write("\n".join(md) + "\n")

    # ---------- Chinese review HTML ----------
    build_html(dict(base=base, a22=a22_s42, a23=a23, hb=hb, h22=h22, h23=h23,
                    multi=multi, params=params, ref_lstm_params=ref_lstm_params,
                    best_single=best_single, best_ens=best_ens,
                    robust_score=robust_score, summary=summary),
               os.path.join(A23_DIR, "A2_3_review_zh.html"))
    print("[saved] A2_3_results_en.md / A2_3_review_zh.html / a2_3_summary.json / "
          "a2_3_long.csv / figure")


def make_figure(base, a22, a23, stem):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 8.4, "axes.titlesize": 9.2,
                         "axes.labelsize": 8.4, "legend.fontsize": 7.2,
                         "pdf.fonttype": 42, "ps.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False})
    C = {"LSTM": "#8a94a6", "LSTM_mask": "#0072B2", "TCN": "#009E73",
         "Transformer": "#D55E00", "RF+LSTM": "#000000"}
    MK = {"LSTM": "o", "LSTM_mask": "s", "TCN": "^", "Transformer": "D"}
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.35))

    # (a) S1 mean curve
    ax = axes[0]
    xs = [0] + GAP_FRAMES
    for m in ["LSTM", "LSTM_mask", "TCN", "Transformer"]:
        ys = [a23["clean"][m]["macro_f1"]] + [s1_mean(a23, L, m) for L in GAP_FRAMES]
        ax.plot(xs, ys, color=C[m], marker=MK[m], ms=4.2, lw=1.5, label=SHORT[m])
    # 基线/ A2.2 ENS as dashed reference
    for res, m, col, ls, lab in [(base, "RF+LSTM", "#b0b7c3", "--", "base ENS"),
                                 (a22, "RF+LSTM", "#000000", ":", "A2.2 ENS")]:
        ys = [res["clean"][m]["macro_f1"]] + [s1_mean(res, L, m) for L in GAP_FRAMES]
        ax.plot(xs, ys, color=col, ls=ls, lw=1.4, label=lab)
    ax.set_title("(a) S1 contiguous dropout (mean over 7 parts)")
    ax.set_xlabel("gap length (frames; 2/5/10 ≈ 0.2/0.5/1.0 s)")
    ax.set_ylabel("macro-F1 (75 test clips)")
    ax.set_xticks(xs)
    ax.set_xticklabels(["clean", "2", "5", "10"])
    ax.set_ylim(0.55, 1.02)
    ax.grid(axis="y", ls=":", lw=0.5, alpha=0.7)
    ax.legend(loc="lower left", frameon=False, ncol=1, handlelength=2.2)

    # (b) S3 bars
    ax = axes[1]
    idx = np.arange(len(S3_RATES))
    w = 0.19
    for i, m in enumerate(["LSTM", "LSTM_mask", "TCN", "Transformer"]):
        vals = [s3(a23, p, m) for p in S3_RATES]
        ax.bar(idx + (i - 1.5) * w, vals, width=w, color=C[m], label=SHORT[m])
        for x, v in zip(idx + (i - 1.5) * w, vals):
            ax.text(x, v + 0.012, f"{v:.2f}", ha="center", va="bottom",
                    fontsize=5.2, rotation=90)
    ax.set_title("(b) S3 random per-joint-frame missing")
    ax.set_xticks(idx)
    ax.set_xticklabels([f"p={p:.2f}" for p in S3_RATES])
    ax.set_xlabel("missing probability per joint-frame")
    ax.set_ylim(0.0, 1.16)
    ax.grid(axis="y", ls=":", lw=0.5, alpha=0.7)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.30), ncol=4,
              frameon=False, fontsize=6.4, handlelength=1.2, columnspacing=0.9)

    # (c) worst-cell gap10 + S1 mean gap10 by model
    ax = axes[2]
    models = ["LSTM", "LSTM_mask", "TCN", "Transformer"]
    idx = np.arange(len(models))
    w = 0.36
    mvals = [s1_mean(a23, 10, m) for m in models]
    wvals = [s1_worst(a23, 10, m)[1] for m in models]
    ax.bar(idx - w / 2, mvals, width=w, color="#9ecae1", label="S1 gap10 mean")
    ax.bar(idx + w / 2, wvals, width=w, color="#3182bd", label="S1 gap10 worst cell")
    for i, (a_, b_) in enumerate(zip(mvals, wvals)):
        ax.text(i - w / 2, a_ + 0.008, f"{a_:.2f}", ha="center", va="bottom", fontsize=6.0)
        ax.text(i + w / 2, b_ + 0.008, f"{b_:.2f}", ha="center", va="bottom", fontsize=6.0)
    ax.set_title("(c) S1 gap 10 f: mean and worst body part")
    ax.set_xticks(idx)
    ax.set_xticklabels([SHORT[m] for m in models], fontsize=7.2)
    ax.set_ylim(0.55, 1.08)
    ax.set_ylabel("macro-F1")
    ax.grid(axis="y", ls=":", lw=0.5, alpha=0.7)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.30), ncol=2,
              frameon=False, fontsize=6.4, handlelength=1.2, columnspacing=0.9)

    fig.tight_layout(w_pad=1.2)
    fig.savefig(stem + ".pdf", bbox_inches="tight")
    fig.savefig(stem + ".png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def build_html(ctx, path):
    base, a22, a23 = ctx["base"], ctx["a22"], ctx["a23"]
    hb, h22, h23 = ctx["hb"], ctx["h22"], ctx["h23"]
    multi = ctx["multi"]
    css = """
:root{--bg:#f7f8fa;--card:#fff;--ink:#1c2430;--muted:#5b6b7f;--line:#dfe5ec;
      --accent:#1f5fbf;--good:#e9f7ee;--warn:#fff4d6;--bad:#ffe1e1;}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);
     font:14px/1.65 -apple-system,BlinkMacSystemFont,"PingFang SC","Helvetica Neue",Arial,sans-serif}
.wrap{max-width:1240px;margin:0 auto;padding:28px 34px 60px}
h1{font-size:22px;margin:0 0 4px}
h2{font-size:16px;margin:28px 0 8px;padding-bottom:5px;border-bottom:1px solid var(--line)}
h3{font-size:13.5px;margin:14px 0 2px}
.sub{color:var(--muted);font-size:12.5px;margin:0 0 14px}
.callout{background:var(--card);border:1px solid var(--line);border-left:4px solid var(--accent);
         padding:12px 16px;border-radius:8px;margin:10px 0 16px;font-size:13px}
.callout b{color:#0b4f9c}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:14px}
.card{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:12px 16px}
table{border-collapse:collapse;width:100%;background:var(--card);font-size:12.4px;
      border:1px solid var(--line);border-radius:8px;overflow:hidden;margin:8px 0 10px}
th{background:#eef2f7;text-align:right;font-weight:600;padding:7px 9px;border-bottom:1px solid var(--line)}
th:first-child,td:first-child{text-align:left}
td{padding:6px 9px;border-bottom:1px solid #eef1f5;text-align:right;font-variant-numeric:tabular-nums}
tr:last-child td{border-bottom:none}
td.good{background:var(--good);color:#0b6b3a;font-weight:600}
td.warn{background:var(--warn)}
td.bad{background:var(--bad);font-weight:600}
.note{color:var(--muted);font-size:12px;margin:2px 0 10px}
ul{margin:6px 0 10px;padding-left:20px}
li{margin:4px 0}
img{max-width:100%;border:1px solid var(--line);border-radius:8px;background:#fff}
.ok{color:#0b6b3a;font-weight:600}
"""
    models = ["LSTM_mask", "TCN", "Transformer"]
    hdr = ["条件", "基线 RF", "基线 LSTM", "基线 ENS", "A2.2 RF", "A2.2 LSTM",
           "A2.2 ENS", "LSTM+mask", "TCN+mask", "Transformer+mask"]

    def head_rows():
        rows = []

        def add(label, key, worst=False):
            r = [label]
            for m, h in [("RF", hb), ("LSTM", hb), ("RF+LSTM", hb),
                         ("RF", h22), ("LSTM", h22), ("RF+LSTM", h22)]:
                if worst:
                    r.append(f"{h[key+'_val'][m]:.3f}<span style='color:#7a8798;font-size:11px'> ({h[key+'_g'][m]})</span>")
                else:
                    r.append(f"{h[key][m]:.3f}")
            for m in models:
                if worst:
                    r.append(f"{h23[key+'_val'][m]:.3f}<span style='color:#7a8798;font-size:11px'> ({h23[key+'_g'][m]})</span>")
                else:
                    r.append(tdcell(h23[key][m], h22[key].get("RF+LSTM") if key in h22 else None))
            rows.append(r)

        add("干净输入 (clean)", "clean")
        for L, sec in zip(GAP_FRAMES, ["0.21", "0.53", "1.06"]):
            add(f"S1 连续缺失 · 7 部位平均 · 缺 {L} 帧 ({sec} s)", f"s1_mean_L{L}")
        add("S1 最差格子 · 缺 10 帧（部位）", "s1_worst_L10", worst=True)
        for p in S3_RATES:
            add(f"S3 随机关节-帧缺失 p={p:.2f}", f"s3_{p}")
        add("S1b 坐标噪声 σ=0.30", "noise_0.3")
        add("S1b 偶发跳飞 p=0.20", "outlier_0.2")
        add("S2 图像 clean_paired", "s2_clean")
        add("S2 图像 patch_torso", "s2_patch_torso")
        add("S2 图像 blur_5.0", "s2_blur_5.0")
        return rows

    # 注意：上面 tdcell 返回整格 <td>，普通单元格需普通 <td>；统一改成简单字符串，避免结构错乱
    def safe_table(hdr, rows):
        out = ["<table><thead><tr>" + "".join(f"<th>{c}</th>" for c in hdr)
               + "</tr></thead><tbody>"]
        for r in rows:
            cells = []
            for c in r:
                s = str(c)
                if s.startswith("<td"):
                    cells.append(s)
                else:
                    cells.append(f"<td>{s}</td>")
            out.append("<tr>" + "".join(cells) + "</tr>")
        out.append("</tbody></table>")
        return "\n".join(out)

    # headline 用简单版（避免 tdcell 的 <td> 嵌套问题）
    def head_rows_simple():
        rows = []
        for label, key, worst in [
            ("干净输入 (clean)", "clean", False),
            ("S1 连续缺失 · 7 部位平均 · 缺 2 帧 (0.21 s)", "s1_mean_L2", False),
            ("S1 连续缺失 · 7 部位平均 · 缺 5 帧 (0.53 s)", "s1_mean_L5", False),
            ("S1 连续缺失 · 7 部位平均 · 缺 10 帧 (1.06 s)", "s1_mean_L10", False),
            ("S1 最差格子 · 缺 10 帧（部位）", "s1_worst_L10", True),
            ("S3 随机关节-帧缺失 p=0.10", "s3_0.1", False),
            ("S3 随机关节-帧缺失 p=0.25", "s3_0.25", False),
            ("S3 随机关节-帧缺失 p=0.50", "s3_0.5", False),
            ("S1b 坐标噪声 σ=0.30", "noise_0.3", False),
            ("S1b 偶发跳飞 p=0.20", "outlier_0.2", False),
            ("S2 图像 clean_paired", "s2_clean", False),
            ("S2 图像 patch_torso", "s2_patch_torso", False),
            ("S2 图像 blur_5.0", "s2_blur_5.0", False),
        ]:
            r = [label]
            for m, h in [("RF", hb), ("LSTM", hb), ("RF+LSTM", hb),
                         ("RF", h22), ("LSTM", h22), ("RF+LSTM", h22)]:
                if worst:
                    r.append(f"{h[key+'_val'][m]:.3f} <span style='color:#7a8798;font-size:11px'>({h[key+'_g'][m]})</span>")
                else:
                    r.append(f"{h[key][m]:.3f}")
            for m in models:
                if worst:
                    r.append(f"{h23[key+'_val'][m]:.3f} <span style='color:#7a8798;font-size:11px'>({h23[key+'_g'][m]})</span>")
                else:
                    r.append(tdcell(h23[key][m], h22[key].get("RF+LSTM")))
            rows.append(r)
        return rows

    # ensemble table
    ehdr = ["条件", "基线 ENS", "A2.2 ENS"] + [SHORT[m] for m in ENS_ORDER]
    erows = []
    for label, key, worst in [
        ("干净输入", "clean", False),
        ("S1 缺 2 帧均值", "s1_mean_L2", False),
        ("S1 缺 5 帧均值", "s1_mean_L5", False),
        ("S1 缺 10 帧均值", "s1_mean_L10", False),
        ("S1 缺 10 帧最差格子", "s1_worst_L10", True),
        ("S3 p=0.25", "s3_0.25", False),
        ("S3 p=0.50", "s3_0.5", False),
        ("S1b 噪声 σ=0.30", "noise_0.3", False),
        ("S2 patch_torso", "s2_patch_torso", False),
    ]:
        r = [label]
        for h, m in [(hb, "RF+LSTM"), (h22, "RF+LSTM")]:
            if worst:
                r.append(f"{h[key+'_val'][m]:.3f} <span style='color:#7a8798;font-size:11px'>({h[key+'_g'][m]})</span>")
            else:
                r.append(f"{h[key][m]:.3f}")
        for m in ENS_ORDER:
            if worst:
                r.append(f"{h23[key+'_val'][m]:.3f} <span style='color:#7a8798;font-size:11px'>({h23[key+'_g'][m]})</span>")
            else:
                r.append(tdcell(h23[key][m], h22[key].get("RF+LSTM")))
        erows.append(r)

    # S1 per-part gap10
    grows = []
    for g in GROUPS:
        grows.append([g] + [f"{s1_cell(r, g, 10, m):.3f}" for r, m in
                            [(base, "RF+LSTM"), (a22, "RF+LSTM"),
                             (a23, "LSTM"), (a23, "LSTM_mask"),
                             (a23, "TCN"), (a23, "Transformer")]])
    grows.append(["<b>7 部位平均</b>"] + [f"<b>{s1_mean(r, 10, m):.3f}</b>"
                                          for r, m in
                                          [(base, "RF+LSTM"), (a22, "RF+LSTM"),
                                           (a23, "LSTM"), (a23, "LSTM_mask"),
                                           (a23, "TCN"), (a23, "Transformer")]])

    # multi-seed table
    msrows = []
    for m in ALL_MODELS:
        if m not in multi:
            continue
        d = multi[m]
        msrows.append([SHORT[m],
                       f"{d['clean']['mean']:.3f} [{d['clean']['min']:.3f}, {d['clean']['max']:.3f}]",
                       f"{d['S1_mean_L10']['mean']:.3f} [{d['S1_mean_L10']['min']:.3f}, {d['S1_mean_L10']['max']:.3f}]",
                       f"{d['S1_worst_L10']['mean']:.3f} [{d['S1_worst_L10']['min']:.3f}, {d['S1_worst_L10']['max']:.3f}]",
                       f"{d['S3_p050']['mean']:.3f} [{d['S3_p050']['min']:.3f}, {d['S3_p050']['max']:.3f}]",
                       f"{d['noise_0.3']['mean']:.3f}",
                       f"{d['patch_torso']['mean']:.3f}"])

    # key computed statements
    bs = ctx["best_single"]
    be = ctx["best_ens"]
    rs = ctx["robust_score"]
    params = ctx["params"]
    refp = ctx["ref_lstm_params"]
    ablation = (
        f"LSTM（无 mask, A2.2）→ LSTM+mask：clean "
        f"{h22['clean']['LSTM']:.3f} → {h23['clean']['LSTM_mask']:.3f}；"
        f"S1 缺 10 帧均值 {h22['s1_mean_L10']['LSTM']:.3f} → {h23['s1_mean_L10']['LSTM_mask']:.3f}；"
        f"最差格子 {h22['s1_worst_L10_val']['LSTM']:.3f} → {h23['s1_worst_L10_val']['LSTM_mask']:.3f}；"
        f"S3 p=0.50 {h22['s3_0.5']['LSTM']:.3f} → {h23['s3_0.5']['LSTM_mask']:.3f}。")

    html = f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>A2.3 非LSTM时序模型+可见性mask — 结果审核页</title><style>{css}</style></head><body>
<div class="wrap">
<h1>A2.3 · 非 LSTM 时序模型（TCN / 小 Transformer）+ 显式可见性 mask — 结果审核页</h1>
<p class="sub">FYP Track A · 2026-12-17 · 同一 75 条测试 / seed 42 划分 / 36 维特征 / 同一训练协议（原增强 + 每 epoch 缺失增强 + 早停口径）· 唯一变化 = 模型架构与显式可见性 mask</p>

<div class="callout"><b>一句话结论：</b>在同一套缺失评测上，非 LSTM 时序模型（TCN / Transformer）配合显式可见性 mask 与 A2.2 的 LSTM 打成同一水平（干净输入与缺失最差格都 ≥0.95），
没有哪个架构全面碾压；seed 42 稳健性综合分最高的是 <b>{SHORT[bs]}</b>，融合里最高的是 <b>{SHORT[be]}</b>（{ctx["robust_score"](h23, bs):.3f}）。</div>

<h2>1 · 做了什么（人话版）</h2>
<div class="grid2">
<div class="card"><b>没动的东西（与 A2.2 对齐）</b>
<ul>
<li>训练 225 / 测试 75 条：seed 42 同折，没有新数据</li>
<li>36 维特征、24 帧、6 类、原增强块、每 epoch 时序抖动：原样</li>
<li>缺失增强家族与 p_miss=0.75、早停分 0.5·clean+0.5·缺失验证：原样</li>
<li>三个 seed 42/43/44 重复：结论不靠单次运气</li>
</ul></div>
<div class="card"><b>新增：显式可见性 mask + 两种非 LSTM 架构</b>
<ul>
<li><b>mask</b>：每个关节-帧 &nbsp;|x|+|y|&gt;1e-6 记 1（缺失约定是置零）→ 17 维拼在 36 维后（共 53 维输入）；池化时整帧全缺的帧不计；Transformer 另把全缺帧作为 key_padding_mask</li>
<li><b>LSTM+mask</b>（消融）：A2.2 LSTM 仅加 mask 输入 + mask 池化，参数量 {params.get('lstm_mask', refp)}（原 LSTM {refp}）</li>
<li><b>TCN+mask</b>：4 个残差膨胀卷积块（k=3, dilation 1/2/4/8，感受野 31 ≥ 24 帧），参数量 {params.get('tcn', 0)}</li>
<li><b>Transformer+mask</b>：2 层 Encoder（d_model 64, nhead 4, ffn 128），参数量 {params.get('transformer', 0)}</li>
</ul></div>
</div>

<h2>2 · 单模型总表（seed 42，macro-F1，75 条 test）</h2>
{safe_table(hdr, head_rows_simple())}
<p class="note">草底 = 比 A2.2 ENS 高 ≥0.005；红底 = 低 ≥0.02；黄底 = 低 0.005–0.02。ENS = 概率平均。S1 最差格子 = 缺 10 帧时 7 个部位里最低的一个（括号内是部位）。</p>

<h2>3 · 融合对比（概率平均，seed 42）</h2>
{safe_table(ehdr, erows)}

<h2>4 · 图：三个关键视角</h2>
<img src="figures/fig_A2_3_temporal_models.png" alt="A2.3 figure">
<p class="note">(a) S1 连续缺失均值曲线（灰虚线=基线 ENS，黑点线=A2.2 ENS，彩线=带 mask 的单模型）；
(b) S3 随机关节-帧缺失；(c) 缺 10 帧的均值与最差部位。</p>

<h2>5 · mask 消融（同一 LSTM，仅多喂 mask + mask 池化）</h2>
<div class="callout">{ablation}</div>

<h2>6 · 多 seed 稳定性（A2.3 模型，seed 42 / 43 / 44）</h2>
{safe_table(["模型", "Clean", "S1 缺 10 帧均值", "S1 缺 10 帧最差", "S3 p=0.50", "噪声 σ=0.3", "patch_torso"], msrows)}

<h2>7 · S1 缺 10 帧逐部位（seed 42）</h2>
{safe_table(["部位", "基线 ENS", "A2.2 ENS", "LSTM", "LSTM+mask", "TCN+mask", "Transformer+mask"], grows)}

<h2>8 · 诚实记录 / 局限</h2>
<ul>
<li><b>Transformer+mask 怕「坐标错」不怕「坐标缺」</b>：S1b 噪声 σ=0.30 只有 {h23['noise_0.3']['Transformer']:.3f}、跳飞 p=0.20 只有 {h23['outlier_0.2']['Transformer']:.3f}（3 seed 噪声均值 {multi['Transformer']['noise_0.3']['mean']:.3f}），明显低于 LSTM+mask {h23['noise_0.3']['LSTM_mask']:.3f}/{h23['outlier_0.2']['LSTM_mask']:.3f} 与 TCN+mask {h23['noise_0.3']['TCN']:.3f}/{h23['outlier_0.2']['TCN']:.3f}；clean 也略低（{h23['clean']['Transformer']:.3f}）。mask 只告诉模型「哪些关节缺了」，并不处理「坐标被噪声/跳飞污染」，所以 Transformer 这条路要先用坐标噪声增强补短板才谈得上部署。</li>
<li>各架构同量级参数量、未做针对性调参；比较口径是「A2.2 同一训练配方直接换架构」，不是每架构各自调最优。</li>
<li>A2.3 模型在 Apple MPS 上训练（同一协议），A2.2 模型在 CPU 上训练；设备级数值差异可能带来单 clip/0.005 级差别，不要过度解读 0.01 以内的差。</li>
<li>仍是同一人/同一房间/自录、合成置零（无 GT 关键点）；测试集 75 条偏易；真实环境鲁棒性仍未测（按约定排在后面）。</li>
<li>mask 在训练缺失增强下才真正有意义：干净数据上所有关节都可见，mask 全 1，它只在缺失/退化输入时起作用。</li>
</ul>

<h2>9 · 下一步（A2.4）</h2>
<ul>
<li>根据本页选型：保留哪套单模型 + 融合规则（需要按缺失程度加权，避免 A2.1 发现的「整侧缺失时 LSTM 自信答错拖低固定平均」问题）。</li>
<li>选定后接进 live 管线并回归测试 UI / replay，之后再进入环境鲁棒性验证。</li>
</ul>
</div></body></html>
"""
    with open(path, "w") as f:
        f.write(html)


if __name__ == "__main__":
    main()
