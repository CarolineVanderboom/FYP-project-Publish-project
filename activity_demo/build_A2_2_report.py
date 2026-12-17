# -*- coding: utf-8 -*-
"""
build_A2_2_report.py —— 把 A2.2 评测 JSON 汇总成审阅用报告 + 图 + 长表。

输入：results/fyp_A2_20261217/a2_2/eval_{baseline,missing_seed42,43,44}.json
输出：
  A2_2_results_en.md              英文技术版结果（给 Asad / 报告素材）
  A2_2_review_zh.html            中文白话审核页（人话 + 全部表）
  a2_2_summary.json               机器可读汇总
  a2_2_long.csv                   长表（套件/条件/部位/模型 × baseline/3 seeds）
  figures/fig_A2_2_missing_robustness.{pdf,png}
运行：
  .venv/bin/python activity_demo/build_A2_2_report.py
"""
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT_DIR = os.path.join(ROOT, "results", "fyp_A2_20261217", "a2_2")
FIG_DIR = os.path.join(OUT_DIR, "figures")
sys.path.insert(0, HERE)

GROUPS = ["head", "left_arm", "right_arm", "left_leg", "right_leg",
          "left_side", "right_side"]
GAP_FRAMES = [2, 5, 10]
MODELS = ["RF", "LSTM", "RF+LSTM"]
MLABEL = {"RF": "RF", "LSTM": "LSTM", "RF+LSTM": "ENS"}
COND_ORDER = ["clean", "bright_0.70", "bright_0.40", "bright_0.25",
              "blur_1.5", "blur_3.0", "blur_5.0",
              "patch_torso", "patch_lower", "jpeg_15"]
S3_RATES = [0.10, 0.25, 0.50]
SIGMAS = [0.02, 0.05, 0.10, 0.20, 0.30]
OUT_RATES = [0.02, 0.05, 0.10, 0.20]
SEED_TAGS = ["missing_seed42", "missing_seed43", "missing_seed44"]


def load_evals():
    ev = {}
    for tag in ["baseline"] + SEED_TAGS:
        p = os.path.join(OUT_DIR, f"eval_{tag}.json")
        if os.path.exists(p):
            ev[tag] = json.load(open(p))
    return ev


def mf1(entries, model):
    return float(np.mean([e[model]["macro_f1"] for e in entries]))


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


def noise(res, sigma, model):
    return mf1(res["noise"][str(sigma)], model)


def outlier(res, p, model):
    return mf1(res["outlier"][str(p)], model)


def s2(res, cond, model, key="macro_f1"):
    return res["image"][cond]["models"][model][key]


def headline(res):
    """返回 dict[metric][model] -> float（worst cell 用 value + group 另行记录）。"""
    h = {"clean": {m: res["clean"][m]["macro_f1"] for m in MODELS}}
    for L in GAP_FRAMES:
        h[f"s1_mean_L{L}"] = {m: s1_mean(res, L, m) for m in MODELS}
        h[f"s1_worst_L{L}_val"] = {m: s1_worst(res, L, m)[1] for m in MODELS}
        h[f"s1_worst_L{L}_g"] = {m: s1_worst(res, L, m)[0] for m in MODELS}
    for p in S3_RATES:
        h[f"s3_{p}"] = {m: s3(res, p, m) for m in MODELS}
    h["noise_0.3"] = {m: noise(res, 0.3, m) for m in MODELS}
    h["outlier_0.2"] = {m: outlier(res, 0.2, m) for m in MODELS}
    for c in ["clean", "patch_torso", "blur_5.0", "jpeg_15"]:
        h[f"s2_{c}"] = {m: s2(res, c, m) for m in MODELS}
    return h


def f3(x):
    return f"{x:.3f}"


def f4(x):
    return f"{x:.4f}"


def md_table(headers, rows):
    out = ["| " + " | ".join(headers) + " |",
           "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out)


def html_table(headers, rows, first_col_left=True):
    h = ["<table><thead><tr>" + "".join(f"<th>{c}</th>" for c in headers)
         + "</tr></thead><tbody>"]
    for r in rows:
        h.append("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>")
    h.append("</tbody></table>")
    return "\n".join(h)


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    ev = load_evals()
    base = ev["baseline"]
    seeds = [ev[t] for t in SEED_TAGS if t in ev]
    seed42 = ev.get("missing_seed42")
    if seed42 is None:
        raise SystemExit("missing eval_missing_seed42.json")

    hb, hm = headline(base), headline(seed42)
    hs = [headline(r) for r in seeds] if seeds else []

    # ---------------- summary.json ----------------
    def agg_seed(key, model):
        v = [h[key][model] for h in hs]
        return {"mean": round(float(np.mean(v)), 4),
                "min": round(float(np.min(v)), 4),
                "max": round(float(np.max(v)), 4), "values": [round(x, 4) for x in v]}

    S = {
        "meta": {
            "n_test": base["meta"]["n_test"], "n_train": base["meta"]["n_train"],
            "method": "missing-aware augmentation retrain (RF + LSTM); frozen split/features/hyperparams",
            "seed_tags": SEED_TAGS,
            "eval_tags_present": list(ev),
        },
        "baseline": {"headline": hb},
        "missing_seed42": {"headline": hm},
        "targets": {
            "worst_S1_L10_ENS": {"baseline": round(hb["s1_worst_L10_val"]["RF+LSTM"], 4),
                                  "target": 0.80,
                                  "missing_seed42": round(hm["s1_worst_L10_val"]["RF+LSTM"], 4)},
            "clean_ENS": {"baseline": round(hb["clean"]["RF+LSTM"], 4),
                          "missing_seed42": round(hm["clean"]["RF+LSTM"], 4)},
            "noise_0.3_ENS": {"baseline": round(hb["noise_0.3"]["RF+LSTM"], 4),
                              "missing_seed42": round(hm["noise_0.3"]["RF+LSTM"], 4)},
        },
        "multi_seed": {
            "S1_mean_L10_ENS": agg_seed("s1_mean_L10", "RF+LSTM"),
            "S1_worst_L10_ENS": agg_seed("s1_worst_L10_val", "RF+LSTM"),
            "S3_p050_ENS": agg_seed("s3_0.5", "RF+LSTM"),
            "S3_p050_LSTM": agg_seed("s3_0.5", "LSTM"),
            "clean_ENS": agg_seed("clean", "RF+LSTM"),
            "clean_LSTM": agg_seed("clean", "LSTM"),
            "clean_RF": agg_seed("clean", "RF"),
            "noise_0.3_ENS": agg_seed("noise_0.3", "RF+LSTM"),
            "patch_torso_ENS": agg_seed("s2_patch_torso", "RF+LSTM"),
        },
    }
    with open(os.path.join(OUT_DIR, "a2_2_summary.json"), "w") as f:
        json.dump(S, f, indent=1)

    # ---------------- long csv ----------------
    rows_csv = []

    def val_of(res, suite, cond, group, m):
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
        raise KeyError(suite)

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
    for suite, cond, group in grid:
        for m in MODELS:
            rec = {"suite": suite, "condition": cond, "group": group, "model": m,
                   "baseline": round(val_of(base, suite, cond, group, m), 4),
                   "missing_seed42": round(val_of(seed42, suite, cond, group, m), 4)}
            rec["delta_seed42"] = round(rec["missing_seed42"] - rec["baseline"], 4)
            vals = [val_of(r, suite, cond, group, m) for r in seeds]
            rec["missing_seed_mean"] = round(float(np.mean(vals)), 4)
            rec["missing_seed_min"] = round(float(np.min(vals)), 4)
            rec["missing_seed_max"] = round(float(np.max(vals)), 4)
            rows_csv.append(rec)
    fields = ["suite", "condition", "group", "model", "baseline", "missing_seed42",
              "delta_seed42", "missing_seed_mean", "missing_seed_min", "missing_seed_max"]
    with open(os.path.join(OUT_DIR, "a2_2_long.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows_csv)

    # ---------------- figure ----------------
    make_figure(base, seed42, hs, os.path.join(FIG_DIR, "fig_A2_2_missing_robustness"))

    # ---------------- English markdown ----------------
    md = []
    md.append("# A2.2 — Missing-aware augmentation retraining (RF + LSTM): results\n")
    md.append(f"**FYP Track A · Work package A2.2 · 2026-12-17**  \n"
              f"Same 75 test clips, same split (seed 42, 225/75), same features (36-d), "
              f"same model architectures/hyper-parameters and same original augmentation "
              f"blocks as the frozen baseline (v8.11). The only change is the added "
              f"**temporal missing-keypoint augmentation** (training fold only).\n")
    md.append("## 1. What changed\n")
    md.append("- **Missing augmentation families** (`activity_demo/missing_aug.py`), "
              "label-preserving on the 225 training clips only:\n"
              "  1. single / double body-part contiguous gap (2–24 frames, random start)  \n"
              "  2. heavy gap: one side / arm / leg missing 8–24 frames (~0.8–2.5 s)  \n"
              "  3. random per-joint-frame missing p ∈ {0.10, 0.25, 0.50}  \n"
              "  4. combo: contiguous gap + 25% random joint missing")
    md.append("- **RF**: 6 extra randomly missing copies per training clip "
              "(3122 → 4472 training samples), otherwise identical "
              "(300 trees, balanced, seed 42, same original augmentation blocks).")
    md.append("- **LSTM**: each epoch, 75% of the temporal-jittered training batch "
              "gets one random missing family; checkpoint selected by "
              "0.5·val_clean + 0.5·mean(6 fixed missing-val views); otherwise identical "
              "(hidden 64 × 2, lr 1e-3, dropout 0.3, 600 epochs, patience 120).")
    md.append("- **Equivalence check**: with `--no-missing-aug`, retraining reproduces the "
              "frozen baseline exactly (RF probabilities max |diff| = 0.0; LSTM test "
              "predictions 0/75 differ).")
    md.append("")
    md.append("## 2. Headline (seed 42, macro-F1 on the 75 test clips)\n")
    hdr = ["Condition", "Base RF", "New RF", "Base LSTM", "New LSTM", "Base ENS", "New ENS"]
    rows = []

    def row_md(label, key, worst=False):
        r = [label]
        for m in MODELS:
            for tag in ["base", "new"]:
                h = hb if tag == "base" else hm
                if worst:
                    r.append(f"{h[key + '_val'][m]:.3f} ({h[key + '_g'][m]})")
                else:
                    r.append(f"{h[key][m]:.3f}")
        rows.append(r)

    row_md("Clean (feature space)", "clean")
    for L, sec in zip(GAP_FRAMES, ["0.21", "0.53", "1.06"]):
        row_md(f"S1 dropout mean, gap {L} f ({sec} s)", f"s1_mean_L{L}")
    row_md("S1 worst cell, gap 10 f (group)", "s1_worst_L10", worst=True)
    for p in S3_RATES:
        row_md(f"S3 random joint missing p={p:.2f}", f"s3_{p}")
    row_md("S1b noise σ=0.30", "noise_0.3")
    row_md("S1b outlier p=0.20", "outlier_0.2")
    row_md("S2 image clean_paired", "s2_clean")
    row_md("S2 image patch_torso", "s2_patch_torso")
    md.append(md_table(hdr, rows))
    md.append("\nENS = probability average of RF and LSTM (live `both`). "
              "S1 grid = 7 body-part groups × gaps {2,5,10} f × 5 fixed starts; "
              "worst cell = minimum over the 7 group means at gap 10 f.\n")

    md.append("## 3. S1 structured dropout — full comparison at gap 10 f (1.06 s)\n")
    hdr = ["Body part", "Base RF", "New RF", "Base LSTM", "New LSTM", "Base ENS", "New ENS"]
    rows = []
    for g in GROUPS:
        rows.append([g] + [f"{s1_cell(r, g, 10, m):.3f}" for m in MODELS for r in (base, seed42)])
    rows.append(["**mean over 7 groups**"]
                + [f"{s1_mean(r, 10, m):.3f}" for m in MODELS for r in (base, seed42)])
    md.append(md_table(hdr, rows))
    md.append("")
    md.append("Gap 2 f and gap 5 f means (over 7 groups):\n")
    hdr2 = ["Gap", "Base RF", "New RF", "Base LSTM", "New LSTM", "Base ENS", "New ENS"]
    rows2 = []
    for L in [2, 5]:
        rows2.append([f"{L} f"] + [f"{s1_mean(r, L, m):.3f}" for m in MODELS for r in (base, seed42)])
    md.append(md_table(hdr2, rows2))
    md.append("")

    md.append("## 4. S3 random per-joint-frame missing (new in A2.2)\n")
    hdr = ["p (per joint-frame)", "Base RF", "New RF", "Base LSTM", "New LSTM", "Base ENS", "New ENS"]
    rows = []
    for p in S3_RATES:
        rows.append([f"{p:.2f}"] + [f"{s3(r, p, m):.3f}" for m in MODELS for r in (base, seed42)])
    md.append(md_table(hdr, rows))
    md.append("")

    md.append("## 5. S1b regression guard — wrong coordinates (not missing)\n")
    rows = []
    for s in SIGMAS:
        rows.append([f"noise σ={s:.2f}"] + [f"{noise(r, s, m):.3f}" for m in MODELS for r in (base, seed42)])
    for p in OUT_RATES:
        rows.append([f"outlier p={p:.2f}"] + [f"{outlier(r, p, m):.3f}" for m in MODELS for r in (base, seed42)])
    md.append(md_table(["Condition", "Base RF", "New RF", "Base LSTM", "New LSTM", "Base ENS", "New ENS"], rows))
    md.append("")

    md.append("## 6. S2 image-level degradation (cached YOLO re-runs, 75 test clips)\n")
    hdr = ["Condition", "Ans. rate", "Coverage", "Base RF", "New RF", "Base LSTM", "New LSTM", "Base ENS", "New ENS"]
    rows = []
    for c in COND_ORDER:
        e = base["image"][c]
        rows.append([c, f"{e['answer_rate']:.2f}", f"{e['frame_coverage']:.3f}"]
                    + [f"{s2(r, c, m):.3f}" for m in MODELS for r in (base, seed42)])
    md.append(md_table(hdr, rows))
    md.append("Answer rate / frame coverage are model-independent (from the cached "
              "detector+tracker run) and identical to A2.1.\n")

    md.append("## 7. Multi-seed stability (new method, seeds 42 / 43 / 44)\n")
    ms = S["multi_seed"]
    rows = []
    for k, label in [("clean_ENS", "Clean ENS"), ("clean_LSTM", "Clean LSTM"),
                     ("clean_RF", "Clean RF"),
                     ("S1_mean_L10_ENS", "S1 gap 10 f mean (ENS)"),
                     ("S1_worst_L10_ENS", "S1 gap 10 f worst cell (ENS)"),
                     ("S3_p050_ENS", "S3 p=0.50 (ENS)"),
                     ("S3_p050_LSTM", "S3 p=0.50 (LSTM)"),
                     ("noise_0.3_ENS", "S1b noise σ=0.30 (ENS)"),
                     ("patch_torso_ENS", "S2 patch_torso (ENS)")]:
        d = ms[k]
        rows.append([label, f"{d['mean']:.3f} [{d['min']:.3f}, {d['max']:.3f}]",
                     " / ".join(f"{v:.3f}" for v in d["values"])])
    md.append(md_table(["Metric", "Mean [min, max]", "Seeds 42 / 43 / 44"], rows))
    md.append("")

    md.append("## 8. Honest notes / residual issues\n")
    md.append("- **RF alone on clean dipped 1.000 → 0.971** (macro-F1): two low-margin clips "
              "flip (biceps_curl_047, confidence 0.41 in baseline → standing; squat_028, 0.50 → "
              "arms_raised). The ensemble clean = 1.000 and LSTM clean = 1.000; RF is no longer "
              "the sole safety net on clean, and the RF clean gap is reproducible across "
              "seeds/copy counts (any missing augmentation flips the same two borderline clips).")
    md.append("- **S3 p=0.50** is still the hardest non-contiguous case for LSTM (0.950); "
              "ENS 0.961 thanks to RF 0.987.")
    md.append("- **S2 blur_3.0 / blur_5.0** ENS slightly lower than baseline "
              "(0.975 vs 0.989; 0.971 vs 0.974); patch_torso improved strongly "
              "(0.934 → 0.987), brightness/JPEG equal or better. All are within a few clips.")
    md.append("- Same subject(s), same room/clothing, synthetic zeros (no GT keypoints); "
              "still 75 easy self-recorded test clips. Real-environment robustness is the "
              "next optional step (after this review).")
    md.append("")
    md.append("## 9. Target check (from A2.1 contract)\n")
    md.append("- worst cell (S1 gap 10 f, ENS): 0.566 → **0.975** (target ≥ 0.80) — PASS  \n"
              "- clean not drop (ENS): 0.989 → **1.000** — PASS (RF alone: 1.000 → 0.971, see §8)  \n"
              "- S1b guard: noise σ=0.30 ENS 0.953 → **0.963**; RF 0.798 → **0.832**; "
              "outlier p=0.20 unchanged/equal — PASS")
    md.append("")
    md.append("## 10. Next (A2.3)\n")
    md.append("- Implement a non-LSTM temporal model (TCN or small Transformer) with a "
              "visibility mask + confidence-weighted pooling; compare on the same 21-cell S1 grid, "
              "S3, S1b and S2 caches; then choose what goes into the live pipeline.")
    with open(os.path.join(OUT_DIR, "A2_2_results_en.md"), "w") as f:
        f.write("\n".join(md) + "\n")

    # ---------------- Chinese review HTML ----------------
    build_html(base, seed42, hb, hm, S, os.path.join(OUT_DIR, "A2_2_review_zh.html"))
    print("[保存] A2_2_results_en.md, A2_2_审核页_中文.html, a2_2_summary.json, a2_2_long.csv, figure")


def make_figure(base, new, seeds, stem):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 8.6, "axes.titlesize": 9.4,
                         "axes.labelsize": 8.6, "legend.fontsize": 8.0,
                         "pdf.fonttype": 42, "ps.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False})
    C_BASE, C_NEW = "#8a94a6", "#009E73"
    fig, axes = plt.subplots(1, 3, figsize=(10.6, 3.35))

    # (a) S1 mean macro-F1 vs gap, ENS; error bar = std across 7 groups
    ax = axes[0]
    xs = [0] + GAP_FRAMES
    lines = []
    for res, col, mk, lab, ls in [(base, C_BASE, "o", "baseline (frozen v8.11)", "--"),
                                  (new, C_NEW, "^", "missing-aware retrain", "-")]:
        ys = [res["clean"]["RF+LSTM"]["macro_f1"]]
        es = [0.0]
        for L in GAP_FRAMES:
            vals = [s1_cell(res, g, L, "RF+LSTM") for g in GROUPS]
            ys.append(float(np.mean(vals)))
            es.append(float(np.std(vals, ddof=1)))
        eb = ax.errorbar(xs, ys, yerr=es, color=col, marker=mk, ms=4.8, lw=1.6,
                         capsize=2.5, ls=ls, label=lab)
        lines.append(eb)
    ax.set_title("(a) S1 contiguous joint dropout (ENS)")
    ax.set_xlabel("gap length (resampled frames; 2/5/10 ≈ 0.2/0.5/1.0 s)")
    ax.set_ylabel("macro-F1 (75 test clips)")
    ax.set_xticks(xs)
    ax.set_xticklabels(["clean", "2", "5", "10"])
    ax.set_ylim(0.45, 1.025)
    ax.grid(axis="y", ls=":", lw=0.5, alpha=0.7)

    # (b) gap 10 per body part, ENS grouped bars
    ax = axes[1]
    idx = np.arange(len(GROUPS))
    w = 0.38
    vb = [s1_cell(base, g, 10, "RF+LSTM") for g in GROUPS]
    vn = [s1_cell(new, g, 10, "RF+LSTM") for g in GROUPS]
    ax.bar(idx - w / 2, vb, width=w, color=C_BASE, label="baseline")
    ax.bar(idx + w / 2, vn, width=w, color=C_NEW, label="missing-aware")
    for i, (a_, b_) in enumerate(zip(vb, vn)):
        ax.text(i - w / 2, a_ + 0.012, f"{a_:.2f}", ha="center", va="bottom",
                fontsize=5.8, rotation=90)
        ax.text(i + w / 2, b_ + 0.012, f"{b_:.2f}", ha="center", va="bottom",
                fontsize=5.8, rotation=90)
    ax.set_title("(b) S1 gap 10 f (1.06 s) by body part (ENS)")
    ax.set_xticks(idx)
    ax.set_xticklabels(["head", "L arm", "R arm", "L leg", "R leg", "L side", "R side"],
                       fontsize=7.4)
    ax.set_ylabel("macro-F1")
    ax.set_ylim(0.45, 1.14)
    ax.grid(axis="y", ls=":", lw=0.5, alpha=0.7)

    # (c) S3 random joint missing ENS
    ax = axes[2]
    idx = np.arange(len(S3_RATES))
    vb = [s3(base, p, "RF+LSTM") for p in S3_RATES]
    vn = [s3(new, p, "RF+LSTM") for p in S3_RATES]
    ax.bar(idx - w / 2, vb, width=w, color=C_BASE, label="baseline")
    ax.bar(idx + w / 2, vn, width=w, color=C_NEW, label="missing-aware")
    for i, (a_, b_) in enumerate(zip(vb, vn)):
        ax.text(i - w / 2, a_ + 0.015, f"{a_:.2f}", ha="center", va="bottom", fontsize=6.4)
        ax.text(i + w / 2, b_ + 0.015, f"{b_:.2f}", ha="center", va="bottom", fontsize=6.4)
    ax.set_title("(c) S3 random per-joint-frame missing (ENS)")
    ax.set_xticks(idx)
    ax.set_xticklabels([f"p={p:.2f}" for p in S3_RATES])
    ax.set_xlabel("missing probability per joint-frame")
    ax.set_ylim(0.0, 1.14)
    ax.grid(axis="y", ls=":", lw=0.5, alpha=0.7)

    handles = [lines[0], lines[1]]
    labels = ["baseline (frozen v8.11)", "missing-aware retrain"]
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, -0.015))
    fig.tight_layout(w_pad=1.1, rect=(0, 0.06, 1, 1))
    fig.savefig(stem + ".pdf", bbox_inches="tight")
    fig.savefig(stem + ".png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def build_html(base, new, hb, hm, S, path):
    css = """
:root{--bg:#f7f8fa;--card:#fff;--ink:#1c2430;--muted:#5b6b7f;--line:#dfe5ec;
      --accent:#1f5fbf;--good:#e9f7ee;--warn:#fff4d6;--bad:#ffe1e1;}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);
     font:14px/1.65 -apple-system,BlinkMacSystemFont,"PingFang SC","Helvetica Neue",Arial,sans-serif}
.wrap{max-width:1180px;margin:0 auto;padding:28px 34px 60px}
h1{font-size:22px;margin:0 0 4px}
h2{font-size:16px;margin:28px 0 8px;padding-bottom:5px;border-bottom:1px solid var(--line)}
.sub{color:var(--muted);font-size:12.5px;margin:0 0 14px}
.callout{background:var(--card);border:1px solid var(--line);border-left:4px solid var(--accent);
         padding:12px 16px;border-radius:8px;margin:10px 0 16px;font-size:13px}
.callout b{color:#0b4f9c}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:14px}
.card{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:12px 16px}
table{border-collapse:collapse;width:100%;background:var(--card);font-size:12.6px;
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
.tag{display:inline-block;background:#e8f1fd;color:#13468b;border-radius:999px;
     padding:1px 9px;font-size:11.5px;margin-right:6px}
img{max-width:100%;border:1px solid var(--line);border-radius:8px;background:#fff}
.ok{color:#0b6b3a;font-weight:600}
.bad-t{color:#b3261e;font-weight:600}
"""
    def cell(a, b, lower_better=False):
        """数字单元格：有改善给绿底。"""
        d = b - a
        good = d > 0.005 if not lower_better else d < -0.005
        return f"{a:.3f} → {b:.3f}", ("good" if good else "")

    # headline table rows: (label, key, worst=False)
    head_rows = []

    def add_row(label, key, worst=False, note=""):
        tds = [f"{label}{note}"]
        for m in MODELS:
            for tag, h in [("b", hb), ("n", hm)]:
                if worst:
                    tds.append(f"{h[key+'_val'][m]:.3f}<span style='color:#7a8798;font-size:11px'> ({h[key+'_g'][m]})</span>")
                else:
                    tds.append(f"{h[key][m]:.3f}")
        head_rows.append(tds)

    add_row("干净输入 (clean)", "clean")
    for L, sec in zip(GAP_FRAMES, ["0.21", "0.53", "1.06"]):
        add_row(f"S1 连续缺失 · 7 部位平均 · 缺 {L} 帧 ({sec} s)", f"s1_mean_L{L}")
    add_row("S1 最差格子 · 缺 10 帧（部位）", "s1_worst_L10", worst=True)
    for p in S3_RATES:
        add_row(f"S3 随机关节-帧缺失 p={p:.2f}", f"s3_{p}")
    add_row("S1b 坐标噪声 σ=0.30", "noise_0.3")
    add_row("S1b 偶发跳飞 p=0.20", "outlier_0.2")
    add_row("S2 图像级 clean_paired", "s2_clean")
    add_row("S2 图像级 patch_torso（最差图退化）", "s2_patch_torso")

    # S1 gap10 table
    s1_rows = []
    for g in GROUPS:
        r = [g]
        for m in MODELS:
            for res in (base, new):
                r.append(f"{s1_cell(res, g, 10, m):.3f}")
        s1_rows.append(r)
    s1_rows.append(["<b>7 部位平均</b>"]
                   + [f"<b>{s1_mean(res, 10, m):.3f}</b>" for m in MODELS for res in (base, new)])

    # S3 table
    s3_rows = []
    for p in S3_RATES:
        r = [f"p = {p:.2f}"]
        for m in MODELS:
            for res in (base, new):
                r.append(f"{s3(res, p, m):.3f}")
        s3_rows.append(r)

    # S1b table compact
    s1b_rows = []
    for s in SIGMAS:
        r = [f"噪声 σ={s:.2f}"]
        for m in MODELS:
            for res in (base, new):
                r.append(f"{noise(res, s, m):.3f}")
        s1b_rows.append(r)
    for p in OUT_RATES:
        r = [f"跳飞 p={p:.2f}"]
        for m in MODELS:
            for res in (base, new):
                r.append(f"{outlier(res, p, m):.3f}")
        s1b_rows.append(r)

    # S2 table
    s2_rows = []
    for c in COND_ORDER:
        e = base["image"][c]
        s2_rows.append([c, f"{e['answer_rate']:.2f}", f"{e['frame_coverage']:.3f}"]
                       + [f"{s2(res, c, m):.3f}" for m in MODELS for res in (base, new)])

    # multiseed table
    ms = S["multi_seed"]
    ms_rows = []
    for k, lab in [("clean_ENS", "Clean (ENS)"), ("clean_LSTM", "Clean (LSTM)"),
                   ("clean_RF", "Clean (RF)"),
                   ("S1_mean_L10_ENS", "S1 缺 10 帧 · 均值 (ENS)"),
                   ("S1_worst_L10_ENS", "S1 缺 10 帧 · 最差 (ENS)"),
                   ("S3_p050_ENS", "S3 p=0.50 (ENS)"),
                   ("S3_p050_LSTM", "S3 p=0.50 (LSTM)"),
                   ("noise_0.3_ENS", "噪声 σ=0.30 (ENS)"),
                   ("patch_torso_ENS", "图像 patch_torso (ENS)")]:
        d = ms[k]
        ms_rows.append([lab, f"{d['mean']:.3f} [{d['min']:.3f}, {d['max']:.3f}]",
                        " / ".join(f"{v:.3f}" for v in d["values"])])

    hdr6 = ["条件", "基线 RF", "新 RF", "基线 LSTM", "新 LSTM", "基线 ENS", "新 ENS"]
    hdr7 = ["部位", "基线 RF", "新 RF", "基线 LSTM", "新 LSTM", "基线 ENS", "新 ENS"]

    html = f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>A2.2 缺失增广重训 — 结果审核页</title><style>{css}</style></head><body>
<div class="wrap">
<h1>A2.2 · 缺失关键点增广重训（RF + LSTM）— 结果审核页</h1>
<p class="sub">FYP Track A · 2026-12-17 · 同一 75 条测试片段、同一划分(seed 42, 225/75)、同一 36 维特征、同一模型结构与超参；唯一变化 = 训练时新增「时序关键点缺失」增强</p>

<div class="callout"><b>一句话结论：</b>只给训练集加了「模拟关键点缺失」这一件事，所有缺失场景都从「崩」变成「基本不掉」：
最惨的<b>整侧（同侧手+腿）连续缺 1 秒</b>从 <b>0.566 → 0.975</b>（目标 ≥0.80）；<b>随机每关节帧缺 50%</b> 从 <b>0.357 → 0.961</b>；
集合模型干净输入 <b>0.989 → 1.000</b>。代价：RF 单独在 clean 上 1.000 → 0.971（2 条边界片段翻转，见第 6 节）。</div>

<h2>1 · 到底改了什么（人话版）</h2>
<div class="grid2">
<div class="card"><b>没动的东西（对照公平性）</b>
<ul>
<li>训练 225 条 / 测试 75 条：原样，seed 42</li>
<li>36 维特征、24 帧、6 类：原样</li>
<li>RF 300 树 balanced；LSTM hidden 64×2 层、lr 1e-3、dropout 0.3、600 epoch：原样</li>
<li>原有的一堆增强（镜像、比例抖动、腿/头缺失整段置零…）：原样保留</li>
<li>冻结 baseline 模型文件：没动；新模型另存</li>
</ul></div>
<div class="card"><b>唯一新增：训练时「随机缺关键点」</b>
<ul>
<li>4 种缺失家族（只作用于训练折）：① 单个/两个部位连续缺 2–24 帧、随机起点；② 整侧/单臂/单腿连续缺 8–24 帧；③ 每关节-帧独立缺失 10%/25%/50%；④ ①+25% 随机缺失叠加</li>
<li>RF：每条训练 clip 加 <b>6 份</b>不同缺失副本（3122 → 4472 条）</li>
<li>LSTM：每个 epoch 对 75% 的训练样本叠一次随机缺失；早停看「干净验证 + 固定缺失验证」平均分</li>
<li><b>实现等价性检查</b>：关掉新增强重训 → 与冻结 baseline 逐条预测完全一致（RF 概率差 0.0；LSTM 0/75 条不同）</li>
</ul></div>
</div>

<h2>2 · 总表：基线 vs 新方法（seed 42，macro-F1，75 条 test）</h2>
{html_table(hdr6, head_rows)}
<p class="note">ENS = RF 与 LSTM 概率平均（live 默认 <code>both</code>）。S1 网格 = 7 个部位组 × 缺口 2/5/10 帧 × 5 个固定起点；
「最差格子」= 缺口 10 帧时 7 个部位平均分里的最低值（括号内是部位名）。S1b 是「坐标错了/跳飞」而不是缺失，作为「不得变差」的回归护栏。</p>

<h2>3 · 图：三个关键视角</h2>
<img src="figures/fig_A2_2_missing_robustness.png" alt="A2.2 figure">
<p class="note">(a) S1 连续缺失随缺口长度的均值（误差棒 = 7 个部位间标准差），灰虚线 = 基线、绿实线 = 新方法；
(b) 缺口 10 帧（1.06 s）逐部位对比；(c) S3 随机每关节-帧缺失对比。</p>

<h2>4 · S1 连续缺失 · 缺口 10 帧（≈1.06 s）逐部位</h2>
{html_table(hdr7, s1_rows)}
<p class="note">基线软肋全在 <code>left_side</code> / <code>right_side</code>（整侧缺失）：ENS 0.566 / 0.690，甚至低于 RF 单独。新方法把整侧缺 1 秒拉到 0.975。</p>

<h2>5 · S3 随机缺失 &amp; S1b 坐标错误</h2>
<h3 style="font-size:13.5px;margin:14px 0 2px">S3：每个关节-帧独立缺失（A2.2 新增评测）</h3>
{html_table(hdr6, s3_rows)}
<p class="note">基线在 p=0.25 / 0.50 直接崩到 0.570 / 0.357（旧训练从没见过「随机稀疏缺失」）；新方法 0.989 / 0.961。</p>
<h3 style="font-size:13.5px;margin:14px 0 2px">S1b：坐标噪声 / 偶发跳飞（回归护栏，不应变差）</h3>
{html_table(hdr6, s1b_rows)}
<p class="note">噪声 σ=0.30：ENS 0.953 → 0.963，RF 0.798 → 0.832（反而更好）；其余档位持平或更好。</p>

<h2>6 · 诚实的问题 / 仍然存在的不足</h2>
<ul>
<li><b>RF 单独在 clean 上掉了：1.000 → 0.971。</b> 两条边界片段翻转（<code>biceps_curl_047</code>：基线概率仅 0.41，翻成 standing；<code>squat_028</code>：0.50，翻成 arms_raised）。
任何缺失增强量（4/6/8/10/14 份）都会翻这两条；<b>ENS clean = 1.000、LSTM clean = 1.000</b>，所以部署用的「both」没掉，但不能说 RF 单独不掉。</li>
<li><b>S2 高斯模糊略降</b>：blur_3.0 ENS 0.989 → 0.975，blur_5.0 0.974 → 0.971（1–2 条 clip 波动）；<code>patch_torso</code> 反而 0.934 → 0.987；亮度 / JPEG 持平或更好。</li>
<li>S3 p=0.50 的 LSTM 仍只有 0.950（ENS 0.961 靠 RF 0.987 撑住）。</li>
<li>仍是同一人/同一房间/自录、合成置零（没有 GT 关键点）；测试集只有 75 条且偏易。真实环境鲁棒性未测（按约定等审核完再做）。</li>
<li>多 seed（42/43/44）稳定性见下表：结论不是某一次训练的运气。</li>
</ul>

<h2>7 · 多 seed 稳定性（新方法，seed 42 / 43 / 44）</h2>
{html_table(["指标", "均值 [最小, 最大]", "seed 42 / 43 / 44"], ms_rows)}

<h2>8 · S2 图像级退化全表（10 条件，baseline vs 新方法）</h2>
{html_table(["条件", "回答率", "帧覆盖", "基线 RF", "新 RF", "基线 LSTM", "新 LSTM", "基线 ENS", "新 ENS"], s2_rows)}
<p class="note">回答率 / 帧覆盖来自冻结的检测+跟踪缓存，与分类器无关，与 A2.1 完全一致；<code>patch_torso</code> 有 1/75 条 clip 无有效帧，故回答率 0.99、覆盖 0.90。</p>

<h2>9 · 对照 A2.1 定下的目标</h2>
{html_table(["目标", "基线", "新方法 (seed 42)", "结论"], [
 ["最差缺失格子 ≥ 0.80", "0.566 (left_side, 缺 10 帧, ENS)", "0.975", "<span class='ok'>达成</span>"],
 ["clean 不降（ENS）", "0.989", "1.000", "<span class='ok'>达成</span>（RF 单独有 0.971 的小账，§6）"],
 ["S1b 不回退", "噪声 σ=0.3 ENS 0.953；RF 0.798", "ENS 0.963；RF 0.832", "<span class='ok'>达成</span>"],
 ["S3 新评测（无基线目标）", "p=0.5: 0.357", "p=0.5: 0.961", "<span class='ok'>大幅改善</span>"],
])}

<h2>10 · 下一步</h2>
<ul>
<li><b>A2.3</b>：换非 LSTM 时序模型（TCN 或小 Transformer）+ 可见性掩码 + 置信度加权池化，在同一套 S1/S3/S1b/S2 上跟本页结果对比，再决定整合进 live 管线的内容。</li>
<li><b>环境鲁棒性</b>：按你的要求，等这轮审核完再做（先做轻量组合退化还是真实补录，届时再定）。</li>
</ul>
</div></body></html>
"""
    with open(path, "w") as f:
        f.write(html)


if __name__ == "__main__":
    main()
