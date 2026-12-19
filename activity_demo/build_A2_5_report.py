# -*- coding: utf-8 -*-
"""
build_A2_5_report.py —— 把 A2.5 组合像素退化（轻量档 6 + 重档 7）结果汇总成
中文审核页 + 英文结果 + 图 + 汇总 JSON/CSV + README。

输入：results/fyp_A2_20261217/a2_5/data/env_degradation_eval.json（eval_env_degradation.py 生成）
输出（同目录）：
  A2_5_review_zh.html / A2_5_results_en.md / a2_5_summary.json /
  a2_5_table.csv / figures/fig_A2_5_env_degradation.{pdf,png} / README.md

运行：.venv/bin/python activity_demo/build_A2_5_report.py
"""
import csv
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
A25_DIR = os.path.join(ROOT, "results", "fyp_A2_20261217", "a2_5")
DATA_DIR = os.path.join(A25_DIR, "data")
FIG_DIR = os.path.join(A25_DIR, "figures")
EVAL_JSON = os.path.join(DATA_DIR, "env_degradation_eval.json")
S2_JSON = os.path.join(ROOT, "results", "image_degradation_20261216",
                       "data", "image_degradation_eval.json")

CLASSES = ["standing", "arms_raised", "squat", "biceps_curl",
           "shoulder_press", "jumping_jack"]
LIGHT = ["dim_blur", "dim_noise", "warm_dim", "lowres_jpeg",
         "dim_patch_lower", "stack_mild"]
HEAVY = ["stack_heavy", "dark_blur", "noise_lowres", "dim_patch_torso",
         "heavy_patch_lower", "overexposed", "stack_heavy_patch"]
COMBOS = LIGHT + HEAVY
CONDS = ["clean"] + COMBOS
TIER_ZH = {"clean": "—", **{c: "轻" for c in LIGHT}, **{c: "重" for c in HEAVY}}
TIER_EN = {"clean": "-", **{c: "light" for c in LIGHT}, **{c: "heavy" for c in HEAVY}}

COMBO_DEF_ZH = {
    "clean": "原帧（复用 S2 clean_paired）",
    "dim_blur": "亮度 ×0.50 → 高斯模糊 σ=2.0（室内偏暗 + 镜头虚/脏）",
    "dim_noise": "亮度 ×0.45 → 高斯传感器噪声 σ=10（暗光 + 摄像头噪点）",
    "warm_dim": "BGR 增益 (0.75, 0.90, 1.12) → 亮度 ×0.85（暖色灯偏色 + 略暗）",
    "lowres_jpeg": "0.5× 降采样→放大 → JPEG q=30（低清摄像头/距离 + 压缩）",
    "dim_patch_lower": "亮度 ×0.55 → 膝/踝灰块（同 S2 patch_lower）→ JPEG q=25",
    "stack_mild": "亮度 ×0.60 → 模糊 σ=1.5 → 噪声 σ=8 → JPEG q=30（四个轻档叠加）",
    "stack_heavy": "亮度 ×0.35 → 模糊 σ=3.0 → 噪声 σ=18 → JPEG q=15 → 0.5× 低清（五重叠加）",
    "dark_blur": "亮度 ×0.22 → 模糊 σ=4.5 → JPEG q=15（极暗 + 强虚焦 + 重压缩）",
    "noise_lowres": "亮度 ×0.30 → 噪声 σ=28 → 0.35× 低清 → JPEG q=10（极暗 + 强噪 + 低清低码率）",
    "dim_patch_torso": "亮度 ×0.40 → 躯干灰块（同 S2 patch_torso）→ 模糊 σ=2.0 → JPEG q=15",
    "heavy_patch_lower": "亮度 ×0.35 → 膝/踝灰块 → 模糊 σ=2.0 → 噪声 σ=12 → JPEG q=15",
    "overexposed": "亮度 ×1.9 → 模糊 σ=2.0 → 噪声 σ=8 → JPEG q=25（过曝/逆光方向）",
    "stack_heavy_patch": "亮度 ×0.35 → 模糊 σ=2.5 → 0.5× 低清 → 膝/踝灰块 → JPEG q=15（最重叠加）",
}
COMBO_DEF_EN = {
    "clean": "identity (reused S2 clean_paired cache)",
    "dim_blur": "brightness x0.50 -> Gaussian blur sigma=2.0 (dim indoor + defocus/dirty lens)",
    "dim_noise": "brightness x0.45 -> additive Gaussian noise sigma=10 (low light + webcam sensor noise)",
    "warm_dim": "BGR gains (0.75,0.90,1.12) -> brightness x0.85 (warm lamp cast + slightly dim)",
    "lowres_jpeg": "0.5x area downscale -> bilinear upscale -> JPEG q=30 (low-res camera / distance + compression)",
    "dim_patch_lower": "brightness x0.55 -> gray patch over knees/ankles (S2 patch_lower) -> JPEG q=25",
    "stack_mild": "brightness x0.60 -> blur sigma=1.5 -> noise sigma=8 -> JPEG q=30 (four mild ops stacked)",
    "stack_heavy": "brightness x0.35 -> blur sigma=3.0 -> noise sigma=18 -> JPEG q=15 -> lowres 0.5x (five ops)",
    "dark_blur": "brightness x0.22 -> blur sigma=4.5 -> JPEG q=15 (very dark + strong defocus + heavy compression)",
    "noise_lowres": "brightness x0.30 -> noise sigma=28 -> lowres 0.35x -> JPEG q=10",
    "dim_patch_torso": "brightness x0.40 -> gray patch over torso (S2 patch_torso) -> blur sigma=2.0 -> JPEG q=15",
    "heavy_patch_lower": "brightness x0.35 -> patch_lower -> blur sigma=2.0 -> noise sigma=12 -> JPEG q=15",
    "overexposed": "brightness x1.9 -> blur sigma=2.0 -> noise sigma=8 -> JPEG q=25 (overexposure / glare direction)",
    "stack_heavy_patch": "brightness x0.35 -> blur sigma=2.5 -> lowres 0.5x -> patch_lower -> JPEG q=15 (heaviest)",
}
SHORT = {
    "clean": "clean", "dim_blur": "dim+blur", "dim_noise": "dim+noise",
    "warm_dim": "warm+dim", "lowres_jpeg": "lowres+jpeg",
    "dim_patch_lower": "dim+patch_low+jpeg", "stack_mild": "stack_mild",
    "stack_heavy": "stack_heavy", "dark_blur": "dark+blur",
    "noise_lowres": "noise+lowres", "dim_patch_torso": "dim+patch_torso+jpeg",
    "heavy_patch_lower": "heavy_patch_lower", "overexposed": "overexposed",
    "stack_heavy_patch": "stack_heavy_patch",
}
XLAB = {
    "clean": "clean", "dim_blur": "dim\n+blur", "dim_noise": "dim\n+noise",
    "warm_dim": "warm\n+dim", "lowres_jpeg": "lowres\n+jpeg",
    "dim_patch_lower": "dim+patchlow\n+jpeg", "stack_mild": "stack\nmild",
    "stack_heavy": "stack\nheavy", "dark_blur": "dark\n+blur",
    "noise_lowres": "noise\n+lowres", "dim_patch_torso": "dim+patch\ntorso+jpeg",
    "heavy_patch_lower": "heavy\npatch_low", "overexposed": "over-\nexposed",
    "stack_heavy_patch": "stack_heavy\n+patch",
}
MODELS_SHOW = [
    ("RF", "冻结 RF"),
    ("LSTM", "冻结 LSTM"),
    ("ENS", "冻结 ENS"),
    ("A24_RF", "A2.4 RF"),
    ("A24_LSTM_mask", "A2.4 LSTM+mask"),
    ("A24_fixed", "A2.4 固定 .5"),
    ("A24_adaptive", "A2.4 自适应 ★"),
]


def md_table(hdr, rows):
    out = ["| " + " | ".join(hdr) + " |",
           "|" + "|".join(["---"] * len(hdr)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out)


def html_table(hdr, rows, raw=False):
    h = ["<table><thead><tr>" + "".join(f"<th>{c}</th>" for c in hdr)
         + "</tr></thead><tbody>"]
    for r in rows:
        cells = []
        for c in r:
            s = str(c)
            cells.append(s if s.startswith("<td") else f"<td>{s}</td>")
        h.append("<tr>" + "".join(cells) + "</tr>")
    h.append("</tbody></table>")
    return "\n".join(h)


def td(v, ref=None, good=0.005, bad=0.02):
    val = float(v)
    if not np.isfinite(val):
        return "<td>—</td>"
    if ref is None:
        return f"<td>{val:.3f}</td>"
    d = val - float(ref)
    if d >= good:
        return f'<td class="good">{val:.3f}</td>'
    if d <= -bad:
        return f'<td class="bad">{val:.3f}</td>'
    return f"<td>{val:.3f}</td>"


def f1(res, c, m):
    v = res["conditions"][c]["models"][m]["macro_f1"]
    return float("nan") if v is None else float(v)


def f1u(res, c, m):
    v = res["conditions"][c]["models"][m]["macro_f1_unanswered_as_error"]
    return float("nan") if v is None else float(v)


def cov(res, c):
    return float(res["conditions"][c]["frame_coverage"])


def mval(res, c, k):
    d = res["conditions"][c].get("missing") or {}
    v = d.get(k, float("nan"))
    return float("nan") if v is None else float(v)


def shift(res, c, k):
    d = res["conditions"][c].get("shift_vs_clean") or {}
    v = d.get(k, float("nan"))
    return float("nan") if v is None else float(v)


def kpconf(res, c):
    v = res["conditions"][c].get("kp_conf_mean")
    return float("nan") if v is None else float(v)


def make_figure(res, stem):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.size": 8.2, "axes.titlesize": 8.8, "axes.labelsize": 7.8,
        "legend.fontsize": 6.9, "xtick.labelsize": 6.2, "ytick.labelsize": 7.2,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    xs = np.arange(len(CONDS))
    xlab = [XLAB[c] for c in CONDS]
    boundary = len(LIGHT) + 0.5  # clean+light 后、heavy 前

    fig, axes = plt.subplots(3, 1, figsize=(10.4, 8.7), sharex=True,
                             gridspec_kw={"height_ratios": [2.3, 1.35, 1.35],
                                          "hspace": 0.22})

    def tone(ax):
        ax.axvspan(boundary, len(CONDS) - 0.5, color="#b03a2e", alpha=0.045, lw=0)
        ax.axvline(boundary, color="#8a94a3", ls=":", lw=0.9)

    # (a) macro-F1 on answered clips
    ax = axes[0]
    tone(ax)
    series = [
        ("ENS", "baseline ENS (frozen)", "#7a8699", "--", "o", 4.2),
        ("A24_fixed", "A2.4 RF+LSTM+mask fixed 0.5/0.5", "#7fb3d5", ":", "^", 4.2),
        ("A24_adaptive", "A2.4 missing-adaptive (seed42) ★", "#0b4f9c", "-", "D", 4.8),
    ]
    for m, lab, col, ls, mk, ms in series:
        ys = [f1(res, c, m) for c in CONDS]
        ax.plot(xs, ys, color=col, ls=ls, marker=mk, ms=ms, lw=1.6, label=lab)
    all_f = [f1(res, c, m) for c in CONDS
             for m in ("ENS", "A24_fixed", "A24_adaptive")]
    all_f = [v for v in all_f if np.isfinite(v)]
    lo_all = min(all_f) if all_f else 0.8
    ax.set_ylim(max(0.0, np.floor((lo_all - 0.10) * 20) / 20), 1.005)
    ax.set_ylabel("macro-F1 (answered clips)")
    ax.set_title("(a) Combined image degradation: macro-F1  (left: light tier, right: heavy tier shaded)")
    ax.grid(axis="y", ls=":", lw=0.5, alpha=0.7)
    ax.legend(loc="lower left", frameon=False, ncol=1)
    for x, c in zip(xs, CONDS):
        nv, nc = res["conditions"][c]["n_verdict"], res["conditions"][c]["n_clips"]
        if nv < nc:
            ax.annotate(f"{nv}/{nc}\nanswered", (x, 0.995), rotation=0,
                        ha="center", va="top", fontsize=5.7, color="#b03a2e",
                        bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=0.5))

    # (b) frame coverage + kp conf
    ax = axes[1]
    tone(ax)
    cv = [100 * cov(res, c) for c in CONDS]
    ax.bar(xs, cv, width=0.58, color="#c9d3df", edgecolor="#8fa1b5", lw=0.7)
    ax.set_ylim(0, 118)
    ax.set_ylabel("frame coverage (%)")
    ax2 = ax.twinx()
    conf = [kpconf(res, c) for c in CONDS]
    ax2.plot(xs, conf, color="#c0392b", marker="s", ms=3.4, lw=1.3)
    lo, hi = np.nanmin(conf), np.nanmax(conf)
    pad = max(0.02, (hi - lo) * 0.35)
    ax2.set_ylim(max(0.0, lo - pad), min(1.0, hi + pad))
    ax2.set_ylabel("mean keypoint conf", color="#c0392b")
    ax2.tick_params(axis="y", colors="#c0392b")
    ax2.spines["right"].set_visible(True)
    ax2.spines["right"].set_color("#c0392b")
    for x, v in zip(xs, cv):
        ax2.text(x, (v + 2.0) / 118.0, f"{v:.0f}", ha="center", va="bottom", fontsize=5.8,
                 color="#34495e", transform=ax2.get_xaxis_transform(), zorder=6,
                 bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=0.4))
    ax.set_title("(b) Detection coverage and keypoint confidence")
    ax.grid(axis="y", ls=":", lw=0.5, alpha=0.6)

    # (c) missing exposure & fusion weight
    ax = axes[2]
    tone(ax)
    mm = [100 * mval(res, c, "joint_frame_missing_ratio_mean") for c in CONDS]
    mm_plot = [0.0 if not np.isfinite(v) else v for v in mm]
    ax.bar(xs, mm_plot, width=0.58, color="#d6eadf", edgecolor="#6aa989", lw=0.7,
           label="mean window missing ratio m (%)")
    for x, v in zip(xs, mm_plot):
        if v > 0:
            ax.text(x, v + 0.6, f"{v:.0f}" if v >= 10 else f"{v:.1f}",
                    ha="center", va="bottom", fontsize=5.8, color="#1d6b4c",
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=0.3))
    ax.axhline(30, color="#b9770e", ls="--", lw=0.9)
    ax.text(len(CONDS) - 0.55, 30.8, "w_rf starts rising (m=0.30)", ha="right",
            va="bottom", fontsize=6.1, color="#b9770e")
    top = max(40.0, max(mm_plot) * 1.35 if mm_plot else 40.0)
    ax.set_ylim(0, top)
    ax.set_ylabel("missing joint-frames (%)")
    ax3 = ax.twinx()
    w = [mval(res, c, "w_rf_mean") for c in CONDS]
    w_plot = [0.5 if not np.isfinite(v) else v for v in w]
    ax3.plot(xs, w_plot, color="#1f5fbf", marker="D", ms=3.4, lw=1.3)
    ax3.set_ylim(0.48, max(0.62, max(w_plot) + 0.05))
    ax3.set_ylabel("mean w_rf", color="#1f5fbf")
    ax3.tick_params(axis="y", colors="#1f5fbf")
    ax3.spines["right"].set_visible(True)
    ax3.spines["right"].set_color("#1f5fbf")
    ax.set_title("(c) Induced keypoint missing and adaptive RF weight")
    ax.grid(axis="y", ls=":", lw=0.5, alpha=0.6)

    ax.set_xticks(xs)
    ax.set_xticklabels(xlab)
    ax.set_xlabel("condition (clean + 6 light-tier + 7 heavy-tier combined pixel degradations)")
    ax.set_xlim(-0.55, len(CONDS) - 0.45)

    for ext in ("pdf", "png"):
        fig.savefig(f"{stem}.{ext}", bbox_inches="tight",
                    dpi=200 if ext == "png" else None)
    plt.close(fig)


def main():
    res = json.load(open(EVAL_JSON))
    old_env = json.load(open(S2_JSON)) if os.path.exists(S2_JSON) else None
    os.makedirs(FIG_DIR, exist_ok=True)

    # ---------- 汇总 JSON + 表 CSV ----------
    summary = {
        "track": "FYP A2.5 environment robustness (light + heavy combined degradations)",
        "date": "2026-12-18 light tier; 2026-12-19 heavy tier",
        "n_test": 75,
        "tiers": {"light": LIGHT, "heavy": HEAVY},
        "conditions": {},
        "contrasts": {},
        "meta": res["meta"],
    }
    for c in CONDS:
        d = res["conditions"][c]
        summary["conditions"][c] = {
            "tier": TIER_ZH[c] if c != "clean" else "clean",
            "n_verdict": d["n_verdict"],
            "frame_coverage": round(d["frame_coverage"], 4),
            "kp_conf_mean": None if d["kp_conf_mean"] is None else round(d["kp_conf_mean"], 4),
            "missing_ratio_m_mean": round(mval(res, c, "joint_frame_missing_ratio_mean"), 4),
            "w_rf_mean": round(mval(res, c, "w_rf_mean"), 4),
            "w_rf_share_gt_0.5": round(mval(res, c, "w_rf_share_gt_0.5"), 4),
            "shift_median_sw": round(shift(res, c, "joint_frame_median_sw"), 4),
            "shift_p90_sw": round(shift(res, c, "joint_frame_p90_sw"), 4),
            "high_conf_frac_gt_0.5sw": round(
                shift(res, c, "high_conf_frac_gt_0.5sw"), 4),
            "macro_f1": {m: (None if d["models"][m]["macro_f1"] is None
                             else round(d["models"][m]["macro_f1"], 4))
                         for m in d["models"]},
            "macro_f1_unanswered_as_error": {
                m: round(d["models"][m]["macro_f1_unanswered_as_error"], 4)
                for m in d["models"]},
        }
    for c in COMBOS:
        summary["contrasts"][c] = {
            "adaptive_minus_ENS_answered": round(
                f1(res, c, "A24_adaptive") - f1(res, c, "ENS"), 4),
            "adaptive_minus_ENS_unanswered": round(
                f1u(res, c, "A24_adaptive") - f1u(res, c, "ENS"), 4),
            "adaptive_minus_fixed_answered": round(
                f1(res, c, "A24_adaptive") - f1(res, c, "A24_fixed"), 4),
        }
    with open(os.path.join(A25_DIR, "a2_5_summary.json"), "w") as f:
        json.dump(summary, f, indent=1, ensure_ascii=False)

    with open(os.path.join(A25_DIR, "a2_5_table.csv"), "w", newline="") as f:
        w = csv.writer(f)
        hdr = ["condition", "tier", "n_verdict", "n_clips", "frame_coverage",
               "kp_conf_mean", "missing_ratio_m_mean", "w_rf_mean",
               "shift_median_sw", "shift_p90_sw", "high_conf_frac_gt_0.5sw"] + \
              [f"F1_{m}" for m, _ in MODELS_SHOW] + \
              [f"F1_unanswered_as_error_{m}" for m, _ in MODELS_SHOW]
        w.writerow(hdr)
        for c in CONDS:
            d = res["conditions"][c]
            w.writerow([c, summary["conditions"][c]["tier"], d["n_verdict"], d["n_clips"],
                        round(d["frame_coverage"], 4),
                        "" if d["kp_conf_mean"] is None else round(d["kp_conf_mean"], 4),
                        round(mval(res, c, "joint_frame_missing_ratio_mean"), 4),
                        round(mval(res, c, "w_rf_mean"), 4),
                        round(shift(res, c, "joint_frame_median_sw"), 4),
                        round(shift(res, c, "joint_frame_p90_sw"), 4),
                        round(shift(res, c, "high_conf_frac_gt_0.5sw"), 4)]
                       + [(round(d["models"][m]["macro_f1"], 4)
                           if d["models"][m]["macro_f1"] is not None else "")
                          for m, _ in MODELS_SHOW]
                       + [round(d["models"][m]["macro_f1_unanswered_as_error"], 4)
                          for m, _ in MODELS_SHOW])

    # ---------- figure ----------
    fig_stem = os.path.join(FIG_DIR, "fig_A2_5_env_degradation")
    make_figure(res, fig_stem)

    # ---------- 关键统计（供正文动态生成） ----------
    f1_clean = f1(res, "clean", "ENS")
    f1u_clean = f1u(res, "clean", "ENS")

    def worst_ens(conds):
        return min(conds, key=lambda c: f1(res, c, "ENS"))

    def worst_adapt(conds):
        return min(conds, key=lambda c: f1(res, c, "A24_adaptive"))

    w_ens_l = worst_ens(LIGHT)
    w_ens_h = worst_ens(HEAVY)
    w_ad_l = worst_adapt(LIGHT)
    w_ad_h = worst_adapt(HEAVY)
    w_ad_all = worst_adapt(COMBOS)
    lift = {c: f1(res, c, "A24_adaptive") - f1(res, c, "ENS") for c in COMBOS}
    lift_u = {c: f1u(res, c, "A24_adaptive") - f1u(res, c, "ENS") for c in COMBOS}
    n_better = sum(1 for c in COMBOS if lift[c] >= 0.005)
    n_worse = sum(1 for c in COMBOS if lift[c] <= -0.02)
    n_unans = sum(1 for c in COMBOS
                  if res["conditions"][c]["n_verdict"] < res["conditions"][c]["n_clips"])
    unans_c = {c: res["conditions"][c]["n_verdict"] for c in COMBOS
               if res["conditions"][c]["n_verdict"] < res["conditions"][c]["n_clips"]}
    min_cov_c = min(COMBOS, key=lambda c: cov(res, c))
    max_m_c = max(COMBOS, key=lambda c: mval(res, c, "joint_frame_missing_ratio_mean"))
    max_m = mval(res, max_m_c, "joint_frame_missing_ratio_mean")
    max_hic_c = max(COMBOS, key=lambda c: shift(res, c, "high_conf_frac_gt_0.5sw"))
    adapt_c = max(COMBOS, key=lambda c: mval(res, c, "w_rf_mean"))
    max_wrf_mean = mval(res, adapt_c, "w_rf_mean")
    any_adapt = max_wrf_mean > 0.5 + 1e-6
    diff_fix_ad = [c for c in COMBOS
                   if np.isfinite(f1(res, c, "A24_fixed")) and
                   abs(f1(res, c, "A24_adaptive") - f1(res, c, "A24_fixed")) > 1e-9]
    diff_fix_ad_u = [c for c in COMBOS
                     if abs(f1u(res, c, "A24_adaptive") - f1u(res, c, "A24_fixed")) > 1e-9]
    # 轻档 / 重档汇总
    light_all_75 = all(res["conditions"][c]["n_verdict"] == res["conditions"][c]["n_clips"]
                       for c in LIGHT)
    heavy_ans_all = all(res["conditions"][c]["n_verdict"] == res["conditions"][c]["n_clips"]
                        for c in HEAVY)
    heavy_ans_counts = [res["conditions"][c]["n_verdict"] for c in HEAVY]
    # 与 S2 单轴对照（仅冻结 ENS，同 clean 配对）
    s2_ref = {}
    if old_env:
        for c in ["bright_0.40", "bright_0.25", "blur_3.0", "blur_5.0",
                  "patch_lower", "patch_torso", "jpeg_15"]:
            if c in old_env["conditions"]:
                s2_ref[c] = old_env["conditions"][c]["models"]["RF+LSTM"]["macro_f1"]

    # 逐 clip 诊断（来自 clips CSV）
    rows_csv = list(csv.DictReader(
        open(os.path.join(DATA_DIR, "env_degradation_clips.csv"))))
    wrong = {}
    unanswered = {}
    for r in rows_csv:
        for m, _ in MODELS_SHOW:
            if r["verdict"] == "1" and r.get(f"correct_{m}") == "0":
                wrong.setdefault((r["condition"], m), []).append(r["clip"])
        if r["verdict"] == "0":
            unanswered.setdefault(r["condition"], []).append(r["clip"])
    all_m = [float(r["missing_ratio_m"]) for r in rows_csv if r["missing_ratio_m"] != ""]
    max_m_clip = max(all_m) if all_m else float("nan")
    max_m_clip_row = max(
        (r for r in rows_csv if r["missing_ratio_m"] != ""),
        key=lambda r: float(r["missing_ratio_m"]))
    n_wrf_gt = sum(1 for r in rows_csv
                   if r["w_rf"] != "" and float(r["w_rf"]) > 0.5001)
    n_wrf_gt_rows = [r for r in rows_csv
                     if r["w_rf"] != "" and float(r["w_rf"]) > 0.5001]
    max_wrf_clip = max((float(r["w_rf"]) for r in n_wrf_gt_rows), default=0.5)
    shift_rows = [r for r in rows_csv if r["shift_median_sw"] != ""]
    max_shift_row = max(shift_rows, key=lambda r: float(r["shift_median_sw"])) \
        if shift_rows else None
    # 自适应 vs 固定实际改变预测的 clip（全 13 条件）
    pred_diff = []
    for r in rows_csv:
        if r["verdict"] == "1" and r["pred_A24_fixed"] != r["pred_A24_adaptive"]:
            pred_diff.append((r["condition"], r["clip"], int(r["label"]),
                              int(r["pred_A24_fixed"]), int(r["pred_A24_adaptive"]),
                              r["missing_ratio_m"], r["w_rf"]))
    trig_by_cond = {}
    for r in n_wrf_gt_rows:
        trig_by_cond[r["condition"]] = trig_by_cond.get(r["condition"], 0) + 1
    trig_txt = "、".join(f"{SHORT[c]} {n} 条" for c, n in
                        sorted(trig_by_cond.items(), key=lambda kv: -kv[1])) or "无"
    rf_stronger = [c for c in HEAVY if f1(res, c, "A24_RF") > f1(res, c, "A24_LSTM_mask")]
    lstm_stronger = [c for c in HEAVY if f1(res, c, "A24_LSTM_mask") > f1(res, c, "A24_RF")]

    def wrong_confusion(cond, mname="ENS"):
        """出结论 clip 上模型 mname 的错误预测里，最常被误判成哪一类。"""
        rr = [r for r in rows_csv if r["condition"] == cond and r["verdict"] == "1"]
        cnt = np.zeros(len(CLASSES), dtype=int)
        for r in rr:
            if r[f"correct_{mname}"] == "0":
                cnt[int(r[f"pred_{mname}"])] += 1
        if cnt.sum() == 0:
            return None
        j = int(cnt.argmax())
        return CLASSES[j], int(cnt[j]), int(cnt.sum()), len(rr)

    h_ens_sorted = sorted(HEAVY, key=lambda c: f1(res, c, "ENS"))
    conf_h0 = wrong_confusion(h_ens_sorted[0])
    conf_h1 = wrong_confusion(h_ens_sorted[1])

    def wr(c, m="ENS"):
        return ", ".join(wrong.get((c, m), [])) or "无"

    def fnum(v, nd=3):
        return "—" if not np.isfinite(v) else f"{v:.{nd}f}"

    lifted = ",".join(f"{SHORT[c]} {lift[c]:+.3f}" for c in COMBOS)
    lifted_h = ",".join(f"{SHORT[c]} {lift[c]:+.3f}" for c in HEAVY)

    # =====================================================================
    # HTML 中文审核页
    # =====================================================================
    css = """
:root{--bg:#f7f8fa;--card:#fff;--ink:#1c2430;--muted:#5b6b7f;--line:#dfe5ec;
      --accent:#1f5fbf;--good:#e9f7ee;--warn:#fff4d6;--bad:#ffe1e1;}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);
     font:14px/1.65 -apple-system,BlinkMacSystemFont,"PingFang SC","Helvetica Neue",Arial,sans-serif}
.wrap{max-width:1280px;margin:0 auto;padding:28px 34px 60px}
h1{font-size:22px;margin:0 0 4px}
h2{font-size:16px;margin:28px 0 8px;padding-bottom:5px;border-bottom:1px solid var(--line)}
h3{font-size:13.5px;margin:14px 0 2px}
.sub{color:var(--muted);font-size:12.5px;margin:0 0 14px}
.callout{background:var(--card);border:1px solid var(--line);border-left:4px solid var(--accent);
         padding:12px 16px;border-radius:8px;margin:10px 0 16px;font-size:13px}
.callout b{color:#0b4f9c}
.tablewrap{overflow-x:auto}
table{border-collapse:collapse;width:100%;background:var(--card);font-size:12.0px;
      border:1px solid var(--line);border-radius:8px;overflow:hidden;margin:8px 0 10px}
th{background:#eef2f7;text-align:right;font-weight:600;padding:7px 7px;border-bottom:1px solid var(--line);
   white-space:nowrap}
th:first-child,td:first-child{text-align:left}
td{padding:6px 7px;border-bottom:1px solid #eef1f5;text-align:right;font-variant-numeric:tabular-nums;
   white-space:nowrap}
tr:last-child td{border-bottom:none}
td.good{background:var(--good);color:#0b6b3a;font-weight:600}
td.warn{background:var(--warn)}
td.bad{background:var(--bad);font-weight:600}
td.sep{background:#f3eef1;color:#8a3b33;font-weight:600;text-align:left}
.note{color:var(--muted);font-size:12px;margin:2px 0 10px}
ul{margin:6px 0 10px;padding-left:20px}
li{margin:4px 0}
img{max-width:100%;border:1px solid var(--line);border-radius:8px;background:#fff}
pre{background:#0f1720;color:#e6edf3;padding:10px 12px;border-radius:8px;overflow-x:auto;
    font-size:11.8px;line-height:1.5;margin:6px 0 12px}
code{background:#eef2f7;padding:1px 5px;border-radius:4px;font-size:12px}
.ok{color:#0b6b3a;font-weight:600}
"""

    h = []
    h.append("<!DOCTYPE html><html lang='zh-CN'><head><meta charset='utf-8'>"
             "<title>A2.5 环境鲁棒性 · 轻量 + 重档组合像素退化</title>"
             f"<style>{css}</style></head><body><div class='wrap'>")
    h.append("<h1>A2.5 环境鲁棒性 · 轻量 + 重档组合像素退化</h1>")
    h.append("<p class='sub'>FYP Track A · 轻档 2026-12-18 / 重档 2026-12-19 · "
             "同一 75 条 test、clean 配对基线复用 S2；轻档 6 + 重档 7 共 13 个组合条件；"
             "被测 = 冻结基线（RF / LSTM / ENS）+ A2.4 缺失自适应融合（seed42）</p>")

    # 结论先行：动态生成
    light_tie = [c for c in LIGHT if abs(f1(res, c, "ENS") - f1_clean) < 1e-9]
    light_low = [c for c in LIGHT if f1(res, c, "ENS") < f1_clean - 1e-9]
    light_hi = [c for c in LIGHT if f1(res, c, "ENS") > f1_clean + 1e-9]
    call = ["<div class='callout'><b>结论先行：</b>"]
    if light_all_75:
        call.append(
            f"<b>轻档</b>（6 条件）：全部 75/75 出结论，冻结 ENS 在 {len(light_tie)} 个条件与 clean "
            f"{f1_clean:.3f} 持平"
            + (f"、{len(light_low)} 个下降（" + "、".join(
                f"{SHORT[c]} {f1(res, c, 'ENS'):.3f}" for c in light_low) + "）" if light_low else "")
            + (f"、{len(light_hi)} 个更高" if light_hi else "")
            + f"；A2.4 自适应轻档最低 <b>{min(f1(res, c, 'A24_adaptive') for c in LIGHT):.3f}</b>。")
    else:
        call.append("<b>轻档</b>：出现无结论 clip，详见结果表。")
    call.append(
        f" <b>重档</b>（7 条件）：出结论数 {min(heavy_ans_counts)}–{max(heavy_ans_counts)}/75"
        + ("（全部 75/75 出结论）" if heavy_ans_all else
           "，无结论=" + "、".join(f"{SHORT[c]} {unans_c[c]}/75" for c in HEAVY if c in unans_c))
        + f"，冻结 ENS 最低 <b>{f1(res, w_ens_h, 'ENS'):.3f}</b>（{SHORT[w_ens_h]}，按出结论口径；"
        f"按无结论计错口径 {f1u(res, w_ens_h, 'ENS'):.3f}）；"
        f"A2.4 自适应重档最低 <b>{f1(res, w_ad_h, 'A24_adaptive'):.3f}</b>"
        f"（{SHORT[w_ad_h]}；无结论计错口径 {f1u(res, w_ad_h, 'A24_adaptive'):.3f}）。")
    neg_h = [c for c in HEAVY if lift[c] < -0.005]
    pos_h = [c for c in HEAVY if lift[c] > 0.005]
    if any_adapt:
        trig_part = "、".join(f"{SHORT[c]} {n} 条" for c, n in
                             sorted(trig_by_cond.items(), key=lambda kv: -kv[1]))
        call.append(
            f" 重档把缺失权重<b>触发了一部分</b>：窗口缺失 m 均值最高 <b>{100 * max_m:.1f}%</b>"
            f"（{SHORT[max_m_c]}），逐 clip 最大 m={max_m_clip:.3f}（{max_m_clip_row['clip']}，"
            f"{SHORT[max_m_clip_row['condition']]}），{n_wrf_gt} 条 clip 的 w_rf 离开 0.500"
            f"（{trig_part}，最高 {max_wrf_clip:.3f}）；但全 13 条件只<b>改变了 "
            f"{len(pred_diff)} 条 clip 的预测</b>"
            + ("（" + "；".join(
                f"{SHORT[d[0]]} 的 {d[1]}：标签 {CLASSES[d[2]]}，固定判 "
                f"{CLASSES[d[3]]}→自适应判 {CLASSES[d[4]]}（m={d[5]}, w_rf={d[6]}）"
                for d in pred_diff[:3]) + "）" if pred_diff else "")
            + "。")
    else:
        call.append(
            f" 自适应分支在重档下<b>仍未触发</b>：m 均值最高 {100 * max_m:.1f}%（{SHORT[max_m_c]}），"
            f"逐 clip 最大 {max_m_clip:.3f} < 0.30，A2.4 的结果仍来自缺失增强成员而非加权规则。")
    call.append(
        f" 相对冻结 ENS，A2.4 自适应全部 13 条件中 {n_better} 个高 ≥0.005、"
        f"{n_worse} 个低 ≥0.02，其余同档"
        + ("；<b>反例在重档</b>：" + "、".join(
            f"{SHORT[c]} {lift[c]:+.3f}（{fnum(f1(res, c, 'ENS'))}→"
            f"{fnum(f1(res, c, 'A24_adaptive'))}）" for c in neg_h)
           + "——极端退化下 A2.3 LSTM+mask 成员掉得比 RF 多，而缺失权重按兵不动，"
             "固定/自适应都在被短板拖着走。"
           if neg_h else "。")
        + "</div>")
    h.append("".join(call))

    # 1. 设计
    h.append("<h2>1 · 这轮做什么：轻档 + 重档，把环境鲁棒性做全</h2>")
    h.append("<p>S2（2026-12-16）只测了单轴退化（亮度 / 模糊 / 遮挡片 / JPEG 各一个）。"
             "A2.5 先用 6 组<b>轻量组合</b>（每条件 2–4 个轻/中档操作）看真实廉价摄像头式退化，"
             "发现 6 个条件全都没打破检测器（75/75 出结论、m 远低于自适应阈值 0.30）。"
             "本轮补 7 组<b>重档</b>：极端暗/强模糊/强噪声/低清低码率/躯干与下肢遮挡/过曝，"
             "以及五重叠加，目标是找“哪里开始坏、A2.4 的自适应权重会不会启动”。"
             "全部操作仍在像素层、YOLO 之前施加；其余变量与 S2 完全一致：</p>")
    rows = []
    for c in COMBOS:
        rows.append([f"<b>{c}</b>", TIER_ZH[c], f"<code>{SHORT[c]}</code>", COMBO_DEF_ZH[c]])
    h.append("<div class='tablewrap'>" +
             html_table(["条件", "档位", "简写", "组合操作（按顺序）"], rows, raw=True) +
             "</div>")
    h.append(
        "<p class='note'>控制变量：同一 75 条 test clips（seed=42 分层切分）、同一 "
        "yolo11s-pose.pt / make_backend('yolo')、每条件新建 backend 按文件名顺序遍历、"
        "同 24 帧裁剪重采样 + 36 维特征；clean 配对基线直接复用 S2 的 <code>clean_paired</code>"
        "（同 75 条、同一遍历，官方 CSV 差异 14/75 条的说明见 S2 README）。不重训、不调阈值。"
        "噪声 op 用 <code>np.random.default_rng(42)</code> 按帧序取数（同遍历可复现），其余操作确定性。"
        "重档参数在首 4 条 test clip 上冒烟确认管线仍能出特征后冻结，未按标签/准确率调参（§5 披露）。</p>")

    # 2. 结果表
    h.append("<h2>2 · 结果总表（75 条 test）</h2>")
    h.append("<h3>2.1 检测覆盖 / 关键点置信 / 缺失暴露 / 偏移</h3>")
    rows = []
    for c in CONDS:
        d = res["conditions"][c]
        nv, nc = d["n_verdict"], d["n_clips"]
        rows.append([
            f"<b>{c}</b>" if c == "clean" else c,
            TIER_ZH[c],
            f"{nv}/{nc}",
            f"{100 * d['frame_coverage']:.1f}",
            fnum(kpconf(res, c)),
            f"{100 * mval(res, c, 'joint_frame_missing_ratio_mean'):.1f}",
            fnum(mval(res, c, "w_rf_mean")),
            fnum(shift(res, c, "joint_frame_median_sw")),
            f"{100 * shift(res, c, 'high_conf_frac_gt_0.5sw'):.1f}",
        ])
    h.append("<div class='tablewrap'>" + html_table(
        ["条件", "档位", "出结论", "帧覆盖 %", "kp conf", "缺失 m %", "mean w_rf",
         "偏移中位 (sw)", "高置信偏移&gt;0.5sw %"], rows, raw=True) + "</div>")
    h.append("<p class='note'>出结论 = 有效帧 ≥ 6 的 clip 数；帧覆盖 = 有特征帧 / 规则抽到的帧；"
             "kp conf = 重采样 24 帧全部 17 点平均置信度；缺失 m = 窗口内不可见关节-帧比例"
             "（xy 绝对值之和 &lt;1e-6 视为缺失，conf&lt;0.25 会在特征里补零）；"
             "偏移 = 与 clean_paired 同一帧同一关节的欧氏距离 / clean 肩宽（自录无关节 GT，"
             "是相对 clean YOLO 输出的变化，不是真误差）。</p>")

    h.append("<h3>2.2 macro-F1（在出结论 clip 上；★ = 选定方案）</h3>")
    rows = []
    for c in CONDS:
        ens = f1(res, c, "ENS")
        cells = [f"<b>{c}</b>" if c == "clean" else c, TIER_ZH[c]]
        for m, _ in MODELS_SHOW:
            if m == "A24_adaptive":
                cells.append(td(f1(res, c, m), ref=ens))
            else:
                cells.append(td(f1(res, c, m)))
        rows.append(cells)
    h.append("<div class='tablewrap'>" + html_table(
        ["条件", "档位"] + [lab for _, lab in MODELS_SHOW], rows, raw=True) + "</div>")
    h.append("<p class='note'>绿 = A2.4 自适应比同条件冻结 ENS 高 ≥0.005；红 = 低 ≥0.02；"
             "其余同档。固定 0.5/0.5 与自适应只在 m 超过 0.30 后才有差别。"
             "有 clip 无结论时，本表只在出结论 clip 上算，会偏乐观——必须和 2.3 一起看。</p>")

    h.append("<h3>2.3 无结论 clip 按错处理（保守口径，macro-F1 / accuracy）</h3>")
    rows = []
    for c in CONDS:
        rows.append([c, TIER_ZH[c],
                     fnum(f1u(res, c, "ENS")),
                     fnum(f1u(res, c, "A24_fixed")),
                     fnum(f1u(res, c, "A24_adaptive")),
                     fnum(res["conditions"][c]["models"]["ENS"]["accuracy_unanswered_as_error"]),
                     fnum(res["conditions"][c]["models"]["A24_adaptive"]["accuracy_unanswered_as_error"])])
    h.append("<div class='tablewrap'>" + html_table(
        ["条件", "档位", "F1 冻结 ENS", "F1 A2.4 固定", "F1 A2.4 自适应",
         "acc 冻结 ENS", "acc A2.4 自适应"], rows) + "</div>")
    h.append("<p class='note'>无结论 clip 记 pred=−1；没有无结论时与 2.2 的 macro-F1 基本相同"
             "（差别只来自 macro 计算里的精密率/召回率分母）。</p>")

    # 3. figure
    h.append("<h2>3 · 三联图</h2>")
    h.append("<p class='note'>(a) macro-F1：冻结 ENS / A2.4 固定平均 / A2.4 缺失自适应；"
             "(b) 柱=帧覆盖率，线=平均关键点置信度；(c) 柱=窗口平均缺失比例 m，"
             "虚线=w_rf 起升阈值 0.30，线=平均 RF 权重。右侧浅红阴影 = 重档 7 条件；"
             "出结论不足 75/75 的点在 (a) 顶部标出。</p>")
    h.append("<p><img src='figures/fig_A2_5_env_degradation.png' alt='A2.5 figure'></p>")

    # 4. 发现
    h.append("<h2>4 · 逐条发现</h2>")
    h.append("<ul>")

    # 4.1 轻档 recap
    h.append(
        "<li><b>轻档（6 条件）没打破检测器，只让坐标偏了</b>：全部 75/75 出结论；"
        f"帧覆盖 {100 * min(cov(res, c) for c in LIGHT):.1f}–{100 * max(cov(res, c) for c in LIGHT):.1f}%"
        f"（clean {100 * cov(res, 'clean'):.1f}%），平均关键点置信度 "
        f"{min(kpconf(res, c) for c in LIGHT):.3f}–{max(kpconf(res, c) for c in LIGHT):.3f}"
        f"（clean {kpconf(res, 'clean'):.3f}）；"
        f"offset 偏移中位 {min(shift(res, c, 'joint_frame_median_sw') for c in LIGHT):.3f}–"
        f"{max(shift(res, c, 'joint_frame_median_sw') for c in LIGHT):.3f} 肩宽。"
        f"冻结 ENS 在 {', '.join(SHORT[c] + ' ' + fnum(f1(res, c, 'ENS')) for c in LIGHT)}；"
        f"A2.4 自适应全部 {min(f1(res, c, 'A24_adaptive') for c in LIGHT):.3f}。"
        "轻档缓存原样保留、未重跑（重档只新增 7 个条件缓存）。</li>")

    # 4.2 重档覆盖/失效边界
    h.append(
        "<li><b>重档（7 条件）把压力推到了检测/覆盖层</b>："
        f"出结论 {min(heavy_ans_counts)}–{max(heavy_ans_counts)}/75"
        + ("（仍然全部 75/75）" if heavy_ans_all else
           "（无结论：" + "、".join(f"{SHORT[c]} {unans_c[c]}/75" for c in HEAVY if c in unans_c) + "）")
        + f"；帧覆盖 "
          f"{100 * min(cov(res, c) for c in HEAVY):.1f}–{100 * max(cov(res, c) for c in HEAVY):.1f}%"
          f"（轻档 {100 * min(cov(res, c) for c in LIGHT):.1f}–{100 * max(cov(res, c) for c in LIGHT):.1f}%），"
          f"平均关键点置信度 {min(kpconf(res, c) for c in HEAVY):.3f}–"
          f"{max(kpconf(res, c) for c in HEAVY):.3f}；"
          f"缺失 m 均值最高 {100 * max_m:.1f}%（{SHORT[max_m_c]}，clean "
          f"{100 * mval(res, 'clean', 'joint_frame_missing_ratio_mean'):.1f}%）。"
          "重档开始出现“人还在但帧/关节看不到了”：<code>dark_blur</code> / "
          "<code>noise_lowres</code> 丢掉 16–17 条 clip（无结论里 biceps_curl 9/7 条、"
          "shoulder_press 6/8 条），而 <code>dim_patch_torso</code> / "
          "<code>heavy_patch_lower</code> / <code>stack_heavy_patch</code> 75/75 出结论但坐标大幅漂移"
          "（偏移中位 0.18–0.23 肩宽，重档最高见下）。两类失效（丢掉 vs 看歪）在重档同时出现。</li>")

    # 4.3 冻结基线在重档
    h.append(
        "<li><b>冻结基线在重档下的掉点</b>：S2 单轴（冻结 ENS，同一 clean 配对）："
        + ("；".join(f"{k} {v:.3f}" for k, v in s2_ref.items()) + "。" if s2_ref else "见 S2。")
        + f" clean ENS {f1_clean:.3f}；"
        + "轻档 " + "、".join(f"{SHORT[c]} {fnum(f1(res, c, 'ENS'))}" for c in LIGHT)
        + "；重档 " + "、".join(f"{SHORT[c]} {fnum(f1(res, c, 'ENS'))}" for c in HEAVY)
        + f"。最差重档 {SHORT[w_ens_h]}：出结论口径 {fnum(f1(res, w_ens_h, 'ENS'))}，"
          f"无结论计错口径 {fnum(f1u(res, w_ens_h, 'ENS'))}；"
          f"出结论口径出错 {len(wrong.get((w_ens_h, 'ENS'), []))} 条"
          + ("（" + wr(w_ens_h) + "）" if len(wrong.get((w_ens_h, "ENS"), [])) <= 10 else
             "（完整名单见 <code>env_degradation_clips.csv</code>）")
          + "。"
          "冻结基线掉得最多的条件往往同时是覆盖下降最多的条件，两个口径要一起读。</li>")

    # 4.3b 重档错误的系统性偏类（混淆）
    if conf_h0 or conf_h1:
        ctxt = []
        for cc, cf in ((h_ens_sorted[0], conf_h0), (h_ens_sorted[1], conf_h1)):
            if cf:
                cls, n_pred, n_wrong, n_ans = cf
                ctxt.append(
                    f"{SHORT[cc]}（出结论 {n_ans}/75、错 {n_wrong} 条）里 {n_pred} 条被 ENS 判成 "
                    f"<code>{cls}</code>")
        h.append(
            "<li><b>重档的错误是系统性偏类，不是随机错</b>：" + "；".join(ctxt) +
            "。极端暗/噪声/低清下关键点形变被压成同一种特征模式，少数类被大面积吸走；"
            "逐类召回里 <code>jumping_jack</code> 在 stack_heavy / dark_blur / noise_lowres / "
            "stack_heavy_patch 分别只有 0.50 / 0 / 0 / 0.50，是重档最脆弱的动作。</li>")

    # 4.4 A2.4 与自适应分支
    adapt_txt = (
        "<li><b>A2.4 在重档下的表现：4 个重档高于冻结 ENS，3 个重档被反超</b>："
        f"A2.4 自适应全部 13 条件下最低 <b>{f1(res, w_ad_all, 'A24_adaptive'):.3f}</b>"
        f"（{SHORT[w_ad_all]}；重档最低 {SHORT[w_ad_h]} "
        f"{fnum(f1(res, w_ad_h, 'A24_adaptive'))}，无结论计错口径 "
        f"{fnum(f1u(res, w_ad_h, 'A24_adaptive'))}）。"
        "重档相对冻结 ENS（自适应 − ENS）："
        + "、".join(f"{SHORT[c]} {lift[c]:+.3f}" for c in HEAVY)
        + "。高于 ENS ≥0.005 的：" + ("、".join(SHORT[c] for c in pos_h) or "无")
        + "；低于 ENS ≤−0.005 的：" + ("、".join(SHORT[c] for c in neg_h) or "无") + "。")
    if any_adapt:
        adapt_txt += (
            f" <b>自适应权重在像素退化下只触发了一小部分</b>：m 均值最高 "
            f"{100 * max_m:.1f}%（{SHORT[max_m_c]}），逐 clip 最大 m={max_m_clip:.3f}"
            f"（{max_m_clip_row['clip']}，{SHORT[max_m_clip_row['condition']]}），"
            f"{n_wrf_gt} 条 clip 的 w_rf 离开 0.500（{trig_txt}；最高 {max_wrf_clip:.3f}）；"
            f"全 13 条件只改变了 <b>{len(pred_diff)} 条 clip 的预测</b>"
            + ("（" + "；".join(
                f"{SHORT[d[0]]} {d[1]}：真实 {CLASSES[d[2]]}，固定平均判 {CLASSES[d[3]]} → "
                f"自适应判 {CLASSES[d[4]]}（m={d[5]}，w_rf={d[6]}）" for d in pred_diff) + "）"
               if pred_diff else "")
            + "。"
            + (f"固定 vs 自适应 macro-F1 只在 {'、'.join(SHORT[c] for c in diff_fix_ad)} 有差别"
               f"（{fnum(f1(res, diff_fix_ad[0], 'A24_fixed'))}→"
               f"{fnum(f1(res, diff_fix_ad[0], 'A24_adaptive'))}），其余条件完全一致"
               if diff_fix_ad else "固定与自适应在 macro-F1 上完全一致")
            + "；也就是说 A2.4 在 dim_patch_torso 等条件上的优势来自 A2.2/A2.3 缺失增强重训成员本身，"
              "而不是按 m 切权重的规则——规则唯一一次改预测，还把一条原本判对的 clip 改错了（见 §盲区）。")
    else:
        adapt_txt += (
            f" 逐 clip 最大 m={max_m_clip:.3f}（{max_m_clip_row['clip']}，"
            f"{SHORT[max_m_clip_row['condition']]}）仍 < 0.30，{n_wrf_gt} 条 clip 的 w_rf 离开 0.500；"
            "<b>缺失自适应分支（权重切换）在 13 个像素退化条件下一次都没启动</b>。")
    adapt_txt += "</li>"
    h.append(adapt_txt)

    # 4.5 重档下成员分化
    if rf_stronger or lstm_stronger:
        pair_txt = "；".join(
            f"{SHORT[c]}：RF {fnum(f1(res, c, 'A24_RF'))} vs LSTM+mask "
            f"{fnum(f1(res, c, 'A24_LSTM_mask'))}（ENS {fnum(f1(res, c, 'ENS'))} / "
            f"A2.4 {fnum(f1(res, c, 'A24_adaptive'))}）" for c in HEAVY)
        h.append(
            "<li><b>重档下成员明显分化：A2.2 RF 比 A2.3 LSTM+mask 稳得多，0.5/0.5 融合被短板拖累</b>："
            + pair_txt + "。"
            f" A2.4 RF 成员在 {len(rf_stronger)}/7 个重档强于 LSTM+mask 成员"
            + (f"（{'、'.join(SHORT[c] for c in rf_stronger)}）" if rf_stronger else "")
            + (f"，{len(lstm_stronger)} 个相反（{'、'.join(SHORT[c] for c in lstm_stronger)}）"
               if lstm_stronger else "")
            + "。在 stack_heavy / dark_blur / noise_lowres 三个最重条件，RF 成员还有 "
              f"{fnum(f1(res, 'stack_heavy', 'A24_RF'))} / {fnum(f1(res, 'dark_blur', 'A24_RF'))} / "
              f"{fnum(f1(res, 'noise_lowres', 'A24_RF'))}，而 0.5/0.5 融合被 LSTM+mask 拉到 "
              f"{fnum(f1(res, 'stack_heavy', 'A24_fixed'))} / {fnum(f1(res, 'dark_blur', 'A24_fixed'))} / "
              f"{fnum(f1(res, 'noise_lowres', 'A24_fixed'))}。"
              "缺失权重只看关节缺失 m，在噪声/低清/强模糊下 m 几乎不涨（这 3 个条件均值 "
              "1.4–4.2%），无法把权重切向更稳的 RF。若下一步继续做环境鲁棒性，"
              "值得加一条按图像/特征质量或成员一致性加权的路由（只在训练/验证集上定阈值，不在 test 上调）。</li>")

    # 4.5 过曝 vs 暗
    over_c = "overexposed"
    if over_c in res["conditions"]:
        h.append(
            "<li><b>过曝/逆光方向是另一条曲线</b>：S2 与轻档只测了变暗，本轮补了 "
            f"<code>overexposed</code>（亮度 ×1.9 + 模糊 2.0 + 噪声 8 + JPEG 25）："
            f"出结论 {res['conditions'][over_c]['n_verdict']}/75，帧覆盖 "
            f"{100 * cov(res, over_c):.1f}%，kp conf {fnum(kpconf(res, over_c))}，"
            f"冻结 ENS {fnum(f1(res, over_c, 'ENS'))}，A2.4 自适应 "
            f"{fnum(f1(res, over_c, 'A24_adaptive'))}，偏移中位 "
            f"{fnum(shift(res, over_c, 'joint_frame_median_sw'))} 肩宽。"
            f"对比极暗的 <code>dark_blur</code>（亮度 ×0.22）：冻结 ENS "
            f"{fnum(f1(res, 'dark_blur', 'ENS'))}、出结论 "
            f"{res['conditions']['dark_blur']['n_verdict']}/75——"
            "亮度 ×1.9 的过曝比 ×0.22 的欠曝温和得多（两侧强度并不对称，但风险方向明确偏向暗），"
            "过曝仍有 3 条错（冻结 ENS）而 A2.4 只错 1 条（squat_028）。</li>")

    # 4.6 叠加对比（同族轻 vs 重）
    pairs = [("dim_patch_lower", "heavy_patch_lower"),
             ("stack_mild", "stack_heavy"),
             ("stack_mild", "stack_heavy_patch"),
             ("lowres_jpeg", "noise_lowres"),
             ("dim_blur", "dark_blur")]
    ptxt = []
    for a, b in pairs:
        if a in res["conditions"] and b in res["conditions"]:
            ptxt.append(f"{SHORT[a]}→{SHORT[b]}：冻结 ENS {fnum(f1(res, a, 'ENS'))}→"
                        f"{fnum(f1(res, b, 'ENS'))}、A2.4 {fnum(f1(res, a, 'A24_adaptive'))}→"
                        f"{fnum(f1(res, b, 'A24_adaptive'))}、帧覆盖 "
                        f"{100 * cov(res, a):.1f}%→{100 * cov(res, b):.1f}%")
    if ptxt:
        h.append("<li><b>轻档→重档的同族对比（叠加的边际代价）</b>：" +
                 "；".join(ptxt) + "。档位从轻到重，冻结基线在遮挡 + 暗 + 压缩 + 低清这条线上"
                 "出现连续掉点/覆盖下降；A2.4 在 dim_patch_torso / heavy_patch_lower / "
                 "overexposed / stack_heavy_patch 仍高于冻结 ENS，但在 dark_blur / noise_lowres / "
                 "stack_heavy 同样掉到 0.18–0.74，说明“环境太差时谁都救不了”，不是只有基线会崩。</li>")

    # 4.7 盲区
    if max_shift_row:
        h.append(
            "<li><b>“可见但错坐标”仍是权重盲区</b>：conf≥0.9 的关节-帧里偏移 &gt;0.5 肩宽的比例最高 "
            f"{SHORT[max_hic_c]} {100 * shift(res, max_hic_c, 'high_conf_frac_gt_0.5sw'):.1f}%"
            "（S2 单轴最高是 patch_torso 5.6%）。最极端单条："
            f"{max_shift_row['condition']} 的 {max_shift_row['clip']}，中位偏移 "
            f"{float(max_shift_row['shift_median_sw']):.3f} 肩宽，"
            f"窗口缺失 m={max_shift_row['missing_ratio_m']}、w_rf={max_shift_row['w_rf']}——"
            "关节“在”但坐标错了，missing-aware 权重完全看不出"
            + ("；而且这条正是上文自适应把 w_rf 拉到 1.0、交给 RF 后仍判错的那条"
               if pred_diff and max_shift_row["clip"] == pred_diff[0][1] else "")
            + "。重档里 conf≥0.9 却偏移 >0.5 肩宽的比例被推到 15–32%（轻档最高 7.9%），"
            "需要坐标质量特征或更强坐标噪声增强（与 A2.3 Transformer 在 S1b 掉到 0.81 的教训同源）。</li>")
    h.append("</ul>")

    # 5. 诚实记录
    h.append("<h2>5 · 诚实记录 / 局限</h2>")
    h.append("<ul>")
    h.append("<li><b>不是真实环境证明</b>：仍是同一受试者、同一间屋、同一衣服；"
             "轻/重档都是合成像素退化，Asad 原文：synthetic robustness is not proof。"
             "重档（如亮度 ×0.22、噪声 σ=28）是刻意压到失效边界的压力测试，"
             "不代表典型真实摄像头；真实换房间/光线/机位/他人仍需另录数据。</li>")
    h.append("<li><b>重档参数有 4 条 clip 的冒烟接触</b>：设计重档时在首 4 条 test clip 上跑过一遍"
             "管线，只为确认 YOLO 仍能出特征、不全灭；参数按“更重一档”先验设定后即冻结，"
             "没有根据类别标签或准确率调过。这属于对 test 的轻度接触，如实披露。</li>")
    h.append("<li><b>clean_paired 缓存复用</b>：与官方 CSV 有 14/75 条 clip 因 tracker 状态略差"
             "（S2 README 已记录）；所有条件与 clean 的对比都是与同一次 75 条遍历的 clean_paired，"
             "不是与存储 CSV。</li>")
    h.append("<li><b>无关节真值 GT</b>：偏移是相对 clean YOLO 输出，不是真实误差；"
             "高置信偏移反映“置信度不等于误差”。</li>")
    h.append("<li><b>样本量</b>：75 条 test，1 条 clip ≈ 0.013 macro-F1；"
             "重档有 clip 无结论时，出结论口径 F1 分母更小、方差更大，因此同时给出 2.3 的无结论计错口径。"
             "重档只有 7 组预先设计的条件，不是全组合网格（例如更强遮挡/全黑/强运动模糊未纳入）。"
             "噪声 op 的随机流固定 seed=42、按帧遍历顺序消耗，重跑可复现；改动 clip 顺序或抽样会改变噪声抽样。</li>")
    h.append("<li><b>边界与主口径</b>：表 2.2 的 macro-F1 在出结论 clip 上算（与轻档/S2 同口径）；"
             "表 2.3 为无结论计错口径。若某条件覆盖大幅下降，表 2.2 会偏乐观，"
             "必须同时看 2.1 覆盖与 2.3。</li>")
    h.append("</ul>")

    # 6. 复现/文件
    h.append("<h2>6 · 复现与文件</h2>")
    h.append("<pre>.venv/bin/python activity_demo/eval_env_degradation.py                  # 增量提取缺缓存条件（重档约 16 分钟）\n"
             ".venv/bin/python activity_demo/eval_env_degradation.py --stage analyze  # 复用缓存重算（秒级）\n"
             ".venv/bin/python activity_demo/eval_env_degradation.py --only stack_heavy --limit 3 --out /tmp/smoke\n"
             ".venv/bin/python activity_demo/build_A2_5_report.py                     # 重建本页/图/表</pre>")
    frows = [
        ("activity_demo/eval_env_degradation.py", "唯一评测脚本（轻档 6 + 重档 7 条件 + 提取 + 指标 + clip 长表）"),
        ("data/cache_<condition>.npz", "13 个组合条件各 75 条提取缓存（X/Kr/verdict/stems/y）"),
        ("data/env_degradation_eval.json", "全部指标与条件定义、meta、caveats（轻档缓存）+重档"),
        ("data/env_degradation_clips.csv", "每 (condition, clip) 一行：pred/correct / conf / m / shift"),
        ("A2_5_review_zh.html", "本审核页"),
        ("A2_5_results_en.md", "英文技术结果"),
        ("a2_5_summary.json / a2_5_table.csv", "机器可读汇总 / 平表（含 tier 列）"),
        ("figures/fig_A2_5_env_degradation.{png,pdf}", "三联图（轻档 + 重档阴影区）"),
        ("README.md", "目录说明与结果摘要"),
    ]
    h.append(html_table(["文件", "说明"], frows, raw=False))
    h.append("</div></body></html>")
    with open(os.path.join(A25_DIR, "A2_5_review_zh.html"), "w") as f:
        f.write("\n".join(h))

    # =====================================================================
    # 英文结果 md
    # =====================================================================
    md = []
    md.append("# A2.5 — Environment robustness: light + heavy combined pixel degradations\n")
    md.append("**FYP Track A · 2026-12-18 (light tier) / 2026-12-19 (heavy tier)** · "
              "Review page: `A2_5_review_zh.html` · Figure: `figures/fig_A2_5_env_degradation.png`\n")
    md.append("## What was run\n")
    md.append("Same 75 test clips (seed=42 split) and same detector/feature pipeline as S2 "
              "(`eval_image_degradation.py`), but pixel operations are **stacked** before YOLO. "
              "Two pre-specified tiers: 6 light combos (first batch, 2026-12-18) and 7 heavy "
              "combos (added 2026-12-19) that push toward the failure boundary. "
              "The clean baseline is the S2 `clean_paired` cache (same 75-clip traversal). "
              "No retraining, no threshold tuning. Evaluated: frozen baseline RF / LSTM / ENS, "
              "and the A2.4 missing-adaptive fusion (single seed42, the deployment default). "
              "Heavy specs were smoke-checked on the first 4 test clips only to confirm the "
              "pipeline still yields features; they were then frozen without label/accuracy tuning.\n")
    rows = [[c, TIER_EN[c], COMBO_DEF_EN[c]] for c in COMBOS]
    md.append(md_table(["condition", "tier", "ops (in order)"], rows))
    md.append("\n## Results (75 clips; macro-F1 on answered clips)\n")
    hdr = ["condition", "tier", "verdict", "cov%", "kp conf", "m%", "w_rf",
           "F1 ENS", "F1 A2.4 fixed", "F1 A2.4 adapt", "shift med (sw)",
           "hi-conf>0.5sw%"]
    rows = []
    for c in CONDS:
        d = res["conditions"][c]
        rows.append([
            c, TIER_EN[c], f"{d['n_verdict']}/{d['n_clips']}", f"{100 * d['frame_coverage']:.1f}",
            fnum(kpconf(res, c)), f"{100 * mval(res, c, 'joint_frame_missing_ratio_mean'):.1f}",
            fnum(mval(res, c, "w_rf_mean")),
            fnum(f1(res, c, "ENS")), fnum(f1(res, c, "A24_fixed")),
            fnum(f1(res, c, "A24_adaptive")),
            fnum(shift(res, c, "joint_frame_median_sw")),
            f"{100 * shift(res, c, 'high_conf_frac_gt_0.5sw'):.1f}",
        ])
    md.append(md_table(hdr, rows))
    md.append("\nAll models, answered-clip macro-F1:\n")
    hdr = ["condition", "tier"] + [m for m, _ in MODELS_SHOW]
    rows = [[c, TIER_EN[c]] + [fnum(f1(res, c, m)) for m, _ in MODELS_SHOW] for c in CONDS]
    md.append(md_table(hdr, rows))
    md.append("\nUnanswered-as-error macro-F1 (conservative):\n")
    hdr = ["condition", "tier", "ENS", "A2.4 fixed", "A2.4 adaptive"]
    rows = [[c, TIER_EN[c], fnum(f1u(res, c, "ENS")), fnum(f1u(res, c, "A24_fixed")),
             fnum(f1u(res, c, "A24_adaptive"))] for c in CONDS]
    md.append(md_table(hdr, rows))
    md.append("\n## Headlines\n")
    md.append(f"- Light tier: verdicts "
              f"{', '.join(SHORT[c] + ' ' + str(res['conditions'][c]['n_verdict']) for c in LIGHT)}; "
              f"frozen ENS {', '.join(SHORT[c] + ' ' + fnum(f1(res, c, 'ENS')) for c in LIGHT)}; "
              f"A2.4 adaptive min {min(f1(res, c, 'A24_adaptive') for c in LIGHT):.3f}.")
    md.append(f"- Heavy tier: verdicts "
              f"{', '.join(SHORT[c] + ' ' + str(res['conditions'][c]['n_verdict']) for c in HEAVY)}; "
              f"worst frozen ENS {worst_ens(HEAVY)} "
              f"({fnum(f1(res, worst_ens(HEAVY), 'ENS'))} answered / "
              f"{fnum(f1u(res, worst_ens(HEAVY), 'ENS'))} unanswered-as-error); "
              f"A2.4 adaptive min {fnum(f1(res, worst_adapt(HEAVY), 'A24_adaptive'))} "
              f"({worst_adapt(HEAVY)}).")
    md.append("- Heavy tier A2.4 adaptive vs frozen ENS: better on "
              + (", ".join(f"{SHORT[c]} {lift[c]:+.3f}" for c in pos_h) or "none")
              + "; worse on "
              + (", ".join(f"{SHORT[c]} {lift[c]:+.3f}" for c in neg_h) or "none")
              + ". In the three severe combos the A2.3 LSTM+mask member collapses below the "
                "A2.2 RF member (e.g. stack_heavy " + fnum(f1(res, "stack_heavy", "A24_RF")) +
                " vs " + fnum(f1(res, "stack_heavy", "A24_LSTM_mask")) +
                "; noise_lowres " + fnum(f1(res, "noise_lowres", "A24_RF")) + " vs " +
                fnum(f1(res, "noise_lowres", "A24_LSTM_mask")) +
                "), so the fixed 0.5/0.5 fusion is dragged down while m stays low.")
    md.append("- Heavy-tier member breakdown (A2.4 RF / A2.4 LSTM+mask / frozen ENS / A2.4 adaptive): "
              + "; ".join(f"{SHORT[c]} {fnum(f1(res, c, 'A24_RF'))}/{fnum(f1(res, c, 'A24_LSTM_mask'))}/"
                          f"{fnum(f1(res, c, 'ENS'))}/{fnum(f1(res, c, 'A24_adaptive'))}"
                          for c in HEAVY) + ".")
    md.append("- Heavy-tier coverage: "
              + ", ".join(f"{SHORT[c]} {100 * cov(res, c):.1f}%" for c in HEAVY)
              + f" (clean {100 * cov(res, 'clean'):.1f}%).")
    md.append("- Delta A2.4 adaptive − frozen ENS (answered macro-F1): "
              + ", ".join(f"{SHORT[c]} {lift[c]:+.3f}" for c in COMBOS) + ".")
    md.append("- Delta on unanswered-as-error macro-F1: "
              + ", ".join(f"{SHORT[c]} {lift_u[c]:+.3f}" for c in COMBOS) + ".")
    md.append(f"- Coverage: lowest {SHORT[min_cov_c]} {100 * cov(res, min_cov_c):.1f}% "
              f"(clean {100 * cov(res, 'clean'):.1f}%).")
    md.append(f"- Induced window missing ratio m: mean max {100 * max_m:.1f}% ({SHORT[max_m_c]}); "
              f"per-clip max m {max_m_clip:.3f} ({SHORT[max_m_clip_row['condition']]}, "
              f"{max_m_clip_row['clip']}); mean w_rf max {max_wrf_mean:.3f} ({SHORT[adapt_c]}); "
              f"{n_wrf_gt} clips have w_rf > 0.5 (threshold m=0.30).")
    if any_adapt:
        md.append("- Adaptive weights engaged only marginally: "
                  + ", ".join(f"{SHORT[c]} {n} {'clip' if n == 1 else 'clips'}" for c, n in
                              sorted(trig_by_cond.items(), key=lambda kv: -kv[1]))
                  + f" ({n_wrf_gt} clip-condition rows with w_rf > 0.5; max w_rf {max_wrf_clip:.3f}); "
                  + f"predictions changed on {len(pred_diff)} clip(s) across all 13 conditions"
                  + (": " + "; ".join(
                      f"{SHORT[d[0]]} {d[1]} true={CLASSES[d[2]]} fixed={CLASSES[d[3]]} "
                      f"adaptive={CLASSES[d[4]]} (m={d[5]}, w_rf={d[6]})" for d in pred_diff)
                     if pred_diff else "")
                  + ". Adaptive vs fixed answered macro-F1 differs on: "
                  + (", ".join(f"{SHORT[c]} {fnum(f1(res, c, 'A24_fixed'))}->"
                               f"{fnum(f1(res, c, 'A24_adaptive'))}" for c in diff_fix_ad) or "none")
                  + "; unanswered-as-error differs on: "
                  + (", ".join(SHORT[c] for c in diff_fix_ad_u) or "none") + ".")
    else:
        md.append("- **The adaptive branch never engaged** across all 13 pixel conditions "
                  "(all w_rf = 0.500; max per-clip m below 0.30). A2.4's results come from the "
                  "missing-augmented retrained members (A2.3 LSTM+mask) and mask, not from "
                  "weight switching.")
    md.append("- Heavy tier frozen ENS: "
              + ", ".join(f"{SHORT[c]} {fnum(f1(res, c, 'ENS'))}"
                          f" (unans {fnum(f1u(res, c, 'ENS'))})" for c in HEAVY) + ".")
    md.append("- Compounding (frozen ENS light -> heavy): "
              + "; ".join(f"{SHORT[a]} {fnum(f1(res, a, 'ENS'))} -> {SHORT[b]} {fnum(f1(res, b, 'ENS'))}"
                          for a, b in pairs) + ".")
    md.append("- Clean ENS " + fnum(f1_clean) + " (wrong: " + wr("clean") + "); "
              + "worst heavy wrong clips: " + SHORT[w_ens_h] + " -> "
              + (wr(w_ens_h) if len(wrong.get((w_ens_h, "ENS"), [])) <= 10
                 else f"{len(wrong.get((w_ens_h, 'ENS'), []))} clips, see clips CSV") + ".")
    if conf_h0 and conf_h1:
        md.append("- Heavy errors are systematically biased to one class: "
                  + "; ".join(f"{SHORT[cc]} {cf[1]}/{cf[2]} wrong answered clips predicted as "
                              f"{cf[0]} (answered {cf[3]}/75)" for cc, cf in
                              ((h_ens_sorted[0], conf_h0), (h_ens_sorted[1], conf_h1)))
                  + "; jumping_jack ENS recall 0.50 / 0 / 0 / 0.50 on stack_heavy / dark_blur / "
                    "noise_lowres / stack_heavy_patch.")
    md.append(f"- High-confidence shift remains: hi-conf>0.5sw up to "
              f"{100 * shift(res, max_hic_c, 'high_conf_frac_gt_0.5sw'):.1f}% ({SHORT[max_hic_c]}); "
              + (f"largest single-clip median shift {max_shift_row['clip']} "
                 f"({max_shift_row['condition']}) = {float(max_shift_row['shift_median_sw']):.3f} sw "
                 f"with m={max_shift_row['missing_ratio_m']} (visible but wrong coordinates)."
                 if max_shift_row else ""))
    if s2_ref:
        md.append("- S2 single-axis frozen ENS reference (same clean pairing): "
                  + ", ".join(f"{k} {v:.3f}" for k, v in s2_ref.items()) + ".")
    md.append("\n## Caveats\n")
    for cav in res["meta"]["caveats"]:
        md.append(f"- {cav}")
    md.append("- Only 13 pre-specified combos (6 light + 7 heavy), not a full combination grid; "
              "noise RNG is np.random.default_rng(42) per condition stepped per processed frame, "
              "so reproducibility assumes the same clip traversal order.")
    md.append("- Heavy strengths are deliberate stress tests (e.g. brightness x0.22, noise sigma=28) "
              "to find failure boundaries, not typical real cameras; 75 test clips means one clip "
              "~0.013 macro-F1, and answered-clip F1 is optimistic when coverage drops.")
    md.append("\n## Files\n")
    md.append("- `activity_demo/eval_env_degradation.py` — condition specs (light + heavy) + extraction + evaluation")
    md.append("- `data/cache_<condition>.npz`, `data/env_degradation_eval.json`, `data/env_degradation_clips.csv`")
    md.append("- `A2_5_review_zh.html`, `A2_5_results_en.md`, `a2_5_summary.json`, `a2_5_table.csv`")
    md.append("- `figures/fig_A2_5_env_degradation.{png,pdf}`, `README.md`")
    with open(os.path.join(A25_DIR, "A2_5_results_en.md"), "w") as f:
        f.write("\n".join(md) + "\n")

    # =====================================================================
    # README
    # =====================================================================
    rm = []
    rm.append("# A2.5 — 环境鲁棒性：轻量 + 重档组合像素退化（轻档 2026-12-18 / 重档 2026-12-19）\n")
    rm.append("对应 FYP 线清单 A2.5（环境鲁棒性）。与 S2 单轴像素退化"
              "（`results/image_degradation_20261216/`）互补：轻档 6 个条件（2–4 个轻/中档操作叠加）"
              "在 2026-12-18 首测；重档 7 个条件（极暗/强模糊/强噪声/低清低码率/躯干与下肢遮挡/过曝/最重叠加）"
              "在 2026-12-19 补齐，目标是找检测与融合的失效边界。全部在 YOLO 之前改帧；"
              "clean 配对基线复用 S2 的 `clean_paired` 缓存。同时评测冻结基线（RF/LSTM/ENS）与 "
              "A2.4 缺失自适应融合（seed42，部署默认）。\n")
    rm.append("## 13 个组合条件\n")
    rows = [[c, TIER_ZH[c], COMBO_DEF_ZH[c]] for c in COMBOS]
    rm.append(md_table(["条件", "档位", "组合操作（按顺序）"], rows))
    rm.append("\n## 结果摘要（macro-F1 在出结论 clip 上）\n")
    rows = []
    for c in CONDS:
        d = res["conditions"][c]
        rows.append([c, TIER_ZH[c], f"{d['n_verdict']}/{d['n_clips']}",
                     f"{100 * d['frame_coverage']:.1f}",
                     f"{100 * mval(res, c, 'joint_frame_missing_ratio_mean'):.1f}",
                     fnum(mval(res, c, "w_rf_mean")),
                     fnum(f1(res, c, "ENS")), fnum(f1(res, c, "A24_fixed")),
                     fnum(f1(res, c, "A24_adaptive"))])
    rm.append(md_table(["条件", "档位", "出结论", "帧覆盖%", "缺失 m%", "mean w_rf",
                        "冻结 ENS", "A2.4 固定", "A2.4 自适应 ★"], rows))
    rm.append(f"\n- 轻档冻结 ENS："
              + "；".join(f"{SHORT[c]} {fnum(f1(res, c, 'ENS'))}" for c in LIGHT)
              + f"；A2.4 自适应最低 {min(f1(res, c, 'A24_adaptive') for c in LIGHT):.3f}。")
    rm.append(f"- 重档冻结 ENS 最差：{SHORT[w_ens_h]} {fnum(f1(res, w_ens_h, 'ENS'))}"
              f"（出结论口径）/ {fnum(f1u(res, w_ens_h, 'ENS'))}（无结论计错）；"
              f"A2.4 自适应重档最低 {fnum(f1(res, w_ad_h, 'A24_adaptive'))}"
              f"（{SHORT[w_ad_h]}），全部 13 条件最低 {min(f1(res, c, 'A24_adaptive') for c in COMBOS):.3f}。")
    rm.append("- 相对冻结 ENS（自适应 − ENS，出结论口径）："
              + "；".join(f"{SHORT[c]} {lift[c]:+.3f}" for c in COMBOS))
    rm.append(f"- 窗口缺失 m 均值最高 {100 * max_m:.1f}%（{SHORT[max_m_c]}），逐 clip 最大 "
              f"{max_m_clip:.3f}（{SHORT[max_m_clip_row['condition']]} / "
              f"{max_m_clip_row['clip']}）；{n_wrf_gt} 条 clip 的 w_rf>0.5"
              f"（最高 {max_wrf_clip:.3f}），mean w_rf 最高 {max_wrf_mean:.3f}（{SHORT[adapt_c]}）"
              + (f"——自适应权重只在少数重档触发（{trig_txt}），全 13 条件只改变 "
                 f"{len(pred_diff)} 条 clip 的预测。" if any_adapt else "——自适应分支未触发。"))
    rm.append("- 重档暴露 A2.4 反例：相对冻结 ENS 在 "
              + ("、".join(f"{SHORT[c]} {lift[c]:+.3f}" for c in neg_h) or "无")
              + " 被反超；A2.2 RF 成员在 "
              f"{len(rf_stronger)}/7 个重档强于 A2.3 LSTM+mask 成员"
              f"（如 stack_heavy RF {fnum(f1(res, 'stack_heavy', 'A24_RF'))} vs LSTM+mask "
              f"{fnum(f1(res, 'stack_heavy', 'A24_LSTM_mask'))}，noise_lowres "
              f"{fnum(f1(res, 'noise_lowres', 'A24_RF'))} vs "
              f"{fnum(f1(res, 'noise_lowres', 'A24_LSTM_mask'))}），但 0.5/0.5 融合被短板拖累，"
              "而 m 在噪声/低清/强模糊下几乎不涨，缺失权重无法切向 RF。"
              "重档失效边界：dark_blur 58/75 出结论、noise_lowres 59/75；最差冻结 ENS 0.200（dark_blur）。")
    rm.append("\n## 局限（详见审核页 §5）\n")
    rm.append("- 同一受试者/房间/衣服；合成组合退化 ≠ 真实环境证明（synthetic robustness is not proof）；"
              "重档是刻意压到失效边界的压力测试，不代表典型真实摄像头。")
    rm.append("- 重档参数在首 4 条 test clip 上冒烟确认管线后冻结（未按标签/准确率调参），属对 test 的轻度接触；")
    rm.append("- 无关节 GT：偏移是相对 clean_paired YOLO 输出；clean_paired 与存储 CSV 有 14/75 条 tracker 差异（见 S2 README）。")
    rm.append("- 仅 13 组预先设计的组合（6 轻 + 7 重），非全组合网格；75 条 test，1 条 clip≈0.013 macro-F1，"
              "覆盖下降时出结论口径偏乐观，需与无结论计错口径同看。")
    rm.append("\n## 复现\n")
    rm.append("```bash\n.venv/bin/python activity_demo/eval_env_degradation.py\n"
              ".venv/bin/python activity_demo/eval_env_degradation.py --stage analyze\n"
              ".venv/bin/python activity_demo/build_A2_5_report.py\n```")
    rm.append("\n## 文件\n")
    rm.append("\n".join(f"- `{a}` — {b}" for a, b in frows))
    with open(os.path.join(A25_DIR, "README.md"), "w") as f:
        f.write("\n".join(rm) + "\n")

    print("[save] A2_5_review_zh.html / A2_5_results_en.md / a2_5_summary.json / "
          "a2_5_table.csv / README.md / figures/fig_A2_5_env_degradation.{pdf,png}")


if __name__ == "__main__":
    main()
