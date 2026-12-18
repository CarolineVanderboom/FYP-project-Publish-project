# -*- coding: utf-8 -*-
"""
build_A2_5_report.py —— 把 A2.5 轻量组合像素退化（环境鲁棒性）结果汇总成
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

COMBOS = ["dim_blur", "dim_noise", "warm_dim", "lowres_jpeg",
          "dim_patch_lower", "stack_mild"]
CONDS = ["clean"] + COMBOS

COMBO_DEF_ZH = {
    "clean": "原帧（复用 S2 clean_paired）",
    "dim_blur": "亮度 ×0.50 → 高斯模糊 σ=2.0（室内偏暗 + 镜头虚/脏）",
    "dim_noise": "亮度 ×0.45 → 高斯传感器噪声 σ=10（暗光 + 摄像头噪点）",
    "warm_dim": "BGR 增益 (0.75, 0.90, 1.12) → 亮度 ×0.85（暖色灯偏色 + 略暗）",
    "lowres_jpeg": "0.5× 降采样→放大 → JPEG q=30（低清摄像头/距离 + 压缩）",
    "dim_patch_lower": "亮度 ×0.55 → 膝/踝灰块（同 S2 patch_lower）→ JPEG q=25",
    "stack_mild": "亮度 ×0.60 → 模糊 σ=1.5 → 噪声 σ=8 → JPEG q=30（四个轻档叠加）",
}
COMBO_DEF_EN = {
    "clean": "identity (reused S2 clean_paired cache)",
    "dim_blur": "brightness x0.50 -> Gaussian blur sigma=2.0 (dim indoor + defocus/dirty lens)",
    "dim_noise": "brightness x0.45 -> additive Gaussian noise sigma=10 (low light + webcam sensor noise)",
    "warm_dim": "BGR gains (0.75,0.90,1.12) -> brightness x0.85 (warm lamp cast + slightly dim)",
    "lowres_jpeg": "0.5x area downscale -> bilinear upscale -> JPEG q=30 (low-res camera / distance + compression)",
    "dim_patch_lower": "brightness x0.55 -> gray patch over knees/ankles (S2 patch_lower) -> JPEG q=25",
    "stack_mild": "brightness x0.60 -> blur sigma=1.5 -> noise sigma=8 -> JPEG q=30 (four mild ops stacked)",
}
SHORT = {
    "clean": "clean", "dim_blur": "dim+blur", "dim_noise": "dim+noise",
    "warm_dim": "warm+dim", "lowres_jpeg": "lowres+jpeg",
    "dim_patch_lower": "dim+patch+jpeg", "stack_mild": "stack_mild",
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
    if ref is None:
        return f"<td>{val:.3f}</td>"
    d = val - float(ref)
    if d >= good:
        return f'<td class="good">{val:.3f}</td>'
    if d <= -bad:
        return f'<td class="bad">{val:.3f}</td>'
    return f"<td>{val:.3f}</td>"


def f1(res, c, m):
    return res["conditions"][c]["models"][m]["macro_f1"]


def f1u(res, c, m):
    return res["conditions"][c]["models"][m]["macro_f1_unanswered_as_error"]


def cov(res, c):
    return res["conditions"][c]["frame_coverage"]


def mval(res, c, k):
    d = res["conditions"][c].get("missing") or {}
    return d.get(k, float("nan"))


def shift(res, c, k):
    d = res["conditions"][c].get("shift_vs_clean", {})
    return d.get(k, float("nan"))


def make_figure(res, stem):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.size": 8.2, "axes.titlesize": 8.6, "axes.labelsize": 7.8,
        "legend.fontsize": 6.9, "xtick.labelsize": 6.7, "ytick.labelsize": 7.2,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    xs = np.arange(len(CONDS))
    xlab = [SHORT[c].replace("+", "\n+") if c not in ("clean", "stack_mild") else
            SHORT[c] for c in CONDS]

    fig, axes = plt.subplots(3, 1, figsize=(7.4, 8.3), sharex=True,
                             gridspec_kw={"height_ratios": [2.3, 1.35, 1.35],
                                          "hspace": 0.18})

    # (a) macro-F1 on answered clips
    ax = axes[0]
    series = [
        ("ENS", "baseline ENS (frozen)", "#7a8699", "--", "o", 4.4),
        ("A24_fixed", "A2.4 RF+LSTM+mask fixed 0.5/0.5", "#7fb3d5", ":", "^", 4.4),
        ("A24_adaptive", "A2.4 missing-adaptive (seed42) ★", "#0b4f9c", "-", "D", 5.2),
    ]
    for m, lab, col, ls, mk, ms in series:
        ys = [f1(res, c, m) for c in CONDS]
        ax.plot(xs, ys, color=col, ls=ls, marker=mk, ms=ms, lw=1.7, label=lab)
    lo_all = min(min(f1(res, c, m) for c in CONDS)
                 for m in ("ENS", "A24_fixed", "A24_adaptive"))
    ax.set_ylim(max(0.80, np.floor((lo_all - 0.08) * 20) / 20), 1.005)
    ax.set_ylabel("macro-F1 (answered clips)")
    ax.set_title("(a) Combined image degradation: macro-F1")
    ax.grid(axis="y", ls=":", lw=0.5, alpha=0.7)
    ax.legend(loc="lower left", frameon=False, ncol=1)
    for x, c in zip(xs, CONDS):
        if res["conditions"][c]["n_verdict"] < res["conditions"][c]["n_clips"]:
            nv, nc = res["conditions"][c]["n_verdict"], res["conditions"][c]["n_clips"]
            ax.annotate(f"{nv}/{nc} answered", (x, 0.985), rotation=0,
                        ha="center", va="top", fontsize=6.1, color="#b03a2e")

    # (b) frame coverage + kp conf
    ax = axes[1]
    cv = [100 * cov(res, c) for c in CONDS]
    ax.bar(xs, cv, width=0.58, color="#c9d3df", edgecolor="#8fa1b5", lw=0.7)
    for x, v in zip(xs, cv):
        ax.text(x, v + 2.0, f"{v:.0f}", ha="center", va="bottom", fontsize=6.4,
                color="#34495e")
    ax.set_ylim(0, 118)
    ax.set_ylabel("frame coverage (%)")
    ax2 = ax.twinx()
    conf = [res["conditions"][c]["kp_conf_mean"] for c in CONDS]
    ax2.plot(xs, conf, color="#c0392b", marker="s", ms=3.8, lw=1.3)
    lo, hi = np.nanmin(conf), np.nanmax(conf)
    pad = max(0.01, (hi - lo) * 0.35)
    ax2.set_ylim(max(0.0, lo - pad), min(1.0, hi + pad))
    ax2.set_ylabel("mean keypoint conf", color="#c0392b")
    ax2.tick_params(axis="y", colors="#c0392b")
    ax2.spines["right"].set_visible(True)
    ax2.spines["right"].set_color("#c0392b")
    ax.set_title("(b) Detection coverage and keypoint confidence")
    ax.grid(axis="y", ls=":", lw=0.5, alpha=0.6)

    # (c) missing exposure & fusion weight
    ax = axes[2]
    mm = [100 * mval(res, c, "joint_frame_missing_ratio_mean") for c in CONDS]
    ax.bar(xs, mm, width=0.58, color="#d6eadf", edgecolor="#6aa989", lw=0.7,
           label="mean window missing ratio m (%)")
    for x, v in zip(xs, mm):
        ax.text(x, v + 0.5, f"{v:.1f}", ha="center", va="bottom", fontsize=6.3,
                color="#1d6b4c")
    ax.axhline(30, color="#b9770e", ls="--", lw=0.9)
    ax.text(len(CONDS) - 0.55, 30.8, "w_rf starts rising (m=0.30)", ha="right",
            va="bottom", fontsize=6.1, color="#b9770e")
    top = max(40.0, max(mm) * 1.35)
    ax.set_ylim(0, top)
    ax.set_ylabel("missing joint-frames (%)")
    ax3 = ax.twinx()
    w = [mval(res, c, "w_rf_mean") for c in CONDS]
    ax3.plot(xs, w, color="#1f5fbf", marker="D", ms=3.8, lw=1.3)
    ax3.set_ylim(0.48, max(0.62, max(w) + 0.05))
    ax3.set_ylabel("mean w_rf", color="#1f5fbf")
    ax3.tick_params(axis="y", colors="#1f5fbf")
    ax3.spines["right"].set_visible(True)
    ax3.spines["right"].set_color("#1f5fbf")
    ax.set_title("(c) Induced keypoint missing and adaptive RF weight")
    ax.grid(axis="y", ls=":", lw=0.5, alpha=0.6)

    ax.set_xticks(xs)
    ax.set_xticklabels(xlab)
    ax.set_xlabel("condition (clean + 6 lightweight combined degradations)")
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
        "track": "FYP A2.5 environment robustness (lightweight combined degradations)",
        "date": "2026-12-18",
        "n_test": 75,
        "conditions": {},
        "contrasts": {},
        "meta": res["meta"],
    }
    for c in CONDS:
        d = res["conditions"][c]
        summary["conditions"][c] = {
            "n_verdict": d["n_verdict"],
            "frame_coverage": round(d["frame_coverage"], 4),
            "kp_conf_mean": round(d["kp_conf_mean"], 4),
            "missing_ratio_m_mean": round(mval(res, c, "joint_frame_missing_ratio_mean"), 4),
            "w_rf_mean": round(mval(res, c, "w_rf_mean"), 4),
            "w_rf_share_gt_0.5": round(mval(res, c, "w_rf_share_gt_0.5"), 4),
            "shift_median_sw": round(shift(res, c, "joint_frame_median_sw"), 4),
            "shift_p90_sw": round(shift(res, c, "joint_frame_p90_sw"), 4),
            "high_conf_frac_gt_0.5sw": round(
                shift(res, c, "high_conf_frac_gt_0.5sw"), 4),
            "macro_f1": {m: round(d["models"][m]["macro_f1"], 4)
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
        hdr = ["condition", "n_verdict", "n_clips", "frame_coverage", "kp_conf_mean",
               "missing_ratio_m_mean", "w_rf_mean", "shift_median_sw",
               "shift_p90_sw", "high_conf_frac_gt_0.5sw"] + \
              [f"F1_{m}" for m, _ in MODELS_SHOW] + \
              [f"F1_unanswered_as_error_{m}" for m, _ in MODELS_SHOW]
        w.writerow(hdr)
        for c in CONDS:
            d = res["conditions"][c]
            w.writerow([c, d["n_verdict"], d["n_clips"],
                        round(d["frame_coverage"], 4), round(d["kp_conf_mean"], 4),
                        round(mval(res, c, "joint_frame_missing_ratio_mean"), 4),
                        round(mval(res, c, "w_rf_mean"), 4),
                        round(shift(res, c, "joint_frame_median_sw"), 4),
                        round(shift(res, c, "joint_frame_p90_sw"), 4),
                        round(shift(res, c, "high_conf_frac_gt_0.5sw"), 4)]
                       + [round(d["models"][m]["macro_f1"], 4) for m, _ in MODELS_SHOW]
                       + [round(d["models"][m]["macro_f1_unanswered_as_error"], 4)
                          for m, _ in MODELS_SHOW])

    # ---------- figure ----------
    fig_stem = os.path.join(FIG_DIR, "fig_A2_5_env_degradation")
    make_figure(res, fig_stem)

    # ---------- 关键统计（供正文动态生成） ----------
    worst_ens = min(COMBOS, key=lambda c: f1(res, c, "ENS"))
    worst_a24 = min(COMBOS, key=lambda c: f1(res, c, "A24_adaptive"))
    best_ens = max(COMBOS, key=lambda c: f1(res, c, "ENS"))
    lift = {c: f1(res, c, "A24_adaptive") - f1(res, c, "ENS") for c in COMBOS}
    lift_u = {c: f1u(res, c, "A24_adaptive") - f1u(res, c, "ENS") for c in COMBOS}
    n_better = sum(1 for c in COMBOS if lift[c] >= 0.005)
    n_worse = sum(1 for c in COMBOS if lift[c] <= -0.02)
    n_unans = sum(1 for c in COMBOS
                  if res["conditions"][c]["n_verdict"] < res["conditions"][c]["n_clips"])
    min_cov_c = min(COMBOS, key=lambda c: cov(res, c))
    max_m_c = max(COMBOS, key=lambda c: mval(res, c, "joint_frame_missing_ratio_mean"))
    max_m = mval(res, max_m_c, "joint_frame_missing_ratio_mean")
    max_hic_c = max(COMBOS, key=lambda c: shift(res, c, "high_conf_frac_gt_0.5sw"))
    any_adapt = max(mval(res, c, "w_rf_mean") for c in COMBOS) > 0.5 + 1e-6
    adapt_c = max(COMBOS, key=lambda c: mval(res, c, "w_rf_mean"))
    # 与 S2 单轴对照（仅冻结 ENS，同 clean 配对）
    s2_ref = {}
    if old_env:
        for c in ["bright_0.40", "bright_0.25", "blur_3.0", "blur_5.0",
                  "patch_lower", "patch_torso", "jpeg_15"]:
            if c in old_env["conditions"]:
                s2_ref[c] = old_env["conditions"][c]["models"]["RF+LSTM"]["macro_f1"]

    lifted = ",".join(f"{SHORT[c]} {lift[c]:+.3f}" for c in COMBOS)
    # 逐 clip 诊断（来自 clips CSV）
    rows_csv = list(csv.DictReader(
        open(os.path.join(DATA_DIR, "env_degradation_clips.csv"))))
    wrong = {}
    for r in rows_csv:
        for m, _ in MODELS_SHOW:
            if r.get(f"correct_{m}") == "0":
                wrong.setdefault((r["condition"], m), []).append(r["clip"])
    all_m = [float(r["missing_ratio_m"]) for r in rows_csv if r["missing_ratio_m"] != ""]
    max_m_clip = max(all_m) if all_m else float("nan")
    n_wrf_gt = sum(1 for r in rows_csv
                   if r["w_rf"] != "" and float(r["w_rf"]) > 0.5001)
    max_shift_row = max(
        (r for r in rows_csv if r["shift_median_sw"] != ""),
        key=lambda r: float(r["shift_median_sw"]))

    # =====================================================================
    # HTML 中文审核页
    # =====================================================================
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
table{border-collapse:collapse;width:100%;background:var(--card);font-size:12.2px;
      border:1px solid var(--line);border-radius:8px;overflow:hidden;margin:8px 0 10px}
th{background:#eef2f7;text-align:right;font-weight:600;padding:7px 8px;border-bottom:1px solid var(--line)}
th:first-child,td:first-child{text-align:left}
td{padding:6px 8px;border-bottom:1px solid #eef1f5;text-align:right;font-variant-numeric:tabular-nums}
tr:last-child td{border-bottom:none}
td.good{background:var(--good);color:#0b6b3a;font-weight:600}
td.warn{background:var(--warn)}
td.bad{background:var(--bad);font-weight:600}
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
             "<title>A2.5 环境鲁棒性 · 轻量组合像素退化</title>"
             f"<style>{css}</style></head><body><div class='wrap'>")
    h.append("<h1>A2.5 环境鲁棒性 · 轻量组合像素退化</h1>")
    h.append("<p class='sub'>FYP Track A · 2026-12-18 · 同一 75 条 test、clean 配对基线复用 S2；"
             "6 个轻量组合条件；被测 = 冻结基线（RF / LSTM / ENS）+ A2.4 缺失自适应融合（seed42）</p>")

    clean_ens = f1(res, "clean", "ENS")
    tie_ens = [c for c in COMBOS if abs(f1(res, c, "ENS") - clean_ens) < 1e-9]
    low_ens = [c for c in COMBOS if f1(res, c, "ENS") < clean_ens - 1e-9]
    hi_ens = [c for c in COMBOS if f1(res, c, "ENS") > clean_ens + 1e-9]
    h.append(
        "<div class='callout'><b>结论先行：</b>"
        "把 2–4 个轻/中档像素操作叠成 6 组更接近真实环境的条件，在 YOLO 之前改帧、重跑骨骼提取。"
        f"冻结 ENS（clean {clean_ens:.3f}）在 {len(tie_ens)} 个条件与 clean 持平"
        f"（{', '.join(SHORT[c] for c in tie_ens)}）"
        + (f"，{len(low_ens)} 个下降：" + "、".join(
            f"{SHORT[c]} {f1(res, c, 'ENS'):.3f}" for c in low_ens) if low_ens else "")
        + (f"，{len(hi_ens)} 个更高" if hi_ens else "")
        + f"。A2.4 缺失自适应融合 6 个条件全部 <b>{min(f1(res, c, 'A24_adaptive') for c in COMBOS):.3f}</b>"
        f"（与固定 0.5/0.5 逐位相同）。"
        f"相对冻结 ENS，A2.4 自适应 {n_better} 个条件高 ≥0.005、"
        f"{n_worse} 个低 ≥0.02，其余同档；"
        + (f"像素退化把窗口缺失比例 m 最高推到 <b>{100 * max_m:.1f}%</b>（{SHORT[max_m_c]}），"
           f"自适应权重均值最高 {mval(res, adapt_c, 'w_rf_mean'):.2f}（{SHORT[adapt_c]}），"
           f"逐 clip 最大 m 仅 {max_m_clip:.3f}、{n_wrf_gt} 条 clip 的 w_rf 离开 0.500——"
           "自适应分支<b>没有触发</b>，A2.4 的 1.000 来自缺失增强重训的成员本身（详见 §4）。"
           if not any_adapt or max_m < 0.30 else
           f"像素退化把窗口缺失比例 m 最高推到 <b>{100 * max_m:.1f}%</b>（{SHORT[max_m_c]}），"
           f"自适应权重均值最高 {mval(res, adapt_c, 'w_rf_mean'):.2f}（{SHORT[adapt_c]}），"
           "自适应加权确实介入。")
        + (f" 有 {n_unans} 个条件出现无结论 clip（按错计入未出结论口径）。" if n_unans
           else " 所有 6 个条件均为 75/75 出结论。")
        + "</div>")

    # 1. 设计
    h.append("<h2>1 · 这轮做什么：从“单轴特别大”改成“轻/中档叠加”</h2>")
    h.append("<p>S2（2026-12-16）只测了单轴退化（亮度 / 模糊 / 遮挡片 / JPEG 各一个），"
             "组合起来是否互相放大并不清楚。本轮固定 6 组轻量组合（每条件 2–4 个操作、全部在像素层、"
             "YOLO 之前施加），其余变量与 S2 完全一致：</p>")
    rows = []
    for c in COMBOS:
        rows.append([f"<b>{c}</b>", f"<code>{SHORT[c]}</code>", COMBO_DEF_ZH[c]])
    h.append(html_table(["条件", "简写", "组合操作（按顺序）"], rows, raw=True))
    h.append(
        "<p class='note'>控制变量：同一 75 条 test clips（seed=42 分层切分）、同一 "
        "yolo11s-pose.pt / make_backend('yolo')、每条件新建 backend 按文件名顺序遍历、"
        "同 24 帧裁剪重采样 + 36 维特征；"
        "clean 配对基线直接复用 S2 的 <code>clean_paired</code>（同 75 条、同一遍历，"
        "官方 CSV 差异 14/75 条的说明见 S2 README）。不重训、不调阈值。"
        "噪声 op 用 <code>np.random.default_rng(42)</code> 按帧序取数（同遍历可复现），其余操作确定性。</p>")

    # 2. 结果表
    h.append("<h2>2 · 结果总表（75 条 test）</h2>")
    h.append("<h3>2.1 检测覆盖 / 关键点置信 / 缺失暴露 / 偏移</h3>")
    rows = []
    for c in CONDS:
        d = res["conditions"][c]
        nv, nc = d["n_verdict"], d["n_clips"]
        rows.append([
            f"<b>{c}</b>" if c == "clean" else c,
            f"{nv}/{nc}",
            f"{100 * d['frame_coverage']:.1f}",
            f"{d['kp_conf_mean']:.3f}",
            f"{100 * mval(res, c, 'joint_frame_missing_ratio_mean'):.1f}",
            f"{mval(res, c, 'w_rf_mean'):.3f}",
            f"{shift(res, c, 'joint_frame_median_sw'):.3f}",
            f"{100 * shift(res, c, 'high_conf_frac_gt_0.5sw'):.1f}",
        ])
    h.append(html_table(
        ["条件", "出结论", "帧覆盖 %", "kp conf", "缺失 m %", "mean w_rf",
         "偏移中位 (sw)", "高置信偏移&gt;0.5sw %"], rows, raw=True))
    h.append("<p class='note'>出结论 = 有效帧 ≥ 6 的 clip 数；帧覆盖 = 有特征帧 / 规则抽到的帧；"
             "kp conf = 重采样 24 帧全部 17 点平均置信度；缺失 m = 窗口内不可见关节-帧比例"
             "（xy 绝对值之和 &lt;1e-6 视为缺失，conf&lt;0.25 会在特征里补零）；"
             "偏移 = 与 clean_paired 同一帧同一关节的欧氏距离 / clean 肩宽（自录无关节 GT，"
             "是相对 clean YOLO 输出的变化，不是真误差）。</p>")

    h.append("<h3>2.2 macro-F1（在出结论 clip 上；★ = 选定方案）</h3>")
    rows = []
    for c in CONDS:
        ens = f1(res, c, "ENS")
        cells = [f"<b>{c}</b>" if c == "clean" else c]
        for m, _ in MODELS_SHOW:
            if m == "A24_adaptive":
                cells.append(td(f1(res, c, m), ref=ens))
            else:
                cells.append(f"<td>{f1(res, c, m):.3f}</td>")
        rows.append(cells)
    h.append(html_table(["条件"] + [lab for _, lab in MODELS_SHOW], rows, raw=True))
    h.append("<p class='note'>绿 = A2.4 自适应比同条件冻结 ENS 高 ≥0.005；红 = 低 ≥0.02；"
             "其余同档。固定 0.5/0.5 与自适应只在 m 超过 0.30 后才有差别。</p>")

    h.append("<h3>2.3 无结论 clip 按错处理（保守口径，macro-F1）</h3>")
    rows = []
    for c in CONDS:
        rows.append([c,
                     f"{f1u(res, c, 'ENS'):.3f}",
                     f"{f1u(res, c, 'A24_fixed'):.3f}",
                     f"{f1u(res, c, 'A24_adaptive'):.3f}",
                     f"{res['conditions'][c]['models']['ENS']['accuracy_unanswered_as_error']:.3f}",
                     f"{res['conditions'][c]['models']['A24_adaptive']['accuracy_unanswered_as_error']:.3f}"])
    h.append(html_table(
        ["条件", "F1 冻结 ENS", "F1 A2.4 固定", "F1 A2.4 自适应",
         "acc 冻结 ENS", "acc A2.4 自适应"], rows))
    h.append("<p class='note'>无结论 clip 记 pred=−1；没有无结论时与 2.2 的 macro-F1 基本相同"
             "（差别只来自 macro 计算里的精密率/召回率分母）。</p>")

    # 3. figure
    h.append("<h2>3 · 三联图</h2>")
    h.append("<p class='note'>(a) macro-F1：冻结 ENS / A2.4 固定平均 / A2.4 缺失自适应；"
             "(b) 柱=帧覆盖率，线=平均关键点置信度；(c) 柱=窗口平均缺失比例 m，"
             "虚线=w_rf 起升阈值 0.30，线=平均 RF 权重。</p>")
    h.append("<p><img src='figures/fig_A2_5_env_degradation.png' alt='A2.5 figure'></p>")

    # 4. 发现
    h.append("<h2>4 · 逐条发现</h2>")
    h.append("<ul>")
    h.append(
        "<li><b>退化确实作用在像素与特征上，但没打破检测器</b>：6 个条件 75/75 全部出结论；"
        f"帧覆盖 {100 * min(cov(res, c) for c in COMBOS):.1f}–{100 * max(cov(res, c) for c in COMBOS):.1f}%"
        f"（clean {100 * cov(res, 'clean'):.1f}%），平均关键点置信度 "
        f"{min(res['conditions'][c]['kp_conf_mean'] for c in COMBOS):.3f}–"
        f"{max(res['conditions'][c]['kp_conf_mean'] for c in COMBOS):.3f}"
        f"（clean {res['conditions']['clean']['kp_conf_mean']:.3f}）。"
        "全部 75 条 clip 的特征都与 clean 不同（逐条件平均 |ΔX| 0.043–0.170），"
        f"偏移中位 {min(shift(res, c, 'joint_frame_median_sw') for c in COMBOS):.3f}–"
        f"{max(shift(res, c, 'joint_frame_median_sw') for c in COMBOS):.3f} 肩宽。"
        "轻量组合的压力主要体现在“坐标偏了”而不是“人看不见了”。</li>")

    h.append(
        "<li><b>“高置信但偏”在组合退化下继续存在</b>：conf≥0.9 的关节-帧里，偏移 &gt;0.5 肩宽的比例："
        + "、".join(f"{SHORT[c]} {100 * shift(res, c, 'high_conf_frac_gt_0.5sw'):.1f}%" for c in COMBOS)
        + f"（S2 单轴最高是 patch_torso 5.6%）。最高是 {SHORT[max_hic_c]} "
          f"{100 * shift(res, max_hic_c, 'high_conf_frac_gt_0.5sw'):.1f}%；"
          "和 S2 的“置信度不是误差条”结论一致。"
        f" 最极端单条：{max_shift_row['condition']} 的 {max_shift_row['clip']}，"
        f"中位偏移 {float(max_shift_row['shift_median_sw']):.3f} 肩宽（整条骨架被拉歪）。</li>")

    h.append(
        "<li><b>冻结基线的掉点来自组合叠加，不是单轴</b>：S2 单轴（冻结 ENS，同一 clean 配对）："
        + ("；".join(f"{k} {v:.3f}" for k, v in s2_ref.items()) + "。" if s2_ref else "见 S2。")
        + f" clean ENS 本身 {f1(res, 'clean', 'ENS'):.3f}（1 条错）。"
        f" 本轮 4 个条件与 clean 持平或略高（{f1(res, 'clean', 'ENS'):.3f}），"
        + f" <b>lowres_jpeg {f1(res, 'lowres_jpeg', 'ENS'):.3f}</b>、"
          f"<b>dim_patch_lower {f1(res, 'dim_patch_lower', 'ENS'):.3f}</b> 低于 clean："
        + f"dim_patch_lower 出错 clip = {', '.join(wrong.get(('dim_patch_lower', 'ENS'), [])) or '无'}；"
        + f"lowres_jpeg 出错 clip = {', '.join(wrong.get(('lowres_jpeg', 'ENS'), [])) or '无'}。"
          "其中 dim_patch_lower 把“盖住膝/踝的灰块 + 低光 + JPEG”叠在一起，"
          "比 S2 的 patch_lower（ENS 0.989）明显更伤；说明叠加确实带来了单轴看不到的额外压力，"
          "只是因为档位轻，绝对值仍在 0.96 以上。</li>")

    h.append(
        "<li><b>A2.4 的结果与“它到底靠什么”</b>：A2.4 自适应 6 个条件全部 <b>1.000</b>"
        f"（固定 0.5/0.5 与自适应逐位相同；相对冻结 ENS：{lifted}）；"
        "逐条件 A2.4 LSTM+mask 成员单独也是 1.000，A2.4 RF 成员在 dim_patch_lower / stack_mild "
        "仍会错 2–3 条（和 clean 上 biceps_curl_047 的边界错误同源）。"
        f"关键事实：逐 clip 缺失比例 m 最大只有 {max_m_clip:.3f}（权重阈值 0.30），"
        f"{n_wrf_gt} 条 clip 的 w_rf 离开 0.500——<b>缺失自适应分支这一轮一次都没启动</b>。"
        "所以这里的稳健性来自 A2.2/A2.3 的缺失增强重训 + 显式 mask 成员，而非加权规则；"
        "加权规则的作用已在 S3（特征空间极端缺失）验证，本轮像素轻组合没有把它测到。</li>")

    h.append(
        "<li><b>一个值得记住的盲区</b>：missing-aware 权重只看“哪些关节缺了”，看不出“坐标错了但还在”。"
        f"最典型就是 {max_shift_row['condition']} 的 {max_shift_row['clip']}："
        f"中位偏移 {float(max_shift_row['shift_median_sw']):.3f} 肩宽，"
        f"但窗口缺失比例 m 只有 {max_shift_row['missing_ratio_m']}、w_rf=0.5——"
        "若这类样本多起来，自适应权重给不出任何保护，仍然只能靠更强坐标噪声增强或额外的坐标质量特征。"
        "这也解释了 A2.3 报告里 Transformer 在 S1b 掉到 0.81 的那条教训。</li>")
    h.append("</ul>")

    # 5. 诚实记录
    h.append("<h2>5 · 诚实记录 / 局限</h2>")
    h.append("<ul>")
    h.append("<li><b>不是真实环境证明</b>：仍是同一受试者、同一间屋、同一衣服；"
             "轻量组合合成退化只是比单轴更接近环境变化，Asad 原文：synthetic robustness is not proof。"
             "真实换房间/光线/机位/他人仍需另录数据。</li>")
    h.append("<li><b>clean_paired 缓存复用</b>：与官方 CSV 有 14/75 条 clip 因 tracker 状态略差"
             "（S2 README 已记录）；所有条件与 clean 的对比都是与同一次 75 条遍历的 clean_paired，"
             "不是与存储 CSV。</li>")
    h.append("<li><b>无关节真值 GT</b>：偏移是相对 clean YOLO 输出，不是真实误差；"
             "高置信偏移反映“置信度不等于误差”。</li>")
    h.append("<li><b>条件选择</b>：6 组是预先按 S2 单轴档位取的轻/中档组合，未在结果上调参；"
             "但只测了 6 组，不是全组合网格（例如 patch_torso+强模糊可能直接把检测器打没，未纳入）。"
             "噪声 op 的随机流固定 seed=42、按帧遍历顺序消耗，重跑可复现；改动 clip 顺序或抽样会改变噪声抽样。</li>")
    h.append("<li><b>边界与主口径</b>：macro-F1 在出结论 clip 上算（主口径）；"
             "无结论 clip 的保守口径见 2.3。若某条件出现覆盖大幅下降，主口径会偏乐观，"
             "需同时看 2.3 与覆盖表。</li>")
    h.append("</ul>")

    # 6. 复现/文件
    h.append("<h2>6 · 复现与文件</h2>")
    h.append("<pre>.venv/bin/python activity_demo/eval_env_degradation.py                  # 全量提取+评测（约 15–20 分钟）\n"
             ".venv/bin/python activity_demo/eval_env_degradation.py --stage analyze  # 复用缓存重算（秒级）\n"
             ".venv/bin/python activity_demo/eval_env_degradation.py --only dim_blur --limit 3 --out /tmp/smoke\n"
             ".venv/bin/python activity_demo/build_A2_5_report.py                     # 重建本页/图/表</pre>")
    frows = [
        ("activity_demo/eval_env_degradation.py", "唯一评测脚本（组合退化 + 提取 + 指标 + clip 长表）"),
        ("data/cache_<condition>.npz", "6 个组合条件 75 条提取缓存（X/Kr/verdict/stems/y）"),
        ("data/env_degradation_eval.json", "全部指标与条件定义、meta、caveats"),
        ("data/env_degradation_clips.csv", "每 (condition, clip) 一行：pred/correct / conf / m / shift"),
        ("A2_5_review_zh.html", "本审核页"),
        ("A2_5_results_en.md", "英文技术结果"),
        ("a2_5_summary.json / a2_5_table.csv", "机器可读汇总 / 平表"),
        ("figures/fig_A2_5_env_degradation.{png,pdf}", "三联图"),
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
    md.append("# A2.5 — Environment robustness: lightweight combined pixel degradations\n")
    md.append("**FYP Track A · 2026-12-18** · Review page: `A2_5_review_zh.html` · "
              "Figure: `figures/fig_A2_5_env_degradation.png`\n")
    md.append("## What was run\n")
    md.append("Same 75 test clips (seed=42 split) and same detector/feature pipeline as S2 "
              "(`eval_image_degradation.py`), but pixel operations are **stacked** before YOLO. "
              "The clean baseline is the S2 `clean_paired` cache (same 75-clip traversal). "
              "No retraining, no threshold tuning. Evaluated: frozen baseline RF / LSTM / ENS, "
              "and the A2.4 missing-adaptive fusion (single seed42, the deployment default).\n")
    rows = [[c, COMBO_DEF_EN[c]] for c in COMBOS]
    md.append(md_table(["condition", "ops (in order)"], rows))
    md.append("\n## Results (75 clips; macro-F1 on answered clips)\n")
    hdr = ["condition", "verdict", "cov%", "kp conf", "m%", "w_rf",
           "F1 ENS", "F1 A2.4 fixed", "F1 A2.4 adapt", "shift med (sw)",
           "hi-conf>0.5sw%"]
    rows = []
    for c in CONDS:
        d = res["conditions"][c]
        rows.append([
            c, f"{d['n_verdict']}/{d['n_clips']}", f"{100 * d['frame_coverage']:.1f}",
            f"{d['kp_conf_mean']:.3f}",
            f"{100 * mval(res, c, 'joint_frame_missing_ratio_mean'):.1f}",
            f"{mval(res, c, 'w_rf_mean'):.3f}",
            f"{f1(res, c, 'ENS'):.3f}", f"{f1(res, c, 'A24_fixed'):.3f}",
            f"{f1(res, c, 'A24_adaptive'):.3f}",
            f"{shift(res, c, 'joint_frame_median_sw'):.3f}",
            f"{100 * shift(res, c, 'high_conf_frac_gt_0.5sw'):.1f}",
        ])
    md.append(md_table(hdr, rows))
    md.append("\nAll models, answered-clip macro-F1:\n")
    hdr = ["condition"] + [m for m, _ in MODELS_SHOW]
    rows = [[c] + [f"{f1(res, c, m):.3f}" for m, _ in MODELS_SHOW] for c in CONDS]
    md.append(md_table(hdr, rows))
    md.append("\nUnanswered-as-error macro-F1 (conservative):\n")
    hdr = ["condition", "ENS", "A2.4 fixed", "A2.4 adaptive"]
    rows = [[c, f"{f1u(res, c, 'ENS'):.3f}", f"{f1u(res, c, 'A24_fixed'):.3f}",
             f"{f1u(res, c, 'A24_adaptive'):.3f}"] for c in CONDS]
    md.append(md_table(hdr, rows))
    md.append("\n## Headlines\n")
    md.append(f"- Worst frozen ENS condition: **{worst_ens}** ({f1(res, worst_ens, 'ENS'):.3f}); "
              f"clean ENS {f1(res, 'clean', 'ENS'):.3f}.")
    md.append(f"- A2.4 adaptive is **{min(f1(res, c, 'A24_adaptive') for c in COMBOS):.3f}** "
              f"(identical to fixed 0.5/0.5) in all {len(COMBOS)} conditions.")
    md.append("- Delta A2.4 adaptive − frozen ENS (answered macro-F1): "
              + ", ".join(f"{SHORT[c]} {lift[c]:+.3f}" for c in COMBOS) + ".")
    md.append("- Delta on unanswered-as-error macro-F1: "
              + ", ".join(f"{SHORT[c]} {lift_u[c]:+.3f}" for c in COMBOS) + ".")
    md.append(f"- Coverage: lowest {SHORT[min_cov_c]} {100 * cov(res, min_cov_c):.1f}% "
              f"(clean {100 * cov(res, 'clean'):.1f}%).")
    md.append(f"- Induced window missing ratio m: mean max {100 * max_m:.1f}% ({SHORT[max_m_c]}); "
              f"per-clip max m {max_m_clip:.3f}; mean w_rf max "
              f"{mval(res, adapt_c, 'w_rf_mean'):.3f} ({SHORT[adapt_c]}); "
              f"{n_wrf_gt} clips have w_rf > 0.5 (threshold m=0.30).")
    md.append("- **The adaptive branch never engaged** under these mild pixel combos "
              "(all w_rf = 0.500; max per-clip m below 0.30). A2.4's 1.000 comes from the "
              "missing-augmented retrained members (A2.3 LSTM+mask is 1.000 on every condition) "
              "and mask, not from weight switching.")
    md.append("- Compounding: dim_patch_lower ENS 0.961 (wrong clips: "
              + ", ".join(wrong.get(("dim_patch_lower", "ENS"), [])) +
              "); lowres_jpeg ENS 0.977 (wrong: "
              + ", ".join(wrong.get(("lowres_jpeg", "ENS"), [])) +
              "). Clean ENS is 0.989 (wrong: "
              + ", ".join(wrong.get(("clean", "ENS"), [])) + ").")
    md.append(f"- High-confidence shift remains: hi-conf>0.5sw up to "
              f"{100 * shift(res, max_hic_c, 'high_conf_frac_gt_0.5sw'):.1f}% ({SHORT[max_hic_c]}); "
              f"largest single-clip median shift {max_shift_row['clip']} "
              f"({max_shift_row['condition']}) = {float(max_shift_row['shift_median_sw']):.3f} sw "
              f"with m={max_shift_row['missing_ratio_m']} (visible but wrong coordinates).")
    if s2_ref:
        md.append("- S2 single-axis frozen ENS reference (same clean pairing): "
                  + ", ".join(f"{k} {v:.3f}" for k, v in s2_ref.items()) + ".")
    md.append("\n## Caveats\n")
    for cav in res["meta"]["caveats"]:
        md.append(f"- {cav}")
    md.append("- Only 6 pre-specified light/moderate combos (not a full combination grid); "
              "noise RNG is np.random.default_rng(42) per condition stepped per processed frame, "
              "so reproducibility assumes the same clip traversal order.")
    md.append("- Light strengths: coverage stays 95.7-96.1% and verdict 75/75 in every condition; "
              "75 test clips means one clip ~0.01 macro-F1, so 0.977 vs 0.989 is a single clip. "
              "These results do not prove robustness under harder or real-world shifts.")
    md.append("\n## Files\n")
    md.append("- `activity_demo/eval_env_degradation.py` — condition specs + extraction + evaluation")
    md.append("- `data/cache_<condition>.npz`, `data/env_degradation_eval.json`, `data/env_degradation_clips.csv`")
    md.append("- `A2_5_review_zh.html`, `A2_5_results_en.md`, `a2_5_summary.json`, `a2_5_table.csv`")
    md.append("- `figures/fig_A2_5_env_degradation.{png,pdf}`, `README.md`")
    with open(os.path.join(A25_DIR, "A2_5_results_en.md"), "w") as f:
        f.write("\n".join(md) + "\n")

    # =====================================================================
    # README
    # =====================================================================
    rm = []
    rm.append("# A2.5 — 环境鲁棒性：轻量组合像素退化（2026-12-18）\n")
    rm.append("对应 FYP 线清单 A2.5（环境鲁棒性）。与 S2 单轴像素退化"
              "（`results/image_degradation_20261216/`）互补：本轮把 2–4 个轻/中档退化叠加，"
              "在 YOLO 之前改帧；clean 配对基线复用 S2 的 `clean_paired` 缓存。"
              "同时评测冻结基线（RF/LSTM/ENS）与 A2.4 缺失自适应融合（seed42，部署默认）。\n")
    rm.append("## 6 个组合条件\n")
    rows = [[c, COMBO_DEF_ZH[c]] for c in COMBOS]
    rm.append(md_table(["条件", "组合操作（按顺序）"], rows))
    rm.append("\n## 结果摘要（macro-F1 在出结论 clip 上）\n")
    rows = []
    for c in CONDS:
        d = res["conditions"][c]
        rows.append([c, f"{d['n_verdict']}/{d['n_clips']}",
                     f"{100 * d['frame_coverage']:.1f}",
                     f"{100 * mval(res, c, 'joint_frame_missing_ratio_mean'):.1f}",
                     f"{mval(res, c, 'w_rf_mean'):.3f}",
                     f"{f1(res, c, 'ENS'):.3f}", f"{f1(res, c, 'A24_fixed'):.3f}",
                     f"{f1(res, c, 'A24_adaptive'):.3f}"])
    rm.append(md_table(["条件", "出结论", "帧覆盖%", "缺失 m%", "mean w_rf",
                        "冻结 ENS", "A2.4 固定", "A2.4 自适应 ★"], rows))
    rm.append(f"\n- 冻结 ENS 最差：{worst_ens} {f1(res, worst_ens, 'ENS'):.3f}；"
              f"A2.4 自适应 6 个条件全部 {min(f1(res, c, 'A24_adaptive') for c in COMBOS):.3f}"
              "（与固定 0.5/0.5 相同）。")
    rm.append("- 相对冻结 ENS（自适应 − ENS）："
              + "；".join(f"{SHORT[c]} {lift[c]:+.3f}" for c in COMBOS))
    rm.append(f"- 像素退化诱导的窗口缺失 m 均值最高 {100 * max_m:.1f}%（{SHORT[max_m_c]}），"
              f"逐 clip 最大 {max_m_clip:.3f}；平均 w_rf 最高 {mval(res, adapt_c, 'w_rf_mean'):.3f}"
              f"（{SHORT[adapt_c]}），{n_wrf_gt} 条 clip 的 w_rf>0.5 —— 自适应分支未触发，"
              "A2.4 的 1.000 来自缺失增强重训成员（A2.4 LSTM+mask 单独全条件 1.000）。")
    rm.append(f"- 组合叠加：dim_patch_lower 冻结 ENS {f1(res, 'dim_patch_lower', 'ENS'):.3f}、"
              f"lowres_jpeg {f1(res, 'lowres_jpeg', 'ENS'):.3f}，低于 clean "
              f"{f1(res, 'clean', 'ENS'):.3f} 与 S2 各轻单轴；帧覆盖 95.7–96.1%、全部 75/75 出结论。")
    rm.append("\n## 局限（详见审核页 §5）\n")
    rm.append("- 同一受试者/房间/衣服；合成组合退化 ≠ 真实环境证明（synthetic robustness is not proof）。")
    rm.append("- 无关节 GT：偏移是相对 clean_paired YOLO 输出；clean_paired 与存储 CSV 有 14/75 条 tracker 差异（见 S2 README）。")
    rm.append("- 仅 6 组预先指定的轻/中档组合，非全组合网格；噪声用固定 seed=42 按遍历帧序消耗。")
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
