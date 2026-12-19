# -*- coding: utf-8 -*-
"""
build_A2_6_report.py —— 把 A2.6 质量门控路由 + 警示评测汇总成中文审核页 + 英文结果 + 图 + README。

输入：
  results/fyp_A2_20261217/a2_6/data/a2_6_eval.json
  results/fyp_A2_20261217/a2_6/data/a2_6_clips.csv
  results/fyp_A2_20261217/a2_6/gate_train.json
输出（results/fyp_A2_20261217/a2_6/）：
  A2_6_review_zh.html / A2_6_results_en.md / a2_6_summary.json /
  figures/fig_A2_6_quality_gate.png / README.md
运行：.venv/bin/python activity_demo/build_A2_6_report.py
"""
import json
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "results", "fyp_A2_20261217", "a2_6")
DATA = os.path.join(OUT, "data")
FIG = os.path.join(OUT, "figures")

CONDS = ["clean", "dim_blur", "dim_noise", "warm_dim", "lowres_jpeg",
         "dim_patch_lower", "stack_mild", "stack_heavy", "dark_blur",
         "noise_lowres", "dim_patch_torso", "heavy_patch_lower",
         "overexposed", "stack_heavy_patch"]
LIGHT = ["dim_blur", "dim_noise", "warm_dim", "lowres_jpeg",
         "dim_patch_lower", "stack_mild"]
HEAVY = ["stack_heavy", "dark_blur", "noise_lowres", "dim_patch_torso",
         "heavy_patch_lower", "overexposed", "stack_heavy_patch"]
COND_DEF = {
    "clean": "原帧",
    "dim_blur": "亮度×0.50 → 模糊σ2.0",
    "dim_noise": "亮度×0.45 → 噪声σ10",
    "warm_dim": "暖色偏色 → 亮度×0.85",
    "lowres_jpeg": "0.5×低清 → JPEG q30",
    "dim_patch_lower": "亮度×0.55 → 膝/踝灰块 → JPEG q25",
    "stack_mild": "亮度×0.60 → 模糊σ1.5 → 噪声σ8 → JPEG q30",
    "stack_heavy": "亮度×0.35 → 模糊σ3.0 → 噪声σ18 → JPEG q15 → 低清0.5×",
    "dark_blur": "亮度×0.22 → 模糊σ4.5 → JPEG q15",
    "noise_lowres": "亮度×0.30 → 噪声σ28 → 低清0.35× → JPEG q10",
    "dim_patch_torso": "亮度×0.40 → 躯干灰块 → 模糊σ2.0 → JPEG q15",
    "heavy_patch_lower": "亮度×0.35 → 膝/踝灰块 → 模糊σ2.0 → 噪声σ12 → JPEG q15",
    "overexposed": "亮度×1.9 → 模糊σ2.0 → 噪声σ8 → JPEG q25",
    "stack_heavy_patch": "亮度×0.35 → 模糊σ2.5 → 低清0.5× → 膝/踝灰块 → JPEG q15",
}


def loadj(p):
    return json.load(open(p))


def fnum(v, n=3):
    return "—" if v is None else f"{v:.{n}f}"


def pct(v, n=1):
    return "—" if v is None else f"{100 * float(v):.{n}f}%"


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


def html_table(hdr, rows):
    h = ["<div class='tablewrap'><table><thead><tr>" +
         "".join(f"<th>{c}</th>" for c in hdr) + "</tr></thead><tbody>"]
    for r in rows:
        cells = []
        for c in r:
            s = str(c)
            if s.startswith("<td"):
                cells.append(s)
            else:
                cells.append(f"<td>{s}</td>")
        h.append("<tr>" + "".join(cells) + "</tr>")
    h.append("</tbody></table></div>")
    return "\n".join(h)


def md_table(hdr, rows):
    out = ["| " + " | ".join(hdr) + " |",
           "|" + "|".join(["---"] * len(hdr)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out)


def make_figure(res, tr, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.size": 8.5, "axes.titlesize": 10, "axes.labelsize": 8.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "figure.facecolor": "white", "axes.facecolor": "white",
    })
    thr = tr["meta"]["threshold"]
    fig, axes = plt.subplots(1, 3, figsize=(17.0, 4.8),
                             gridspec_kw={"width_ratios": [1.18, 1.0, 1.0]})

    # (a) q_prob per condition (min..max + median)
    ax = axes[0]
    xs = np.arange(len(CONDS))
    lo = np.array([min(float(r["q_prob"]) for r in rows if r["condition"] == c) for c in CONDS])
    hi = np.array([max(float(r["q_prob"]) for r in rows if r["condition"] == c) for c in CONDS])
    med = np.array([np.median([float(r["q_prob"]) for r in rows if r["condition"] == c]) for c in CONDS])
    for x, l, h, m in zip(xs, lo, hi, med):
        ax.plot([x, x], [l, h], color="#9fb3c8", lw=2.2, solid_capstyle="round", zorder=2)
        ax.plot([x - 0.24, x + 0.24], [m, m], color="#1f4e79", lw=1.4, zorder=3)
    ax.axhline(thr, color="#c0392b", ls="--", lw=0.9)
    ax.text(len(CONDS) - 0.5, thr + 0.03, f"threshold = {thr:.3f}", color="#c0392b",
            ha="right", va="bottom", fontsize=7.6)
    ax.set_xticks(xs)
    ax.set_xticklabels(CONDS, rotation=55, ha="right", fontsize=6.8)
    ax.set_ylim(-0.04, 1.13)
    ax.set_ylabel("quality monitor P(severe)")
    ax.set_title("(a) Gate score by condition (range + median)")
    ax.axvspan(-0.5, 6.5, color="#e8f5e9", alpha=0.55, zorder=0)
    ax.axvspan(6.5, 13.5, color="#fdecea", alpha=0.55, zorder=0)
    ax.text(3.0, 1.055, "normal / light (7)", ha="center", fontsize=7.6, color="#2e7d32")
    ax.text(10.0, 1.055, "heavy (7)", ha="center", fontsize=7.6, color="#b03a2e")
    ax.grid(axis="y", ls=":", lw=0.45, alpha=0.6)

    # (b) heavy macro-F1: ENS vs A2.4 adaptive vs A2.6 gate
    ax = axes[1]
    xs = np.arange(len(HEAVY))
    w = 0.26
    v_ens = [res["conditions"][c]["models"]["ENS"]["macro_f1"] for c in HEAVY]
    v_a24 = [res["conditions"][c]["models"]["A24_adaptive"]["macro_f1"] for c in HEAVY]
    v_a26 = [res["conditions"][c]["models"]["A26_gate"]["macro_f1"] for c in HEAVY]
    ax.bar(xs - w, v_ens, w, color="#c5ccd6", label="Frozen ENS", zorder=2)
    ax.bar(xs, v_a24, w, color="#9ec5e8", label="A2.4 adaptive (missing only)", zorder=2)
    ax.bar(xs + w, v_a26, w, color="#1f4e79", label="A2.6 quality-gated ★", zorder=2)
    for x, va, vb in zip(xs, v_a24, v_a26):
        ax.text(x + w, vb + 0.012, f"{vb:.2f}", ha="center", va="bottom", fontsize=6.4, color="#12324a")
    ax.set_xticks(xs)
    ax.set_xticklabels(HEAVY, rotation=40, ha="right", fontsize=7.2)
    ax.set_ylim(0, 1.40)
    ax.set_ylabel("macro-F1 (answered clips)")
    ax.set_title("(b) Heavy tier macro-F1 (answered clips)")
    ax.legend(fontsize=6.6, frameon=False, loc="upper right", ncol=1, borderaxespad=0.2)
    ax.grid(axis="y", ls=":", lw=0.45, alpha=0.6)

    # (c) confidence-low warning: fire rate & caught errors
    ax = axes[2]
    xs = np.arange(len(HEAVY))
    conf_rate = [100.0 * res["conditions"][c]["warnings"]["conf_low_verdict_clips"] /
                 max(res["conditions"][c]["n_verdict"], 1) for c in HEAVY]
    caught = [res["conditions"][c]["warnings"]["conf_low_catches_routed_errors"] for c in HEAVY]
    errs = [res["conditions"][c]["warnings"]["routed_errors_total"] for c in HEAVY]
    ax.bar(xs, conf_rate, 0.55, color="#e6a15c", label="conf-low warning rate (%)", zorder=2)
    for x, c, e in zip(xs, caught, errs):
        ax.text(x, conf_rate[x] + 2.0, f"{c}/{e}", ha="center", va="bottom", fontsize=6.8,
                color="#6b3d12")
    ax.set_ylim(0, 110)
    ax.set_xticks(xs)
    ax.set_xticklabels(HEAVY, rotation=40, ha="right", fontsize=7.2)
    ax.set_ylabel("conf-low flag rate (%)")
    ax.set_title("(c) Conf-low warning: rate & errors caught")
    ax.legend(fontsize=7.0, frameon=False, loc="upper left")
    ax.grid(axis="y", ls=":", lw=0.45, alpha=0.6)

    fig.tight_layout()
    os.makedirs(FIG, exist_ok=True)
    p = os.path.join(FIG, "fig_A2_6_quality_gate.png")
    fig.savefig(p, dpi=190, bbox_inches="tight")
    plt.close(fig)
    return p


def main():
    res = loadj(os.path.join(DATA, "a2_6_eval.json"))
    tr = loadj(os.path.join(OUT, "gate_train.json"))
    import csv
    rows = list(csv.DictReader(open(os.path.join(DATA, "a2_6_clips.csv"))))
    thr = tr["meta"]["threshold"]
    conds_res = res["conditions"]
    sumry = res["gate_summary"]

    def cond_res(c):
        return conds_res[c]

    qprob = {}
    for c in CONDS:
        qs = [float(r["q_prob"]) for r in rows if r["condition"] == c]
        qprob[c] = {"min": min(qs), "med": float(np.median(qs)), "max": max(qs)}

    norm_max = max(qprob[c]["max"] for c in ["clean"] + LIGHT)
    heavy_min = min(qprob[c]["min"] for c in HEAVY)

    # ---------- summary json ----------
    summary = {
        "track": "FYP A2.6 input-quality gated fusion + warnings",
        "gate": {
            "threshold": thr, "oof_auc": tr["meta"]["oof_auc"],
            "target_fpr": tr["meta"]["target_fpr"],
            "normal_light_flagged_test": sum(cond_res(c)["gate"]["n_low_all"]
                                             for c in ["clean"] + LIGHT),
            "normal_light_clips_test": 7 * 75,
            "heavy_flagged_test": sum(cond_res(c)["gate"]["n_low_all"] for c in HEAVY),
            "heavy_clips_test": 7 * 75,
            "normal_light_qmax": norm_max, "heavy_qmin": heavy_min,
        },
        "mean_macro_f1": sumry,
        "heavy": {c: {
            "n_verdict": cond_res(c)["n_verdict"],
            "ENS": cond_res(c)["models"]["ENS"]["macro_f1"],
            "A24_adaptive": cond_res(c)["models"]["A24_adaptive"]["macro_f1"],
            "A26_gate": cond_res(c)["models"]["A26_gate"]["macro_f1"],
            "delta_vs_A24": cond_res(c)["models"]["A26_gate"]["macro_f1"] -
                            cond_res(c)["models"]["A24_adaptive"]["macro_f1"],
            "ENS_unanswered_as_error": cond_res(c)["models"]["ENS"]["macro_f1_unanswered_as_error"],
            "A24_unanswered_as_error": cond_res(c)["models"]["A24_adaptive"]["macro_f1_unanswered_as_error"],
            "A26_unanswered_as_error": cond_res(c)["models"]["A26_gate"]["macro_f1_unanswered_as_error"],
            "conf_low_verdict": cond_res(c)["warnings"]["conf_low_verdict_clips"],
            "errors": cond_res(c)["warnings"]["routed_errors_total"],
            "errors_caught_conf_low": cond_res(c)["warnings"]["conf_low_catches_routed_errors"],
        } for c in HEAVY},
        "warnings": {
            "routed_errors_total": sum(cond_res(c)["warnings"]["routed_errors_total"] for c in CONDS),
            "caught_by_conf_low": sum(cond_res(c)["warnings"]["conf_low_catches_routed_errors"] for c in CONDS),
            "unflagged_errors": sum(cond_res(c)["warnings"]["routed_errors_total"] -
                                    cond_res(c)["warnings"]["conf_low_catches_routed_errors"]
                                    for c in CONDS),
            "normal_light_false_conf_low": sum(cond_res(c)["warnings"]["conf_low_verdict_clips"]
                                               for c in ["clean"] + LIGHT),
        },
    }
    with open(os.path.join(OUT, "a2_6_summary.json"), "w") as f:
        json.dump(summary, f, indent=1, ensure_ascii=False)

    fig_path = make_figure(res, tr, rows)

    css = """
:root{--bg:#f7f8fa;--card:#fff;--ink:#1c2430;--muted:#5b6b7f;--line:#dfe5ec;
      --accent:#1f5fbf;--good:#e9f7ee;--warn:#fff4d6;--bad:#ffe1e1;}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);
     font:14px/1.65 -apple-system,BlinkMacSystemFont,"PingFang SC","Helvetica Neue",Arial,sans-serif}
.wrap{max-width:1320px;margin:0 auto;padding:28px 34px 60px}
h1{font-size:22px;margin:0 0 4px}
h2{font-size:16px;margin:26px 0 8px;padding-bottom:5px;border-bottom:1px solid var(--line)}
h3{font-size:13.5px;margin:14px 0 3px}
.sub{color:var(--muted);font-size:12.5px;margin:0 0 14px}
.callout{background:var(--card);border:1px solid var(--line);border-left:4px solid var(--accent);
         padding:12px 16px;border-radius:8px;margin:10px 0 14px;font-size:13px}
.callout b{color:#0b4f9c}
.box{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:10px 14px;margin:8px 0 12px;font-size:12.8px}
.formula{background:#f3f6fa;border:1px solid var(--line);border-radius:6px;padding:8px 12px;font-family:ui-monospace,Menlo,monospace;font-size:12.3px;margin:6px 0 10px;white-space:pre-wrap}
.tablewrap{overflow-x:auto}
table{border-collapse:collapse;width:100%;background:var(--card);font-size:12px;
      border:1px solid var(--line);border-radius:8px;overflow:hidden;margin:8px 0 10px}
th{background:#eef2f7;text-align:right;font-weight:600;padding:7px;border-bottom:1px solid var(--line);white-space:nowrap}
th:first-child,td:first-child{text-align:left}
td{padding:6px 7px;border-bottom:1px solid #eef1f5;text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
tr:last-child td{border-bottom:none}
td.good{background:var(--good);color:#0b6b3a;font-weight:600}
td.bad{background:var(--bad);font-weight:600}
.note{color:var(--muted);font-size:12px;margin:2px 0 10px}
ul{margin:6px 0 10px;padding-left:20px}
li{margin:4px 0}
img{max-width:100%;border:1px solid var(--line);border-radius:8px;background:#fff}
code{background:#eef2f7;padding:1px 5px;border-radius:4px;font-size:12px}
.tag{display:inline-block;background:#eef2f7;border:1px solid var(--line);border-radius:10px;padding:0 8px;margin:0 3px 3px 0;font-size:11.5px}
"""

    heavy_pos = [c for c in HEAVY if cond_res(c)["models"]["A26_gate"]["macro_f1"] >
                 cond_res(c)["models"]["A24_adaptive"]["macro_f1"] + 0.005]
    heavy_neg = [c for c in HEAVY if cond_res(c)["models"]["A26_gate"]["macro_f1"] <
                 cond_res(c)["models"]["A24_adaptive"]["macro_f1"] - 0.005]
    heavy_best = max(HEAVY, key=lambda c: cond_res(c)["models"]["A26_gate"]["macro_f1"] -
                     cond_res(c)["models"]["A24_adaptive"]["macro_f1"])

    h = []
    h.append("<!DOCTYPE html><html lang='zh-CN'><head><meta charset='utf-8'>"
             "<title>A2.6 输入质量门控路由 + 低质量/低可信警示</title>"
             f"<style>{css}</style></head><body><div class='wrap'>")
    h.append("<h1>A2.6 输入质量门控路由 + 低质量 / 低可信警示</h1>")
    h.append("<p class='sub'>FYP Track A · 2026-12-19 · 同一 75 条 test clip 与 A2.5 的 13 个组合退化条件；"
             "被测 = 冻结 ENS / A2.4 缺失自适应 / <b>A2.6 质量门控路由</b>；"
             "门控模型只用 225 条训练 clips 的合成退化拟合</p>")

    # ---------- 0 结论先行 ----------
    m_light = sumry["mean_macro_f1_light"]
    m_heavy = sumry["mean_macro_f1_heavy"]
    m_all = sumry["mean_macro_f1_all13"]
    h.append("<div class='callout'><b>结论先行：</b>")
    h.append(
        f"<b>能补，而且补得很明显，但它只负责“把极端画质路由给更稳的 RF 成员 + 提醒人”</b>。"
        f"测试集上质量门控在 7 个正常/轻档条件共 525 个 clip-条件里 <b>0 次误报</b>"
        f"（质量分最高 {norm_max:.3f} &lt; 阈值 {thr:.3f}），在 7 个重档条件 525 个里 "
        f"<b>全部触发</b>（最低 {heavy_min:.3f}）。<br>")
    h.append(
        f"重档 7 条件平均 macro-F1：冻结 ENS {m_heavy['ENS']:.3f} → A2.4 自适应 "
        f"{m_heavy['A24_adaptive']:.3f} → <b>A2.6 门控 {m_heavy['A26_gate']:.3f}</b>"
        f"（对 A2.4 <b>+{m_heavy['A26_gate'] - m_heavy['A24_adaptive']:.3f}</b>，"
        f"对冻结 ENS +{m_heavy['A26_gate'] - m_heavy['ENS']:.3f}）；"
        f"全部 13 条件均值 {m_all['ENS']:.3f} → {m_all['A24_adaptive']:.3f} → "
        f"<b>{m_all['A26_gate']:.3f}</b>；clean / 轻档 6 条件保持 <b>1.000</b> 不变。"
        f"提升最大的 {heavy_best}（{cond_res(heavy_best)['models']['A24_adaptive']['macro_f1']:.3f} → "
        f"{cond_res(heavy_best)['models']['A26_gate']['macro_f1']:.3f}），"
        f"{len(heavy_pos)}/7 个重档高于 A2.4。<br>")
    h.append(
        f"<b>有代价与边界</b>：{('、'.join(heavy_neg) or '无')} 上比 A2.4 低"
        f"（门控把所有重档都交给 RF，而这两个条件 RF 单独略弱）；"
        f"最重的 <code>dark_blur</code> 即使路由到 RF 也只有 "
        f"{cond_res('dark_blur')['models']['A26_gate']['macro_f1']:.3f}（58/75 能出结论），"
        f"不是靠路由能救的——这时<b>警示</b>才是兜底。<br>")
    h.append(
        f"<b>警示</b>：“输入质量低”在重档召回 100%、正常/轻档误报 0（合成条件太干净，真实场景会有灰区）；"
        f"“可信度低”（top1&lt;0.60 或 top1−top2&lt;0.20 或两成员不一致）罩住了路由后 "
        f"{summary['warnings']['caught_by_conf_low']}/{summary['warnings']['routed_errors_total']} "
        f"个错误，但也在每个正常/轻档条件上误标 1–3 条（都判对，偏保守）。"
        f"<b>建议把警示当“提示人工复核”而不是自动弃答</b>：弃答可让回答里准确率变 1.000，"
        f"但覆盖会掉到 15–88%。</div>")

    h.append(f"<img src='figures/fig_A2_6_quality_gate.png' alt='A2.6 质量门控三联图'>")
    h.append("<p class='note'>图 (a) 每条件门控分（竖线=最小–最大，横线=中位，红虚线=阈值）；"
             "(b) 重档 7 条件 macro-F1（出结论口径）三联：冻结 ENS / A2.4 自适应 / A2.6 门控；"
             "(c) 可信度低警示触发率（柱）与罩住的错误数/总错误数（柱顶数字）。</p>")

    # ---------- 1 方法 ----------
    h.append("<h2>1 · 方法（一句话：画质门控 → 融合权重切向 RF + 两条警示）</h2>")
    h.append("<div class='formula'>"
             "w_route = max( w_rf_m(m),  1.0 if quality_low else 0.5 )\n"
             "p_route = w_route · p_RF(A2.2) + (1 − w_route) · p_LSTM_mask(A2.3)\n\n"
             "quality_low = P_severe(图像质量统计) ≥ threshold\n"
             "P_severe = 标准化 LogisticRegression(10 维图像质量统计；只用训练 clips 合成退化拟合)\n"
             "threshold = 训练集 OOF 负样本(clean+light)的 99.5% 分位 → 可接受画面误报 ≤0.5%\n"
             "confidence_low = (top1 < 0.60) 或 (top1 − top2 < 0.20) 或 (RF top1 ≠ LSTM_mask top1)"
             "</div>")
    h.append(
        "<div class='box'><b>图像质量统计（10 维，全部在退化帧进 YOLO 之前算，无标签、无额外模型推理）：</b>"
        "亮度均值 / 标准差 / p05 / p95 / 暗像素占比(≤16) / 过曝占比(≥240)；"
        "原分辨率中心 256×256 裁剪上的 Laplacian 方差、对比度归一化清晰度、"
        "高通 MAD 噪声估计、8×8 块边界差归一化（JPEG 块效应）。"
        "<br><b>为什么只用训练 clips 标定：</b>对 225 条训练 clips 也跑同样的 14 个合成条件"
        "（clean/轻档=0，重档=1），按 clip 分组 5 折 OOF 选阈值；"
        "阈值/系数从不看 test 标签。<b>test 的 75 条</b>只用于最终评测。</div>")

    # ---------- 2 门控表现 ----------
    h.append("<h2>2 · 质量门控在 test 上的触发情况</h2>")
    gate_rows = []
    for c in CONDS:
        r = cond_res(c)
        tier = "干净" if c == "clean" else ("轻档" if c in LIGHT else "重档")
        why = r["gate"]["reasons_all"]
        why_s = "、".join(f"{k} {v}" for k, v in
                          sorted(why.items(), key=lambda kv: -kv[1])) if why else "—"
        q = qprob[c]
        gate_rows.append([c, tier, f"{r['gate']['n_low_all']}/75",
                          f"{q['min']:.3f} / {q['med']:.3f} / {q['max']:.3f}", why_s])
    h.append(html_table(["条件", "档位", "判为低质量", "q_prob 最小/中位/最大", "重档触发原因（全 clip 计数）"],
                        gate_rows))
    h.append("<p class='note'>阈值 = {:.3f}（训练集 OOF 选出的）。train 上 GroupKFold OOF AUC = {:.3f}；"
             "train 轻档有少量误报（dim_blur 1.3%、dim_patch_lower 2.2%），test 上全部 0 误报，"
             "因为同一房间/机位/动作集上的合成退化签名非常稳定。<b>真实场景画质会连续变化，"
             "不能指望这种完美间隔。</b></p>"
             .format(thr, tr["meta"]["oof_auc"]))

    # ---------- 3 路由效果 ----------
    h.append("<h2>3 · 路由效果（宏观 macro-F1，出结论口径）</h2>")
    rrows = []
    for c in HEAVY:
        r = cond_res(c)
        md = r["models"]
        e, a4, a6 = md["ENS"]["macro_f1"], md["A24_adaptive"]["macro_f1"], md["A26_gate"]["macro_f1"]
        rrows.append([c, f"{r['n_verdict']}/75",
                      f"{e:.3f}", f"{a4:.3f}",
                      td(a6, ref=a4), f"{a6 - e:+.3f}", f"{a6 - a4:+.3f}",
                      f"{md['A26_gate']['macro_f1_unanswered_as_error']:.3f}"])
    rrows.append(["<b>重档均值</b>", "", f"{m_heavy['ENS']:.3f}", f"{m_heavy['A24_adaptive']:.3f}",
                  f"<b>{m_heavy['A26_gate']:.3f}</b>",
                  f"{m_heavy['A26_gate'] - m_heavy['ENS']:+.3f}",
                  f"{m_heavy['A26_gate'] - m_heavy['A24_adaptive']:+.3f}", ""])
    h.append(html_table(
        ["重档条件", "出结论", "冻结 ENS", "A2.4 自适应", "A2.6 门控", "Δ vs ENS", "Δ vs A2.4",
         "A2.6 无结论计错"], rrows))
    h.append("<div class='box'><b>怎么读：</b>"
             "① test 上所有重档 clip 都被门控触发 → A2.6 的重档成绩 = A2.2 RF 成员单独成绩"
             "（A2.5 里看到 RF 在 6/7 重档强于 LSTM+mask）；"
             "② 绿色 = 比 A2.4 高 ≥0.005；红色 = 低 ≥0.02；"
             "③ 负向的两个条件都是“全重档路由到 RF”的代价："
             f"<code>overexposed</code>（RF {cond_res('overexposed')['models']['A26_gate']['macro_f1']:.3f} vs "
             f"A2.4 {cond_res('overexposed')['models']['A24_adaptive']['macro_f1']:.3f}）与 "
             f"<code>stack_heavy_patch</code>（{cond_res('stack_heavy_patch')['models']['A26_gate']['macro_f1']:.3f} vs "
             f"{cond_res('stack_heavy_patch')['models']['A24_adaptive']['macro_f1']:.3f}）；"
             "④ “无结论计错”把无结论 clip 记 -1 参加 macro-F1，更保守，尤其要一起看 "
             "<code>dark_blur</code>（58/75）与 <code>noise_lowres</code>（59/75）。</div>")
    light_rows = []
    for c in ["clean"] + LIGHT:
        r = cond_res(c)
        light_rows.append([c, f"{r['gate']['n_low_all']}/75",
                           f"{r['models']['ENS']['macro_f1']:.3f}",
                           f"{r['models']['A24_adaptive']['macro_f1']:.3f}",
                           f"{r['models']['A26_gate']['macro_f1']:.3f}"])
    h.append(html_table(["正常/轻档", "门控触发", "冻结 ENS", "A2.4 自适应", "A2.6 门控"], light_rows))
    h.append("<p class='note'>正常 / 轻档门控 0 触发 → A2.6 完全沿用 A2.4（1.000 全对），没有任何误伤。</p>")

    # ---------- 4 警示 ----------
    h.append("<h2>4 · 两条警示：输入质量低 + 可信度低</h2>")
    h.append("<div class='box'>"
             "<b>输入质量低（input_quality_low）</b>：画质门控触发；原因标签由特征对干净参考分位的偏离给出"
             "（过暗 / 过曝 / 模糊 / 噪声 / 压缩低清）。本实验 7 个正常+轻档条件共 525 clip-条件 0 触发；"
             "重档 525 全触发（暗类：过暗+压缩/低清；过曝类：过曝+模糊+压缩/低清）。"
             "<br><b>可信度低（confidence_low）</b>：融合后 top1 概率 &lt;0.60，或 top1−top2 &lt;0.20，"
             "或 RF 成员与 LSTM+mask 成员 top1 不一致（预注册规则，未按 test 调）。</div>")
    wrows = []
    for c in HEAVY:
        r = cond_res(c)
        w = r["warnings"]
        wrows.append([
            c, f"{r['gate']['n_low_all']}/75",
            f"{w['conf_low_verdict_clips']}/{r['n_verdict']}",
            pct(w["conf_low_routed_accuracy"]), pct(w["conf_ok_routed_accuracy"]),
            f"{w['routed_errors_total']}",
            f"{w['conf_low_catches_routed_errors']}/{w['routed_errors_total']}"])
    h.append(html_table(
        ["重档条件", "质量低警示", "conf_low 触发(出结论)", "触发者路由准确率",
         "未触发者路由准确率", "路由错误数", "conf_low 罩住错误"], wrows))
    n_ok_flags = ", ".join(f"{c} {cond_res(c)['warnings']['conf_low_verdict_clips']}/75"
                           for c in ["clean"] + LIGHT)
    h.append("<p class='note'>正常/轻档上 conf_low 误标：" + n_ok_flags + "（全判对，偏保守）。"
             "路由错误共 {}/{} 被 conf_low 罩住，剩下未罩住的 {} 个 = "
             "<code>dark_blur</code> 6 个 + <code>stack_heavy_patch</code> 2 个（高置信但错，"
             "正是质量警示 100% 已触发、但置信规则看不出的形态）。</p>"
             .format(summary["warnings"]["caught_by_conf_low"],
                     summary["warnings"]["routed_errors_total"],
                     summary["warnings"]["unflagged_errors"]))

    h.append("<h3>如果把警示当“弃答”会怎样（可选变体，仅作取舍参考）</h3>")
    ab_rows = []
    for c in HEAVY:
        r = cond_res(c)
        ab = r["models"]["A26_gate_abstain"]
        g = r["models"]["A26_gate"]
        ab_rows.append([c, f"{ab['n_answered']}/{r['n_verdict']} ({pct(ab['answer_rate'])})",
                        fnum(ab["macro_f1"]), f"{ab['macro_f1_unanswered_as_error']:.3f}",
                        f"{g['macro_f1']:.3f}"])
    h.append(html_table(["重档条件", "conf_low 弃答后回答数", "弃答后 macro-F1（答者口径）",
                         "弃答后无结论计错 macro-F1", "不弃答 A2.6 macro-F1"], ab_rows))
    h.append("<p class='note'>弃答（conf_low → 不出结论）让“回答了的部分”几乎全对（多数 1.000），"
             "但覆盖掉得厉害（<code>noise_lowres</code> 只剩 15%，<code>dark_blur</code> 17%），"
             "按无结论计错口径反而远差于直接给答案。因此建议：<b>警示只做风险提示</b>"
             "（UI 角标/日志），不自动弃答；除非应用场景明确要“宁缺毋滥”。</p>")

    # ---------- 5 诚实局限 & 下一步 ----------
    h.append("<h2>5 · 诚实局限（必须和上面的漂亮数字一起读）</h2>")
    h.append("<ul>")
    h.append("<li><b>路由方向不是独立发现</b>：把“低质量→更信 RF”这个方向，是从 A2.5 在这套 test 上"
             "看到 RF 在 6/7 重档更强推出来的；同一套合成条件上验证，属于方法验证，偏乐观，"
             "不是新数据上的确证。</li>")
    h.append("<li><b>门控间隔过于完美</b>：test 正常/轻档最高分 {:.3f}、重档最低分 {:.3f}，阈值 {:.3f} 夹在中间；"
             "train OOF 也几乎 1.000 AUC。这是同一房间、同一人、同一机位、合成退化参数离散的好处，"
             "真实摄像头/真实房间光线是连续的，门控会出现灰区，必须用真实录屏或用新增验证集"
             "重新标定阈值，不能把这个 0/100% 当真实世界预期。</li>"
             .format(norm_max, heavy_min, thr))
    h.append("<li><b>过曝是反例</b>：<code>overexposed</code> 上 RF 并不更强（{:.3f} vs A2.4 {:.3f}，"
             "比冻结 ENS {:.3f} 还低 {:.3f}）；门控只看“画质差不差”，不管“往哪个方向差”。"
             "若进一步做，可以把“过曝”单独分流到 LSTM+mask 或保持固定融合（但别再在 test 上调——"
             "用 train 退化验证即可）。</li>"
             .format(cond_res("overexposed")["models"]["A26_gate"]["macro_f1"],
                     cond_res("overexposed")["models"]["A24_adaptive"]["macro_f1"],
                     cond_res("overexposed")["models"]["ENS"]["macro_f1"],
                     cond_res("overexposed")["models"]["ENS"]["macro_f1"] -
                     cond_res("overexposed")["models"]["A26_gate"]["macro_f1"]))
    h.append("<li><b>最重条件仍弱</b>：<code>dark_blur</code> 路由后 0.344（58/75 出结论，"
             "无结论计错 0.300），<code>noise_lowres</code> 0.871（59/75，无结论计错 0.783），"
             "<code>stack_heavy_patch</code> 0.891。路由不是万灵药；画质低到检测器都丢人时，"
             "只能靠“低质量警示 + 人工复核/重拍”。</li>")
    h.append("<li><b>样本与口径</b>：75 条 test；1 条 clip ≈ 0.013 macro-F1；"
             "重档里有 3 个条件有 16–17 条无结论 clip（出结论口径偏乐观，必须配无结论计错口径读）；"
             "所有退化都是合成、同人同屋同衣服 → 不等于真实环境证明。</li>")
    h.append("</ul>")

    h.append("<h2>6 · 下一步建议</h2>")
    h.append("<ul>"
             "<li><b>接着做（短期可落地）</b>：把 quality gate + 两条警示接进 <code>live_demo.py</code> / "
             "<code>ui_demo.py</code> 的 <code>--model missing</code> 路径（下一帧的原始帧算 10 维统计，"
             "画在 HUD 上：输入质量低/可信度低）；只在本地实机看效果，先不碰冻结模型。</li>"
             "<li><b>补强（中期）</b>：录 1 组换房间/换灯/换机位的真实 clips 验证门控阈值与路由；"
             "若真实灰区误报高，改成软权重（质量分连续映射 w_rf）而不是硬切 0.5/1.0。</li>"
             "<li><b>论文/答辩怎么写</b>：这轮是“发现失效边界（A2.5）→ 提出按图像质量路由 + 双重警示"
             "（A2.6）→ 重档均值 0.727→0.837、仍诚实地标出 dark_blur 0.344 与过曝反例”的完整闭环，"
             "比单报一个高分更站得住。</li>"
             "</ul>")
    h.append("<p class='note'>产物：<code>activity_demo/quality_gate.py</code>（质量特征+门控+警示）、"
             "<code>activity_demo/eval_A2_6.py</code>、<code>activity_demo/build_A2_6_report.py</code>；"
             "数据 <code>data/qstats_train.npz / qstats_test.npz / a2_6_eval.json / a2_6_clips.csv</code>；"
             "模型 <code>models/quality_monitor.joblib</code>；图表 <code>figures/fig_A2_6_quality_gate.png</code>。</p>")
    h.append("</div></body></html>")
    with open(os.path.join(OUT, "A2_6_review_zh.html"), "w") as f:
        f.write("\n".join(h))

    # ---------- 英文结果 md ----------
    md = []
    md.append("# A2.6 Input-quality-gated fusion + low-quality / low-confidence warnings\n")
    md.append(f"- Date: {res['meta']['date']}")
    md.append("- Same 75 test clips and the 13 combined pixel-degradation conditions as A2.5.")
    md.append("- Gate trained ONLY on 225 train clips × 14 synthetic conditions (GroupKFold OOF, "
              f"threshold = negative-FPR ≤0.005, threshold={thr:.3f}, OOF AUC={tr['meta']['oof_auc']:.3f}).")
    md.append("- Route: `w_route=max(w_rf_m(m), 1.0 if quality_low else 0.5)`; "
              "`p_route=w_route*p_RF(A2.2)+(1-w_route)*p_LSTM_mask(A2.3)`.")
    md.append("- Confidence-low (pre-registered): `ptop<0.60 or margin<0.20 or RF_top!=LSTM_mask_top`.\n")
    md.append("## Headline\n")
    md.append(f"- Test gate: normal+light {sum(cond_res(c)['gate']['n_low_all'] for c in ['clean']+LIGHT)}/525 flagged "
              f"(max q_prob {norm_max:.3f} < {thr:.3f}); heavy "
              f"{sum(cond_res(c)['gate']['n_low_all'] for c in HEAVY)}/525 flagged (min q_prob {heavy_min:.3f}).")
    md.append(f"- Mean macro-F1 (light 6): ENS {m_light['ENS']:.3f}, A2.4 {m_light['A24_adaptive']:.3f}, "
              f"A2.6 {m_light['A26_gate']:.3f}.")
    md.append(f"- Mean macro-F1 (heavy 7): ENS {m_heavy['ENS']:.3f}, A2.4 {m_heavy['A24_adaptive']:.3f}, "
              f"A2.6 {m_heavy['A26_gate']:.3f}.")
    md.append(f"- Mean macro-F1 (all 13 degraded): ENS {m_all['ENS']:.3f}, "
              f"A2.4 {m_all['A24_adaptive']:.3f}, A2.6 {m_all['A26_gate']:.3f}.\n")
    md.append("## Heavy tier (answered-clip macro-F1)\n")
    hrows = []
    for c in HEAVY:
        r = cond_res(c)
        mdv = r["models"]
        hrows.append([c, f"{r['n_verdict']}/75", f"{mdv['ENS']['macro_f1']:.3f}",
                      f"{mdv['A24_adaptive']['macro_f1']:.3f}", f"{mdv['A26_gate']['macro_f1']:.3f}",
                      f"{mdv['A26_gate']['macro_f1_unanswered_as_error']:.3f}",
                      f"{r['warnings']['conf_low_catches_routed_errors']}/{r['warnings']['routed_errors_total']}"])
    md.append(md_table(["condition", "verdict", "frozen ENS", "A2.4 adaptive", "A2.6 gate",
                        "A2.6 unanswered-as-error", "conf-low caught errors"], hrows))
    md.append(f"\n- conf_low: caught {summary['warnings']['caught_by_conf_low']}/"
              f"{summary['warnings']['routed_errors_total']} routed errors; "
              f"false flags on clean+light: {summary['warnings']['normal_light_false_conf_low']}/525 "
              f"(all correct predictions, conservative rule).")
    md.append("- Abstention on conf_low yields ~100% accuracy on answered heavy clips in 5/7 conditions "
              "but coverage drops to 15–88% and unanswered-as-error is much worse than answering; "
              "recommend warnings as advisory rather than auto-refusal.")
    md.append("- Counter-examples: overexposed (A2.6 0.954 vs A2.4 0.988) and stack_heavy_patch "
              "(0.891 vs 0.906); dark_blur remains 0.344 (58/75 answered).")
    md.append("\n## Caveats\n")
    for cav in res["meta"]["caveats"]:
        md.append(f"- {cav}")
    md.append("- Gate separation on synthetic test is near-perfect (normal max 0.175 vs heavy min 0.702); "
              "real-world image quality is continuous and will have a grey zone — recalibrate on real recordings.")
    with open(os.path.join(OUT, "A2_6_results_en.md"), "w") as f:
        f.write("\n".join(md) + "\n")

    # ---------- README ----------
    readme = f"""# A2.6 输入质量门控路由 + 警示（中文审核页见 `A2_6_review_zh.html`）

## 一句话
在推理最前面加 10 维无标签图像质量门控（只用训练 clips 的合成退化拟合）：
判为“重档画质”时把融合权重切向更稳的 A2.2 RF（`w_route → 1.0`），
同时输出“输入质量低（含原因）”与“可信度低（top1/margin/成员不一致）”两条警示。

## 关键数字（同一 75 条 test、A2.5 的 13 个组合退化条件）
- 门控：正常+轻档 0/525 误报（q_prob 最高 {norm_max:.3f} < 阈值 {thr:.3f}）；重档 525/525 触发（最低 {heavy_min:.3f}）。
- 重档均值 macro-F1：ENS {m_heavy['ENS']:.3f} → A2.4 {m_heavy['A24_adaptive']:.3f} → A2.6 {m_heavy['A26_gate']:.3f}
  （5/7 高；overexposed 0.954 vs 0.988、stack_heavy_patch 0.891 vs 0.906 为代价；dark_blur 仍只有 0.344）。
- 正常/轻档 7 条件保持 1.000（门控 0 触发）。
- 警示：质量低 100% 罩住重档；conf_low 罩住 {summary['warnings']['caught_by_conf_low']}/{summary['warnings']['routed_errors_total']}
  个路由错误，正常/轻档误标 1–3 条/条件（都判对）。弃答变体覆盖太低，不推荐自动弃答。

## 文件
- `activity_demo/quality_gate.py`：10 维图像质量特征 + QualityMonitor（Logistic） + 原因标签。
- `activity_demo/eval_A2_6.py`：stats / fit / eval 三阶段；`--stage all` 可复现。
- `activity_demo/build_A2_6_report.py`：生成本页、英文结果、三联图、summary。
- `data/qstats_train.npz`（225 clips×14 条件统计）、`data/qstats_test.npz`（75×14）、
  `data/a2_6_eval.json`、`data/a2_6_clips.csv`、`models/quality_monitor.joblib`、`gate_train.json`。
- `figures/fig_A2_6_quality_gate.png`。

## 复现
```bash
.venv/bin/python activity_demo/eval_A2_6.py --stage all      # 统计约 6 分钟（12 进程）+ 拟合/评测 <1 分钟
.venv/bin/python activity_demo/build_A2_6_report.py
```

## 诚实局限
路由方向（低质量→RF）由 A2.5 在这套 test 上的观察启发，同套合成条件验证偏乐观；
合成门控间隔近完美，真实场景有灰区；过曝反例；dark_blur 仍弱；75 条 test、同人同屋同衣。
"""
    with open(os.path.join(OUT, "README.md"), "w") as f:
        f.write(readme)

    print("[built] A2_6_review_zh.html / A2_6_results_en.md / a2_6_summary.json / README.md")
    print("[figure]", fig_path)


if __name__ == "__main__":
    main()
