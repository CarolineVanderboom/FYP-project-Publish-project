# -*- coding: utf-8 -*-
"""
eval_A2_6.py —— A2.6：输入质量门控的融合路由 + 低质量/低可信警示（评测脚本）

== 思路（用户提议）==
A2.5 显示：极端退化（极暗+强模糊、强噪声+低清、五重叠加）下 RF 成员比
LSTM+mask 成员稳得多，但 A2.4 的自适应权重只看缺失比例 m，切不过去。
本实验在推理最前面加一个“图像质量门控”（无标签，全部取自退化后帧）：
    q_prob = 质量监控器判“像不像重档退化”
    quality_low = q_prob >= threshold
    w_route = max(w_rf_m(m), 1.0 if quality_low else 0.5)
    p_route = w_route·p_RF + (1−w_route)·p_LSTM_mask
同时产出两条警示：
    - input_quality_low：画质门控触发 + 可解释原因（过暗/过曝/模糊/噪声/压缩低清）
    - confidence_low：融合后 top1 概率 < 0.60，或 top1−top2 间隔 < 0.20，
      或两成员 top1 不一致（预注册规则，不看 test 标签）
可选“警示→弃答”变体：confidence_low 的 clip 记无结论，用于看覆盖率/错误率取舍。

== 不泄漏 ==
- 质量监控器只用 **训练 clips（225 条）的合成退化** 标定（clean/轻档=0，重档=1），
  按 clip 分组的 GroupKFold 得到 OOF 概率，阈值取 OOF 负样本的 99.5% 分位
  （训练可接受画面误报 ≤0.5%）。
- 测试 clips（75 条）不参与阈值/模型拟合，只做最终评测。
- 诚实声明：路由方向“低质量→更信 RF”受 A2.5 test 观测启发（6/7 重档 RF 更强）；
  本轮不是在新数据上的发现性验证，而是同一套合成退化上的方法验证，结论偏乐观。
  预警/弃答阈值是预注册的通用规则，未在 test 上调。

== 阶段 ==
    stats  : 抽 train/test 每条件质量统计 -> data/qstats_train.npz / qstats_test.npz（约 4–6 分钟）
    fit    : 训练 QualityMonitor（训练 clips 退化统计）-> models/quality_monitor.joblib + gate_train.json
    eval   : 用 A2.5 已有缓存（特征）模拟路由 + 警示 -> data/a2_6_eval.json + a2_6_clips.csv
    all    : 顺序执行以上（已有 stats/模型可复用）
"""
import argparse
import csv
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

DEFAULT_OUT = os.path.join(ROOT, "results", "fyp_A2_20261217", "a2_6")
S2_CLEAN = os.path.join(ROOT, "results", "image_degradation_20261216", "data", "cache_clean.npz")
A25_DATA = os.path.join(ROOT, "results", "fyp_A2_20261217", "a2_5", "data")

SEQ_LEN = 24
TARGET_FPR = 0.005          # 训练可接受画面（clean+light）误报上界
CONF_P_TOP = 0.60           # 预注册：top1 概率低于 0.60 → 可信度低
CONF_MARGIN = 0.20          # 预注册：top1−top2 间隔低于 0.20 → 可信度低


def _conds():
    from eval_env_degradation import LIGHT_NAMES, HEAVY_NAMES
    return ["clean"] + LIGHT_NAMES + HEAVY_NAMES, set(HEAVY_NAMES)


# ----------------------------------------------------------------------------
# 阶段 1：并行质量统计（按条件分 worker，每个条件内部顺序遍历，共享同一 rng 流）
# ----------------------------------------------------------------------------
def _stats_worker(task):
    name, stems = task
    import numpy as np
    sys.path.insert(0, ROOT)
    sys.path.insert(0, HERE)
    import eval_image_degradation as base
    from eval_env_degradation import EnvPreprocessLayer, COND_SPEC
    from quality_gate import extract_clip_stats
    t0 = time.time()
    pre = EnvPreprocessLayer(name, COND_SPEC[name], seed=42)
    S, nf = extract_clip_stats(list(stems), name, COND_SPEC[name],
                               base.clip_path, pre_layer=pre)
    return name, S, nf, time.time() - t0


def compute_stats(split_name, stems, conds, out_path, workers=12):
    print(f"[stats] {split_name}: {len(stems)} clips × {len(conds)} conditions ...", flush=True)
    t0 = time.time()
    tasks = [(c, list(stems)) for c in conds]
    res = {}
    with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as ex:
        for name, S, nf, dt in ex.map(_stats_worker, tasks):
            res[name] = (S, nf)
            print(f"  [{split_name}] {name:<17} done {dt:.0f}s  mean_mu={S[:, 0].mean():.1f}", flush=True)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    payload = {"stems": np.array(stems), "conds": np.array(list(conds))}
    for c, (S, nf) in res.items():
        payload[f"S_{c}"] = S
        payload[f"nf_{c}"] = nf
    np.savez_compressed(out_path, **payload)
    print(f"[stats] {split_name} done in {time.time() - t0:.0f}s -> {out_path}", flush=True)


def load_stats(path):
    z = np.load(path, allow_pickle=True)
    conds = [str(c) for c in z["conds"]]
    return {c: (z[f"S_{c}"], z[f"nf_{c}"]) for c in conds}, [str(s) for s in z["stems"]]


# ----------------------------------------------------------------------------
# 阶段 2：拟合质量门控（只用 train 退化统计）
# ----------------------------------------------------------------------------
def _clean_ref(S_clean):
    def q(col, p):
        return float(np.quantile(S_clean[:, col], p))
    return {
        "luma_p01": q(0, 0.01), "luma_p99": q(0, 0.99),
        "hi_frac_p99": q(5, 0.99),
        "sharp_rel_p01": q(7, 0.01),
        "noise_p99": q(8, 0.99),
        "block_p99": q(9, 0.99),
        "clean_summary": {
            "luma_mean_med": float(np.median(S_clean[:, 0])),
            "luma_mean_min": float(S_clean[:, 0].min()),
            "sharp_rel_med": float(np.median(S_clean[:, 7])),
        },
    }


def fit_monitor_stage(train_stats, stems, out_dir, target_fpr=TARGET_FPR):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import StandardScaler
    from quality_gate import (FEATURE_NAMES, QualityMonitor, transform_features)
    conds, heavy = _conds()
    X_rows, y_gate, groups, cond_col = [], [], [], []
    for c in conds:
        S, _ = train_stats[c]
        X_rows.append(S)
        y_gate.append(np.full(len(S), 1 if c in heavy else 0, dtype=np.int32))
        groups.append(np.asarray(stems))
        cond_col.append(np.full(len(S), c, dtype=object))
    X = np.concatenate(X_rows, axis=0).astype(np.float32)
    yg = np.concatenate(y_gate)
    grp = np.concatenate(groups)
    cc = np.concatenate(cond_col)
    tx = transform_features(X)
    oof = np.zeros(len(X), dtype=np.float32)
    gkf = GroupKFold(n_splits=5)
    for tr_idx, va_idx in gkf.split(tx, yg, grp):
        sc = StandardScaler().fit(tx[tr_idx])
        lr = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced", random_state=0)
        lr.fit(sc.transform(tx[tr_idx]), yg[tr_idx])
        oof[va_idx] = lr.predict_proba(sc.transform(tx[va_idx]))[:, 1]
    thr = float(np.quantile(oof[yg == 0], 1.0 - target_fpr))
    auc = float(roc_auc_score(yg, oof))
    sc = StandardScaler().fit(tx)
    lr = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced", random_state=0)
    lr.fit(sc.transform(tx), yg)
    ref = _clean_ref(train_stats["clean"][0])
    mon = QualityMonitor(threshold=thr, mean=sc.mean_, scale=sc.scale_,
                         coef=lr.coef_, intercept=float(lr.intercept_[0]), ref=ref)
    os.makedirs(os.path.join(out_dir, "models"), exist_ok=True)
    import joblib
    mpath = os.path.join(out_dir, "models", "quality_monitor.joblib")
    joblib.dump(mon, mpath)

    def rates(score, th):
        d = {}
        for c in conds:
            m = cc == c
            d[c] = float((score[m] >= th).mean())
        return d

    info = {
        "meta": {
            "track": "FYP A2.6 input-quality gate + warnings",
            "fit_data": f"{len(stems)} train clips × {len(conds)} synthetic conditions (clean/light=0, heavy=1)",
            "oof": "5-fold GroupKFold by clip; threshold = (1-target_fpr) quantile of OOF negatives",
            "target_fpr": target_fpr,
            "threshold": thr,
            "oof_auc": auc,
            "n_rows": int(len(X)), "n_clips": int(len(stems)),
            "features": FEATURE_NAMES,
            "log_features": sorted(["sharp", "sharp_rel", "noise"]),
        },
        "oof_fire_rate_by_condition": rates(oof, thr),
        "train_full_fire_rate_by_condition": rates(mon.severe_prob(X), thr),
        "standardized_coef": {n: float(c) for n, c in zip(FEATURE_NAMES, lr.coef_[0])},
        "clean_ref": ref,
        "monitor_path": mpath,
    }
    with open(os.path.join(out_dir, "gate_train.json"), "w") as f:
        json.dump(info, f, indent=1, ensure_ascii=False)
    print(f"[fit] OOF AUC={auc:.3f} thr={thr:.3f}")
    print("       OOF fire rate (0=clean/light, 1=heavy):")
    for c in conds:
        print(f"       {c:<17} {info['oof_fire_rate_by_condition'][c]:.3f}")
    return mon, info


# ----------------------------------------------------------------------------
# 阶段 3：test 模拟路由 + 警示
# ----------------------------------------------------------------------------
def eval_stage(out_dir, target_fpr=TARGET_FPR):
    import joblib
    from sklearn.metrics import f1_score, accuracy_score
    import eval_image_degradation as base
    from eval_env_degradation import EnvModels, MODEL_NAMES
    from quality_gate import QualityMonitor
    from fusion_missing import missing_stats, rf_weight

    conds, heavy = _conds()
    from eval_env_degradation import LIGHT_NAMES, HEAVY_NAMES
    light_set, heavy_set = set(LIGHT_NAMES), set(HEAVY_NAMES)

    mon = joblib.load(os.path.join(out_dir, "models", "quality_monitor.joblib"))
    test_stats, stats_stems = load_stats(os.path.join(out_dir, "data", "qstats_test.npz"))
    clean = {k: v for k, v in np.load(S2_CLEAN, allow_pickle=True).items()}
    stems = [str(s) for s in clean["stems"]]
    assert stems == stats_stems, "qstats_test 的 clip 顺序与 clean_paired 不一致"
    y_te = clean["y"].astype(np.int64)
    n = len(stems)
    classes = [str(c) for c in base.load_classes()] if hasattr(base, "load_classes") else None
    if classes is None:
        _, _, y_all, classes_all, _ = base.load_test_split()
        classes = [str(c) for c in classes_all]
    labels = list(range(len(classes)))

    models = EnvModels()
    rows = []
    res_cond = {}
    for c in conds:
        z = np.load(S2_CLEAN if c == "clean" else
                    os.path.join(A25_DATA, f"cache_{c}.npz"), allow_pickle=True)
        cache = {k: z[k] for k in z.files}
        assert [str(s) for s in cache["stems"]] == stems
        verdict = cache["verdict"].astype(bool)
        S, nfq = test_stats[c]
        q_prob = mon.severe_prob(S)
        q_low = q_prob >= mon.threshold
        # reasons only for flagged clips
        reasons = [mon.reasons(S[i]) if q_low[i] else [] for i in range(n)]

        out_models = {}
        pred_full = {}
        conf_low_full = np.zeros(n, dtype=bool)
        ptop_full = np.zeros(n, dtype=np.float32)
        agree_full = np.zeros(n, dtype=bool)
        pred_rf_full = np.full(n, -1, dtype=np.int64)
        pred_lm_full = np.full(n, -1, dtype=np.int64)
        w_route_full = np.full(n, np.nan, dtype=np.float32)

        if verdict.any():
            vidx = np.flatnonzero(verdict)
            Xv = cache["X"][verdict]
            probs = models.probs(Xv)
            m, fm, w_m = models.weights(Xv)
            p_rf, p_lm = probs["A24_RF"], probs["A24_LSTM_mask"]
            w_q = np.where(q_low[verdict], 1.0, 0.5).astype(np.float32)
            w_route = np.maximum(w_m, w_q)
            p_route = w_route[:, None] * p_rf + (1.0 - w_route)[:, None] * p_lm
            # routed + confidence warnings
            srt = np.sort(p_route, axis=1)
            top = srt[:, -1]
            second = srt[:, -2]
            margin = top - second
            pred_route = p_route.argmax(1)
            pred_rf = p_rf.argmax(1)
            pred_lm = p_lm.argmax(1)
            agree = pred_rf == pred_lm
            conf_low = (top < CONF_P_TOP) | (margin < CONF_MARGIN) | (~agree)
            pred_full["ENS"] = np.full(n, -1, dtype=np.int64)
            pred_full["A24_adaptive"] = np.full(n, -1, dtype=np.int64)
            pred_full["A26_gate"] = np.full(n, -1, dtype=np.int64)
            pred_full["A26_gate_abstain"] = np.full(n, -1, dtype=np.int64)
            pred_full["A26_gate_qabstain"] = np.full(n, -1, dtype=np.int64)
            pred_full["ENS"][verdict] = probs["ENS"].argmax(1)
            pred_full["A24_adaptive"][verdict] = probs["A24_adaptive"].argmax(1)
            pred_full["A26_gate"][verdict] = pred_route
            # 弃答变体 1：conf_low → 无结论
            keep1 = ~conf_low
            pred_full["A26_gate_abstain"][vidx[keep1]] = pred_route[keep1]
            # 弃答变体 2：quality_low 且 conf_low → 无结论
            keep2 = ~(q_low[verdict] & conf_low)
            pred_full["A26_gate_qabstain"][vidx[keep2]] = pred_route[keep2]
            conf_low_full[vidx] = conf_low
            ptop_full[vidx] = top
            agree_full[vidx] = agree
            pred_rf_full[vidx] = pred_rf
            pred_lm_full[vidx] = pred_lm
            w_route_full[vidx] = w_route
            # per-model metrics
            model_probs = {
                "ENS": probs["ENS"], "A24_adaptive": probs["A24_adaptive"],
                "A26_gate": p_route,
            }
            for mname in ("ENS", "A24_adaptive", "A26_gate"):
                if mname == "A26_gate":
                    pf = pred_full["A26_gate"]
                else:
                    pr = model_probs[mname].argmax(1)
                    pf = np.full(n, -1, dtype=np.int64)
                    pf[verdict] = pr
                out_models[mname] = _metric_block(y_te, pf, verdict, labels)
            # extra member diagnostics
            out_models["A26_gate"]["w_route_mean"] = float(w_route.mean())
            out_models["A26_gate"]["w_route_share_gt_0.5"] = float((w_route > 0.5001).mean())
            out_models["A26_gate"]["gate_replaced_m_a24_fixed_points"] = float(
                (w_route > w_m + 1e-6).mean())
            out_models["A26_gate"]["pred_diff_vs_A24_adaptive"] = int(
                (pred_route != probs["A24_adaptive"].argmax(1)).sum())
            # abstain variants
            for vname in ("A26_gate_abstain", "A26_gate_qabstain"):
                out_models[vname] = _metric_block(y_te, pred_full[vname], verdict, labels)
            # warning stats on verdict clips
            err = pred_full["A26_gate"] != y_te
            err_v = err[verdict]
            q_v = q_low[verdict]
            conf_v = conf_low_full[verdict]
            warn = {
                "quality_low_all_clips": int(q_low.sum()),
                "quality_low_verdict_clips": int(q_v.sum()),
                "quality_low_routed_accuracy": float((~err_v[q_v]).mean()) if q_v.any() else None,
                "quality_ok_routed_accuracy": float((~err_v[~q_v]).mean()) if (~q_v).any() else None,
                "quality_low_catches_routed_errors": int((err_v & q_v).sum()),
                "routed_errors_total": int(err_v.sum()),
                "conf_low_verdict_clips": int(conf_v.sum()),
                "conf_low_routed_accuracy": float((~err_v[conf_v]).mean()) if conf_v.any() else None,
                "conf_ok_routed_accuracy": float((~err_v[~conf_v]).mean()) if (~conf_v).any() else None,
                "conf_low_catches_routed_errors": int((err_v & conf_v).sum()),
                "conf_low_share_among_routed_errors": float((err_v & conf_v).sum() / max(int(err_v.sum()), 1)),
                "member_disagree_verdict_clips": int((~agree_full[verdict]).sum()),
                "any_warning_verdict_clips": int((conf_v | q_v).sum()),
                "any_warning_catches_routed_errors": int((err_v & (conf_v | q_v)).sum()),
            }
            why = {}
            for i in range(n):
                for r in reasons[i]:
                    why[r] = why.get(r, 0) + 1
            warn["quality_low_reasons_all"] = why
        else:
            for mname in MODEL_NAMES + ["A26_gate", "A26_gate_abstain", "A26_gate_qabstain"]:
                pred_full[mname] = np.full(n, -1, dtype=np.int64)
            for mname in ("ENS", "A24_adaptive", "A26_gate", "A26_gate_abstain", "A26_gate_qabstain"):
                out_models[mname] = _metric_block(y_te, pred_full[mname], verdict, labels)
            warn = {"quality_low_all_clips": int(q_low.sum())}

        # rows
        for i in range(n):
            r = {
                "condition": c, "clip": stems[i], "label": int(y_te[i]),
                "verdict": int(verdict[i]), "tier": ("clean" if c == "clean" else "heavy" if c in heavy_set else "light"),
                "q_prob": round(float(q_prob[i]), 4), "quality_low": int(q_low[i]),
                "quality_reasons": "|".join(reasons[i]),
                "conf_low": int(conf_low_full[i]), "ptop_routed": round(float(ptop_full[i]), 4) if verdict[i] else "",
                "member_agree": int(agree_full[i]) if verdict[i] else "",
                "w_route": round(float(w_route_full[i]), 4) if verdict[i] else "",
                "pred_RF_member": int(pred_rf_full[i]) if verdict[i] else "",
                "pred_LSTM_mask_member": int(pred_lm_full[i]) if verdict[i] else "",
                "pred_ENS": int(pred_full["ENS"][i]) if verdict[i] else "",
                "correct_ENS": int(verdict[i] and pred_full["ENS"][i] == y_te[i]),
                "pred_A24_adaptive": int(pred_full["A24_adaptive"][i]) if verdict[i] else "",
                "correct_A24_adaptive": int(verdict[i] and pred_full["A24_adaptive"][i] == y_te[i]),
                "pred_A26_gate": int(pred_full["A26_gate"][i]) if verdict[i] else "",
                "correct_A26_gate": int(verdict[i] and pred_full["A26_gate"][i] == y_te[i]),
                "pred_A26_gate_abstain": int(pred_full["A26_gate_abstain"][i]) if pred_full["A26_gate_abstain"][i] >= 0 else "",
                "correct_A26_gate_abstain": int(verdict[i] and pred_full["A26_gate_abstain"][i] == y_te[i]),
                "pred_A26_gate_qabstain": int(pred_full["A26_gate_qabstain"][i]) if pred_full["A26_gate_qabstain"][i] >= 0 else "",
                "correct_A26_gate_qabstain": int(verdict[i] and pred_full["A26_gate_qabstain"][i] == y_te[i]),
            }
            rows.append(r)

        res_cond[c] = {
            "tier": "clean" if c == "clean" else ("heavy" if c in heavy_set else "light"),
            "n_clips": n, "n_verdict": int(verdict.sum()),
            "frame_coverage": float(cache["n_feat"].sum() / max(int(cache["n_proc"].sum()), 1)),
            "gate": {
                "threshold": mon.threshold,
                "n_low_all": int(q_low.sum()), "rate_low_all": float(q_low.mean()),
                "n_low_verdict": int(q_low[verdict].sum()),
                "reasons_all": warn.get("quality_low_reasons_all", {}),
            },
            "warnings": warn,
            "models": out_models,
        }
        print(f"[eval] {c:<17} verd={verdict.sum():2d}/{n} gate_all={q_low.sum():2d} "
              f"gate_v={q_low[verdict].sum():2d} "
              f"ENS={out_models['ENS']['macro_f1']:.3f} "
              f"A24={out_models['A24_adaptive']['macro_f1']:.3f} "
              f"A26={out_models['A26_gate']['macro_f1']:.3f} "
              f"abst={out_models['A26_gate_abstain']['macro_f1_unanswered_as_error']:.3f}",
              flush=True)

    # overall summaries across 13 degraded conditions & tier means
    def mean_f1(cond_list, mname):
        vals = [res_cond[c]["models"][mname]["macro_f1"] for c in cond_list
                if res_cond[c]["models"][mname]["macro_f1"] is not None]
        return float(np.mean(vals)) if vals else None

    combos = [c for c in conds if c != "clean"]
    summary = {
        "mean_macro_f1_light": {m: mean_f1(LIGHT_NAMES, m) for m in
                                ("ENS", "A24_adaptive", "A26_gate")},
        "mean_macro_f1_heavy": {m: mean_f1(HEAVY_NAMES, m) for m in
                                ("ENS", "A24_adaptive", "A26_gate")},
        "mean_macro_f1_all13": {m: mean_f1(combos, m) for m in
                                ("ENS", "A24_adaptive", "A26_gate")},
    }
    meta = {
        "script": "activity_demo/eval_A2_6.py",
        "track": "FYP A2.6 input-quality gated fusion + quality/confidence warnings",
        "date": time.strftime("%Y-%m-%d"),
        "data": "same 75 test clips (seed=42 stratified 225/75) + A2.5 caches",
        "gate": "QualityMonitor trained only on 225 train clips × 14 synthetic conditions; "
                "GroupKFold OOF threshold at negative-FPR ≤ 0.005; test stats computed independently",
        "route": "w_route = max(w_rf_m(m), 1.0 if quality_low else 0.5); "
                 "p_route = w_route*p_RF(A2.2) + (1-w_route)*p_LSTM_mask(A2.3)",
        "confidence_low": f"ptop<{CONF_P_TOP} or margin<{CONF_MARGIN} or RF_top!=LSTM_mask_top",
        "caveats": [
            "route direction (low quality -> trust RF more) was motivated by A2.5 test observations; "
            "same synthetic test conditions -> optimistic, not new-data validation",
            "gate threshold calibrated on train-clip synthetic degradations only; test clips never used for fitting",
            "same person/room/clothing synthetic degradations, NOT real-environment proof",
            "test clips n=75; one clip ≈ 0.013 macro-F1; heavy conditions with low coverage must be read with unanswered-as-error",
        ],
    }
    res = {"meta": meta, "gate_summary": summary, "conditions": res_cond}
    os.makedirs(os.path.join(out_dir, "data"), exist_ok=True)
    with open(os.path.join(out_dir, "data", "a2_6_eval.json"), "w") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    fields = list(rows[0].keys())
    with open(os.path.join(out_dir, "data", "a2_6_clips.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print("\n[summary]", json.dumps(summary, ensure_ascii=False))
    print(f"[saved] {out_dir}/data/a2_6_eval.json, a2_6_clips.csv")
    return res


def _metric_block(y_true, pred_full, verdict, labels):
    from sklearn.metrics import f1_score, accuracy_score
    from eval_image_degradation import _recalls
    n = len(y_true)
    keep = verdict & (pred_full >= 0)
    n_ans = int(keep.sum())
    if n_ans:
        yv, pv = y_true[keep], pred_full[keep]
        ans = {
            "n_answered": n_ans,
            "answer_rate": float(n_ans / n),
            "accuracy": float(accuracy_score(yv, pv)),
            "macro_f1": float(f1_score(yv, pv, labels=labels, average="macro", zero_division=0)),
            "per_class_recall": _recalls(yv, pv, labels),
        }
    else:
        ans = {"n_answered": 0, "answer_rate": 0.0, "accuracy": None,
               "macro_f1": None, "per_class_recall": [None] * len(labels)}
    ans["accuracy_unanswered_as_error"] = float((pred_full == y_true).sum() / n)
    ans["macro_f1_unanswered_as_error"] = float(f1_score(
        y_true, pred_full, labels=labels, average="macro", zero_division=0))
    return ans


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--stage", choices=["all", "stats", "fit", "eval"], default="all")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--target-fpr", type=float, default=TARGET_FPR)
    args = ap.parse_args()
    out_dir = os.path.abspath(args.out)
    os.makedirs(os.path.join(out_dir, "data"), exist_ok=True)

    import eval_image_degradation as base
    if args.stage in ("all", "stats"):
        tr, te, y, classes, groups = base.load_test_split()
        conds, _ = _conds()
        tr_stems = [str(groups[i]) for i in tr]
        clean_stems = [str(s) for s in np.load(S2_CLEAN, allow_pickle=True)["stems"]]
        test_stems = [str(groups[i]) for i in te]
        assert test_stems == clean_stems, "test split order mismatch with clean_paired"
        qtr = os.path.join(out_dir, "data", "qstats_train.npz")
        qte = os.path.join(out_dir, "data", "qstats_test.npz")
        if not os.path.exists(qtr):
            compute_stats("train", tr_stems, conds, qtr, args.workers)
        else:
            print("[stats] reuse", qtr)
        if not os.path.exists(qte):
            # 75 test clips × 14 conds; 每个条件一个 worker（内部顺序共享 rng）
            compute_stats("test", test_stems, conds, qte, args.workers)
        else:
            print("[stats] reuse", qte)

    if args.stage in ("all", "fit"):
        train_stats, tr_stems = load_stats(os.path.join(out_dir, "data", "qstats_train.npz"))
        fit_monitor_stage(train_stats, tr_stems, out_dir, target_fpr=args.target_fpr)

    if args.stage in ("all", "eval"):
        eval_stage(out_dir, target_fpr=args.target_fpr)


if __name__ == "__main__":
    main()
