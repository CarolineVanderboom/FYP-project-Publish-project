# -*- coding: utf-8 -*-
"""
eval_A2_6_online.py —— A2.6 在线滚动门控 vs 离线整段门控 一致性核查（75 test × 14 条件）

== 目的 ==
A2.6 离线评测的门控输入是"整段 clip 的质量统计中位数"。实时 live/ui 接的是
滚动窗口（OnlineQualityGate：最近 24 帧逐维中位数）。本脚本用完全相同的数据
遍历（同 EnvPreprocessLayer seed=42 流、同抽帧步长）逐帧跑在线门控，核对：
  1) 正常+轻档 7 条件有没有误触发；重档 7 条件触发多少条 clip / 多少帧
  2) 在线 clip 级决策（预热后 ≥50% 帧 low）与离线 clip 级 q_low 的一致率
  3) 用在线决策替换离线 q_low 后，A2.6 路由的 macro-F1 是否保持
     （A24_RF + A24_LSTM_mask 成员概率取自 A2.5 缓存，只换门控开关）
不重训、不调阈值；只读既有缓存与模型。

产物：results/fyp_A2_20261217/a2_6/live_ui/online_gate_eval.json
运行：.venv/bin/python activity_demo/eval_A2_6_online.py
"""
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

OUT = os.path.join(ROOT, "results", "fyp_A2_20261217", "a2_6", "live_ui")
S2_CLEAN = os.path.join(ROOT, "results", "image_degradation_20261216", "data", "cache_clean.npz")
A25_DATA = os.path.join(ROOT, "results", "fyp_A2_20261217", "a2_5", "data")
A26_EVAL = os.path.join(ROOT, "results", "fyp_A2_20261217", "a2_6", "data", "a2_6_eval.json")
QSTATS_TEST = os.path.join(ROOT, "results", "fyp_A2_20261217", "a2_6", "data", "qstats_test.npz")


def _online_worker(task):
    name, stems = task
    import cv2
    sys.path.insert(0, ROOT)
    sys.path.insert(0, HERE)
    import eval_image_degradation as base
    from eval_env_degradation import EnvPreprocessLayer, COND_SPEC
    from extract_keypoints import TARGET_FPS
    from quality_gate_live import GATE_MIN_FRAMES, OnlineQualityGate

    gate = OnlineQualityGate()
    pre = EnvPreprocessLayer(name, COND_SPEC[name], seed=42)
    out = {}
    t0 = time.time()
    for stem in stems:
        gate.reset()
        cap = cv2.VideoCapture(base.clip_path(stem))
        vfps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        skip = max(1, int(round(vfps / TARGET_FPS)))
        idx = 0
        low_after = []
        n_seen = 0
        low_any = False
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            idx += 1
            if idx % skip:
                continue
            f = pre(frame)
            low = gate.push_frame(f)
            n_seen += 1
            if n_seen > GATE_MIN_FRAMES:
                low_after.append(bool(low))
            if low:
                low_any = True
        cap.release()
        lf = float(np.mean(low_after)) if low_after else 0.0
        out[stem] = {
            "n_proc": int(n_seen),
            "low_frac_after_warmup": round(lf, 4),
            "online_low": bool(lf >= 0.5),        # clip 级在线决策（用于路由模拟）
            "any_low": bool(low_any),
            "last_low": bool(gate.low),
            "q_last": None if gate.q_prob is None else round(float(gate.q_prob), 4),
            "reasons": list(gate.reasons),
        }
    return name, out, time.time() - t0


def main():
    from eval_env_degradation import COND_SPEC, HEAVY_NAMES, LIGHT_NAMES
    from eval_env_degradation import EnvModels
    from sklearn.metrics import f1_score

    conds = ["clean"] + LIGHT_NAMES + HEAVY_NAMES
    clean_z = np.load(S2_CLEAN, allow_pickle=True)
    stems = [str(s) for s in clean_z["stems"]]
    y = clean_z["y"].astype(np.int64)
    labels = list(range(int(y.max()) + 1))

    qs = np.load(QSTATS_TEST, allow_pickle=True)
    qconds = [str(c) for c in qs["conds"]]
    assert qconds == conds, (qconds, conds)

    t0 = time.time()
    print(f"[online] {len(stems)} test clips × {len(conds)} conditions, "
          f"online rolling gate ...", flush=True)
    online = {}
    with ProcessPoolExecutor(max_workers=min(12, len(conds))) as ex:
        for name, res, dt in ex.map(_online_worker, [(c, stems) for c in conds]):
            online[name] = res
            print(f"  {name:<17} done {dt:.0f}s", flush=True)

    # offline clip decisions from qstats_test (same as eval_A2_6)
    import joblib
    mon = joblib.load(os.path.join(ROOT, "results", "fyp_A2_20261217", "a2_6",
                                  "models", "quality_monitor.joblib"))
    thr = mon.threshold

    models = EnvModels()
    res = {}
    f1_online_all, f1_offline_all, f1_a24_all = [], [], []
    for c in conds:
        S, _ = qs[f"S_{c}"], qs[f"nf_{c}"]
        q_off = mon.severe_prob(S)
        off_low = q_off >= thr
        on = [online[c][s] for s in stems]
        on_low = np.array([o["online_low"] for o in on], dtype=bool)
        any_low = np.array([o["any_low"] for o in on], dtype=bool)
        last_low = np.array([o["last_low"] for o in on], dtype=bool)
        lf = np.array([o["low_frac_after_warmup"] for o in on], dtype=np.float64)

        z = np.load(S2_CLEAN if c == "clean" else
                    os.path.join(A25_DATA, f"cache_{c}.npz"), allow_pickle=True)
        cache = {k: z[k] for k in z.files}
        verdict = cache["verdict"].astype(bool)
        if verdict.any():
            X = cache["X"]
            p = models.probs(X[verdict])
            m, _fm, w_m = models.weights(X[verdict])
            p_rf, p_lm = p["A24_RF"], p["A24_LSTM_mask"]
            on_low_v = on_low[verdict]
            w = np.where(on_low_v, 1.0, w_m).astype(np.float32)[:, None]
            p_on = w * p_rf + (1 - w) * p_lm
            pred_on = p_on.argmax(1)
            f1_on = float(f1_score(y[verdict], pred_on, labels=labels,
                                   average="macro", zero_division=0))
            pred_a24 = p["A24_adaptive"].argmax(1)
            f1_a24 = float(f1_score(y[verdict], pred_a24, labels=labels,
                                    average="macro", zero_division=0))
        else:
            f1_on = f1_a24 = None
        # offline A2.6 macro-F1 from existing eval (same formula)
        f1_off = None
        if os.path.exists(A26_EVAL):
            d = json.load(open(A26_EVAL))
            f1_off = d["conditions"][c]["models"]["A26_gate"]["macro_f1"]
        f1_online_all.append(f1_on); f1_offline_all.append(f1_off); f1_a24_all.append(f1_a24)

        res[c] = {
            "tier": "clean" if c == "clean" else ("heavy" if c in HEAVY_NAMES else "light"),
            "offline_low_n": int(off_low.sum()),
            "online_low_n": int(on_low.sum()),           # ≥50% post-warmup frames low
            "online_any_low_n": int(any_low.sum()),
            "online_last_low_n": int(last_low.sum()),
            "mean_low_frac_after_warmup": float(lf.mean()),
            "agree_offline_vs_online_clip": int((off_low == on_low).sum()),
            "agree_offline_vs_last": int((off_low == last_low).sum()),
            "offline_low_not_online": int((off_low & ~on_low).sum()),
            "online_low_not_offline": int((on_low & ~off_low).sum()),
            "macro_f1_online_routed": f1_on,
            "macro_f1_offline_A26_reference": f1_off,
            "macro_f1_A24_reference": f1_a24,
        }
        print(f"{c:<17} off_low={int(off_low.sum()):2d} on_low={int(on_low.sum()):2d} "
              f"any={int(any_low.sum()):2d} last={int(last_low.sum()):2d} "
              f"agree={int((off_low == on_low).sum()):2d}/75 "
              f"mean_lowfrac={lf.mean():.2f} F1_on={f1_on if f1_on is None else round(f1_on,3)} "
              f"F1_off={f1_off if f1_off is None else round(f1_off,3)}", flush=True)

    def m(arr):
        vals = [v for v in arr if v is not None]
        return float(np.mean(vals)) if vals else None

    summary = {
        "script": "activity_demo/eval_A2_6_online.py",
        "date": time.strftime("%Y-%m-%d %H:%M"),
        "gate": {"threshold": float(thr), "window": 24, "min_frames": 6},
        "mean_macro_f1": {
            "online_routed_heavy": m([res[c]["macro_f1_online_routed"] for c in HEAVY_NAMES]),
            "offline_A26_heavy": m([res[c]["macro_f1_offline_A26_reference"] for c in HEAVY_NAMES]),
            "A24_heavy": m([res[c]["macro_f1_A24_reference"] for c in HEAVY_NAMES]),
            "online_routed_all13": m([res[c]["macro_f1_online_routed"] for c in conds if c != "clean"]),
            "offline_A26_all13": m([res[c]["macro_f1_offline_A26_reference"] for c in conds if c != "clean"]),
        },
        "normal_light_online_low_clips": int(sum(res[c]["online_low_n"] for c in ["clean"] + LIGHT_NAMES)),
        "normal_light_any_low_clips": int(sum(res[c]["online_any_low_n"] for c in ["clean"] + LIGHT_NAMES)),
        "heavy_online_low_clips": int(sum(res[c]["online_low_n"] for c in HEAVY_NAMES)),
        "heavy_clips_total": int(75 * len(HEAVY_NAMES)),
        "conditions": res,
    }
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "online_gate_eval.json"), "w") as f:
        json.dump(summary, f, indent=1, ensure_ascii=False)
    print(f"\n[done] {time.time() - t0:.0f}s -> {OUT}/online_gate_eval.json")
    print("normal+light online_low clips:", summary["normal_light_online_low_clips"],
          "(any_low:", summary["normal_light_any_low_clips"], ")")
    print("heavy online_low clips:", summary["heavy_online_low_clips"], "/", summary["heavy_clips_total"])
    print("mean macro-F1:", json.dumps(summary["mean_macro_f1"], ensure_ascii=False))


if __name__ == "__main__":
    main()
