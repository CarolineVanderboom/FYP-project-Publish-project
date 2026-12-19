# -*- coding: utf-8 -*-
"""
quality_gate_live.py —— 把 A2.6 输入质量门控 + 双警示接进实时管线（live_demo / ui_demo）

== 离线 A2.6 与在线的差别 ==
离线 eval_A2_6.py 是"整段 clip 中位数"判一次（75 条 test，q_prob 在整段上算）。
实时没有完整的 clip，本模块改成：
    - 每帧（YOLO 之前，画质退化对检测器可见的那一帧）算 1 次 10 维图像质量统计
      （frame_quality_stats，720p 实测 ≈1 ms/帧）
    - 滚动缓冲最近 window=24 帧，取逐维中位数（aggregate_frames，抗单帧抖动）→ q_prob
    - q_prob >= 监控器阈值（训练 clips 负样本 99.5% 分位 = 0.197）→ low=True，
      并给出中文原因（过暗/过曝/模糊/噪声/压缩低清）与英文 HUD 文案

== 路由（与 eval_A2_6 完全同式）==
    m       = 1 - 窗口内可见关节-帧 / (T*17)         （只决定 0.5→1.0 的爬升）
    w_rf(m) = 0.5 + 0.5*clip((m-0.30)/(0.50-0.30), 0, 1)
    w_route = 1.0 if quality_low else w_rf(m)
    p_route = w_route*p_RF(A2.2) + (1-w_route)*p_LSTM_mask(A2.3)
未触发画质门控时 w_route == w_rf(m) → 与 A2.4 逐位一致（--no-gate 可对照）。

== 双警示 ==
    input_quality_low : 门控 low（全局，HUD 顶部横幅；带原因码 + q_prob）
    confidence_low    : 融合后 top1<0.60 或 top1-top2<0.20 或两成员 top1 不一致
                        （与 eval_A2_6 预注册规则相同；只作提示，不自动弃答——
                          A2.6 已测得弃答覆盖掉到 15–88%、无结论计错更差）

== 不依赖 live_demo ==
本文件只 import cv2/numpy/joblib 与 quality_gate/fusion_missing；
live_demo.load_predictor(..., gate=gate) 里包装成 predict(w)->(idx,prob)。
"""
import os
import time
from collections import deque

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DEFAULT_MONITOR = os.path.join(
    ROOT, "results", "fyp_A2_20261217", "a2_6", "models", "quality_monitor.joblib")

# 与 eval_A2_6.py 相同的预注册阈值（警示只提示、不弃答）
CONF_P_TOP = 0.60
CONF_MARGIN = 0.20

# 在线滚动窗口/预热帧数：24 帧 ≈ 0.8s@30fps，与特征窗口长度一致
GATE_WINDOW = 24
GATE_MIN_FRAMES = 6

REASON_EN = {
    "过暗": "dark",
    "过曝": "overexposed",
    "模糊": "blurry",
    "噪声": "noisy",
    "压缩/低清": "compressed/low-res",
    "图像质量异常": "abnormal",
}


class OnlineQualityGate:
    """滚动窗口版的 A2.6 输入质量门控（全局一条，作用在所有真人帧上）。"""

    def __init__(self, monitor_path=DEFAULT_MONITOR, window=GATE_WINDOW,
                 min_frames=GATE_MIN_FRAMES):
        import joblib
        from quality_gate import QualityMonitor
        if not os.path.exists(monitor_path):
            raise FileNotFoundError(f"quality monitor not found: {monitor_path}")
        mon = joblib.load(monitor_path)
        if not isinstance(mon, QualityMonitor):
            raise TypeError(f"unexpected monitor object: {type(mon)}")
        self.monitor = mon
        self.window = int(window)
        self.min_frames = int(min_frames)
        self.buf = deque(maxlen=self.window)
        self.last_agg = None
        self.q_prob = None
        self.low = False
        self.reasons = []

    def reset(self):
        """换输入源 / 切镜时清空滚动窗口（别把上一路的画质带过来）。"""
        self.buf.clear()
        self.last_agg = None
        self.q_prob = None
        self.low = False
        self.reasons = []

    def push_frame(self, frame_bgr):
        """每帧（YOLO 之前）调用一次。返回 self.low。"""
        from quality_gate import aggregate_frames, frame_quality_stats
        self.buf.append(frame_quality_stats(frame_bgr))
        if len(self.buf) < self.min_frames:
            # 预热中：不触发（避免开头几帧噪声误报）；q_prob 仍给当前估计
            self.last_agg = aggregate_frames(list(self.buf))
            self.q_prob = float(self.monitor.severe_prob(self.last_agg))
            self.low = False
            self.reasons = []
            return self.low
        self.last_agg = aggregate_frames(list(self.buf))
        self.q_prob = float(self.monitor.severe_prob(self.last_agg))
        self.low = bool(self.q_prob >= self.monitor.threshold)
        self.reasons = self.monitor.reasons(self.last_agg) if self.low else []
        return self.low

    def snapshot(self):
        return {
            "q_prob": self.q_prob, "low": self.low,
            "reasons": list(self.reasons),
            "n_buf": len(self.buf), "window": self.window,
        }

    def banner_text(self):
        """HUD 横幅（英文，OpenCV 不能画中文）：仅 low 时非空。"""
        if not self.low:
            return ""
        why = ", ".join(REASON_EN.get(r, r) for r in (self.reasons or []))
        return (f"LOW INPUT QUALITY: {why}  (q={self.q_prob:.2f})"
                f"  -> routing to RF")


class GatedMissingFusion:
    """A2.6：A2.4 缺失自适应融合 + 画质门控路由 + 双警示。

    predict(w) 与 A2.4 接口一致；每次调用后 self.last 记录本次诊断：
        pred, top, margin, conf_low, agree, pred_rf, pred_lm,
        w_route, m, q_prob, gate_low, gate_reasons
    """

    def __init__(self, gate, seeds=(42,), a22_dir=None, a23_dir=None):
        from fusion_missing import (DEFAULT_SEEDS, MissingAwareFusion,
                                    missing_stats, rf_weight)
        if gate is None:
            raise ValueError("GatedMissingFusion requires an OnlineQualityGate")
        self.gate = gate
        self.seeds = tuple(seeds) if seeds else DEFAULT_SEEDS
        kw = {}
        if a22_dir is not None:
            kw["a22_dir"] = a22_dir
        if a23_dir is not None:
            kw["a23_dir"] = a23_dir
        self.fusion = MissingAwareFusion(seeds=self.seeds, **kw)
        self._missing_stats = missing_stats
        self._rf_weight = rf_weight
        self.calls = 0
        self.last = None
        tag = "seed" + "+".join(str(s) for s in self.seeds)
        self.model_name = f"RF+LSTM_mask(missing+quality-gate,{tag})"

    def predict(self, w):
        """w: (T,36) 特征窗（重采样到 seq_len）-> (class_idx, prob)。"""
        X = np.asarray(w, dtype=np.float32)
        if X.ndim == 2:
            X = X[None]
        m, _fm = self._missing_stats(X)
        p = self.fusion.member_probs(X)          # {"RF": (1,C), "LSTM_mask": (1,C)}
        w_m = float(self._rf_weight(m)[0])
        snap = self.gate.snapshot()
        q_low = bool(snap["low"])
        w_route = 1.0 if q_low else w_m
        probs = (w_route * p["RF"][0]
                 + (1.0 - w_route) * p["LSTM_mask"][0]).astype(np.float32)
        srt = np.sort(probs)
        top = float(srt[-1])
        second = float(srt[-2])
        margin = float(top - second)
        pred = int(probs.argmax())
        pred_rf = int(p["RF"][0].argmax())
        pred_lm = int(p["LSTM_mask"][0].argmax())
        agree = pred_rf == pred_lm
        conf_low = bool((top < CONF_P_TOP) or (margin < CONF_MARGIN) or (not agree))
        self.calls += 1
        self.last = {
            "pred": pred, "top": top, "margin": margin, "conf_low": conf_low,
            "agree": agree, "pred_rf": pred_rf, "pred_lm": pred_lm,
            "w_route": float(w_route), "m": float(m[0]),
            "q_prob": snap["q_prob"], "gate_low": q_low,
            "gate_reasons": snap["reasons"], "n_buf": snap["n_buf"],
        }
        return pred, top


def gate_from_argv(args):
    """live_demo/ui_demo 共用：--model missing 且未 --no-gate → 构建 OnlineQualityGate。

    返回 (gate 或 None, 状态消息)；门控文件缺失/异常时退回 A2.4（返回 None+消息）。
    """
    if getattr(args, "model", None) != "missing":
        return None, ""
    if getattr(args, "no_gate", False):
        return None, "[开关] --no-gate：退回 A2.4（无画质门控/警示）"
    try:
        gate = OnlineQualityGate()
    except Exception as e:                       # noqa: BLE001
        return None, f"[警告] 画质门控不可用（{e}），退回 A2.4（无门控/警示）"
    return gate, (f"[加载] A2.6 画质门控：滚动 {gate.window} 帧中位，"
                  f"q_prob>={gate.monitor.threshold:.3f} → 权重切 RF + 双警示")


if __name__ == "__main__":
    # 自检：干净帧 vs stack_heavy 退化帧上滚动门控的响应
    import cv2
    import sys
    sys.path.insert(0, ROOT)
    sys.path.insert(0, HERE)
    import eval_image_degradation as base
    from eval_env_degradation import EnvPreprocessLayer, COND_SPEC
    from eval_image_degradation import load_test_split  # noqa: F401

    gate = OnlineQualityGate()
    print("threshold", round(gate.monitor.threshold, 4))
    _, te, _y, _cls, groups = base.load_test_split()
    stem = groups[te[0]]
    for cond in ("clean", "stack_mild", "stack_heavy", "dark_blur"):
        pre = EnvPreprocessLayer(cond, COND_SPEC[cond])
        cap = cv2.VideoCapture(base.clip_path(stem))
        vfps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        skip = max(1, int(round(vfps / 30.0)))
        gate.reset()
        t0 = time.time()
        idx = 0
        n = 0
        low_hist = []
        while n < 30:
            ok, fr = cap.read()
            if not ok:
                break
            idx += 1
            if idx % skip:
                continue
            low_hist.append(gate.push_frame(pre(fr))) if cond != "clean" else low_hist.append(gate.push_frame(fr))
            n += 1
        cap.release()
        print(f"{cond:<12} frames={n} low_frac={np.mean(low_hist):.2f} "
              f"q={gate.q_prob:.3f} reasons={gate.reasons} "
              f"hud={gate.banner_text()!r}  ({time.time()-t0:.2f}s)")
