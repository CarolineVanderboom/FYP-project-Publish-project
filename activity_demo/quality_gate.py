# -*- coding: utf-8 -*-
"""
quality_gate.py —— A2.6：输入图像质量门控 + 警示（像素层、YOLO 之前）

== 这是什么 ==
A2.5 发现：极端环境退化下，A2.2 RF 成员明显比 A2.3 LSTM+mask 成员稳
（stack_heavy RF .935 vs LSTM .703；noise_lowres .871 vs .515），但 A2.4 的
自适应权重只看关节缺失比例 m，像素退化时 m 很少越过 0.30，切不过去。
本模块在推理最前端（退化帧进入检测器之前）用**无标签的图像质量统计**判断
“当前画面是不是极度糟糕”，作为门控信号把融合权重切向 RF，并给出可解释警示：
    - 输入质量低（input_quality_low）：暗 / 过曝 / 模糊 / 噪声 / 低清 / 重压缩
    - 可信度低（confidence_low）：由融合概率与成员一致性给出（见 eval_A2_6）

本文件只放“质量特征提取 + 门控模型 + 警示原因”，不依赖 live_demo。
所有阈值/模型参数只用训练 clips 的合成退化标定（不用 test 标签）。

== 每帧图像质量特征（全部作用于 BGR uint8，退化后、检测前）==
亮度统计（缩到宽 160 的灰度图）：
    luma_mean / luma_std / luma_p05 / luma_p95 / dark_frac(≤16) / hi_frac(≥240)
纹理统计（原分辨率中心 256×256 裁剪，对齐 8 像素）：
    sharp        Laplacian 方差
    sharp_rel    Laplacian 方差 / 裁剪区域灰度方差（对比度归一化清晰度）
    noise        |灰度 − 高斯σ=1.2 高通| 的 MAD×1.4826（σ 估计）
    block        8×8 JPEG 块边界差均值 − 块内差均值（归一化）
裁剪对齐 8 像素：JPEG 低质量压缩的块效应都在 8×8 网格上。
"""
import os

import cv2
import numpy as np

FEATURE_NAMES = [
    "luma_mean", "luma_std", "luma_p05", "luma_p95",
    "dark_frac", "hi_frac",
    "sharp", "sharp_rel", "noise", "block",
]
# 后续 log 变换（长尾特征）: log1p 后送入线性门控
LOG_FEATURES = {"sharp", "sharp_rel", "noise"}


def frame_quality_stats(frame_bgr):
    """单帧（退化后）-> list[float]，顺序同 FEATURE_NAMES。"""
    g_full = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    H, W = g_full.shape[:2]
    if W > 160:
        gw = 160
        gh = max(1, int(round(H * gw / W)))
        gs = cv2.resize(g_full, (gw, gh), interpolation=cv2.INTER_AREA)
    else:
        gs = g_full
    af = gs.astype(np.float32)
    mu = float(af.mean())
    sd = float(af.std())
    p05, p95 = np.percentile(af, [5, 95])
    dark_frac = float((gs <= 16).mean())
    hi_frac = float((gs >= 240).mean())

    c = min(256, H, W)
    y0 = max(0, ((H - c) // 2) // 8 * 8)
    x0 = max(0, ((W - c) // 2) // 8 * 8)
    crop = g_full[y0:y0 + c, x0:x0 + c]
    cf = crop.astype(np.float32)
    cvar = float(cf.var()) + 1e-3
    sharp = float(cv2.Laplacian(cf, cv2.CV_32F, ksize=3).var())
    sharp_rel = sharp / cvar
    hp = cf - cv2.GaussianBlur(cf, (0, 0), 1.2)
    med = float(np.median(hp))
    noise = float(np.median(np.abs(hp - med)) * 1.4826)
    dx = np.abs(np.diff(cf, axis=1))
    dy = np.abs(np.diff(cf, axis=0))
    bx = dx[:, 7::8].mean()
    by = dy[7::8, :].mean()
    ix = np.delete(dx, np.s_[7::8], axis=1).mean()
    iy = np.delete(dy, np.s_[7::8], axis=0).mean()
    interior = 0.5 * (ix + iy) + 1e-3
    block = float((0.5 * (bx + by) - interior) / interior)
    return [mu, sd, float(p05), float(p95), dark_frac, hi_frac,
            sharp, sharp_rel, noise, block]


def aggregate_frames(frame_stats):
    """多帧特征（n,d）-> 逐维中位数（抗单帧抖动）。"""
    arr = np.asarray(frame_stats, dtype=np.float32)
    if arr.ndim == 1:
        return arr
    return np.median(arr, axis=0).astype(np.float32)


def aggregate_windows(window_stats, frames_per_window=24):
    """流式窗口用：输入每帧特征 (n,d) -> 每 24 帧一个窗口的统计（与离线 clip 中位数一致）。

    只用于在线接口预览；离线评测直接用 aggregate_frames 的整 clip 中位数。
    """
    arr = np.asarray(window_stats, dtype=np.float32)
    n = len(arr)
    out = []
    for s in range(0, n, frames_per_window):
        seg = arr[s:s + frames_per_window]
        if len(seg) > 0:
            out.append(np.median(seg, axis=0).astype(np.float32))
    return np.asarray(out, dtype=np.float32)


def transform_features(vec):
    """(d,) 或 (N,d) -> 加 log1p 后的特征矩阵（float32）。"""
    v = np.asarray(vec, dtype=np.float32)
    if v.ndim == 1:
        v = v[None]
    v = v.copy()
    for j, name in enumerate(FEATURE_NAMES):
        if name in LOG_FEATURES:
            v[:, j] = np.log1p(np.maximum(v[:, j], 0.0))
    return v


class QualityMonitor:
    """线性门控（标准化 + LogisticRegression）—— 只做“像不像重档退化”的判别。

    拟合约 30 行代码，参数存 joblib（threshold + scaler + coef/intercept + clean 参考分位数）。
    用法：
        mon = QualityMonitor.load(path)
        prob = mon.severe_prob(stats_vec)     # (N,) 或 标量
        low = prob >= mon.threshold
        reasons = mon.reasons(stats_vec)      # 警示原因列表
    """

    def __init__(self, threshold=0.5, mean=None, scale=None, coef=None,
                 intercept=0.0, ref=None):
        self.threshold = float(threshold)
        self.mean = None if mean is None else np.asarray(mean, dtype=np.float32)
        self.scale = None if scale is None else np.asarray(scale, dtype=np.float32)
        self.coef = None if coef is None else np.asarray(coef, dtype=np.float32).ravel()
        self.intercept = float(intercept)
        self.ref = ref or {}   # 训练 clean/light 的参考分位数（警示原因用）

    def _logit(self, vec):
        t = transform_features(vec)
        if self.mean is None or self.coef is None:
            raise RuntimeError("QualityMonitor 尚未拟合")
        z = (t - self.mean) / self.scale
        return z @ self.coef + self.intercept

    def severe_prob(self, vec):
        v = np.asarray(vec, dtype=np.float32)
        single = v.ndim == 1
        lg = self._logit(v[None] if single else v)
        p = 1.0 / (1.0 + np.exp(-np.clip(lg, -30, 30)))
        return float(p[0]) if single else p.astype(np.float32)

    def is_low(self, vec):
        p = self.severe_prob(vec)
        if isinstance(p, float):
            return bool(p >= self.threshold)
        return p >= self.threshold

    def reasons(self, vec):
        """可解释警示原因（纯规则，阈值为训练 clean 参考分位数）：返回中文标签列表。"""
        d = {n: float(x) for n, x in zip(FEATURE_NAMES, np.asarray(vec, dtype=np.float32))}
        r = self.ref or {}
        out = []
        if "luma_mean" in d:
            lo = r.get("luma_p01", 25.0)
            hi = r.get("luma_p99", 220.0)
            if d["luma_mean"] < lo:
                out.append("过暗")
            elif d["luma_mean"] > hi or d["hi_frac"] > r.get("hi_frac_p99", 0.10):
                out.append("过曝")
        if d["sharp_rel"] < r.get("sharp_rel_p01", 0.05) and d["luma_mean"] >= r.get("luma_p01", 25.0):
            out.append("模糊")
        if d["noise"] > r.get("noise_p99", 6.0):
            out.append("噪声")
        if d["block"] > r.get("block_p99", 0.08):
            out.append("压缩/低清")
        return out if out else ["图像质量异常"]


def extract_clip_stats(stems, name, spec, clip_path_fn, seed_fn=None,
                       skip_fn=None, pre_layer=None):
    """顺序遍历 clips（与 eval_env_degradation.extract_condition 同一取帧/抽样/退化顺序）。

    - clip_path_fn(stem)->视频绝对路径
    - spec: COND_SPEC[name]；None=clean
    - pre_layer: 可传入已有 EnvPreprocessLayer 以精确复用其共享 rng 流（在线测试用）
    - seed_fn(i) -> 每 clip 独立 seed（离线训练标定并行时用，噪声实现独立）
    返回 (n, d) float32 逐 clip 统计 + (n,) 采样帧数。
    """
    from eval_env_degradation import EnvPreprocessLayer
    from extract_keypoints import TARGET_FPS
    rng_holder = {"pre": pre_layer}

    def get_pre(i):
        if rng_holder["pre"] is not None:
            return rng_holder["pre"]
        seed = 42 if seed_fn is None else int(seed_fn(i))
        return EnvPreprocessLayer(name, spec, seed=seed)

    n = len(stems)
    out = np.zeros((n, len(FEATURE_NAMES)), dtype=np.float32)
    nf = np.zeros(n, dtype=np.int32)
    for i, stem in enumerate(stems):
        pre = get_pre(i)
        cap = cv2.VideoCapture(clip_path_fn(stem))
        vfps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        if skip_fn is not None:
            skip = max(1, int(round(skip_fn(vfps))))
        else:
            skip = max(1, int(round(vfps / TARGET_FPS)))
        stats = []
        idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            idx += 1
            if idx % skip != 0:
                continue
            f = pre(frame) if pre is not None else frame
            stats.append(frame_quality_stats(f))
        cap.release()
        nf[i] = len(stats)
        if stats:
            out[i] = aggregate_frames(stats)
    return out, nf


def fit_monitor(fit_X, fit_y, ref=None, target_fpr=0.005):
    """用训练 clips 的退化统计拟合门控。

    fit_X: (N, d) 原始特征；fit_y: 1=重档退化, 0=clean/轻档
    target_fpr: 在 y=0（可接受画面）上允许的误报率上界 → 定阈值
    返回 QualityMonitor（.threshold 对应 y=0 分数上分位）。
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    tx = transform_features(fit_X)
    sc = StandardScaler().fit(tx)
    z = sc.transform(tx)
    clf = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced",
                             random_state=0)
    clf.fit(z, fit_y)
    lg = clf.decision_function(z)
    p0 = 1.0 / (1.0 + np.exp(-lg[fit_y == 0]))
    thr = float(np.quantile(p0, 1.0 - target_fpr))
    return QualityMonitor(threshold=thr, mean=sc.mean_, scale=sc.scale_,
                          coef=clf.coef_, intercept=float(clf.intercept_[0]),
                          ref=ref or {})
