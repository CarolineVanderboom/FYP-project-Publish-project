# -*- coding: utf-8 -*-
"""
fusion_missing.py —— A2.4：缺失自适应融合（RF + LSTM+mask）

== 做什么 ==
把 A2.2 缺失增强重训的 RF 与 A2.3 带显式可见性 mask 的 LSTM 融合成一个
推理预测器；融合权重按"当前 24 帧窗口缺了多少关节-帧"自适应：

    m    = 1 - (窗口内可见关节-帧数 / (T × 17))
    w_rf = 0.5 + 0.5 · clip((m - W_LO) / (W_HI - W_LO), 0, 1)
    p    = w_rf · p_RF + (1 - w_rf) · p_LSTM_mask

    W_LO = 0.30, W_HI = 0.50

== 为什么要按缺失程度加权（A2.3 的 3 seed 证据）==
- 正常/普通缺失（clean、S1 整侧或单肢连续缺口，m ≤ ~0.27）：
  RF 与 LSTM+mask 固定 0.5/0.5 已经是 3 seed 里最稳的融合之一
  （S1 gap10 worst 0.989 / noise 0.3 0.972 / patch_torso 1.000），
  w_rf = 0.5 不变。
- 极端缺失（S3 每个关节-帧独立缺 50%，实测 m ≈ 0.44~0.62）：
  3 seed 均值 RF 单独 0.986 > LSTM+mask 0.968；固定 0.5 平均只有 0.972，
  被较弱的时序成员拖低。把权重大部分交给"逐帧独立分类、不依赖时序连续性"
  的 RF 后，S3 p=0.50 3 seed 均值 0.986（逐 seed +0.012~0.018），
  其余所有套件的格子不变或微升（120 个 cell 无一比固定平均差）。

== 选型 ==
成员固定为 A2.2 RF（seed42，6 份缺失副本增广）与 A2.3 LSTM+mask（seed42）。
Transformer+mask 在坐标噪声/跳飞下只有 ~0.81，不入选；TCN 与 LSTM+mask
在缺失下打平，但 TCN 在噪声/图像退化略差，故不作主成员（可作替代成员）。

== 接口 ==
    f = MissingAwareFusion()              # seeds=(42,) 默认；可传 (42,43,44)
    f.probs(X)      # X: (N,T,36) -> (N,C) 融合概率
    f.predict(w)    # w: (T,36)  -> (argmax idx, prob)   ← live_demo/ui_demo 接口
    f.weights(w)    # -> (w_rf, m) 诊断用
默认单 seed（predict ≈ 14 ms/窗口，实机流式刷新无压力）；多 seed 平均
（3 seed ≈ 41 ms/窗口）仅作为更稳的可选项、在报告里给出对照。

== 数据约定 ==
特征口径与 features.py / live_demo 相同：36 维 = 17 关节 ×(x,y) + 2 腕高列；
关节不可见（缺失 / conf<0.25 补零）→ 该关节 xy 两列精确为 0（与
missing_aug/eval_corruption 一致）。因此 mask = (|x|+|y| > 1e-6)。
"""
import os

import joblib
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

A22_MODELS = os.path.join(ROOT, "results", "fyp_A2_20261217", "a2_2", "models")
A23_MODELS = os.path.join(ROOT, "results", "fyp_A2_20261217", "a2_3", "models")

N_JOINTS = 17
FEAT_DIM = 36
SEQ_LEN = 24
W_LO, W_HI = 0.30, 0.50      # 缺失比例 m 的过渡区（ramp）
W_RF_CLEAN = 0.5              # clean / 普通缺失：RF 与 LSTM+mask 各 50%
W_RF_MAX = 1.0                # m ≥ W_HI：完全交给 RF
SEED_TAGS = {42: "", 43: "_seed43", 44: "_seed44"}
DEFAULT_SEEDS = (42,)


def _suffix(seed):
    if seed not in SEED_TAGS:
        raise ValueError(f"unknown seed {seed}; expected one of {sorted(SEED_TAGS)}")
    return SEED_TAGS[seed]


def missing_stats(X):
    """X: (N,T,36) 或 (T,36) -> (joint_missing_ratio (N,), frame_missing_ratio (N,)).

    joint_missing_ratio m = 1 - 可见关节-帧 / (T*17)：整窗缺了多少。
    frame_missing_ratio  = 整帧 17 点全缺的帧比例（掩码池化已处理，诊断用）。
    """
    X = np.asarray(X, dtype=np.float32)
    if X.ndim == 2:
        X = X[None]
    if X.shape[-1] != FEAT_DIM:
        raise ValueError(f"expected last dim {FEAT_DIM}, got {X.shape[-1]}")
    xy = X[..., :N_JOINTS * 2].reshape(len(X), X.shape[1], N_JOINTS, 2)
    vis = np.abs(xy).sum(-1) > 1e-6                       # (N,T,17)
    m = 1.0 - vis.mean(axis=(1, 2))
    fm = 1.0 - (vis.sum(-1) > 0).mean(axis=1)
    return m.astype(np.float32), fm.astype(np.float32)


def rf_weight(m):
    """m (N,) -> w_rf (N,) ∈ [0.5, 1.0]：m≤0.30 → 0.5；linear；m≥0.50 → 1.0。"""
    m = np.asarray(m, dtype=np.float32)
    r = np.clip((m - W_LO) / (W_HI - W_LO), 0.0, 1.0)
    return (W_RF_CLEAN + (W_RF_MAX - W_RF_CLEAN) * r).astype(np.float32)


def seed_paths(seed=42, a22_dir=A22_MODELS, a23_dir=A23_MODELS):
    """(rf_joblib_path, lstm_mask_pt_path)。"""
    suf = _suffix(seed)
    return (os.path.join(a22_dir, f"rf_missing{suf}.joblib"),
            os.path.join(a23_dir, f"lstm_mask_missing{suf}.pt"))


def models_available(seeds=DEFAULT_SEEDS, a22_dir=A22_MODELS, a23_dir=A23_MODELS):
    return all(os.path.exists(p) for s in seeds for p in seed_paths(s, a22_dir, a23_dir))


class MissingAwareFusion:
    """RF(A2.2) + LSTM+mask(A2.3)，缺失自适应加权融合。

    seeds: 使用的训练 seed 列表；>1 个时对每个成员的 softmax 概率分别取平均
    （等价于"每 seed 一模一样的融合，再对成员概率平均"——因为权重只依赖输入 m，
    与 seed 无关，顺序可交换）。
    """

    def __init__(self, seeds=DEFAULT_SEEDS, a22_dir=A22_MODELS, a23_dir=A23_MODELS,
                 threads=5):
        seeds = tuple(seeds)
        if not seeds:
            raise ValueError("seeds must not be empty")
        missing = [(s, p) for s in seeds
                   for p in seed_paths(s, a22_dir, a23_dir) if not os.path.exists(p)]
        if missing:
            raise FileNotFoundError(f"A2.4 models missing: {missing}")
        if threads:
            torch.set_num_threads(int(threads))
        self.seeds = seeds
        self._rf, self._lm = [], []
        from temporal_models import load_checkpoint
        for s in seeds:
            rf_path, lm_path = seed_paths(s, a22_dir, a23_dir)
            self._rf.append(joblib.load(rf_path))
            net, _ = load_checkpoint(lm_path)
            net.eval()
            self._lm.append(net)

    # ---- 成员概率 ----
    @staticmethod
    def _as_batch(X):
        X = np.asarray(X, dtype=np.float32)
        if X.ndim == 2:
            X = X[None]
        if X.ndim != 3 or X.shape[1:] != (SEQ_LEN, FEAT_DIM):
            raise ValueError(f"expected window ({SEQ_LEN},{FEAT_DIM}) or batch "
                             f"(N,{SEQ_LEN},{FEAT_DIM}), got {X.shape}")
        return X

    def member_probs(self, X):
        """-> dict {"RF": (N,C), "LSTM_mask": (N,C)}（多 seed 时为各 seed 均值）。"""
        X = self._as_batch(X)
        n = len(X)
        p_rf = sum(clf.predict_proba(X.reshape(n, -1)) for clf in self._rf) / len(self._rf)
        with torch.no_grad():
            xb = torch.from_numpy(X)
            p_lm = sum(torch.softmax(net(xb), dim=1).numpy() for net in self._lm) / len(self._lm)
        return {"RF": p_rf.astype(np.float32), "LSTM_mask": p_lm.astype(np.float32)}

    # ---- 融合 ----
    def probs(self, X):
        """X: (N,T,36) 或 (T,36) -> (N,C) 融合概率（缺失自适应权重）。"""
        X = self._as_batch(X)
        m, _ = missing_stats(X)
        w = rf_weight(m)[:, None]
        p = self.member_probs(X)
        return (w * p["RF"] + (1.0 - w) * p["LSTM_mask"]).astype(np.float32)

    def predict(self, w):
        """live_demo/ui_demo 的统一 predict 接口：单窗口 (T,36) -> (idx, prob)。"""
        p = self.probs(w)[0]
        return int(p.argmax()), float(p.max())

    def explain(self, w):
        """诊断：权重、缺失比例、成员/融合概率与各自 top-1。"""
        X = self._as_batch(w)
        m, fm = missing_stats(X)
        w_rf = rf_weight(m)
        p = self.member_probs(X)
        wv = w_rf[:, None]
        fused = wv * p["RF"] + (1.0 - wv) * p["LSTM_mask"]
        out = []
        for i in range(len(X)):
            out.append({
                "m": float(m[i]), "frame_missing": float(fm[i]),
                "w_rf": float(w_rf[i]),
                "rf": (int(p["RF"][i].argmax()), float(p["RF"][i].max())),
                "lstm_mask": (int(p["LSTM_mask"][i].argmax()), float(p["LSTM_mask"][i].max())),
                "fused": (int(fused[i].argmax()), float(fused[i].max())),
            })
        return out[0] if len(out) == 1 else out


def load_missing_aware_predictor(seeds=DEFAULT_SEEDS):
    """-> (predict(w)->(idx,prob), model_name)。供 live_demo.load_predictor 使用。"""
    f = MissingAwareFusion(seeds=seeds)
    tag = "seed" + "+".join(str(s) for s in f.seeds)
    name = f"RF+LSTM_mask(missing-adaptive,{tag})"
    return f.predict, name


if __name__ == "__main__":
    # 自检：合成窗口上检查权重端点与 predict
    rng = np.random.default_rng(0)
    X = rng.normal(0, 0.3, size=(4, SEQ_LEN, FEAT_DIM)).astype(np.float32)
    X[1, :, :8] = 0.0        # 一侧连续缺
    X[2] = 0.0
    X[2, :, 0] = 0.1         # 只剩一个关节
    m, fm = missing_stats(X)
    print("m      =", np.round(m, 3))
    print("frameM =", np.round(fm, 3))
    print("w_rf   =", np.round(rf_weight(m), 3))
    if models_available():
        f = MissingAwareFusion()
        print("load ok; predict(clean window) =", f.predict(X[0]))
        print("explain(missing window) =", f.explain(X[2]))
    else:
        print("[skip] A2.4 model files not found; weight self-check only")
