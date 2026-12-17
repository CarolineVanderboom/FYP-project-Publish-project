# -*- coding: utf-8 -*-
"""
missing_aug.py —— A2.2 的时序关键点缺失增强（训练端专用）

== 为什么需要它 ==
v8.11 训练集里已有的缺失增强（actions.py：mask_legs / mask_head / mask_lower ...）
都是【整段 24 帧】置零——模型见过"整段没有腿"，但没见过"中间断 2~10 帧
再恢复"或"整个人一侧断 1 秒"。A2.1 的 baseline 表里，这正是最脆的地方：
left_side 连续缺 10 帧（≈1.06 s）时，集成 macro-F1 只有 0.566（RF 0.799 /
LSTM 0.517），比"整段没腿"还差。

本模块把缺失做成【逐样本、逐帧、可叠加】的增强族，全部是对训练折 225 条
自录样本的标签保持变换（不引入测试折 / 12-10 录屏任何帧）：
  1) 单部位连续缺口   —— 7 个部位组 × 缺口长度 2~24 帧 × 随机起点（主菜）
  2) 宽缺口（重度）   —— 一侧 / 单臂 / 单腿连续缺 8~24 帧（覆盖 0.5~1.5 s）
  3) 随机关节-帧缺失  —— 每个关节-帧独立缺失 p ∈ {0.10, 0.25, 0.50}（对齐 S3）
  4) 混合             —— 连续缺口 + 随机关节缺失叠加
约定与 features.compute_features 一致：关节不可见 → 该点 (x, y) 两列置 0；
若手腕缺失，则腕-肩相对高度列（34/35）同时置 0（与 eval_corruption 的
WRIST_REL_COL 约定一致）。

== 用法 ==
  from missing_aug import augment_missing_batch, val_missing_views
  Xm = augment_missing_batch(X, rng, p_apply=1.0)   # X: (N,24,36) -> 增强副本
"""
import numpy as np

# 与 eval_corruption.py 的 GROUPS 完全一致（顺序也一致）
GROUP_JOINTS = {
    "head":       [0, 1, 2, 3, 4],
    "left_arm":   [7, 9],
    "right_arm":  [8, 10],
    "left_leg":   [13, 15],
    "right_leg":  [14, 16],
    "left_side":  [7, 9, 13, 15],
    "right_side": [8, 10, 14, 16],
}
GROUPS = list(GROUP_JOINTS)
WRIST_REL_COL = {9: 34, 10: 35}          # 左/右手腕 -> 腕-肩相对高度列
_GAP_COLS = {}
for _g, _joints in GROUP_JOINTS.items():
    _c = []
    for _j in _joints:
        _c += [2 * _j, 2 * _j + 1]
        if _j in WRIST_REL_COL:
            _c.append(WRIST_REL_COL[_j])
    _GAP_COLS[_g] = sorted(set(_c))

GAP_LENGTHS = (2, 3, 4, 5, 6, 8, 10, 12, 14, 16, 20, 24)
HEAVY_GROUPS = ("left_side", "right_side", "left_arm", "right_arm",
                "left_leg", "right_leg")
HEAVY_LENGTHS = (8, 10, 12, 14, 16, 20, 24)
RANDOM_JOINT_P = (0.10, 0.25, 0.50)

# 家族概率（累计阈值）
_P_BLOCK = 0.40          # 1) 单/双部位连续缺口
_P_HEAVY = 0.62          # 2) 宽缺口（重度）
_P_RANDOM = 0.84         # 3) 随机关节-帧缺失
                         # 4) 剩余 = 连续缺口 + 随机关节叠加


def apply_block_dropout(X, groups, gap_len, start):
    """单样本 (T,36)：把 groups 的列在 [start, start+gap_len) 帧置零。返回副本。"""
    Xc = np.array(X, copy=True)
    T = Xc.shape[0]
    L = min(int(gap_len), T - int(start))
    cols = sorted({c for g in groups for c in _GAP_COLS[g]})
    tmp = Xc[int(start):int(start) + L]
    tmp[:, cols] = 0.0
    return Xc


def apply_random_joint_missing(X, p, rng):
    """单样本 (T,36)：每个关节-帧独立以概率 p 缺失（xy 置 0，腕高列同步置 0）。"""
    Xc = np.array(X, copy=True)
    T = Xc.shape[0]
    hit = rng.rand(T, 17) < float(p)
    for j in range(17):
        m = hit[:, j]
        if m.any():
            Xc[m, 2 * j] = 0.0
            Xc[m, 2 * j + 1] = 0.0
            if j in WRIST_REL_COL:
                Xc[m, WRIST_REL_COL[j]] = 0.0
    return Xc


def augment_one(X, rng):
    """单样本 (T,36) 随机抽一个缺失家族并施加。返回副本。"""
    T = X.shape[0]
    r = rng.rand()
    if r < _P_BLOCK:
        # 1) 单部位 / 双部位 连续缺口
        k = 2 if rng.rand() < 0.25 else 1
        gs = list(rng.choice(GROUPS, size=k, replace=False))
        L = int(rng.choice(GAP_LENGTHS))
        L = min(L, T)
        start = int(rng.randint(0, T - L + 1))
        return apply_block_dropout(X, gs, L, start)
    if r < _P_HEAVY:
        # 2) 宽缺口（一侧/单肢连续缺 8~24 帧）
        g = str(rng.choice(HEAVY_GROUPS))
        L = int(rng.choice(HEAVY_LENGTHS))
        L = min(L, T)
        start = int(rng.randint(0, T - L + 1))
        return apply_block_dropout(X, [g], L, start)
    if r < _P_RANDOM:
        # 3) 随机关节-帧缺失
        p = float(rng.choice(RANDOM_JOINT_P))
        return apply_random_joint_missing(X, p, rng)
    # 4) 连续缺口 + 随机关节缺失叠加
    g = str(rng.choice(GROUPS))
    L = min(int(rng.choice(GAP_LENGTHS)), T)
    start = int(rng.randint(0, T - L + 1))
    Xc = apply_block_dropout(X, [g], L, start)
    return apply_random_joint_missing(Xc, 0.25, rng)


def augment_missing_batch(X, rng, p_apply=1.0):
    """(N,T,36) 批量缺失增强：每个样本以概率 p_apply 施加一个随机缺失家族。"""
    X = np.asarray(X, dtype=np.float32)
    out = X.copy()
    for i in range(len(X)):
        if rng.rand() < p_apply:
            out[i] = augment_one(X[i], rng)
    return out


def val_missing_views(X, seed=20261217):
    """验证集用的固定缺失视角（模拟选 checkpoint，不参与训练随机）。

    返回 [(name, Xv), ...]。固定起点 + 固定随机种子，跨 epoch 不变，
    因此早停分数稳定可比。
    """
    X = np.asarray(X, dtype=np.float32)
    views = [
        ("left_side_gap10",  lambda x: apply_block_dropout(x, ["left_side"], 10, 7)),
        ("right_side_gap10", lambda x: apply_block_dropout(x, ["right_side"], 10, 12)),
        ("left_arm_gap10",   lambda x: apply_block_dropout(x, ["left_arm"], 10, 5)),
        ("right_arm_gap5",   lambda x: apply_block_dropout(x, ["right_arm"], 5, 10)),
        ("left_leg_gap10",   lambda x: apply_block_dropout(x, ["left_leg"], 10, 14)),
    ]
    out = []
    for name, fn in views:
        out.append((name, np.stack([fn(X[i]) for i in range(len(X))])))
    rng = np.random.RandomState(seed)
    Xr = np.stack([apply_random_joint_missing(X[i], 0.25, rng) for i in range(len(X))])
    out.append(("random_joint_p025", Xr))
    return out
