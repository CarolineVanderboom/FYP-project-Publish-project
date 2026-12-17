# -*- coding: utf-8 -*-
"""
train_upper.py —— 上半身（腿不可见）5 类专用分类头

== 为什么需要它（v8.10，2026-12-15 用户要求 A）==
12-10 19:41 双人录屏里，右侧近处那位（P2）在 0–31 s / 99–132 s 站得太近：
头出画 + 腿/脚出画，画面内只剩肩/肘/腕/躯干。主模型（6 类 RF+LSTM）对
这种输入仍按"腿不可见"先验强判 squat（LSTM 0.99），护栏拒判后拿
`mask_lower` 重跑**仍然是 squat 0.70–0.86** → 上肢池分流失败 → uncertain。

根因：主模型在训练时见过 squat/jj 的"半身/头出画"副本（v8.7 全类对称
增强），所以"只剩上半身"的输入仍可能落到 squat/jj；且它只在 6 类里
选，无法保证池内类别。修法不是改护栏阈值，而是给"腿不可见"这个
输入域训一个**专用头**：

  · 只用训练集 300 条自录 npz（`data/sequences/activity_data.npz`）的
    训练切分（与 train.py / train_lstm.py 同一折 seed=42），**不引入任何
    12-10 测试录屏帧**（数据红线）；也**不动主模型**；
  · 类别 = 5 个：standing / arms_raised / biceps_curl / shoulder_press
    （= NO_HIP_ACTIONS，腿不可见时物理上能判的全部类；squat/jj 判别
    全在腿/髋上，不在这个域里）；
  · 输入形态与推理端一致：mask_lower（髋+膝+踝置零）与 mask_head+
    mask_lower（头也出画），再叠 mirror_lr / proportion_jitter /
    y_scale_jitter；arms_raised 额外叠 arms_arc（过头直臂形态）；
  · **只用 RF**（300 树）。留出折 RF 54/54 = 100%；同数据同结构训的 LSTM
    在留出折 53/54，但到 1941 真实半身输入上过度自信（弯举判肩推 0.99、
    直臂举判肩推 0.98），故不纳入专用头（主模型仍 RF+LSTM 不变）。
  · 推理端只在"腿不可见"（legs_fresh < LEGS_FRESH_MIN）或"判 squat 但
    躯干没动"（torso-still）这类输入域里调用它，替代主模型的
    mask_lower 重预测（见 live_demo.PersonTracker._reject_or_route）。

== 用法 ==
.venv/bin/python activity_demo/train_upper.py
"""
import json
import os

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix)
from sklearn.model_selection import train_test_split

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in os.sys.path:
    os.sys.path.insert(0, HERE)

from actions import (NAMES, NAME2IDX, mask_lower, mask_head, mirror_lr,   # noqa: E402
                     proportion_jitter, y_scale_jitter, arms_arc)

DATA = os.path.join(HERE, "data", "sequences", "activity_data.npz")
MODEL_RF = os.path.join(HERE, "models", "upper_rf.joblib")
CLASSES_JSON = os.path.join(HERE, "models", "upper_classes.json")
REPORT = os.path.join(HERE, "results", "upper_train_report.md")

SEED = 42
TEST_SIZE = 0.25          # 与 train.py / train_lstm.py 相同 → 同留出集（只用于报数）

# 专用头的类别顺序（本地下标 0..4）及其在主分类器的全局下标
UP_NAMES = ["standing", "arms_raised", "biceps_curl", "shoulder_press"]
UP_GLOBAL = [NAME2IDX[n] for n in UP_NAMES]        # [0, 1, 3, 4]


def build_variants(Xs, y_local, rng):
    """把 (N,24,36) 的上肢类原样本展开成腿不可见域的增广集。

    返回 (X_aug, y_aug, blocks_desc)。全部是标签保持变换。
    """
    mL = mask_lower(Xs)
    mHL = mask_head(mask_lower(Xs))
    blocks = [
        ("mask_lower（髋+膝+踝置零，头保留）", mL),
        ("mask_head + mask_lower（头也出画，只剩肩/臂/躯干）", mHL),
        ("mask_lower + 左右镜像", mirror_lr(mL)),
        ("mask_head + mask_lower + 左右镜像", mirror_lr(mHL)),
        ("mask_lower + 体型比例抖动 (0.94~1.06)", proportion_jitter(mL, rng)),
        ("mask_head + mask_lower + 体型比例抖动", proportion_jitter(mHL, rng)),
        ("mask_lower + y 比例 0.78~1.08", y_scale_jitter(mL, rng)),
        ("mask_head + mask_lower + y 比例 0.78~1.08", y_scale_jitter(mHL, rng)),
    ]
    X_parts = [b.astype(np.float32) for _, b in blocks]
    y_parts = [y_local.copy() for _ in blocks]
    desc = [d for d, _ in blocks]

    # arms_raised 的"侧平举 → 斜上举 → 过头直臂"形态（只在已有样本上旋转，
    # 见 actions.arms_arc；v8.8 引入）
    arc_cls = UP_NAMES.index("arms_raised")
    arc_sel = (y_local == arc_cls)
    if arc_sel.any():
        for tag, base in (("mask_lower + arms_arc 过头弧线", mL[arc_sel]),
                          ("mask_head+mask_lower + arms_arc 过头弧线", mHL[arc_sel])):
            X_parts.append(arms_arc(base.copy(), rng).astype(np.float32))
            y_parts.append(np.full(int(arc_sel.sum()), arc_cls, dtype=np.int64))
            desc.append(tag)
    return np.concatenate(X_parts, 0), np.concatenate(y_parts, 0), desc


def main():
    if not os.path.exists(DATA):
        print(f"[错误] 找不到 {DATA}")
        return
    d = np.load(DATA, allow_pickle=True)
    X = d["X"].astype(np.float32)
    y = d["y"].astype(np.int64)
    classes = [str(c) for c in d["classes"]]
    n_cls = len(classes)

    # 与主模型完全相同的切分（同 seed、同 test_size、同分层）→ 只借它的
    # train 折训练、留出折报数
    present = int((np.bincount(y, minlength=n_cls) > 0).sum())
    n_test = min(max(present, int(len(y) * TEST_SIZE)), len(y) - present)
    tr, te = train_test_split(np.arange(len(y)), test_size=n_test,
                              random_state=SEED, stratify=y)

    up_set = set(UP_GLOBAL)
    rows = [int(i) for i in tr if int(y[i]) in up_set]
    y_local = np.array([UP_NAMES.index(classes[int(y[i])]) for i in rows],
                       dtype=np.int64)
    Xs = X[rows]
    te_rows = [int(i) for i in te if int(y[i]) in up_set]
    y_te_local = np.array([UP_NAMES.index(classes[int(y[i])]) for i in te_rows],
                          dtype=np.int64)
    print(f"[数据] 300 条自录 npz；train 折 {len(tr)} 条 → 上肢类+standing {len(rows)} 条；"
          f"留出折同类 {len(te_rows)} 条（只报数）")
    print("  训练样本类别分布:",
          {UP_NAMES[i]: int((y_local == i).sum()) for i in range(len(UP_NAMES))})

    rng = np.random.RandomState(SEED)
    X_aug, y_aug, desc = build_variants(Xs, y_local, rng)
    print(f"[增广] {X_aug.shape[0]} 条 = {len(rows)} 基础样本 × 多形态")
    for dd in desc:
        print("   -", dd)

    clf = RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                 random_state=SEED, n_jobs=-1)
    clf.fit(X_aug.reshape(len(X_aug), -1), y_aug)

    # ---------- 留出折报数 ----------
    report_lines = []
    acc_by_mask = {}
    for tag, fn in (("mask_lower", mask_lower),
                    ("mask_head+mask_lower", lambda A: mask_head(mask_lower(A)))):
        Xte = fn(X[te_rows])
        prob = clf.predict_proba(Xte.reshape(len(Xte), -1))
        pred = prob.argmax(1)
        acc = float(accuracy_score(y_te_local, pred))
        acc_by_mask[tag] = acc
        print(f"[留出] {tag:22s} RF acc={acc:.3f} "
              f"({int((pred == y_te_local).sum())}/{len(y_te_local)})")
        cm = confusion_matrix(y_te_local, pred,
                              labels=list(range(len(UP_NAMES))))
        rep = classification_report(y_te_local, pred,
                                    target_names=UP_NAMES, zero_division=0)
        report_lines.append(
            f"### Holdout accuracy ({tag}): **{acc:.3f}** "
            f"({int((pred == y_te_local).sum())}/{len(y_te_local)})\n\n"
            f"```\n{rep}\n```\n\n"
            f"Confusion matrix (rows=true, cols=pred) labels={UP_NAMES}:\n\n"
            f"```\n{cm}\n```\n")

    os.makedirs(os.path.dirname(MODEL_RF), exist_ok=True)
    joblib.dump(clf, MODEL_RF)
    with open(CLASSES_JSON, "w") as f:
        json.dump({"classes": UP_NAMES, "global_idx": UP_GLOBAL,
                   "seq_len": int(X.shape[1]), "feat_dim": int(X.shape[2]),
                   "model": "rf"}, f, indent=2)

    os.makedirs(os.path.dirname(REPORT), exist_ok=True)
    with open(REPORT, "w") as f:
        f.write(
            "# 上半身（腿不可见）专用分类头 —— training report\n\n"
            "- 目的：v8.10（2026-12-15）修 1941 里 P2 贴镜头（头+腿出画）的\n"
            "  上肢动作被判 squat / uncertain。专用头只在「腿不可见」输入域里\n"
            "  替代主模型的 `mask_lower` 重预测；**主模型没有被改动**。\n"
            "- 数据红线：只用 `data/sequences/activity_data.npz` 的 **train 折**\n"
            f"  （{len(rows)} 条 = 4 上肢类 + standing）；12-10 测试录屏只做离线\n"
            "  评测，**没有进训练/增广**。\n"
            f"- 类别（{len(UP_NAMES)} 类，映射到主模型全局下标 {UP_GLOBAL}）："
            f"{', '.join(UP_NAMES)}\n"
            f"- 基础样本类别分布："
            f"{ {UP_NAMES[i]: int((y_local == i).sum()) for i in range(len(UP_NAMES))} }\n"
            "- 增广块（全部是标签保持变换）：\n"
            + "".join(f"  - {dsc}\n" for dsc in desc) +
            f"- 增广后总计 {len(X_aug)} 条（基础样本 {len(rows)} 条）。\n\n"
            "- 模型：RF(300 trees, balanced)。\n"
            "  为什么不用 LSTM：同数据同结构训的 LSTM 留出折 53/54 (98.1%)，\n"
            "  但到 1941 真实半身输入上过度自信（弯举判肩推 0.99、直臂举判肩推\n"
            "  0.98），加入平均后反而把 RF 判对的段拉错 → 专用头只用 RF。\n"
            "- 留出折（与主模型同一 test 折，仅 4 上肢类+standing 行）：\n\n"
            + "\n".join(report_lines))
    print(f"[保存] {MODEL_RF}\n[保存] {CLASSES_JSON}\n[保存] {REPORT}")


if __name__ == "__main__":
    main()
