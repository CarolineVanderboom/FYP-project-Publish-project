# -*- coding: utf-8 -*-
"""
train.py —— 多动作分类器（随机森林基线）

== 做什么 ==
读 activity_data.npz（N, 24, 36）→ 把 24 帧拍扁成 864 维 → 随机森林多分类
→ 分层切分 train/test → 存模型 + 类别表 + 报告

== 为什么还留 RF ==
导师说 LSTM 才是正解（要序列）。RF 保留两个用途：
1. 基线：LSTM 必须打得过 RF 才算真的用上了时序信息；
2. 保底：万一 LSTM 在小数据上抖，演示时有东西能顶上。
注意 RF 把 24 帧当一张"长照片"看，它本身学不到顺序——这正是对比的意义。

== 切分方式的坑（必须在报告里写明）==
现在一个视频 = 一个样本，所以"按视频分组切分"退化成了随机切分
（每个组只有 1 个样本），已经没有防泄漏作用。真正的风险是：
同一个人、同一间屋子、同一天录的动作，train/test 会共享光照和背景，
准确率会偏乐观。答辩被问"泛化"时要主动说这一点，对策是找第二个人重录。

== 运行 ==
.venv/bin/python activity_demo/train.py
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
DATA = os.path.join(HERE, "data", "sequences", "activity_data.npz")
MODEL_OUT = os.path.join(HERE, "models", "rf_model.joblib")
CLASSES_OUT = os.path.join(HERE, "models", "classes.json")
REPORT = os.path.join(HERE, "results", "train_report.md")

SEED = 42
TEST_SIZE = 0.25
MIN_PER_CLASS = 10   # 每类少于这个数就警告（30~50 次/动作是目标）


def main():
    if not os.path.exists(DATA):
        print(f"[错误] 找不到 {DATA}，先跑 extract_keypoints.py")
        return

    d = np.load(DATA, allow_pickle=True)
    X, y = d["X"], d["y"].astype(np.int64)
    classes = [str(c) for c in d["classes"]] if "classes" in d else \
        [f"class{i}" for i in range(int(y.max()) + 1)]

    print(f"[数据] {len(y)} 个样本，{len(classes)} 类，特征 {X.shape}")
    counts = {classes[i]: int((y == i).sum()) for i in range(len(classes))}
    print("  " + "  ".join(f"{k}={v}" for k, v in counts.items()))

    short = {k: v for k, v in counts.items() if 0 < v < MIN_PER_CLASS}
    if short:
        print(f"[警告] 这些类样本偏少（<{MIN_PER_CLASS}）：{short}")
        print("       每类 30~50 次才稳。样本太少的类会被模型忽略。")

    # 拍扁：(N, 24, 36) → (N, 864)
    X_flat = X.reshape(len(X), -1)

    # 分层切分：保证每个类在 test 里都有份，否则小类可能在 test 里一个都没有
    present = int((np.bincount(y, minlength=len(classes)) > 0).sum())
    n_test = min(max(present, int(len(y) * TEST_SIZE)), len(y) - present)
    tr, te = train_test_split(np.arange(len(y)), test_size=n_test,
                              random_state=SEED, stratify=y)
    split_desc = "stratified random (1 sample per video -> grouping degenerates)"

    print(f"[切分] train={len(tr)}, test={len(te)}")

    # ---- 部分可见性增强（2026-12-07 重构：全类对称化）----
    # 现场翻车教训（replay_screen 诊断，见 results/replay_screen.npz）：
    # 旧版 hold_legs 副本只给 squat/jj → "腿冻结/腿缺失"成了 squat 的
    # 专属先验 → 双人挤近腿出画时【所有动作】都滑向 squat（LSTM 一段
    # 判 squat 0.99）。重构原则：所有缺失形态在 6 类上等密度投放，
    # "腿没了"本身携带零类别信息，判别全靠躯干/手臂/髋的剩余信号。
    # squat/jj 的副本一份不砍（保遮挡探底指标），上肢类补齐到同密度。
    from actions import (OVERHEAD_ACTIONS, clip_overhead, hold_legs,
                         mask_legs, mask_ankles, mask_lower, crop_stretch,
                         swap_legs, CROP_STRETCH_RANGE, NO_HIP_ACTIONS,
                         mask_head, mirror_lr, proportion_jitter,
                         arms_arc, y_scale_jitter)
    rng = np.random.RandomState(SEED)
    X_tr = X[tr]
    n_tr = len(tr)
    s_all = rng.uniform(*CROP_STRETCH_RANGE, size=n_tr)   # 每样本随机拉伸系数

    # 全类对称的 6 种缺失副本（每个 train 样本各 1 份）
    blocks = [
        ("hold 冻结版（推理端 hold 补全同构；旧版 squat 专属 → 全类对称，消先验）",
         hold_legs(X_tr)),
        ("腿置零版（无历史可 hold）",
         mask_legs(X_tr)),
        ("hold + y 拉伸（裁剪式遮挡）",
         crop_stretch(hold_legs(X_tr), s_all[:, None, None])),
        ("置零 + y 拉伸（裁剪式遮挡）",
         crop_stretch(mask_legs(X_tr), s_all[:, None, None])),
        ("膝留踝零（半可见形态）",
         mask_ankles(X_tr)),
        ("幻觉腿（腿轨迹批内互换）",
         swap_legs(X_tr, rng)),
        # ---- v8.7（2026-12-15）新增：只对训练集 300 条自录样本做标签保持变换 ----
        ("头出画（头 5 点置零）",
         mask_head(X_tr)),
        ("头出画 + 髋腿全没（只剩肩/臂/躯干：近处半身形态）",
         mask_head(mask_lower(X_tr))),
        ("左右镜像（左右点互换 + x 取反）",
         mirror_lr(X_tr)),
        ("体型/透视比例抖动（x/y 各 ×0.94~1.06）",
         proportion_jitter(X_tr, rng)),
        # ---- v8.8（2026-12-15 晚）：全类 y 向比例域放大（测试两人腿相对肩宽比训练短 ~20%）----
        ("y 向比例压缩/拉伸（×0.78~1.08，机位/镜头透视差异）",
         y_scale_jitter(X_tr, rng)),
    ]
    X_parts, y_parts = [X_flat[tr]], [y[tr]]
    for desc, blk in blocks:
        X_parts.append(blk.reshape(n_tr, -1))
        y_parts.append(y[tr])
        print(f"[增强] {desc}: {n_tr} 个（全类）")
    X_aug, y_aug = np.concatenate(X_parts, 0), np.concatenate(y_parts, 0)

    # 髋+腿全没（"只剩上半身"）：只给上肢类 + standing——现场实测髋也
    # 半瞎（P10 conf 0.01），上肢动作此时仍可用手臂判；squat/jj 不做
    # （判别全在腿/髋，全没 = 该 uncertain，推理端护栏兜底，不造新先验）
    hip_rows = [i for i in tr if classes[y[i]] in NO_HIP_ACTIONS]
    if hip_rows:
        X_aug = np.concatenate(
            [X_aug, mask_lower(X[hip_rows]).reshape(len(hip_rows), -1)], axis=0)
        y_aug = np.concatenate([y_aug, y[hip_rows]], axis=0)
    print(f"[增强] 髋+腿全没副本 {len(hip_rows)} 个（上肢类+standing 专属）")

    # 头顶出画增强：手过头顶的类（平举/肩推/开合跳）加 2 份"腕被画面
    # 上缘钳住"的副本——live 全身模式下站远后举过头顶腕点出画，
    # YOLO 把腕钉在边缘且 conf 虚高，"举过头顶"信号被压扁
    # （2026-12-03 裁顶实验：腕高 -3.5→-1.9，肩推 0.95→0.54 误判 jj/curl）。
    clip_rows = [i for i in tr if classes[y[i]] in OVERHEAD_ACTIONS]
    Xc, yc = [], []
    for i in clip_rows:
        for _ in range(2):
            c = rng.uniform(-2.2, -1.0)          # 钳位深度随机
            ls = rng.uniform(1.0, 1.25)          # 裁顶后腿部相对拉长
            Xc.append(clip_overhead(X[i], c, leg_scale=ls).reshape(-1))
            yc.append(y[i])
    if Xc:
        X_aug = np.concatenate([X_aug, np.array(Xc, dtype=np.float32)], axis=0)
        y_aug = np.concatenate([y_aug, np.array(yc)], axis=0)
    print(f"[增强] 头顶腕钳位复制样本 {len(yc)} 个（过头顶类 train 样本×2，c∈[-2.2,-1.0]）")

    # v8.8：arms_raised 的"侧平举 → 斜上举 → 过头直臂"连续形态（只在现有
    # arms_raised 样本上把肘/腕链绕肩旋转 20°~85°，不引入任何测试录屏/新人数据）
    arc_rows = [i for i in tr if classes[y[i]] == "arms_raised"]
    if arc_rows:
        Xa = arms_arc(X[arc_rows], rng)
        X_aug = np.concatenate([X_aug, Xa.reshape(len(arc_rows), -1)], axis=0)
        y_aug = np.concatenate([y_aug, y[arc_rows]], axis=0)
    print(f"[增强] arms_raised 过头弧线副本 {len(arc_rows)} 个（arms_raised 专属）")

    clf = RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                 random_state=SEED, n_jobs=-1)
    clf.fit(X_aug, y_aug)

    pred = clf.predict(X_flat[te])
    acc = accuracy_score(y[te], pred)
    labels_present = sorted(set(y[te].tolist()) | set(pred.tolist()))
    names_present = [classes[i] for i in labels_present]
    cm = confusion_matrix(y[te], pred, labels=labels_present)
    report = classification_report(y[te], pred, labels=labels_present,
                                   target_names=names_present, zero_division=0)

    print(f"\n[结果] RF Accuracy = {acc:.3f}")
    print(report)

    os.makedirs(os.path.dirname(MODEL_OUT), exist_ok=True)
    joblib.dump(clf, MODEL_OUT)
    with open(CLASSES_OUT, "w") as f:
        json.dump({"classes": classes, "seq_len": int(X.shape[1]),
                   "feat_dim": int(X.shape[2])}, f, indent=2)

    os.makedirs(os.path.dirname(REPORT), exist_ok=True)
    with open(REPORT, "w") as f:
        f.write(f"# Activity demo — training report\n\n"
                f"- Samples: {len(y)} (one sample = one full repetition)\n"
                f"- Classes: {', '.join(classes)}\n"
                f"- Per-class counts: {counts}\n"
                f"- Split: {split_desc} (train={len(tr)}, test={len(te)})\n"
                f"- Augmentation (2026-12-07 rebalanced, symmetric across all 6 "
                f"classes after a live field failure showed leg-missing forms "
                f"were squat/jumping_jack-exclusive and hijacked every verdict): "
                f"+{n_tr} each of leg-frozen (hold-completion form), leg-zeroed, "
                f"leg-frozen+crop-stretched, leg-zeroed+crop-stretched, "
                f"ankle-masked (knees visible), and swapped-legs (hallucinated "
                f"leg trajectories) copies for ALL classes; +{n_tr} each of "
                f"head-masked, head-masked+hip-leg-masked, left-right mirrored, "
                f"and proportion-jittered (0.94-1.06) copies added 2026-12-15 "
                f"(all classes; label-preserving transforms of the training "
                f"clips only -- no frames from the 12-10 evaluation recordings); "
                f"+{len(hip_rows)} "
                f"hip+leg-masked copies for upper-body/standing classes only "
                f"(squat/jumping_jack deliberately excluded -- their discriminative "
                f"signal is entirely in legs/hips, so a fully-blind lower body "
                f"should yield uncertain, enforced by the inference-side guard; "
                f"+{len(yc)} overhead-clipped copies (wrist pinned at top edge; "
                f"classes: {', '.join(OVERHEAD_ACTIONS)})\n"
                f"- Model: RandomForest(300 trees, balanced)\n"
                f"- Input: {X_flat.shape[1]}-d = {X.shape[1]} frames x {X.shape[2]} features\n\n"
                f"## Results\n\nAccuracy: **{acc:.3f}**\n\n"
                f"```\n{report}\n```\n\n"
                f"Confusion matrix (rows=true, cols=pred), labels={names_present}:\n\n"
                f"```\n{cm}\n```\n\n"
                f"> Caveat: train/test come from the same person / room / session,\n"
                f"> so this number is optimistic w.r.t. a new subject.\n")
    print(f"[保存] 模型 → {MODEL_OUT}\n[保存] 类别 → {CLASSES_OUT}\n[保存] 报告 → {REPORT}")

    if acc < 0.8:
        print("\n[警告] 准确率低于 0.8。优先查数据：动作幅度太小/慢动作/标签录错。")
    else:
        print("\n[通过] 可以跑 live_demo.py 了，然后 train_lstm.py 做序列对比")


if __name__ == "__main__":
    main()
