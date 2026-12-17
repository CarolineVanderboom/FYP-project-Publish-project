# -*- coding: utf-8 -*-
"""
eval_corruption.py —— Clean vs corrupted：在 held-out test 折上做可控退化实验（item 4）

== 为什么要有这个脚本 ==
导师 2026-12-13 的研究指南（"For your next supervision meeting" / Weeks 3-4
milestone）要求一张 "clean-versus-corrupted macro-F1 plot"：证明当前 baseline
在干净输入上准确率很高，但在可控退化下会掉点——这是 Idea 1（自适应关节可靠性）
前提之二："the baseline really degrades under corruption"。

== 怎么做的（口径先对齐，避免数字说不清）==
数据：activity_data.npz 的 300 条自录 clips；test 折 = 75 条
      （与 train.py / train_lstm.py 完全相同：分层随机，seed=42，225/75）。
模型：activity_demo/models/ 里的 RF + LSTM；集成 = 两个概率取平均（与 live_demo
      的 "both" 完全一致）。**模型不重训、参数不改**，只换输入。
退化只作用在 test 折的特征上（24 帧 x 36 维），三种退化族：
  1) dropout  —— 结构化关节缺失：一个身体部位（头 / 左臂 / 右臂 / 左腿 / 右腿 /
                 左侧 / 右侧）在连续的 L 帧里被置零（= 该关节"不可见"）。
                 L = 2 / 5 / 10 帧，约等于 0.2 / 0.5 / 1.0 秒（见下）。
                 "不可见 -> 置零" 与 features.compute_features 对 conf<0.25 的
                 处理一致；若缺失含手腕，则腕-肩相对高度列 (34/35) 也同时置零。
  2) noise    —— 错误坐标（body-scale-normalised noise）：17 个关节的 x,y 各加
                 N(0, sigma) 噪声，sigma 单位 = 肩宽（特征本身已除以尺子）。
                 腕-肩相对高度列按同一噪声传播（sqrt(2)*sigma，腕 y 与肩 y 各一份）。
  3) outlier  —— 偶发大误差：每个关节-帧以概率 p 产生"离谱"位移
                 U(0.5, 1.5) 个肩宽（随机方向）；若挑中手腕，相对高度列同步
                 加位移的 y 分量。置信度不变（这正是"retain confidence in some
                 cases"的形态：点飘了，conf 还在）。p 是关节级概率：
                 p=0.05 即平均每帧 ~0.85 个关节异常、每段 ~20 个关节-帧。
时间换算：自录 clips 原始 ~30 fps -> skip 2 -> 15 fps；test 折裁掉头尾静止后的
          动作段中位 38 帧（~2.5 s；p10/p90 = 22/44 帧），均匀重采样到 24 帧
          -> 1 帧 ≈ 0.106 s。因此 2/5/10 帧 ≈ 0.21/0.53/1.06 s（对齐导师指南里的
          0.2、0.5、1 s 连续 gap）。
随机性：dropout 的 gap 起点每个 (clip, 部位, L) 取 5 个固定种子位置（均匀随机）
        并取平均；noise 取 5 个固定种子；outlier 取 5 个固定种子。噪声种子在所有
        模型/条件间固定（paired：同一 clip 同一个坏样本喂给 RF 和 LSTM）。
指标：accuracy、macro-F1（6 类，sklearn f1_score average='macro'）、每类 recall。

== 输出 ==
<out>/data/corruption_eval.json   全部数字（含每类 recall）
<out>/data/corruption_eval_table.csv  长表（family, condition, group, model, ...）
<out>/figures/fig4_clean_vs_corrupted_macro_f1.{pdf,png}
== 运行 ==
.venv/bin/python activity_demo/eval_corruption.py
.venv/bin/python activity_demo/eval_corruption.py --out results/meeting_pack_20261216
"""
import argparse
import csv
import json
import os

import joblib
import numpy as np
import torch
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "sequences", "activity_data.npz")
RF_PATH = os.path.join(HERE, "models", "rf_model.joblib")
LSTM_PATH = os.path.join(HERE, "models", "lstm_model.pt")
SEED = 42
TEST_SIZE = 0.25
SEQ_LEN = 24
FEAT_DIM = 36

# 关节索引（COCO-17），与 features.KPT_NAMES 一致
J = {"nose": 0, "l_eye": 1, "r_eye": 2, "l_ear": 3, "r_ear": 4,
     "l_sh": 5, "r_sh": 6, "l_elb": 7, "r_elb": 8, "l_wr": 9, "r_wr": 10,
     "l_hip": 11, "r_hip": 12, "l_kn": 13, "r_kn": 14, "l_ank": 15, "r_ank": 16}

# 退化部位（导师指南："one arm, one leg, left/right side"）
GROUPS = {
    "head":      [0, 1, 2, 3, 4],
    "left_arm":  [J["l_elb"], J["l_wr"]],
    "right_arm": [J["r_elb"], J["r_wr"]],
    "left_leg":  [J["l_kn"], J["l_ank"]],
    "right_leg": [J["r_kn"], J["r_ank"]],
    "left_side": [J["l_elb"], J["l_wr"], J["l_kn"], J["l_ank"]],
    "right_side": [J["r_elb"], J["r_wr"], J["r_kn"], J["r_ank"]],
}
GAP_FRAMES = [2, 5, 10]                # ~0.2 / 0.5 / 1.0 s
N_POS = 5                              # 每个 (clip, 部位, L) 的 gap 起点数
SIGMAS = [0.02, 0.05, 0.10, 0.20, 0.30]
OUTLIER_RATES = [0.02, 0.05, 0.10, 0.20]
N_SEEDS = 5
WRIST_REL_COL = {J["l_wr"]: 34, J["r_wr"]: 35}   # 腕-肩高度列（左/右）


def joint_cols(joints):
    cols = []
    for j in joints:
        cols += [2 * j, 2 * j + 1]
    return cols


def corrupt_dropout(X, joints, gap_len, start):
    """连续 gap_len 帧把该部位的坐标列置零（= 不可见）。"""
    Xc = X.copy()
    cols = joint_cols(joints)
    Xc[:, start:start + gap_len, cols] = 0.0
    for j in joints:
        if j in WRIST_REL_COL:
            Xc[:, start:start + gap_len, WRIST_REL_COL[j]] = 0.0
    return Xc


def corrupt_noise(X, sigma, rng):
    """坐标加 N(0, sigma) 噪声（单位 = 肩宽）。"""
    Xc = X + rng.normal(0.0, sigma, size=X.shape).astype(np.float32)
    # 腕-肩相对高度 = (腕 y - 肩 y)/尺子 -> 两处独立噪声传播，标准差 sqrt(2)*sigma
    Xc[:, :, 34:] = X[:, :, 34:] + rng.normal(
        0.0, sigma * np.sqrt(2), size=(len(X), SEQ_LEN, 2)).astype(np.float32)
    return Xc.astype(np.float32)


def corrupt_outlier(X, rate, rng, mag=(0.5, 1.5)):
    """每个关节-帧以概率 rate 产生大位移（0.5~1.5 肩宽，方向随机）。

    rate 是**关节级**概率（17 个关节 x 24 帧各自独立）：0.05 即平均每帧
    ~0.85 个关节"飘了"、每段 ~20 个关节-帧。置信度不变（模拟"conf 还高、点已飘"）。
    """
    n = len(X)
    Xc = X.copy()
    hit = rng.rand(n, SEQ_LEN, 17) < rate             # (n, T, 17)
    magv = rng.uniform(mag[0], mag[1], size=(n, SEQ_LEN, 17))
    ang = rng.uniform(0, 2 * np.pi, size=(n, SEQ_LEN, 17))
    dx = (magv * np.cos(ang)).astype(np.float32) * hit
    dy = (magv * np.sin(ang)).astype(np.float32) * hit
    Xc[:, :, 0:34:2] += dx
    Xc[:, :, 1:34:2] += dy
    Xc[:, :, 34] += dy[:, :, J["l_wr"]]
    Xc[:, :, 35] += dy[:, :, J["r_wr"]]
    return Xc.astype(np.float32)


class Models:
    """RF + LSTM + 集成（概率平均，与 live_demo 'both' 同款）；不训练，只加载。"""

    def __init__(self):
        self.clf = joblib.load(RF_PATH)
        ckpt = torch.load(LSTM_PATH, map_location="cpu", weights_only=False)
        import sys
        sys.path.insert(0, HERE)
        from train_lstm import LSTMClassifier
        self.net = LSTMClassifier(
            input_dim=ckpt["input_dim"], hidden=ckpt["hidden"],
            num_classes=ckpt.get("num_classes", 6),
            num_layers=ckpt.get("num_layers", 1))
        self.net.load_state_dict(ckpt["state_dict"])
        self.net.eval()

    def probs(self, X):
        p_rf = self.clf.predict_proba(X.reshape(len(X), -1))
        with torch.no_grad():
            p_lstm = torch.softmax(
                self.net(torch.from_numpy(X.astype(np.float32))), dim=1).numpy()
        return {"RF": p_rf, "LSTM": p_lstm, "RF+LSTM": (p_rf + p_lstm) / 2.0}


def metrics(y_true, prob, n_cls=6):
    pred = prob.argmax(1)
    labels = list(range(n_cls))
    rec = []
    for c in labels:
        m = y_true == c
        rec.append(float((pred[m] == c).mean()) if m.any() else None)
    return {
        "accuracy": float((pred == y_true).mean()),
        "macro_f1": float(f1_score(y_true, pred, labels=labels,
                                   average="macro", zero_division=0)),
        "per_class_recall": rec,
    }


def eval_condition(models, y_te, fn):
    """fn(models) -> 退化后的 X；对每个模型算指标。"""
    out = {}
    for name, p in models.probs(fn(models)).items():
        out[name] = metrics(y_te, p)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "..", "results",
                                                  "meeting_pack_20261216"))
    args = ap.parse_args()
    out_dir = os.path.abspath(args.out)
    data_dir = os.path.join(out_dir, "data")
    fig_dir = os.path.join(out_dir, "figures")
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)

    d = np.load(DATA, allow_pickle=True)
    X = d["X"].astype(np.float32)
    y = d["y"].astype(np.int64)
    classes = [str(c) for c in d["classes"]]
    n_cls = len(classes)
    # 与 train.py / train_lstm.py 完全一致的切分
    present = int((np.bincount(y, minlength=n_cls) > 0).sum())
    n_test = min(max(present, int(len(y) * TEST_SIZE)), len(y) - present)
    tr, te = train_test_split(np.arange(len(y)), test_size=n_test,
                              random_state=SEED, stratify=y)
    X_te, y_te = X[te], y[te]
    print(f"[数据] {len(y)} clips; test={len(te)}; 每类 test 数="
          f"{np.bincount(y_te, minlength=n_cls).tolist()}")

    M = Models()
    res = {
        "meta": {
            "data": "activity_demo/data/sequences/activity_data.npz",
            "n_clips": int(len(y)), "n_train": int(len(tr)), "n_test": int(len(te)),
            "split": "stratified random, seed=42, test_size=0.25 (same as train.py/train_lstm.py)",
            "classes": classes,
            "test_per_class": {classes[i]: int((y_te == i).sum()) for i in range(n_cls)},
            "models": ["RF", "LSTM", "RF+LSTM (probability average)"],
            "feature_units": "all features are body-scale normalised (shoulder-width units)",
            "gap_frames": GAP_FRAMES,
            "gap_seconds_note": "clips ~30 fps -> 15 fps; cropped action segment median 38 frames "
                                "(~2.5 s; p10/p90 = 22/44) resampled to 24 frames -> 1 frame ~ 0.106 s; "
                                "2/5/10 frames ~ 0.21/0.53/1.06 s",
            "n_gap_positions": N_POS, "sigmas": SIGMAS,
            "outlier_rates": OUTLIER_RATES, "n_seeds": N_SEEDS,
        },
        "clean": eval_condition(M, y_te, lambda m: X_te),
        "dropout": {},
        "noise": {},
        "outlier": {},
    }
    for name in ["RF", "LSTM", "RF+LSTM"]:
        c = res["clean"][name]
        print(f"[clean] {name:8s} acc={c['accuracy']:.3f} macroF1={c['macro_f1']:.3f}")

    # ---- 1) structured joint dropout ----
    rows = []          # 长表
    for gi, g in enumerate(GROUPS):
        res["dropout"][g] = {}
        for L in GAP_FRAMES:
            starts = np.random.RandomState(SEED + 100 * L + gi).randint(
                0, SEQ_LEN - L + 1, size=N_POS) if L <= SEQ_LEN else [0]
            per_pos = []
            for s in starts:
                r = eval_condition(M, y_te,
                                   lambda m: corrupt_dropout(X_te, GROUPS[g], L, int(s)))
                per_pos.append(r)
            res["dropout"][g][str(L)] = per_pos
            # 长表行（先对 N_POS 个起点平均）
            for mname in ["RF", "LSTM", "RF+LSTM"]:
                avg_f1 = float(np.mean([p[mname]["macro_f1"] for p in per_pos]))
                avg_acc = float(np.mean([p[mname]["accuracy"] for p in per_pos]))
                rc = np.mean([p[mname]["per_class_recall"] for p in per_pos], axis=0)
                rows.append({
                    "family": "dropout", "condition": f"{L}f", "group": g,
                    "model": mname, "accuracy": round(avg_acc, 4),
                    "macro_f1": round(avg_f1, 4),
                    **{f"recall_{classes[i]}": round(float(rc[i]), 4) for i in range(n_cls)},
                })

    def agg_dropout(model):
        """对部位和起点取平均，返回 {L: (mean, std, min)}（std/min 跨部位均值）。"""
        out = {}
        for L in GAP_FRAMES:
            vals = [np.mean([p[model]["macro_f1"] for p in res["dropout"][g][str(L)]])
                    for g in GROUPS]
            out[L] = (float(np.mean(vals)), float(np.std(vals, ddof=1)), float(np.min(vals)))
        return out

    for name in ["RF", "LSTM", "RF+LSTM"]:
        a = agg_dropout(name)
        print(f"[dropout] {name:8s} " + "  ".join(
            f"L={L}:{a[L][0]:.3f}({a[L][1]:.2f})" for L in GAP_FRAMES))

    # ---- 2) coordinate noise ----
    for sigma in SIGMAS:
        runs = []
        for s in range(N_SEEDS):
            rng = np.random.RandomState(SEED + int(sigma * 1000) + s)
            runs.append(eval_condition(M, y_te, lambda m: corrupt_noise(X_te, sigma, rng)))
        res["noise"][str(sigma)] = runs
        for mname in ["RF", "LSTM", "RF+LSTM"]:
            f1s = [r[mname]["macro_f1"] for r in runs]
            accs = [r[mname]["accuracy"] for r in runs]
            rc = np.mean([r[mname]["per_class_recall"] for r in runs], axis=0)
            rows.append({
                "family": "noise", "condition": f"sigma={sigma}", "group": "all_joints",
                "model": mname, "accuracy": round(float(np.mean(accs)), 4),
                "macro_f1": round(float(np.mean(f1s)), 4),
                **{f"recall_{classes[i]}": round(float(rc[i]), 4) for i in range(n_cls)},
            })
    for name in ["RF", "LSTM", "RF+LSTM"]:
        print(f"[noise]   {name:8s} " + "  ".join(
            f"s={s}:{np.mean([r[name]['macro_f1'] for r in res['noise'][str(s)]]):.3f}"
            for s in SIGMAS))

    # ---- 3) occasional gross outliers ----
    for p in OUTLIER_RATES:
        runs = []
        for s in range(N_SEEDS):
            rng = np.random.RandomState(SEED + 7 * s + int(p * 100))
            runs.append(eval_condition(
                M, y_te, lambda m: corrupt_outlier(X_te, p, rng)))
        res["outlier"][str(p)] = runs
        for mname in ["RF", "LSTM", "RF+LSTM"]:
            f1s = [r[mname]["macro_f1"] for r in runs]
            accs = [r[mname]["accuracy"] for r in runs]
            rc = np.mean([r[mname]["per_class_recall"] for r in runs], axis=0)
            rows.append({
                "family": "outlier", "condition": f"p={p}", "group": "random_joint",
                "model": mname, "accuracy": round(float(np.mean(accs)), 4),
                "macro_f1": round(float(np.mean(f1s)), 4),
                **{f"recall_{classes[i]}": round(float(rc[i]), 4) for i in range(n_cls)},
            })
    for name in ["RF", "LSTM", "RF+LSTM"]:
        print(f"[outlier] {name:8s} " + "  ".join(
            f"p={p}:{np.mean([r[name]['macro_f1'] for r in res['outlier'][str(p)]]):.3f}"
            for p in OUTLIER_RATES))

    with open(os.path.join(data_dir, "corruption_eval.json"), "w") as f:
        json.dump(res, f, indent=1)
    fields = ["family", "condition", "group", "model", "accuracy", "macro_f1"] + \
             [f"recall_{c}" for c in classes]
    with open(os.path.join(data_dir, "corruption_eval_table.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    # ---- 图 ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 9,
                         "axes.labelsize": 8.5, "legend.fontsize": 7.5,
                         "pdf.fonttype": 42, "ps.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False})
    COL = {"RF": "#0072B2", "LSTM": "#D55E00", "RF+LSTM": "#009E73"}
    MK = {"RF": "o", "LSTM": "s", "RF+LSTM": "^"}

    fig, axes = plt.subplots(1, 3, figsize=(10.2, 2.75), sharey=True)
    y0 = 0.45

    # (a) dropout
    ax = axes[0]
    for name in ["RF", "LSTM", "RF+LSTM"]:
        a = agg_dropout(name)
        xs = [0] + GAP_FRAMES
        ys = [res["clean"][name]["macro_f1"]] + [a[L][0] for L in GAP_FRAMES]
        es = [0.0] + [a[L][1] for L in GAP_FRAMES]
        ax.errorbar(xs, ys, yerr=es, color=COL[name], marker=MK[name], markersize=4.5,
                    lw=1.5, capsize=2, label=name)
    ax.set_title("(a) Contiguous joint dropout")
    ax.set_xlabel("gap length (resampled frames; 2/5/10 $\\approx$ 0.2/0.5/1.0 s)")
    ax.set_ylabel("macro-F1 (6 classes, 75 test clips)")
    ax.set_xticks([0] + GAP_FRAMES)
    ax.set_xticklabels(["clean\n(0)", "2", "5", "10"])
    ax.set_ylim(y0, 1.02)
    ax.grid(axis="y", ls=":", lw=0.5, alpha=0.7)
    ax.axhline(1.0, color="grey", lw=0.6, ls="--")

    # (b) Gaussian noise（x 用等距类别位置，避免 "clean" 和 0.02 挤在一起）
    ax = axes[1]
    pos_b = list(range(len(SIGMAS) + 1))
    for name in ["RF", "LSTM", "RF+LSTM"]:
        ys = [res["clean"][name]["macro_f1"]] + \
             [np.mean([r[name]["macro_f1"] for r in res["noise"][str(s)]]) for s in SIGMAS]
        es = [0.0] + \
             [np.std([r[name]["macro_f1"] for r in res["noise"][str(s)]], ddof=1)
              for s in SIGMAS]
        ax.errorbar(pos_b, ys, yerr=es, color=COL[name], marker=MK[name], markersize=4.5,
                    lw=1.5, capsize=2, label=name)
    ax.set_title("(b) Coordinate noise (all 17 joints)")
    ax.set_xlabel("$\\sigma$ (shoulder-width units)")
    ax.set_xticks(pos_b)
    ax.set_xticklabels(["clean"] + [f"{s:.2f}" for s in SIGMAS], fontsize=7.2)
    ax.set_ylim(y0, 1.02)
    ax.grid(axis="y", ls=":", lw=0.5, alpha=0.7)

    # (c) occasional gross outliers
    ax = axes[2]
    pos_c = list(range(len(OUTLIER_RATES) + 1))
    for name in ["RF", "LSTM", "RF+LSTM"]:
        ys = [res["clean"][name]["macro_f1"]] + \
             [np.mean([r[name]["macro_f1"] for r in res["outlier"][str(p)]])
              for p in OUTLIER_RATES]
        es = [0.0] + \
             [np.std([r[name]["macro_f1"] for r in res["outlier"][str(p)]], ddof=1)
              for p in OUTLIER_RATES]
        ax.errorbar(pos_c, ys, yerr=es, color=COL[name], marker=MK[name], markersize=4.5,
                    lw=1.5, capsize=2, label=name)
    ax.set_title("(c) Occasional gross joint errors")
    ax.set_xlabel("per-joint-frame error prob. (displ. 0.5$-$1.5 sw)")
    ax.set_xticks(pos_c)
    ax.set_xticklabels(["clean"] + [f"{p:.2f}" for p in OUTLIER_RATES], fontsize=7.2)
    ax.set_ylim(y0, 1.02)
    ax.grid(axis="y", ls=":", lw=0.5, alpha=0.7)

    axes[2].legend(loc="lower left", frameon=False)
    fig.tight_layout(w_pad=1.2)
    fig.savefig(os.path.join(fig_dir, "fig4_clean_vs_corrupted_macro_f1.pdf"),
                bbox_inches="tight")
    fig.savefig(os.path.join(fig_dir, "fig4_clean_vs_corrupted_macro_f1.png"),
                dpi=200, bbox_inches="tight")
    print(f"[保存] {data_dir}/corruption_eval.json, corruption_eval_table.csv")
    print(f"[保存] {fig_dir}/fig4_clean_vs_corrupted_macro_f1.pdf/.png")


if __name__ == "__main__":
    main()
