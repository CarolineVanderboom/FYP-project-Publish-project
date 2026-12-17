# -*- coding: utf-8 -*-
"""
train_missing_aware.py —— A2.2：缺失增广重训 RF + LSTM（不覆盖冻结模型）

== 做什么 ==
在 225 条训练折上，沿用 train.py / train_lstm.py 的原有增强与超参，
只**新增**时序关键点缺失增强（missing_aug.py，四种缺失家族），重新训练
RF 与 LSTM，保存到独立目录。75 条测试折完全不参与训练。

对比口径（A2.1 已冻结）：
  - 与基线完全相同：split（seed 42, 225/75）、特征（36 维）、原增强块顺序与随机数、
    模型结构/超参（RF 300 树 balanced；LSTM hidden 64 × 2 层，lr 1e-3，
    dropout 0.3，600 epoch，patience 120）。
  - 唯一差异（= 本工作包的方法）：
      RF   ：额外 K 份逐样本随机缺失副本（默认 K=6），接在原增强之后；
      LSTM ：每个 epoch 的 temporal_jitter 之后，对 75% 的样本叠加一次
             随机缺失（每 epoch 重新抽，p_miss=0.75）；早停用
             "clean 验证 acc 与固定缺失视角验证 acc 的均值"（0.5/0.5）。
  - `--no-missing-aug` 为对照复现模式：关掉以上两处新增，应复现训练报告
    的基线（用于确认代码路径等价、排查实现 bug）。

== 输出（默认 results/fyp_A2_20261217/a2_2/models/）==
  rf_<tag>.joblib / lstm_<tag>.pt / meta_<tag>.json
  （tag 默认 "missing"；对照模式为 "control"）

== 运行 ==
.venv/bin/python activity_demo/train_missing_aware.py
.venv/bin/python activity_demo/train_missing_aware.py --no-missing-aug --out /tmp/a2_control
"""
import argparse
import json
import os
import sys
import time

import joblib
import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

from actions import (OVERHEAD_ACTIONS, clip_overhead, hold_legs,  # noqa: E402
                     mask_legs, mask_ankles, mask_lower, crop_stretch,
                     swap_legs, CROP_STRETCH_RANGE, NO_HIP_ACTIONS,
                     mask_head, mirror_lr, proportion_jitter,
                     arms_arc, y_scale_jitter)
from missing_aug import augment_missing_batch, val_missing_views  # noqa: E402
from train_lstm import LSTMClassifier, temporal_jitter  # noqa: E402

DATA = os.path.join(HERE, "data", "sequences", "activity_data.npz")
DEFAULT_OUT = os.path.join(ROOT, "results", "fyp_A2_20261217", "a2_2", "models")

SEED = 42
TEST_SIZE = 0.25
HIDDEN = 64
LAYERS = 2
LR = 1e-3
DROPOUT = 0.3
EPOCHS = 600
PATIENCE = 120


def load_split():
    d = np.load(DATA, allow_pickle=True)
    X = d["X"].astype(np.float32)
    y = d["y"].astype(np.int64)
    classes = [str(c) for c in d["classes"]]
    n_cls = len(classes)
    present = int((np.bincount(y, minlength=n_cls) > 0).sum())
    n_test = min(max(present, int(len(y) * TEST_SIZE)), len(y) - present)
    tr, te = train_test_split(np.arange(len(y)), test_size=n_test,
                              random_state=SEED, stratify=y)
    return X, y, classes, tr, te


def base_aug_rf(X, y, classes, tr):
    """与 train.py 完全一致的原有增强块（顺序 / 随机数调用顺序逐行照搬）。"""
    X_flat = X.reshape(len(X), -1)
    rng = np.random.RandomState(SEED)
    X_tr = X[tr]
    n_tr = len(tr)
    s_all = rng.uniform(*CROP_STRETCH_RANGE, size=n_tr)
    blocks = [
        hold_legs(X_tr),
        mask_legs(X_tr),
        crop_stretch(hold_legs(X_tr), s_all[:, None, None]),
        crop_stretch(mask_legs(X_tr), s_all[:, None, None]),
        mask_ankles(X_tr),
        swap_legs(X_tr, rng),
        mask_head(X_tr),
        mask_head(mask_lower(X_tr)),
        mirror_lr(X_tr),
        proportion_jitter(X_tr, rng),
        y_scale_jitter(X_tr, rng),
    ]
    X_parts, y_parts = [X_flat[tr]], [y[tr]]
    for blk in blocks:
        X_parts.append(blk.reshape(n_tr, -1))
        y_parts.append(y[tr])
    X_aug, y_aug = np.concatenate(X_parts, 0), np.concatenate(y_parts, 0)

    hip_rows = [i for i in tr if classes[y[i]] in NO_HIP_ACTIONS]
    if hip_rows:
        X_aug = np.concatenate(
            [X_aug, mask_lower(X[hip_rows]).reshape(len(hip_rows), -1)], axis=0)
        y_aug = np.concatenate([y_aug, y[hip_rows]], axis=0)

    clip_rows = [i for i in tr if classes[y[i]] in OVERHEAD_ACTIONS]
    Xc, yc = [], []
    for i in clip_rows:
        for _ in range(2):
            c = rng.uniform(-2.2, -1.0)
            ls = rng.uniform(1.0, 1.25)
            Xc.append(clip_overhead(X[i], c, leg_scale=ls).reshape(-1))
            yc.append(y[i])
    if Xc:
        X_aug = np.concatenate([X_aug, np.array(Xc, dtype=np.float32)], axis=0)
        y_aug = np.concatenate([y_aug, np.array(yc)], axis=0)

    arc_rows = [i for i in tr if classes[y[i]] == "arms_raised"]
    if arc_rows:
        Xa = arms_arc(X[arc_rows], rng)
        X_aug = np.concatenate([X_aug, Xa.reshape(len(arc_rows), -1)], axis=0)
        y_aug = np.concatenate([y_aug, y[arc_rows]], axis=0)
    return X_aug, y_aug


def base_aug_lstm(X, y, classes, tr):
    """与 train_lstm.py 完全一致的原有增强块（含各自独立的 rng 调用顺序）。"""
    rng_fill = np.random.RandomState(SEED)
    X_tr_seq = X[tr].astype(np.float32)
    n_tr = len(tr)
    s_all = rng_fill.uniform(*CROP_STRETCH_RANGE, size=n_tr).astype(np.float32)
    blocks = [
        hold_legs(X_tr_seq),
        mask_legs(X_tr_seq),
        crop_stretch(hold_legs(X_tr_seq), s_all[:, None, None]),
        crop_stretch(mask_legs(X_tr_seq), s_all[:, None, None]),
        mask_ankles(X_tr_seq),
        swap_legs(X_tr_seq, rng_fill).astype(np.float32),
        mask_head(X_tr_seq),
        mask_head(mask_lower(X_tr_seq)),
        mirror_lr(X_tr_seq),
        proportion_jitter(X_tr_seq, rng_fill),
        y_scale_jitter(X_tr_seq, rng_fill),
    ]
    X_tr = torch.from_numpy(X[tr])
    y_tr = torch.from_numpy(y[tr])
    for blk in blocks:
        X_tr = torch.cat([X_tr, torch.from_numpy(blk.astype(np.float32))])
        y_tr = torch.cat([y_tr, torch.from_numpy(y[tr])])

    hip_rows = [i for i in tr if classes[y[i]] in NO_HIP_ACTIONS]
    if hip_rows:
        X_tr = torch.cat([X_tr, torch.from_numpy(
            mask_lower(X[hip_rows]).astype(np.float32))])
        y_tr = torch.cat([y_tr, torch.from_numpy(y[hip_rows])])

    rng_aug = np.random.RandomState(SEED)
    clip_rows = [i for i in tr if classes[y[i]] in OVERHEAD_ACTIONS]
    Xc, yc = [], []
    for i in clip_rows:
        for _ in range(2):
            c = rng_aug.uniform(-2.2, -1.0)
            ls = rng_aug.uniform(1.0, 1.25)
            Xc.append(clip_overhead(X[i], c, leg_scale=ls).astype(np.float32))
            yc.append(y[i])
    if Xc:
        X_tr = torch.cat([X_tr, torch.from_numpy(np.stack(Xc))])
        y_tr = torch.cat([y_tr, torch.from_numpy(np.array(yc))])

    arc_rows = [i for i in tr if classes[y[i]] == "arms_raised"]
    if arc_rows:
        Xa = arms_arc(X[arc_rows].astype(np.float32), rng_fill).astype(np.float32)
        X_tr = torch.cat([X_tr, torch.from_numpy(Xa)])
        y_tr = torch.cat([y_tr, torch.from_numpy(y[arc_rows])])
    return X_tr, y_tr


def train_rf(X, y, classes, tr, out_dir, missing, n_copies, seed, tag):
    X_aug, y_aug = base_aug_rf(X, y, classes, tr)
    n_base = len(y_aug)
    if missing:
        rng_m = np.random.RandomState(seed + 1000)
        X_missing_parts, y_missing_parts = [], []
        for _ in range(n_copies):
            Xm = augment_missing_batch(X[tr], rng_m, p_apply=1.0)
            X_missing_parts.append(Xm.reshape(len(tr), -1))
            y_missing_parts.append(y[tr])
        X_aug = np.concatenate([X_aug] + X_missing_parts, axis=0)
        y_aug = np.concatenate([y_aug] + y_missing_parts, axis=0)
    print(f"[RF] 训练样本: 原有增强 {n_base} + 缺失副本 {len(y_aug) - n_base} = {len(y_aug)}")
    t0 = time.time()
    clf = RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                 random_state=seed, n_jobs=-1)
    clf.fit(X_aug, y_aug)
    print(f"[RF] 训练完成 {time.time() - t0:.1f}s")
    path = os.path.join(out_dir, f"rf_{tag}.joblib")
    joblib.dump(clf, path)
    return path, {"n_aug_base": int(n_base),
                  "n_aug_missing": int(len(y_aug) - n_base),
                  "n_aug_total": int(len(y_aug)),
                  "train_seconds": round(time.time() - t0, 1)}


def train_lstm(X, y, classes, tr, out_dir, missing, p_miss, seed, tag,
               epochs=EPOCHS):
    torch.manual_seed(seed)
    np.random.seed(seed)
    n_cls = len(classes)
    X_tr, y_tr = base_aug_lstm(X, y, classes, tr)
    n_base = len(y_tr)
    tr2, va = train_test_split(np.arange(len(y_tr)), test_size=0.2,
                               random_state=SEED, stratify=y_tr.numpy())
    X_fit, y_fit = X_tr[tr2], y_tr[tr2]
    X_va, y_va = X_tr[va], y_tr[va]
    X_fit_np, y_fit_np = X_fit.numpy(), y_fit.numpy()

    val_views = None
    if missing:
        X_va_np = X_va.numpy()
        val_views = [(name, torch.from_numpy(Xv))
                     for name, Xv in val_missing_views(X_va_np)]

    print(f"[LSTM] 训练样本: 原有增强 {n_base} (fit={len(y_fit)}, val={len(y_va)})"
          f"，每 epoch 叠加缺失 p_miss={p_miss}")

    model = LSTMClassifier(input_dim=X.shape[2], hidden=HIDDEN,
                           num_classes=n_cls, num_layers=LAYERS,
                           dropout=DROPOUT)
    counts = np.bincount(y_tr, minlength=n_cls).astype(np.float64)
    w = np.zeros(n_cls, dtype=np.float32)
    nz = counts > 0
    w[nz] = len(y_tr) / (nz.sum() * counts[nz])
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(w))
    opt = torch.optim.Adam(model.parameters(), lr=LR)

    rng = np.random.default_rng(seed)
    rng_miss = np.random.RandomState(seed + 777)
    best_score, best_state, no_improve = -1.0, None, 0
    t0 = time.time()
    model.train()
    for ep in range(1, epochs + 1):
        jit = temporal_jitter(X_fit_np, y_fit_np, classes, rng)
        if missing:
            jit = augment_missing_batch(jit, rng_miss, p_apply=p_miss)
        jit_t = torch.from_numpy(jit)
        opt.zero_grad()
        loss = criterion(model(torch.cat([X_fit, jit_t])),
                         torch.cat([y_fit, y_fit]))
        loss.backward()
        opt.step()

        if ep == 1 or ep % 10 == 0:
            model.eval()
            with torch.no_grad():
                va_acc = (model(X_va).argmax(1) == y_va).float().mean().item()
                if missing:
                    per = [(model(Xv).argmax(1) == y_va).float().mean().item()
                           for _, Xv in val_views]
                    va_miss = float(np.mean(per))
                    score = 0.5 * va_acc + 0.5 * va_miss
                else:
                    va_miss, score = None, va_acc
                tr_acc = (model(torch.cat([X_fit, jit_t])).argmax(1)
                          == torch.cat([y_fit, y_fit])).float().mean().item()
            model.train()
            if score > best_score + 1e-4:
                best_score, no_improve = score, 0
                best_state = {k: v.detach().clone()
                              for k, v in model.state_dict().items()}
            else:
                no_improve += 10
            if ep == 1 or ep % 50 == 0:
                msg = (f"  epoch {ep:3d}  loss={loss.item():.4f}  "
                       f"train_acc={tr_acc:.3f}  val_acc={va_acc:.3f}")
                if missing:
                    msg += f"  val_miss={va_miss:.3f}  score={score:.3f}"
                print(msg + f"  (best={best_score:.3f})")
            if no_improve >= PATIENCE:
                print(f"  [早停] epoch {ep}：{PATIENCE} 轮验证集无提升")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        va_final_clean = (model(X_va).argmax(1) == y_va).float().mean().item()
        va_final_miss = (float(np.mean([(model(Xv).argmax(1) == y_va).float().mean().item()
                                       for _, Xv in val_views]))
                         if missing else None)
    print(f"[LSTM] 训练完成 {time.time() - t0:.1f}s  val_clean={va_final_clean:.3f}"
          + (f"  val_miss={va_final_miss:.3f}" if missing else ""))

    path = os.path.join(out_dir, f"lstm_{tag}.pt")
    torch.save({"state_dict": model.state_dict(),
                "input_dim": int(X.shape[2]),
                "hidden": HIDDEN,
                "num_layers": LAYERS,
                "num_classes": n_cls,
                "classes": classes,
                "seq_len": int(X.shape[1])}, path)
    return path, {
        "n_aug_base": int(n_base),
        "p_miss": float(p_miss),
        "val_clean_acc": round(float(va_final_clean), 4),
        "val_miss_acc": None if va_final_miss is None else round(float(va_final_miss), 4),
        "val_score": round(float(best_score), 4),
        "train_seconds": round(time.time() - t0, 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--no-missing-aug", action="store_true",
                    help="对照复现模式：关闭新增缺失增强（应复现基线）")
    ap.add_argument("--n-missing-copies", type=int, default=6,
                    help="RF 每条训练 clip 的额外缺失副本数（默认 6；sweep 4/6/8/10/14 中 6 的 S1/S3/S1b 最均衡）")
    ap.add_argument("--p-miss", type=float, default=0.75,
                    help="LSTM 每 epoch 每个样本叠加缺失的概率（默认 0.75）")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--skip-rf", action="store_true")
    ap.add_argument("--skip-lstm", action="store_true")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    args = ap.parse_args()

    missing = not args.no_missing_aug
    tag = args.tag or ("missing" if missing else "control")
    out_dir = os.path.abspath(args.out)
    os.makedirs(out_dir, exist_ok=True)

    X, y, classes, tr, te = load_split()
    print(f"[数据] {len(y)} clips; train={len(tr)} test={len(te)}; "
          f"missing_aug={missing} tag={tag} seed={args.seed}")

    meta = {
        "tag": tag,
        "missing_aug": bool(missing),
        "seed": int(args.seed),
        "data": os.path.relpath(DATA, ROOT),
        "n_train": int(len(tr)),
        "n_test": int(len(te)),
        "classes": classes,
        "rf": None,
        "lstm": None,
        "config": {
            "n_missing_copies_rf": int(args.n_missing_copies) if missing else 0,
            "p_miss_lstm": float(args.p_miss) if missing else 0.0,
            "ref_epochs": int(args.epochs),
            "ref_hidden": HIDDEN, "ref_layers": LAYERS, "ref_lr": LR,
            "ref_dropout": DROPOUT, "ref_seed_split": SEED,
            "val_selection": ("0.5*clean + 0.5*mean(6 fixed missing views)"
                              if missing else "clean only (baseline protocol)"),
        },
    }

    t_all = time.time()
    if not args.skip_rf:
        p, m = train_rf(X, y, classes, tr, out_dir, missing,
                        args.n_missing_copies, args.seed, tag)
        meta["rf"] = {"path": os.path.relpath(p, ROOT), **m}
    if not args.skip_lstm:
        p, m = train_lstm(X, y, classes, tr, out_dir, missing, args.p_miss,
                          args.seed, tag, epochs=args.epochs)
        meta["lstm"] = {"path": os.path.relpath(p, ROOT), **m}
    meta["total_seconds"] = round(time.time() - t_all, 1)

    meta_path = os.path.join(out_dir, f"meta_{tag}.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[保存] meta → {meta_path}")

    # 快速在 test 上看一眼 clean（完整评测在 eval_A2_2.py）
    X_te, y_te = X[te], y[te]
    if not args.skip_rf:
        clf = joblib.load(meta["rf"]["path"])
        pred = clf.predict(X_te.reshape(len(X_te), -1))
        print(f"[test clean] RF acc = {(pred == y_te).mean():.3f}")
    if not args.skip_lstm:
        ckpt = torch.load(meta["lstm"]["path"], map_location="cpu", weights_only=False)
        net = LSTMClassifier(input_dim=ckpt["input_dim"], hidden=ckpt["hidden"],
                             num_classes=ckpt["num_classes"],
                             num_layers=ckpt["num_layers"])
        net.load_state_dict(ckpt["state_dict"])
        net.eval()
        with torch.no_grad():
            pred = net(torch.from_numpy(X_te)).argmax(1).numpy()
        print(f"[test clean] LSTM acc = {(pred == y_te).mean():.3f}")


if __name__ == "__main__":
    main()
