# -*- coding: utf-8 -*-
"""
train_A2_3.py —— A2.3：显式可见性 mask 的时序模型训练（TCN / Transformer / LSTM+mask）

协议与 A2.2 对齐（仅架构不同）：
  - 同一 split（seed 42, 225/75）、同一 36 维特征、同一原有增强块
    （复用 train_missing_aware.base_aug_lstm，随机数调用顺序一致）
  - 同一每 epoch 管线：temporal_jitter(75% 副本) + 若 missing 则以
    p_miss=0.75 叠加一次随机缺失（missing_aug.augment_missing_batch）
  - 同一早停口径：score = 0.5*val_clean + 0.5*mean(6 个固定缺失验证视角)，
    patience=120，每 10 epoch 评估一次，最多 600 epoch
  - 同一类别权重（按 y_tr 频次反比）与优化器（Adam lr 1e-3）
  - 同一 seed 语义：torch/np/rng 用 --seed，缺失增强 rng 用 seed+777

模型见 temporal_models.py。测试折 75 条不参与训练；冻结模型在
activity_demo/models/ 不在本脚本触碰范围。

用法：
  .venv/bin/python activity_demo/train_A2_3.py --arch tcn --seed 42
  .venv/bin/python activity_demo/train_A2_3.py --arch transformer --seed 43
  .venv/bin/python activity_demo/train_A2_3.py --arch lstm_mask --seed 42
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

from missing_aug import augment_missing_batch, val_missing_views  # noqa: E402
from temporal_models import (ARCHS, FEAT_DIM, build_model,  # noqa: E402
                             count_params, probs_np, save_checkpoint)
from train_lstm import temporal_jitter  # noqa: E402
from train_missing_aware import (DATA, DEFAULT_OUT as A22_MODELS,  # noqa: E402
                                 EPOCHS, LR, PATIENCE, SEED, TEST_SIZE,
                                 base_aug_lstm, load_split)

DEFAULT_OUT = os.path.join(ROOT, "results", "fyp_A2_20261217", "a2_3", "models")
HIDDEN = 64
DROPOUT = 0.3
P_MISS = 0.75


def train_one(arch, X, y, classes, tr, te, out_dir, missing, p_miss, seed, tag,
              epochs=EPOCHS, hidden=HIDDEN, lr=LR, dropout=DROPOUT,
              device="cpu"):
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
        val_views = [(name, torch.from_numpy(Xv))
                     for name, Xv in val_missing_views(X_va.numpy())]

    num_layers = {"lstm_mask": 2, "tcn": 4, "transformer": 2}[arch]
    # 各架构层数固定（不是可调超参 sweep 的变量）
    dev = torch.device(device)
    model = build_model(arch, input_dim=FEAT_DIM, hidden=hidden,
                        num_classes=n_cls, num_layers=None, dropout=dropout)
    model.to(dev)
    n_params = count_params(model)
    print(f"[{arch}] train samples: base aug {n_base} "
          f"(fit={len(y_fit)}, val={len(y_va)}) params={n_params} "
          f"missing={missing} p_miss={p_miss} seed={seed} tag={tag} dev={device}")

    counts = np.bincount(y_tr, minlength=n_cls).astype(np.float64)
    w = np.zeros(n_cls, dtype=np.float32)
    nz = counts > 0
    w[nz] = len(y_tr) / (nz.sum() * counts[nz])
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(w).to(dev))
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    X_fit_d, y_fit_d = X_fit.to(dev), y_fit.to(dev)
    X_va_d, y_va_d = X_va.to(dev), y_va.to(dev)
    if val_views is not None:
        val_views = [(name, Xv.to(dev)) for name, Xv in val_views]

    rng = np.random.default_rng(seed)
    rng_miss = np.random.RandomState(seed + 777)
    best_score, best_state, no_improve = -1.0, None, 0
    best_clean = None
    t0 = time.time()
    model.train()
    for ep in range(1, epochs + 1):
        jit = temporal_jitter(X_fit_np, y_fit_np, classes, rng)
        if missing:
            jit = augment_missing_batch(jit, rng_miss, p_apply=p_miss)
        jit_t = torch.from_numpy(jit).to(dev)
        opt.zero_grad()
        xin = torch.cat([X_fit_d, jit_t])
        yin = torch.cat([y_fit_d, y_fit_d])
        loss = criterion(model(xin), yin)
        loss.backward()
        opt.step()

        if ep == 1 or ep % 10 == 0:
            model.eval()
            with torch.no_grad():
                va_acc = (model(X_va_d).argmax(1) == y_va_d).float().mean().item()
                if missing:
                    per = [(model(Xv).argmax(1) == y_va_d).float().mean().item()
                           for _, Xv in val_views]
                    va_miss = float(np.mean(per))
                    score = 0.5 * va_acc + 0.5 * va_miss
                else:
                    va_miss, score = None, va_acc
                tr_acc = (model(xin).argmax(1) == yin).float().mean().item()
            model.train()
            if score > best_score + 1e-4:
                best_score, no_improve = score, 0
                best_clean = va_acc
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
                print(f"  [early stop] epoch {ep}: no improvement for {PATIENCE}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        va_final_clean = (model(X_va_d).argmax(1) == y_va_d).float().mean().item()
        va_final_miss = (float(np.mean([
            (model(Xv).argmax(1) == y_va_d).float().mean().item()
            for _, Xv in val_views])) if missing else None)
    train_sec = time.time() - t0
    model.cpu()
    print(f"[{arch}] done {train_sec:.1f}s  val_clean={va_final_clean:.3f}"
          + (f"  val_miss={va_final_miss:.3f}" if missing else ""))

    config = {
        "arch": arch, "hidden": hidden, "dropout": dropout, "lr": lr,
        "num_layers": num_layers, "input_dim": FEAT_DIM,
        "mask_dim": 17, "seed": seed, "missing_aug": bool(missing),
        "p_miss": float(p_miss) if missing else 0.0,
    }
    path = os.path.join(out_dir, f"{arch}_{tag}.pt")
    save_checkpoint(path, arch, model, classes, config)

    # 快速在 test 上看一眼 clean（完整评测在 eval_A2_3.py）
    p_te = probs_np(model, X[te])
    clean_acc = float((p_te.argmax(1) == y[te]).mean())
    print(f"[{arch}] test clean acc = {clean_acc:.3f}")

    return path, {
        "path": os.path.relpath(path, ROOT),
        "arch": arch, "n_params": n_params,
        "n_aug_base": int(n_base),
        "p_miss": float(p_miss) if missing else 0.0,
        "val_clean_acc": round(float(va_final_clean), 4),
        "val_miss_acc": None if va_final_miss is None
                        else round(float(va_final_miss), 4),
        "val_score": round(float(best_score), 4),
        "test_clean_acc": round(clean_acc, 4),
        "train_seconds": round(float(train_sec), 1),
        "config": config,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="all",
                    choices=list(ARCHS) + ["all"])
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--tag", default=None,
                    help="默认 seed42→missing，其他 seed→missing_seed<seed>")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--p-miss", type=float, default=P_MISS)
    ap.add_argument("--no-missing-aug", action="store_true")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "mps"],
                    help="auto: mps if available else cpu（自检：MPS TCN 0.06s/epoch vs CPU 2.7s）")
    args = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)

    if args.threads > 0:
        torch.set_num_threads(args.threads)
    device = args.device
    if device == "auto":
        device = "mps" if torch.backends.mps.is_available() else "cpu"
    missing = not args.no_missing_aug
    tag = args.tag or ("missing" if args.seed == SEED
                       else f"missing_seed{args.seed}")
    if not missing:
        tag = "control" if args.seed == SEED else f"control_seed{args.seed}"
    out_dir = os.path.abspath(args.out)
    os.makedirs(out_dir, exist_ok=True)

    X, y, classes, tr, te = load_split()
    print(f"[data] {len(y)} clips; train={len(tr)} test={len(te)}; "
          f"seed={args.seed} tag={tag} missing={missing} device={device}")

    archs = list(ARCHS) if args.arch == "all" else [args.arch]
    t_all = time.time()
    for arch in archs:
        path, meta = train_one(arch, X, y, classes, tr, te, out_dir, missing,
                               args.p_miss, args.seed, tag,
                               epochs=args.epochs, device=device)
        meta["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        meta_path = os.path.join(out_dir, f"meta_{arch}_{tag}.json")
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2)
        print(f"[save] {path}\n[save] {meta_path}")
    print(f"[total] {time.time() - t_all:.1f}s")


if __name__ == "__main__":
    main()
