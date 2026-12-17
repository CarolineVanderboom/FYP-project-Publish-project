# -*- coding: utf-8 -*-
"""
eval_A2_2.py —— A2.2 评测：同一 75 条 test、同一协议下比较 baseline 与缺失增广重训模型

评测套件（口径与 A2.1 冻结表完全一致）：
  clean        : 特征空间干净输入
  S1  dropout  : 7 部位组 × gap 2/5/10 帧 × 5 个固定起点（同 eval_corruption 的种子）
  S1b noise    : sigma ∈ {0.02,...,0.30} × 5 seeds
  S1b outlier  : p ∈ {0.02,...,0.20} × 5 seeds
  S2  image    : 10 个图像级退化条件，直接复用 image_degradation 的 cache_*.npz
                 （不重跑 YOLO；answer/coverage/verdict 与模型无关，直接沿用缓存）
  S3  random   : 每个关节-帧独立缺失 p ∈ {0.10, 0.25, 0.50} × 5 seeds（A2.2 新增）

用法：
  .venv/bin/python activity_demo/eval_A2_2.py \
      --rf results/fyp_A2_20261217/a2_2/models/rf_missing.joblib \
      --lstm results/fyp_A2_20261217/a2_2/models/lstm_missing.pt \
      --out results/fyp_A2_20261217/a2_2
不加 --rf/--lstm 时默认评测 baseline（activity_demo/models）。
"""
import argparse
import csv
import json
import os
import sys

import joblib
import numpy as np
import torch
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

from eval_corruption import (GROUPS, GAP_FRAMES, N_POS, SIGMAS,  # noqa: E402
                             OUTLIER_RATES, N_SEEDS, SEED,
                             corrupt_dropout, corrupt_noise, corrupt_outlier,
                             metrics)
from missing_aug import apply_random_joint_missing  # noqa: E402
from train_lstm import LSTMClassifier  # noqa: E402

DATA = os.path.join(HERE, "data", "sequences", "activity_data.npz")
BASE_RF = os.path.join(HERE, "models", "rf_model.joblib")
BASE_LSTM = os.path.join(HERE, "models", "lstm_model.pt")
CACHE_DIR = os.path.join(ROOT, "results", "image_degradation_20261216", "data")
COND_ORDER = ["clean", "bright_0.70", "bright_0.40", "bright_0.25",
              "blur_1.5", "blur_3.0", "blur_5.0",
              "patch_torso", "patch_lower", "jpeg_15"]
S3_RATES = [0.10, 0.25, 0.50]
MODELS = ["RF", "LSTM", "RF+LSTM"]


class Bundle:
    def __init__(self, rf_path, lstm_path):
        self.clf = joblib.load(rf_path)
        ckpt = torch.load(lstm_path, map_location="cpu", weights_only=False)
        self.net = LSTMClassifier(
            input_dim=ckpt["input_dim"], hidden=ckpt["hidden"],
            num_classes=ckpt.get("num_classes", 6),
            num_layers=ckpt.get("num_layers", 2))
        self.net.load_state_dict(ckpt["state_dict"])
        self.net.eval()

    def probs(self, X):
        p_rf = self.clf.predict_proba(X.reshape(len(X), -1))
        with torch.no_grad():
            p_lstm = torch.softmax(
                self.net(torch.from_numpy(X.astype(np.float32))), dim=1).numpy()
        return {"RF": p_rf, "LSTM": p_lstm, "RF+LSTM": (p_rf + p_lstm) / 2.0}


def eval_condition(B, y_te, Xc):
    out = {}
    for name, p in B.probs(Xc).items():
        out[name] = metrics(y_te, p)
    return out


def evaluate_bundle(B, X_te, y_te, classes, caches):
    n_cls = len(classes)
    res = {"clean": eval_condition(B, y_te, X_te)}

    # ---- S1 structured dropout ----
    res["dropout"] = {}
    for gi, g in enumerate(GROUPS):
        res["dropout"][g] = {}
        for L in GAP_FRAMES:
            starts = np.random.RandomState(SEED + 100 * L + gi).randint(
                0, 24 - L + 1, size=N_POS)
            per = [eval_condition(B, y_te,
                                  corrupt_dropout(X_te, GROUPS[g], L, int(s)))
                   for s in starts]
            res["dropout"][g][str(L)] = per

    # ---- S1b noise / outlier ----
    res["noise"] = {}
    for sigma in SIGMAS:
        runs = []
        for s in range(N_SEEDS):
            rng = np.random.RandomState(SEED + int(sigma * 1000) + s)
            runs.append(eval_condition(B, y_te,
                                       corrupt_noise(X_te, sigma, rng)))
        res["noise"][str(sigma)] = runs
    res["outlier"] = {}
    for p in OUTLIER_RATES:
        runs = []
        for s in range(N_SEEDS):
            rng = np.random.RandomState(SEED + 7 * s + int(p * 100))
            runs.append(eval_condition(B, y_te,
                                       corrupt_outlier(X_te, p, rng)))
        res["outlier"][str(p)] = runs

    # ---- S3 random per-joint-frame missing ----
    res["random_joint"] = {}
    for p in S3_RATES:
        runs = []
        for s in range(N_SEEDS):
            rng = np.random.RandomState(SEED + 300 + 10 * s + int(p * 100))
            Xc = np.stack([apply_random_joint_missing(X_te[i], p, rng)
                           for i in range(len(X_te))])
            runs.append(eval_condition(B, y_te, Xc))
        res["random_joint"][str(p)] = runs

    # ---- S2 image-level degradation (reuse cached features) ----
    res["image"] = {}
    for cond in COND_ORDER:
        c = caches[cond]
        verdict = c["verdict"].astype(bool)
        n = len(y_te)
        labels = list(range(n_cls))
        entry = {"n_clips": int(n), "n_verdict": int(verdict.sum()),
                 "answer_rate": float(verdict.sum() / n),
                 "frame_coverage": float(c["n_feat"].sum() /
                                         max(int(c["n_proc"].sum()), 1)),
                 "models": {}}
        if verdict.any():
            for mname, p in B.probs(c["X"][verdict]).items():
                pred = p.argmax(1)
                pred_full = np.full(n, -1, dtype=np.int64)
                pred_full[verdict] = pred
                rec = []
                for cl in labels:
                    msk = y_te[verdict] == cl
                    rec.append(float((pred[msk] == cl).mean()) if msk.any() else None)
                entry["models"][mname] = {
                    "accuracy": float((pred == y_te[verdict]).mean()),
                    "macro_f1": float(f1_score(y_te[verdict], pred, labels=labels,
                                               average="macro", zero_division=0)),
                    "per_class_recall": rec,
                    "accuracy_unanswered_as_error":
                        float((pred == y_te[verdict]).sum() / n),
                    "macro_f1_unanswered_as_error": float(f1_score(
                        y_te, pred_full, labels=labels, average="macro",
                        zero_division=0)),
                }
        res["image"][cond] = entry
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rf", default=None)
    ap.add_argument("--lstm", default=None)
    ap.add_argument("--out", default=os.path.join(ROOT, "results",
                                                  "fyp_A2_20261217", "a2_2"))
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()
    out_dir = os.path.abspath(args.out)
    os.makedirs(out_dir, exist_ok=True)

    d = np.load(DATA, allow_pickle=True)
    X = d["X"].astype(np.float32)
    y = d["y"].astype(np.int64)
    classes = [str(c) for c in d["classes"]]
    n_cls = len(classes)
    present = int((np.bincount(y, minlength=n_cls) > 0).sum())
    n_test = min(max(present, int(len(y) * 0.25)), len(y) - present)
    tr, te = train_test_split(np.arange(len(y)), test_size=n_test,
                              random_state=SEED, stratify=y)
    X_te, y_te = X[te], y[te]

    # 校验缓存与 test 顺序一致
    groups = d["groups"]
    test_stems = [str(groups[i]) for i in te]
    caches = {}
    for cond in COND_ORDER:
        c = np.load(os.path.join(CACHE_DIR, f"cache_{cond}.npz"), allow_pickle=True)
        assert [str(s) for s in c["stems"]] == test_stems, cond
        assert np.array_equal(c["y"].astype(np.int64), y_te), cond
        caches[cond] = c

    rf_path = args.rf or BASE_RF
    lstm_path = args.lstm or BASE_LSTM
    tag = args.tag or ("baseline" if (args.rf is None and args.lstm is None)
                       else "missing")
    print(f"[评测] tag={tag} rf={rf_path} lstm={lstm_path}")
    B = Bundle(rf_path, lstm_path)
    res = evaluate_bundle(B, X_te, y_te, classes, caches)
    res["meta"] = {
        "tag": tag, "rf": os.path.relpath(rf_path, ROOT),
        "lstm": os.path.relpath(lstm_path, ROOT),
        "n_test": int(len(te)), "n_train": int(len(tr)),
        "classes": classes,
        "test_per_class": {classes[i]: int((y_te == i).sum())
                           for i in range(n_cls)},
        "protocol": "same 75 test clips, same seeds/conditions as A2.1",
    }
    out_json = os.path.join(out_dir, f"eval_{tag}.json")
    with open(out_json, "w") as f:
        json.dump(res, f, indent=1)
    print(f"[保存] {out_json}")

    # ---- 概览打印 ----
    clean = res["clean"]
    print("[clean]", {m: round(clean[m]["macro_f1"], 4) for m in MODELS})
    print("[S1 dropout mean over 7 groups]")
    for L in GAP_FRAMES:
        row = {}
        for m in MODELS:
            row[m] = round(float(np.mean([
                np.mean([e[m]["macro_f1"] for e in res["dropout"][g][str(L)]])
                for g in GROUPS])), 4)
        print(f"  L={L}: {row}")
    print("[S1 worst group per gap]")
    for L in GAP_FRAMES:
        for m in MODELS:
            vals = {g: float(np.mean([e[m]["macro_f1"]
                                      for e in res["dropout"][g][str(L)]]))
                    for g in GROUPS}
            wg = min(vals, key=vals.get)
            print(f"  L={L} {m:8s} worst={wg:11s} {vals[wg]:.3f}", end="")
        print()
    print("[S1b noise sigma=0.3]",
          {m: round(float(np.mean([r[m]["macro_f1"]
                                   for r in res["noise"]["0.3"]])), 4)
           for m in MODELS})
    print("[S3 random joint missing]")
    for p in S3_RATES:
        print(f"  p={p}:", {m: round(float(np.mean([
            r[m]["macro_f1"] for r in res["random_joint"][str(p)]])), 4)
            for m in MODELS})
    print("[S2 image]")
    for cond in COND_ORDER:
        e = res["image"][cond]
        print(f"  {cond:13s}", {m: round(e["models"][m]["macro_f1"], 4)
                                for m in MODELS},
              f"cov={e['frame_coverage']:.3f}")


if __name__ == "__main__":
    main()
