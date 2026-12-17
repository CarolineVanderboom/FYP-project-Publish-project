# -*- coding: utf-8 -*-
"""
eval_A2_3.py —— A2.3 评测：同一 75 test、同一套件下对比
A2.2 LSTM/RF 与新增 mask 时序模型（LSTM+mask / TCN / Transformer）及融合

评测套件完全复用 eval_A2_2.evaluate_bundle（同一份代码路径）：
  clean / S1 dropout(7 部位 × gap 2/5/10 × 5 起点) / S1b noise+outlier /
  S3 random joint p=.10/.25/.50 × 5 seeds / S2 图像级退化 cache（10 条件）。
因此数字与 A2.1 / A2.2 可直接对比。

用法：
  .venv/bin/python activity_demo/eval_A2_3.py --seed 42
  .venv/bin/python activity_demo/eval_A2_3.py --seed 43
  .venv/bin/python activity_demo/eval_A2_3.py --seed 44
（seed 42 → tag=missing；43/44 → tag=missing_seed43/44）
"""
import argparse
import json
import os
import sys

import joblib
import numpy as np
import torch
from sklearn.model_selection import train_test_split

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

from eval_A2_2 import (CACHE_DIR, COND_ORDER, DATA, SEED,  # noqa: E402
                       evaluate_bundle)
from eval_corruption import GROUPS, GAP_FRAMES  # noqa: E402
from temporal_models import (ARCHS, build_model, load_checkpoint,  # noqa: E402
                             probs_np)
from train_lstm import LSTMClassifier  # noqa: E402

BASE_RF = os.path.join(HERE, "models", "rf_model.joblib")
BASE_LSTM = os.path.join(HERE, "models", "lstm_model.pt")
A22_DIR = os.path.join(ROOT, "results", "fyp_A2_20261217", "a2_2", "models")
A23_DIR = os.path.join(ROOT, "results", "fyp_A2_20261217", "a2_3", "models")
BASE_OUT = os.path.join(ROOT, "results", "fyp_A2_20261217", "a2_3")

SINGLES = ["RF", "LSTM", "LSTM_mask", "TCN", "Transformer"]
ENSEMBLES = {
    "RF+LSTM":        ["RF", "LSTM"],
    "RF+LSTM_mask":   ["RF", "LSTM_mask"],
    "RF+TCN":         ["RF", "TCN"],
    "RF+Transformer": ["RF", "Transformer"],
    "TCN+Transformer": ["TCN", "Transformer"],
    "RF+TCN+Transformer": ["RF", "TCN", "Transformer"],
}
ORDER = SINGLES + list(ENSEMBLES)


def _suffix(seed):
    return "" if seed == SEED else f"_seed{seed}"


def load_rf(path):
    return joblib.load(path)


def load_temporal(path):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if ckpt.get("arch") in ARCHS:
        model, _ = load_checkpoint(path)
        return model
    net = LSTMClassifier(
        input_dim=ckpt["input_dim"], hidden=ckpt["hidden"],
        num_classes=ckpt.get("num_classes", 6),
        num_layers=ckpt.get("num_layers", 2))
    net.load_state_dict(ckpt["state_dict"])
    net.eval()
    return net


class MultiBundle:
    """自定义多模型 bundle：probs(X) 返回 dict[name -> (N,C) 概率]。"""

    def __init__(self, paths):
        self.rf = load_rf(paths["RF"])
        self.models = {"LSTM": load_temporal(paths["LSTM"]),
                       "LSTM_mask": load_temporal(paths["LSTM_mask"]),
                       "TCN": load_temporal(paths["TCN"]),
                       "Transformer": load_temporal(paths["Transformer"])}

    def probs(self, X):
        X = np.asarray(X, dtype=np.float32)
        single = {"RF": self.rf.predict_proba(X.reshape(len(X), -1))}
        for name, net in self.models.items():
            single[name] = probs_np(net, X)
        out = dict(single)
        for ename, members in ENSEMBLES.items():
            ps = [single[m] for m in members]
            out[ename] = sum(ps) / len(ps)
        return {k: out[k] for k in ORDER}


def paths_for(seed, a22_dir=A22_DIR, a23_dir=A23_DIR):
    suf = _suffix(seed)
    return {
        "RF": os.path.join(a22_dir, f"rf_missing{suf}.joblib"),
        "LSTM": os.path.join(a22_dir, f"lstm_missing{suf}.pt"),
        "LSTM_mask": os.path.join(a23_dir, f"lstm_mask_missing{suf}.pt"),
        "TCN": os.path.join(a23_dir, f"tcn_missing{suf}.pt"),
        "Transformer": os.path.join(a23_dir, f"transformer_missing{suf}.pt"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--a22-dir", default=A22_DIR)
    ap.add_argument("--a23-dir", default=A23_DIR)
    ap.add_argument("--out", default=BASE_OUT)
    args = ap.parse_args()
    out_dir = os.path.abspath(args.out)
    os.makedirs(out_dir, exist_ok=True)
    tag = args.tag or ("missing" if args.seed == SEED
                       else f"missing_seed{args.seed}")
    paths = paths_for(args.seed, args.a22_dir, args.a23_dir)
    missing_files = [k for k, p in paths.items() if not os.path.exists(p)]
    if missing_files:
        raise SystemExit(f"missing model files: {missing_files}")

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

    groups = d["groups"]
    test_stems = [str(groups[i]) for i in te]
    caches = {}
    for cond in COND_ORDER:
        c = np.load(os.path.join(CACHE_DIR, f"cache_{cond}.npz"), allow_pickle=True)
        assert [str(s) for s in c["stems"]] == test_stems, cond
        assert np.array_equal(c["y"].astype(np.int64), y_te), cond
        caches[cond] = c

    print(f"[eval A2.3] tag={tag}")
    for k, p in paths.items():
        print(f"  {k:12s} {os.path.relpath(p, ROOT)}")
    B = MultiBundle(paths)
    res = evaluate_bundle(B, X_te, y_te, classes, caches)
    res["meta"] = {
        "tag": tag, "seed": int(args.seed),
        "paths": {k: os.path.relpath(p, ROOT) for k, p in paths.items()},
        "n_test": int(len(te)), "n_train": int(len(tr)),
        "classes": classes,
        "test_per_class": {classes[i]: int((y_te == i).sum())
                           for i in range(n_cls)},
        "models": ORDER,
        "ensembles": ENSEMBLES,
        "protocol": "same 75 test clips & suite as A2.1/A2.2 (eval_A2_2.evaluate_bundle)",
    }
    out_json = os.path.join(out_dir, f"eval_{tag}.json")
    with open(out_json, "w") as f:
        json.dump(res, f, indent=1)
    print(f"[save] {out_json}")

    # ---- 概览 ----
    print("[clean]", {m: round(res["clean"][m]["macro_f1"], 4)
                      for m in ORDER})
    print("[S1 dropout mean over 7 groups]")
    for L in GAP_FRAMES:
        row = {m: round(float(np.mean([
            np.mean([e[m]["macro_f1"] for e in res["dropout"][g][str(L)]])
            for g in GROUPS])), 4) for m in ORDER}
        print(f"  L={L}: {row}")
    print("[S1 worst cell per gap]")
    for L in GAP_FRAMES:
        for m in ["LSTM", "LSTM_mask", "TCN", "Transformer"]:
            vals = {g: float(np.mean([e[m]["macro_f1"]
                                      for e in res["dropout"][g][str(L)]]))
                    for g in GROUPS}
            wg = min(vals, key=vals.get)
            print(f"  L={L} {m:12s} worst={wg:10s} {vals[wg]:.3f}")
    print("[S1b noise sigma=0.3]", {m: round(float(np.mean(
        [r[m]["macro_f1"] for r in res["noise"]["0.3"]])), 4) for m in ORDER})
    print("[S1b outlier p=0.2]", {m: round(float(np.mean(
        [r[m]["macro_f1"] for r in res["outlier"]["0.2"]])), 4) for m in ORDER})
    print("[S3 random joint missing]")
    for p in ["0.1", "0.25", "0.5"]:
        print(f"  p={p}:", {m: round(float(np.mean(
            [r[m]["macro_f1"] for r in res["random_joint"][p]])), 4)
            for m in ORDER})
    print("[S2 image]")
    for cond in COND_ORDER:
        e = res["image"][cond]
        print(f"  {cond:13s}", {m: round(e["models"][m]["macro_f1"], 4)
                                for m in ["LSTM", "LSTM_mask", "TCN",
                                          "Transformer"]})


if __name__ == "__main__":
    main()
