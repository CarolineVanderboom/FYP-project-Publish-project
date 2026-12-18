# -*- coding: utf-8 -*-
"""
eval_A2_4.py —— A2.4 选型整合评测：融合方案对比（同一 75 test、同一套件）

套件完全复用 eval_A2_2.evaluate_bundle（同一份代码路径、同一缺失起点/seed）：
  clean / S1 dropout(7 部位 × gap 2/5/10 × 5 起点) / S1b noise+outlier /
  S3 random joint missing p=.10/.25/.50 × 5 seeds / S2 图像退化 10 条件。

评测两组 bundle：
  1) 每个训练 seed（42/43/44）单独一场：比较 RF / LSTM_mask / TCN 单模型，
     固定 0.5 平均（fix）与缺失自适应加权（w，fusion_missing.rf_weight）
  2) 3-seed 平均（每个成员先对 3 个 seed 的 softmax 概率取平均）：
     对应部署时可选的多 seed 稳定版（每窗口 3× 推理，约 41 ms vs 14 ms）

用法：
  .venv/bin/python activity_demo/eval_A2_4.py                 # 全部（3 seed + seedavg）
  .venv/bin/python activity_demo/eval_A2_4.py --seed 42        # 仅单 seed
  .venv/bin/python activity_demo/eval_A2_4.py --seedavg-only   # 仅 3-seed 平均
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

from eval_A2_2 import (CACHE_DIR, COND_ORDER, DATA, SEED,  # noqa: E402
                       evaluate_bundle)
from eval_corruption import GROUPS, GAP_FRAMES  # noqa: E402
from fusion_missing import (A22_MODELS, A23_MODELS, rf_weight,  # noqa: E402
                            missing_stats, seed_paths)
from temporal_models import load_checkpoint, probs_np  # noqa: E402
import joblib  # noqa: E402

BASE_OUT = os.path.join(ROOT, "results", "fyp_A2_20261217", "a2_4")
SEEDS = (42, 43, 44)

SCHEMES_SEED = ["RF", "LSTM_mask", "TCN",
                "RF+LSTM_mask_fix", "RF+LSTM_mask_w",
                "RF+TCN_fix", "RF+TCN_w"]
SCHEMES_SEEDAVG = ["RF", "LSTM_mask",
                   "RF+LSTM_mask_fix", "RF+LSTM_mask_w", "RF+TCN_w"]


class SeedBundle:
    """单 seed 的成员 + 静态/自适应融合方案。"""

    def __init__(self, seed):
        rf_path, lm_path = seed_paths(seed)
        tcn_path = os.path.join(A23_MODELS, f"tcn_missing"
                                            f"{'' if seed == 42 else f'_seed{seed}'}.pt")
        for p in (rf_path, lm_path, tcn_path):
            if not os.path.exists(p):
                raise FileNotFoundError(p)
        self.rf = joblib.load(rf_path)
        self.lm, _ = load_checkpoint(lm_path)
        self.tcn, _ = load_checkpoint(tcn_path)
        self.tcn.eval()

    def probs(self, X):
        X = np.asarray(X, dtype=np.float32)
        m, _ = missing_stats(X)
        w = rf_weight(m)[:, None]
        p_rf = self.rf.predict_proba(X.reshape(len(X), -1))
        p_lm = probs_np(self.lm, X)
        p_tcn = probs_np(self.tcn, X)
        out = {
            "RF": p_rf,
            "LSTM_mask": p_lm,
            "TCN": p_tcn,
            "RF+LSTM_mask_fix": 0.5 * p_rf + 0.5 * p_lm,
            "RF+LSTM_mask_w": w * p_rf + (1.0 - w) * p_lm,
            "RF+TCN_fix": 0.5 * p_rf + 0.5 * p_tcn,
            "RF+TCN_w": w * p_rf + (1.0 - w) * p_tcn,
        }
        return {k: out[k] for k in SCHEMES_SEED}


class SeedAvgBundle:
    """3-seed 平均：成员概率先跨 seed 平均，再做固定/自适应融合。"""

    def __init__(self, seeds=SEEDS):
        self.members = [SeedBundle(s) for s in seeds]
        self.warn = None

    def probs(self, X):
        X = np.asarray(X, dtype=np.float32)
        m, _ = missing_stats(X)
        w = rf_weight(m)[:, None]
        p_rf = np.mean([b.rf.predict_proba(X.reshape(len(X), -1))
                        for b in self.members], axis=0)
        p_lm = np.mean([probs_np(b.lm, X) for b in self.members], axis=0)
        p_tcn = np.mean([probs_np(b.tcn, X) for b in self.members], axis=0)
        out = {
            "RF": p_rf,
            "LSTM_mask": p_lm,
            "RF+LSTM_mask_fix": 0.5 * p_rf + 0.5 * p_lm,
            "RF+LSTM_mask_w": w * p_rf + (1.0 - w) * p_lm,
            "RF+TCN_w": w * p_rf + (1.0 - w) * p_tcn,
        }
        return {k: out[k] for k in SCHEMES_SEEDAVG}


def get_test_data():
    from sklearn.model_selection import train_test_split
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
    return X_te, y_te, classes, len(tr), len(te), caches


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0,
                    help="只跑某一个 seed；默认 0 = 跑全部 seed + seedavg")
    ap.add_argument("--seedavg-only", action="store_true")
    ap.add_argument("--out", default=BASE_OUT)
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()
    out_dir = os.path.abspath(args.out)
    os.makedirs(out_dir, exist_ok=True)

    X_te, y_te, classes, n_tr, n_te, caches = get_test_data()
    print(f"[A2.4] test={n_te} train={n_tr} classes={classes}", flush=True)

    def run(B, schemes, tag, seed_label, extra=None):
        res = evaluate_bundle(B, X_te, y_te, classes, caches)
        res["meta"] = {"tag": tag, "seed": seed_label, "n_test": int(n_te),
                       "n_train": int(n_tr), "classes": classes,
                       "schemes": schemes,
                       "protocol": "same 75 test clips & suite as A2.1/A2.2/A2.3; "
                                   "eval_A2_2.evaluate_bundle"}
        if extra:
            res["meta"].update(extra)
        with open(os.path.join(out_dir, f"eval_{tag}.json"), "w") as f:
            json.dump(res, f, indent=1)
        print(f"[save] eval_{tag}.json", flush=True)
        print("  clean:", {m: round(res["clean"][m]["macro_f1"], 4) for m in schemes})
        return res

    if not args.seedavg_only:
        seeds = [args.seed] if args.seed else list(SEEDS)
        for s in seeds:
            tag = args.tag or ("missing" if s == SEED else f"missing_seed{s}")
            print(f"[seed {s}]", flush=True)
            run(SeedBundle(s), SCHEMES_SEED, tag, s,
                {"seed": int(s), "fusion": "w_rf(m)=0.5+0.5*clip((m-0.30)/0.20)"})
    if args.seed == 0 or args.seedavg_only:
        if args.tag and not args.seedavg_only:
            pass
        print("[3-seed average]", flush=True)
        run(SeedAvgBundle(), SCHEMES_SEEDAVG, "seedavg", "seed42+43+44",
            {"seeds": list(SEEDS),
             "fusion": "w_rf(m)=0.5+0.5*clip((m-0.30)/0.20)"})


if __name__ == "__main__":
    main()
