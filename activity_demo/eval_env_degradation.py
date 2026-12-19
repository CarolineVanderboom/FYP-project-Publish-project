# -*- coding: utf-8 -*-
"""
eval_env_degradation.py —— A2.5：轻量 + 重档组合像素退化（环境鲁棒性，2026-12-19 扩展重档）

== 这是什么 ==
A2.1–A2.4 只在「36 维特征空间」里测缺失（S1/S1b/S3 + 合成成像 S2）。
S2（eval_image_degradation.py）已测了单轴像素退化（亮度 / 模糊 / 遮挡片 / JPEG），
但真实环境是退化叠在一起（室内偏暗 + 镜头虚 + 传感器噪声 + 码率压缩 + 偏色）。
本脚本分两档测组合退化，每个条件都在 YOLO 之前改帧，所以检测器漏检 /
置信度下降 / 关键点漂移会真实发生：
- 轻量档（6 条件，2026-12-18 首批）：2–4 个轻/中档操作叠加，模拟"廉价摄像头"。
- 重档（7 条件，2026-12-19 扩展）：极端暗/模糊/噪声/低清/遮挡/过曝与五重叠加，
  目标是找失效边界（出结论率、覆盖、m 是否越过自适应阈值 0.30）。

固定变量（与 S2 完全一致，均复用）：
- 数据：activity_data.npz 300 条自录的 test 折 75 条（seed=42 分层随机，225/75）
- 检测器：yolo11s-pose.pt，make_backend("yolo") 默认设置；每条件新建一个 backend，
  75 条按文件名顺序共用（与 S2 的 clean_paired 同一遍历设置）
- 下游：同一 crop_and_resample(24 帧) + compute_features(36 维)
- 配对基线：直接复用 S2 的 clean_paired 缓存（同 75 条、同一遍历）：
  results/image_degradation_20261216/data/cache_clean.npz
- 不重训、不调阈值、不改任何已交付文件

被测模型：
- 冻结基线：RF / LSTM / ENS（概率平均）—— 与 S2 / live "both" 一致
- A2.4 缺失自适应融合（单 seed42，部署默认）：
    A24_RF（A2.2 缺失增强 RF）、A24_LSTM_mask（A2.3 LSTM+mask）、
    A24_fixed（0.5/0.5 固定平均）、A24_adaptive（按窗口缺失比例 m 加权）★
  像素退化会让部分关节低置信（compute_features 里 conf<0.25 补零）或丢帧，
  因此会自然触发 A2.4 的缺失权重，这是本轮同时评测 A2.4 的原因。

== 13 个组合条件（确定性，spec 按顺序依次施加）==
轻量档（light，6 个，2026-12-18 首批，缓存保留不动）：
dim_blur        bright 0.50 → blur σ=2.0          （室内偏暗 + 镜头虚焦/脏镜头）
dim_noise       bright 0.45 → gaussian noise σ=10（暗光 + 摄像头传感器噪声，0–255）
warm_dim        tint B×0.75,G×0.90,R×1.12 → bright 0.85
                                                 （暖色室内灯偏色 + 略暗；等效 B .638/G .765/R .952）
lowres_jpeg     lowres 0.5× 面积平均降采样→双线性放大 → jpeg q=30（远距离/低清摄像头 + 压缩）
dim_patch_lower bright 0.55 → patch_lower（灰块盖膝/踝，同 S2 位置）→ jpeg 25
                                                 （低光 + 下半身遮挡 + 压缩 → 触发关节缺失）
stack_mild      bright 0.60 → blur σ=1.5 → noise σ=8 → jpeg 30
                                                 （四个轻档叠加的“最像廉价摄像头”组合）
重档（heavy，7 个，2026-12-19 扩展；找检测/融合失效边界）：
stack_heavy     bright 0.35 → blur σ=3.0 → noise σ=18 → jpeg 15 → lowres 0.5×
                                                 （廉价/老旧摄像头五重叠加）
dark_blur       bright 0.22 → blur σ=4.5 → jpeg 15
                                                 （极暗 + 强虚焦/失焦 + 重压缩）
noise_lowres    bright 0.30 → noise σ=28 → lowres 0.35× → jpeg 10
                                                 （极暗 + 强传感器噪声 + 低清低码率）
dim_patch_torso bright 0.40 → patch_torso（灰块盖躯干，同 S2 位置）→ blur σ=2.0 → jpeg 15
                                                 （低光 + 躯干遮挡 + 模糊 + 压缩）
heavy_patch_lower bright 0.35 → patch_lower → blur σ=2.0 → noise σ=12 → jpeg 15
                                                 （下半身遮挡叠加暗/模糊/噪声，冲 m>0.30）
overexposed     bright 1.9 → blur σ=2.0 → noise σ=8 → jpeg 25
                                                 （过曝/逆光/高光溢出方向；S2 只测了暗，补另一侧）
stack_heavy_patch bright 0.35 → blur σ=2.5 → lowres 0.5× → patch_lower → jpeg 15
                                                 （遮挡 + 低清 + 压缩 + 暗 + 模糊的最重档）
噪声：每个条件 np.random.default_rng(42)，按处理帧顺序依次取噪声；同一遍历可复现。
重档参数先对首 4 条 test clip 做过冒烟（确认 YOLO 管线仍能出特征、不会全灭）后冻结，
未按类别标签/准确率调参；test 统计口径与轻档完全一致。

== 输出（默认 results/fyp_A2_20261217/a2_5/）==
data/cache_<cond>.npz   每条件 75 条提取缓存（X/Kr/verdict/n_feat/n_proc/stems/y）
data/env_degradation_eval.json   全部指标（7 个模型 × 14 条件含 clean）
data/env_degradation_clips.csv   每 (condition, clip) 一行
README 由 build_A2_5_report.py 一并写

== 运行 ==
.venv/bin/python activity_demo/eval_env_degradation.py                 # 增量：只跑缺缓存的条件（重档约 16 分钟）
.venv/bin/python activity_demo/eval_env_degradation.py --stage analyze # 复用缓存重算
.venv/bin/python activity_demo/eval_env_degradation.py --only stack_heavy --limit 3 --out /tmp/smoke
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import eval_image_degradation as base  # noqa: E402  (复用数据/遍历/遮挡片几何/冻结模型)

DEFAULT_OUT = os.path.join(ROOT, "results", "fyp_A2_20261217", "a2_5")
S2_CLEAN = os.path.join(ROOT, "results", "image_degradation_20261216", "data", "cache_clean.npz")

SEQ_LEN = base.SEQ_LEN
N_JOINTS = 17
SEED = 42

# name -> list of (op, param)；None 表示不退化
LIGHT_CONDITIONS = [
    ("dim_blur", [("bright", 0.50), ("blur", 2.0)]),
    ("dim_noise", [("bright", 0.45), ("noise", 10.0)]),
    ("warm_dim", [("tint", (0.75, 0.90, 1.12)), ("bright", 0.85)]),
    ("lowres_jpeg", [("lowres", 0.5), ("jpeg", 30)]),
    ("dim_patch_lower", [("bright", 0.55), ("patch", "lower"), ("jpeg", 25)]),
    ("stack_mild", [("bright", 0.60), ("blur", 1.5), ("noise", 8.0), ("jpeg", 30)]),
]
HEAVY_CONDITIONS = [
    ("stack_heavy", [("bright", 0.35), ("blur", 3.0), ("noise", 18.0),
                     ("jpeg", 15), ("lowres", 0.5)]),
    ("dark_blur", [("bright", 0.22), ("blur", 4.5), ("jpeg", 15)]),
    ("noise_lowres", [("bright", 0.30), ("noise", 28.0), ("lowres", 0.35),
                      ("jpeg", 10)]),
    ("dim_patch_torso", [("bright", 0.40), ("patch", "torso"), ("blur", 2.0),
                         ("jpeg", 15)]),
    ("heavy_patch_lower", [("bright", 0.35), ("patch", "lower"), ("blur", 2.0),
                           ("noise", 12.0), ("jpeg", 15)]),
    ("overexposed", [("bright", 1.9), ("blur", 2.0), ("noise", 8.0),
                     ("jpeg", 25)]),
    ("stack_heavy_patch", [("bright", 0.35), ("blur", 2.5), ("lowres", 0.5),
                           ("patch", "lower"), ("jpeg", 15)]),
]
CONDITIONS = ([("clean", None)] + LIGHT_CONDITIONS + HEAVY_CONDITIONS)
LIGHT_NAMES = [c for c, _ in LIGHT_CONDITIONS]
HEAVY_NAMES = [c for c, _ in HEAVY_CONDITIONS]
COMBO_NAMES = LIGHT_NAMES + HEAVY_NAMES
COND_SPEC = dict(CONDITIONS)
TIER_OF = {**{c: "light" for c in LIGHT_NAMES}, **{c: "heavy" for c in HEAVY_NAMES}}

MODEL_NAMES = ["RF", "LSTM", "ENS", "A24_RF", "A24_LSTM_mask", "A24_fixed", "A24_adaptive"]
MODEL_LABELS = {
    "RF": "冻结 RF", "LSTM": "冻结 LSTM", "ENS": "冻结 ENS (0.5 RF+0.5 LSTM)",
    "A24_RF": "A2.4 RF 成员", "A24_LSTM_mask": "A2.4 LSTM+mask 成员",
    "A24_fixed": "A2.4 固定平均 (0.5/0.5)",
    "A24_adaptive": "A2.4 缺失自适应融合 ★",
}


# ----------------------------------------------------------------------------
# 组合退化（ops 按顺序施加，确定性；仅 noise 用固定 seed 的 rng）
# ----------------------------------------------------------------------------
def degrade_env(frame, ops, rng):
    if ops is None:
        return frame
    import cv2
    out = frame
    for kind, p in ops:
        if kind == "bright":
            out = np.clip(out.astype(np.float32) * float(p), 0, 255).astype(np.uint8)
        elif kind == "tint":
            g = np.asarray(p, dtype=np.float32).reshape(1, 1, 3)[:, :, ::-1]  # 参数顺序 BGR
            out = np.clip(out.astype(np.float32) * g, 0, 255).astype(np.uint8)
        elif kind == "blur":
            out = cv2.GaussianBlur(out, (0, 0), float(p))
        elif kind == "noise":
            n = rng.normal(0.0, float(p), out.shape).astype(np.float32)
            out = np.clip(out.astype(np.float32) + n, 0, 255).astype(np.uint8)
        elif kind == "lowres":
            H, W = out.shape[:2]
            f = float(p)
            small = cv2.resize(out, (max(1, int(round(W * f))), max(1, int(round(H * f)))),
                               interpolation=cv2.INTER_AREA)
            out = cv2.resize(small, (W, H), interpolation=cv2.INTER_LINEAR)
        elif kind == "patch":
            out = out.copy()
            H, W = out.shape[:2]
            x0, y0, x1, y1 = base._patch_rect(W, H, p)
            out[y0:y1, x0:x1] = base.PATCH_GRAY
        elif kind == "jpeg":
            ok, buf = cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), int(p)])
            if not ok:
                raise RuntimeError("jpeg encode failed")
            out = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        else:
            raise ValueError(f"unknown op: {kind}")
    return out


class EnvPreprocessLayer:
    """YOLO 之前唯一的数据处理层：clean=None 原样放行；否则按 ops 组合退化。"""

    def __init__(self, name, ops, seed=SEED):
        self.name = name
        self.ops = ops
        self.enabled = ops is not None
        self.rng = np.random.default_rng(seed) if ops is not None else None

    def __call__(self, frame):
        if not self.enabled:
            return frame
        return degrade_env(frame, self.ops, self.rng)


# ----------------------------------------------------------------------------
# 阶段 1：对 75 条 test clips 重跑 YOLO（每条件一个缓存 npz）
# ----------------------------------------------------------------------------
def extract_condition(name, stems, label_names, y_sub, limit=None):
    import cv2
    from src.pose_backends import make_backend
    from features import compute_features, kps_to_array
    from extract_keypoints import crop_and_resample, TARGET_FPS, MIN_FRAMES

    pre = EnvPreprocessLayer(name, COND_SPEC[name])
    n = len(stems)
    X = np.zeros((n, SEQ_LEN, base.FEAT_DIM), dtype=np.float32)
    Kr = np.zeros((n, SEQ_LEN, 17, 3), dtype=np.float32)
    verdict = np.zeros(n, dtype=bool)
    n_feat = np.zeros(n, dtype=np.int32)
    n_proc = np.zeros(n, dtype=np.int32)

    yolo = make_backend("yolo", model_path=base.MODEL_PATH)
    todo = range(n if limit is None else min(n, limit))
    t0 = time.time()
    for i in todo:
        stem = stems[i]
        cap = cv2.VideoCapture(base.clip_path(stem))
        v_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        skip = max(1, int(round(v_fps / TARGET_FPS)))
        feats, kparrs = [], []
        idx, npro = 0, 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            idx += 1
            if idx % skip != 0:
                continue
            npro += 1
            frame = pre(frame)          # 组合退化都在 YOLO 之前
            people = yolo.process_frame(frame)
            if not people:
                continue
            f = compute_features(people[0]["keypoints"])
            if f is None:
                continue
            feats.append(f)
            kparrs.append(kps_to_array(people[0]["keypoints"]))
        cap.release()
        n_proc[i] = npro
        n_feat[i] = len(feats)
        if len(feats) >= MIN_FRAMES:
            F = np.stack(feats)
            K = np.stack(kparrs)
            Fr, Kr_, s, e, lo, note = crop_and_resample(F, K, label_names[i], SEQ_LEN)
            X[i] = Fr
            Kr[i] = Kr_
            verdict[i] = True
        print(f"  [{name}] {i + 1}/{n} {stem:<22s} verdict={int(verdict[i])} "
              f"feat={len(feats):>3d} proc={npro:>3d} "
              f"({time.time() - t0:.0f}s)", flush=True)
    return dict(X=X, Kr=Kr, verdict=verdict, n_feat=n_feat, n_proc=n_proc,
                stems=np.array([stems[i] for i in todo]),
                y=np.asarray(y_sub[:len(todo)], dtype=np.int64))


# ----------------------------------------------------------------------------
# 阶段 2：模型组 + 指标
# ----------------------------------------------------------------------------
class EnvModels:
    """冻结基线（RF/LSTM/ENS）+ A2.4 缺失自适应融合（单 seed42）。只加载不训练。"""

    def __init__(self):
        from fusion_missing import MissingAwareFusion, missing_stats, rf_weight
        self.base = base.Models()
        self.fusion = MissingAwareFusion(seeds=(42,))
        self._missing_stats = missing_stats
        self._rf_weight = rf_weight

    def weights(self, X):
        m, fm = self._missing_stats(X)
        return m, fm, self._rf_weight(m)

    def probs(self, X):
        pb = self.base.probs(X)                      # RF / LSTM / RF+LSTM
        pa = self.fusion.member_probs(X)             # RF / LSTM_mask（A2.2/A2.3）
        m, _, w = self.weights(X)
        w = w[:, None].astype(np.float32)
        return {
            "RF": pb["RF"],
            "LSTM": pb["LSTM"],
            "ENS": pb["RF+LSTM"],
            "A24_RF": pa["RF"],
            "A24_LSTM_mask": pa["LSTM_mask"],
            "A24_fixed": 0.5 * pa["RF"] + 0.5 * pa["LSTM_mask"],
            "A24_adaptive": w * pa["RF"] + (1.0 - w) * pa["LSTM_mask"],
        }


def evaluate_condition(cache, y_te, classes, models, clean_cache):
    from sklearn.metrics import f1_score, accuracy_score
    n = len(y_te)
    labels = list(range(len(classes)))
    verdict = cache["verdict"].astype(bool)
    n_verdict = int(verdict.sum())
    X = cache["X"]
    Kr = cache["Kr"]

    out = {
        "n_clips": n,
        "n_verdict": n_verdict,
        "answer_rate": float(n_verdict / n),
        "frame_coverage": float(cache["n_feat"].sum() / max(int(cache["n_proc"].sum()), 1)),
        "n_feat_total": int(cache["n_feat"].sum()),
        "n_proc_total": int(cache["n_proc"].sum()),
        "models": {},
    }
    if n_verdict:
        probs = models.probs(X[verdict])
        m, fm, w_rf = models.weights(X[verdict])
        out["kp_conf_mean"] = float(Kr[verdict][..., 2].mean())
        out["missing"] = {
            "joint_frame_missing_ratio_mean": float(m.mean()),
            "joint_frame_missing_ratio_median": float(np.median(m)),
            "frame_all_missing_ratio_mean": float(fm.mean()),
            "w_rf_mean": float(w_rf.mean()),
            "w_rf_share_gt_0.5": float((w_rf > 0.5 + 1e-6).mean()),
        }
        for mname in MODEL_NAMES:
            p = probs[mname]
            pred = p.argmax(1)
            pred_full = np.full(n, -1, dtype=np.int64)
            pred_full[verdict] = pred
            out["models"][mname] = {
                "accuracy": float(accuracy_score(y_te[verdict], pred)),
                "macro_f1": float(f1_score(y_te[verdict], pred, labels=labels,
                                           average="macro", zero_division=0)),
                "per_class_recall": base._recalls(y_te[verdict], pred, labels),
                "accuracy_unanswered_as_error": float((pred == y_te[verdict]).sum() / n),
                "macro_f1_unanswered_as_error": float(f1_score(
                    y_te, pred_full, labels=labels, average="macro", zero_division=0)),
            }
    else:
        out["kp_conf_mean"] = None
        out["missing"] = None
        for mname in MODEL_NAMES:
            out["models"][mname] = {
                "accuracy": None, "macro_f1": None,
                "per_class_recall": [None] * len(classes),
                "accuracy_unanswered_as_error": 0.0,
                "macro_f1_unanswered_as_error": 0.0,
            }

    # ---- 与 clean_paired 骨架的偏移（肩宽归一化，同 S2 口径）----
    base_v = clean_cache["verdict"].astype(bool)
    both = verdict & base_v
    if both.any():
        Kr_b = clean_cache["Kr"][both]
        Kr_c = Kr[both]
        sw = np.linalg.norm(Kr_b[..., 5, :2] - Kr_b[..., 6, :2], axis=-1)
        sw = np.maximum(sw, 1e-4)[..., None]
        dev = np.linalg.norm(Kr_c[..., :2] - Kr_b[..., :2], axis=-1) / sw
        out["shift_vs_clean"] = {
            "n_paired_clips": int(both.sum()),
            "joint_frame_median_sw": float(np.median(dev)),
            "joint_frame_p90_sw": float(np.quantile(dev, 0.90)),
            "frac_joint_frames_gt_0.5sw": float((dev > 0.5).mean()),
        }
        conf_c = Kr_c[..., 2]
        hi = conf_c >= 0.9
        if hi.any():
            out["shift_vs_clean"]["high_conf_frac_gt_0.5sw"] = float((dev[hi] > 0.5).mean())
            out["shift_vs_clean"]["high_conf_share_of_gt_0.5sw"] = float(
                ((dev > 0.5) & hi).sum() / max(int((dev > 0.5).sum()), 1))
    return out


def make_clip_rows(cond, stems, y_te, cache, models, clean_cache):
    verdict = cache["verdict"].astype(bool)
    n = len(stems)
    preds = {}
    if verdict.any():
        probs = models.probs(cache["X"][verdict])
        missing = models.weights(cache["X"][verdict])
        for k in MODEL_NAMES:
            preds[k] = probs[k].argmax(1)
        vidx = np.flatnonzero(verdict)
    else:
        vidx = np.array([], dtype=np.int64)
    base_v = clean_cache["verdict"].astype(bool)
    rows = []
    for i in range(n):
        r = {
            "condition": cond, "clip": stems[i], "label": int(y_te[i]),
            "verdict": int(verdict[i]),
            "n_feat": int(cache["n_feat"][i]), "n_proc": int(cache["n_proc"][i]),
            "kp_conf_mean": float(cache["Kr"][i, :, :, 2].mean()) if verdict[i] else "",
            "shift_median_sw": "",
            "missing_ratio_m": "", "w_rf": "",
        }
        if verdict[i] and base_v[i]:
            Kr_b = clean_cache["Kr"][i]
            sw = np.maximum(
                np.linalg.norm(Kr_b[:, 5, :2] - Kr_b[:, 6, :2], axis=-1), 1e-4)[:, None]
            dev = np.linalg.norm(cache["Kr"][i, :, :, :2] - Kr_b[:, :, :2], axis=-1) / sw
            r["shift_median_sw"] = round(float(np.median(dev)), 4)
        if verdict[i]:
            pos = int(np.searchsorted(vidx, i))
            r["missing_ratio_m"] = round(float(missing[0][pos]), 4)
            r["w_rf"] = round(float(missing[2][pos]), 4)
        for mname in MODEL_NAMES:
            if verdict[i]:
                p = int(preds[mname][pos])
                r[f"pred_{mname}"] = p
                r[f"correct_{mname}"] = int(p == y_te[i])
            else:
                r[f"pred_{mname}"] = ""
                r[f"correct_{mname}"] = 0
        rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--stage", choices=["all", "extract", "analyze"], default="all")
    ap.add_argument("--only", default="", help="逗号分隔条件名（clean 只用于 analyze 参考，不重提取）")
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 条 clips（冒烟用，0=全部）")
    ap.add_argument("--force", action="store_true", help="忽略已有缓存重跑 extract")
    args = ap.parse_args()

    out_dir = os.path.abspath(args.out)
    data_dir = os.path.join(out_dir, "data")
    os.makedirs(data_dir, exist_ok=True)

    tr, te, y, classes, groups = base.load_test_split()
    stems = [groups[i] for i in te]
    label_names = [classes[i] for i in y[te]]
    y_te = y[te]
    if args.limit:
        stems = stems[:args.limit]
        label_names = label_names[:args.limit]
        y_te = y_te[:args.limit]
    n = len(stems)
    print(f"[数据] total={len(y)} clips; test={len(te)}; 本次跑 {n} clips; "
          f"每类 test={np.bincount(y[te], minlength=len(classes)).tolist()}", flush=True)

    wanted = [c.strip() for c in args.only.split(",") if c.strip()] or COMBO_NAMES
    for c in wanted:
        if c not in COND_SPEC:
            raise SystemExit(f"未知条件：{c}；可选：{list(COND_SPEC)}")

    # ---------------- extract ----------------
    if args.stage in ("all", "extract"):
        for name in wanted:
            if name == "clean":
                print("[extract] clean 复用 S2 clean_paired 缓存，不重提取")
                continue
            cache_path = os.path.join(data_dir, f"cache_{name}.npz")
            if os.path.exists(cache_path) and not args.force:
                print(f"[extract] 已有缓存，跳过 {name}: {cache_path}")
                continue
            print(f"[extract] ==== {name} ====\n  ops={COND_SPEC[name]}", flush=True)
            t0 = time.time()
            cc = extract_condition(name, stems, label_names, y_te)
            np.savez_compressed(cache_path, **cc)
            print(f"[extract] {name} 完成，用时 {time.time() - t0:.0f}s -> {cache_path}",
                  flush=True)

    # ---------------- analyze ----------------
    if args.stage in ("all", "analyze"):
        if not os.path.exists(S2_CLEAN):
            print(f"[analyze] 缺 clean_paired 缓存：{S2_CLEAN}")
            return
        all_names = ["clean"] + COMBO_NAMES
        missing = [c for c in all_names
                   if not os.path.exists(os.path.join(
                       data_dir if c != "clean" else os.path.dirname(S2_CLEAN),
                       f"cache_{c}.npz"))]
        if missing:
            print(f"[analyze] 缺缓存，跳过：{missing}")
            return
        models = EnvModels()
        caches = {"clean": {k: v for k, v in
                            np.load(S2_CLEAN, allow_pickle=True).items()}}
        for c in COMBO_NAMES:
            z = np.load(os.path.join(data_dir, f"cache_{c}.npz"), allow_pickle=True)
            caches[c] = {k: z[k] for k in z.files}
        clean_cache = caches["clean"]
        c_stems = [str(s) for s in clean_cache["stems"]]
        c_y = clean_cache["y"].astype(np.int64)
        if list(c_stems) != stems[:len(c_stems)]:
            print("[analyze] clean_paired 里的 clip 顺序和当前 split 不一致，停")
            return
        if any(len(caches[c]["verdict"]) != len(c_stems) for c in all_names):
            print("[analyze] 各条件缓存条数不一致，停")
            return
        stems, y_te = (stems[:len(c_stems)] if args.limit else c_stems), \
                      (y_te[:len(c_stems)] if args.limit else c_y)
        n = len(stems)

        results, rows = {}, []
        for c in all_names:
            results[c] = evaluate_condition(caches[c], y_te, classes, models, clean_cache)
            rows += make_clip_rows(c, stems, y_te, caches[c], models, clean_cache)

        res = {
            "meta": {
                "script": "activity_demo/eval_env_degradation.py",
                "track": "FYP A2.5 environment robustness (light + heavy combined pixel degradations)",
                "date": "2026-12-18 light tier; 2026-12-19 heavy tier added",
                "tiers": {"light": LIGHT_NAMES, "heavy": HEAVY_NAMES},
                "tier_of": TIER_OF,
                "data": "activity_demo/data/sequences/activity_data.npz (300 self-recorded clips)",
                "n_clips": int(len(y)), "n_test": int(len(te)),
                "split": "stratified random, seed=42, test_size=0.25 (same as train/train_lstm/A2.*)",
                "clean_paired_reused": "results/image_degradation_20261216/data/cache_clean.npz (same 75 clips, same traversal as S2; tracker state caveat applies, see S2 README)",
                "detector": "yolo11s-pose.pt, make_backend('yolo') defaults, one fresh backend per condition, 75 clips in filename order",
                "feature_pipeline": "extract_keypoints.crop_and_resample (24 frames) + features.compute_features (36-d), unchanged",
                "models": MODEL_NAMES,
                "model_descriptions": MODEL_LABELS,
                "a24": "RF (A2.2 missing-aware, seed42) + LSTM+mask (A2.3, seed42); w_rf(m)=0.5+0.5*clip((m-0.30)/(0.50-0.30),0,1); m=1-visible/(24*17); visibility=(|x|+|y|>1e-6)",
                "conditions": {
                    "clean": "reused S2 clean_paired",
                    **{c: [list(op) for op in COND_SPEC[c]] for c in COMBO_NAMES},
                },
                "condition_notes": {
                    "dim_blur": "light: indoor dim + defocus/dirty lens",
                    "dim_noise": "light: low light + webcam sensor noise, additive Gaussian sigma=10 (0-255)",
                    "warm_dim": "light: warm indoor lamp color cast (BGR gains 0.75/0.90/1.12) + 0.85 brightness",
                    "lowres_jpeg": "light: 0.5x area downscale then bilinear upscale + JPEG q=30",
                    "dim_patch_lower": "light: brightness 0.55 + gray patch over knees/ankles (same geometry as S2 patch_lower) + JPEG q=25",
                    "stack_mild": "light: four mild ops stacked: brightness 0.60 + blur sigma=1.5 + noise sigma=8 + JPEG q=30",
                    "stack_heavy": "heavy: bright 0.35 + blur 3.0 + noise 18 + JPEG q15 + lowres 0.5x (five-op cheap legacy camera)",
                    "dark_blur": "heavy: bright 0.22 + blur 4.5 + JPEG q15 (very dark + strong defocus + heavy compression)",
                    "noise_lowres": "heavy: bright 0.30 + noise 28 + lowres 0.35x + JPEG q10",
                    "dim_patch_torso": "heavy: bright 0.40 + gray patch over torso (S2 patch_torso geometry) + blur 2.0 + JPEG q15",
                    "heavy_patch_lower": "heavy: bright 0.35 + patch_lower + blur 2.0 + noise 12 + JPEG q15",
                    "overexposed": "heavy: bright 1.9 + blur 2.0 + noise 8 + JPEG q25 (overexposure / glare direction; S2 only tested dimming)",
                    "stack_heavy_patch": "heavy: bright 0.35 + blur 2.5 + lowres 0.5x + patch_lower + JPEG q15 (heaviest combo)",
                },
                "determinism": "all ops deterministic except Gaussian noise; noise rng = np.random.default_rng(42) per condition, stepped once per processed frame in traversal order",
                "caveats": [
                    "same subject, same room, same clothing: synthetic combined degradations are closer to environment shift but NOT real environment proof",
                    "no ground-truth joint coordinates: shift is vs clean_paired YOLO output on the same frame, not true error",
                    "clean_paired differs from original stored pose_keypoints.csv on 14/75 clips (tracker state across 75-clip traversal); all degraded conditions are paired to clean_paired, not to the stored CSV",
                    "A2.4 weights were calibrated on feature-space missing ratio; heavy image degradation may push m above 0.30 via low-confidence joints, which is exactly the adaptive branch's intended regime",
                    "heavy-tier specs were smoke-checked on the first 4 test clips (only to confirm the YOLO/feature pipeline still produces features and not to tune by label/accuracy) and then frozen; they are synthetic extremes, not calibrated to any real camera",
                    "when heavy conditions drop coverage / answered clips, answered-clip macro-F1 is optimistic; the conservative unanswered-as-error columns must be read together",
                ],
            },
            "conditions": results,
        }
        with open(os.path.join(data_dir, "env_degradation_eval.json"), "w") as f:
            json.dump(res, f, indent=1)

        fields = ["condition", "clip", "label", "verdict", "n_feat", "n_proc",
                  "kp_conf_mean", "shift_median_sw", "missing_ratio_m", "w_rf"]
        for mname in MODEL_NAMES:
            fields += [f"pred_{mname}", f"correct_{mname}"]
        with open(os.path.join(data_dir, "env_degradation_clips.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)

        # ---- 终端汇总 ----
        hdr = (f"{'condition':<16s} {'verd':>5s} {'cov%':>5s} {'conf':>5s} {'m':>5s} "
               f"{'wRF':>5s} {'ENS':>6s} {'A24ad':>6s} {'A24fx':>6s} "
               f"{'unansENS':>8s} {'unansA24':>8s} {'shift':>6s}")
        print("\n" + hdr + "\n" + "-" * len(hdr))
        for c in all_names:
            r = results[c]
            md = r["models"]
            ms = r.get("missing") or {}
            sh = r.get("shift_vs_clean", {})
            print(f"{c:<16s} {r['n_verdict']:>3d}/{n:<2d} {100*r['frame_coverage']:>5.1f} "
                  f"{(r['kp_conf_mean'] or 0):>5.3f} "
                  f"{ms.get('joint_frame_missing_ratio_mean', float('nan')):>5.3f} "
                  f"{ms.get('w_rf_mean', float('nan')):>5.3f} "
                  f"{md['ENS']['macro_f1']:>6.3f} {md['A24_adaptive']['macro_f1']:>6.3f} "
                  f"{md['A24_fixed']['macro_f1']:>6.3f} "
                  f"{md['ENS']['macro_f1_unanswered_as_error']:>8.3f} "
                  f"{md['A24_adaptive']['macro_f1_unanswered_as_error']:>8.3f} "
                  f"{sh.get('joint_frame_median_sw', float('nan')):>6.3f}")
        print(f"\n[保存] {data_dir}/env_degradation_eval.json, env_degradation_clips.csv")


if __name__ == "__main__":
    main()
