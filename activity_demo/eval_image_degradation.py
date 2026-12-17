# -*- coding: utf-8 -*-
"""
eval_image_degradation.py —— 图像级（像素级）退化鲁棒性评测（单独文件，不改主线）

== 为什么单独一个文件 ==
导师 2026-12-13 指南 §7 "Controlled degradation protocol" 的表格最后一行：
    Image-level degradation — Occluding patch, blur or reduced brightness;
    rerun YOLO, retain original clip labels.
Gate C 也要求 "realistic image-level validation"。item 4（eval_corruption.py）只做了
36 维特征空间退化（= 表格里的 Wrong coordinates 行），没有像素级退化。
本脚本只做像素级：**在 YOLO 之前改帧**，所以会连带触发检测器的漏检、置信度下降、
关键点漂移——这些是特征空间扰动模拟不出来的。
管线是分层的：
    取帧/抽帧 -> [PreprocessLayer 开关：退化 or 不退化] -> YOLO 骨骼提取
    -> 24 帧裁剪重采样 / 36 维特征 -> 冻结 RF/LSTM 分类
`PreprocessLayer` 是骨骼提取之前唯一的数据处理层：clean 时 `enabled=False` 原样放行，
退化时 `enabled=True` 在像素层按 spec 改帧；两种情况走完全相同的后续路径（控制变量）。
它与主线（live_demo / features / 两个模型 / 阈值 / activity_data.npz）完全解耦：
不 import live_demo，不重训，不改任何已交付文件；输出全部写到自己的目录。

== 固定变量（控制变量）==
- 数据：activity_data.npz 的 300 条自录里 test 折 75 条
  （与 train.py / train_lstm.py / eval_corruption.py 完全相同的 split：分层随机，
   seed=42，225/75；test 每类 8/12/13/16/18/8）。
- 检测器：同一个 yolo11s-pose.pt、同一套 make_backend("yolo") 默认设置；
  每个条件新建一个 backend，75 条按文件名排序依次过（与 extract_keypoints.py 一样
  共用一个带 tracker 的 backend；只跑 75 条而不是 300 条，所以 clean 条件与 CSV
  允许有极小的 tracker 起点差异，脚本会把 |clean - CSV| 最大差打出来供核对）。
- 下游：同一 24 帧裁剪/重采样（extract_keypoints.crop_and_resample）、同一 36 维
  特征（features.compute_features）、冻结的 rf_model.joblib + lstm_model.pt，
  集成 = 两概率平均（与 live_demo "both" 一致）。不重训、不调阈值。

== 自变量（确定性，无随机流）==
- clean                        原帧（作为配对基线 clean_paired）
- brightness  gain = 0.70 / 0.40 / 0.25     整帧乘增益（对齐 CW：1.00/0.75/0.40 思路）
- blur        sigma = 1.5 / 3.0 / 5.0 px    GaussianBlur
- patch       patch_torso / patch_lower     固定位置、固定大小、填灰 128 的遮挡片
                torso: 边长 0.28*H 的方块，中心 (0.53W, 0.48H) -> 约 15% 人体框面积
                lower: 边长 0.30*H 的方块，中心 (0.55W, 0.82H) -> 覆盖膝/踝区域
                （大小按 test 折 clean 关键点位置统计定：肩 y≈0.39H、髋 0.58H、
                  膝 0.74H、踝 0.88H、x 中位≈0.53–0.55W；0.35H 以上的躯干块会直接
                  把检测器打到漏检，粒度太粗，所以取 0.28H/0.30H）
- jpeg        quality = 15                 编码再解码（模拟低码率压缩）

== 指标（每个条件）==
- verdict 数 / answer rate：有效帧 >= MIN_FRAMES(6) 才出判定，否则记"无结论"
- frame coverage：有特征的帧 / 规则抽到的帧（检出+双肩锚点通过）
- macro-F1 / accuracy / 每类 recall（在出判定的 clips 上）
- macro-F1_unanswered_as_error：无结论 clips 按错处理（pred=-1），保守口径
- mean keypoint conf（resampled 24 帧上全部 17 点）
- 与 clean_paired 骨架的偏移（同一帧、同一关节，欧氏距离 / clean 肩宽）：
  median、p90、>0.5 肩宽占比；以及 conf>=0.9 的关节-帧里偏移 >0.5 肩宽的占比
  （这是 image-level 下"高置信但偏"的形态，Gate A 关心）
注意：自录数据没有关节 GT，所有"偏移"都是"相对 clean YOLO 输出的变化"，不是真误差。

== 输出（默认 results/image_degradation_20261216/）==
data/cache_<condition>.npz       extract 缓存（可 --stage analyze 重算，不用重跑 YOLO）
data/image_degradation_eval.json 全部指标
data/image_degradation_clips.csv 每 (condition, clip) 一行
figures/fig6_image_degradation.{png,pdf}

== 运行 ==
.venv/bin/python activity_demo/eval_image_degradation.py              # 全量（约 30 分钟）
.venv/bin/python activity_demo/eval_image_degradation.py --stage analyze
.venv/bin/python activity_demo/eval_image_degradation.py --only clean,bright_0.40 --limit 3   # 冒烟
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
sys.path.insert(0, ROOT)   # src.pose_backends
sys.path.insert(0, HERE)   # features / actions / extract_keypoints

DATA = os.path.join(HERE, "data", "sequences", "activity_data.npz")
KPT_CSV = os.path.join(HERE, "data", "sequences", "pose_keypoints.csv")
RAW_DIR = os.path.join(HERE, "data", "raw_actions")
MODEL_PATH = os.path.join(ROOT, "yolo11s-pose.pt")
RF_PATH = os.path.join(HERE, "models", "rf_model.joblib")
LSTM_PATH = os.path.join(HERE, "models", "lstm_model.pt")
DEFAULT_OUT = os.path.join(ROOT, "results", "image_degradation_20261216")

SEED, TEST_SIZE = 42, 0.25
SEQ_LEN = 24
FEAT_DIM = 36
PATCH_GRAY = 128

# name -> spec: None=clean; ("brightness", gain); ("blur", sigma); ("patch", kind); ("jpeg", quality)
CONDITIONS = [
    ("clean", None),
    ("bright_0.70", ("brightness", 0.70)),
    ("bright_0.40", ("brightness", 0.40)),
    ("bright_0.25", ("brightness", 0.25)),
    ("blur_1.5", ("blur", 1.5)),
    ("blur_3.0", ("blur", 3.0)),
    ("blur_5.0", ("blur", 5.0)),
    ("patch_torso", ("patch", "torso")),
    ("patch_lower", ("patch", "lower")),
    ("jpeg_15", ("jpeg", 15)),
]
COND_SPEC = dict(CONDITIONS)


# ----------------------------------------------------------------------------
# 数据 / 切分
# ----------------------------------------------------------------------------
def load_test_split():
    from sklearn.model_selection import train_test_split
    d = np.load(DATA, allow_pickle=True)
    y = d["y"].astype(np.int64)
    classes = [str(c) for c in d["classes"]]
    groups = [str(g) for g in d["groups"]]
    n_cls = len(classes)
    present = int((np.bincount(y, minlength=n_cls) > 0).sum())
    n_test = min(max(present, int(len(y) * TEST_SIZE)), len(y) - present)
    tr, te = train_test_split(np.arange(len(y)), test_size=n_test,
                              random_state=SEED, stratify=y)
    return tr, te, y, classes, groups


def load_kpt_csv(stems):
    """读 pose_keypoints.csv -> (n,24,17,3)，按给定 stems 顺序。"""
    want = set(stems)
    buf = {}
    with open(KPT_CSV) as f:
        r = csv.reader(f)
        head = next(r)
        assert head[:4] == ["sample", "label", "action", "frame"]
        for row in r:
            if row[0] not in want:
                continue
            buf.setdefault(row[0], {})[int(row[3])] = np.array(
                row[4:], dtype=np.float32).reshape(17, 3)
    return np.stack([np.stack([buf[s][t] for t in range(SEQ_LEN)]) for s in stems])


def clip_path(stem):
    for ext in (".mp4", ".mov", ".MP4", ".MOV"):
        p = os.path.join(RAW_DIR, stem + ext)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(stem)


# ----------------------------------------------------------------------------
# 像素级退化（确定性，无随机）
# ----------------------------------------------------------------------------
def _patch_rect(W, H, kind):
    if kind == "torso":
        side, cx, cy = int(round(0.28 * H)), 0.53 * W, 0.48 * H
    elif kind == "lower":
        side, cx, cy = int(round(0.30 * H)), 0.55 * W, 0.82 * H
    else:
        raise ValueError(kind)
    x0 = int(round(cx - side / 2))
    y0 = int(round(cy - side / 2))
    x0 = max(0, min(W - side, x0))
    y0 = max(0, min(H - side, y0))
    return x0, y0, x0 + side, y0 + side


def degrade(frame, spec):
    """frame: uint8 BGR (H,W,3)。返回退化后的 uint8 帧（不保证原地）。
    spec=None 是恒等（clean）分支，返回原帧。"""
    if spec is None:
        return frame
    import cv2
    kind, p = spec
    if kind == "brightness":
        return np.clip(frame.astype(np.float32) * float(p), 0, 255).astype(np.uint8)
    if kind == "blur":
        return cv2.GaussianBlur(frame, (0, 0), float(p))
    if kind == "patch":
        out = frame.copy()
        H, W = out.shape[:2]
        x0, y0, x1, y1 = _patch_rect(W, H, p)
        out[y0:y1, x0:x1] = PATCH_GRAY
        return out
    if kind == "jpeg":
        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(p)])
        if not ok:
            raise RuntimeError("jpeg encode failed")
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)
    raise ValueError(spec)


class PreprocessLayer:
    """骨骼提取（YOLO）之前唯一的数据处理层，带一个退化开关。

    数据流（整条评测管线固定为）：
        ok, frame = cap.read()            # 取帧 / 抽帧
        frame = pre(frame)                # <<< 本层：开关决定退化/不退化
        people = yolo.process_frame(frame)  # 骨骼提取
        feat = compute_features(...)      # 36 维特征 -> 冻结 RF/LSTM

    - 开关 enabled=False（clean 条件）：原样返回同一帧，不复制、不改像素；
    - 开关 enabled=True：按 spec 在像素层退化，之后才送 YOLO，因此检测器的
      漏检 / 置信度下降 / 关键点漂移会真实发生。
    开关是控制变量的一部分：clean 与所有退化条件走的是同一条取帧 -> 本层 ->
    YOLO -> 特征 -> 模型的代码路径，唯一差别就是本层的 enabled 和 spec。
    """

    def __init__(self, name, spec):
        self.name = name
        self.spec = spec
        self.enabled = spec is not None

    def __call__(self, frame):
        if not self.enabled:
            return frame
        return degrade(frame, self.spec)


# ----------------------------------------------------------------------------
# 阶段 1：对 75 条 test clips 重跑 YOLO（每个条件一个缓存 npz）
# ----------------------------------------------------------------------------
def extract_condition(name, stems, label_names, y_sub, limit=None):
    import cv2
    from src.pose_backends import make_backend
    from features import compute_features, kps_to_array
    from extract_keypoints import crop_and_resample, TARGET_FPS, MIN_FRAMES

    spec = COND_SPEC[name]
    pre = PreprocessLayer(name, spec)   # 骨骼提取前的开关层：clean=关，退化=开
    n = len(stems)
    X = np.zeros((n, SEQ_LEN, FEAT_DIM), dtype=np.float32)
    Kr = np.zeros((n, SEQ_LEN, 17, 3), dtype=np.float32)
    verdict = np.zeros(n, dtype=bool)
    n_feat = np.zeros(n, dtype=np.int32)
    n_proc = np.zeros(n, dtype=np.int32)

    yolo = make_backend("yolo", model_path=MODEL_PATH)   # 每个条件新建一个（干净 tracker 状态）
    todo = range(n if limit is None else min(n, limit))
    t0 = time.time()
    for i in todo:
        stem = stems[i]
        cap = cv2.VideoCapture(clip_path(stem))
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
            frame = pre(frame)          # 开关层：退化/不退化都在 YOLO 之前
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
# 阶段 2：指标 + 图
# ----------------------------------------------------------------------------
class Models:
    """RF + LSTM + 集成（概率平均）；只加载，不训练。"""

    def __init__(self):
        import joblib
        import torch
        self.clf = joblib.load(RF_PATH)
        ckpt = torch.load(LSTM_PATH, map_location="cpu", weights_only=False)
        from train_lstm import LSTMClassifier
        self.net = LSTMClassifier(
            input_dim=ckpt["input_dim"], hidden=ckpt["hidden"],
            num_classes=ckpt.get("num_classes", 6),
            num_layers=ckpt.get("num_layers", 1))
        self.net.load_state_dict(ckpt["state_dict"])
        self.net.eval()
        self.torch = torch

    def probs(self, X):
        p_rf = self.clf.predict_proba(X.reshape(len(X), -1))
        with self.torch.no_grad():
            p_lstm = self.torch.softmax(
                self.net(self.torch.from_numpy(X.astype(np.float32))), dim=1).numpy()
        return {"RF": p_rf, "LSTM": p_lstm, "RF+LSTM": (p_rf + p_lstm) / 2.0}


def _recalls(y_true, pred, labels):
    out = []
    for c in labels:
        m = y_true == c
        out.append(float((pred[m] == c).mean()) if m.any() else None)
    return out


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
        mean_conf = float(Kr[verdict][..., 2].mean())
        out["kp_conf_mean"] = mean_conf
        for mname, p in probs.items():
            pred = p.argmax(1)
            pred_full = np.full(n, -1, dtype=np.int64)
            pred_full[verdict] = pred
            out["models"][mname] = {
                "accuracy": float(accuracy_score(y_te[verdict], pred)),
                "macro_f1": float(f1_score(y_te[verdict], pred, labels=labels,
                                           average="macro", zero_division=0)),
                "per_class_recall": _recalls(y_te[verdict], pred, labels),
                "accuracy_unanswered_as_error": float((pred == y_te[verdict]).sum() / n),
                "macro_f1_unanswered_as_error": float(f1_score(
                    y_te, pred_full, labels=labels, average="macro", zero_division=0)),
            }
    else:
        out["kp_conf_mean"] = None
        for mname in ["RF", "LSTM", "RF+LSTM"]:
            out["models"][mname] = {
                "accuracy": None, "macro_f1": None,
                "per_class_recall": [None] * len(classes),
                "accuracy_unanswered_as_error": 0.0,
                "macro_f1_unanswered_as_error": 0.0,
            }

    # ---- 与 clean_paired 骨架的偏移（肩宽归一化）----
    base_v = clean_cache["verdict"].astype(bool)
    both = verdict & base_v
    if both.any():
        Kr_b = clean_cache["Kr"][both]
        Kr_c = Kr[both]
        sw = np.linalg.norm(Kr_b[..., 5, :2] - Kr_b[..., 6, :2], axis=-1)  # (m,24)
        sw = np.maximum(sw, 1e-4)[..., None]
        dev = np.linalg.norm(Kr_c[..., :2] - Kr_b[..., :2], axis=-1) / sw  # (m,24,17)
        out["shift_vs_clean"] = {
            "n_paired_clips": int(both.sum()),
            "joint_frame_median_sw": float(np.median(dev)),
            "joint_frame_p90_sw": float(np.quantile(dev, 0.90)),
            "frac_joint_frames_gt_0.5sw": float((dev > 0.5).mean()),
            "per_joint_median_sw": [float(v) for v in np.median(dev, axis=(0, 1))],
        }
        conf_c = Kr_c[..., 2]
        hi = conf_c >= 0.9
        if hi.any():
            out["shift_vs_clean"]["high_conf_frac_gt_0.5sw"] = float(
                (dev[hi] > 0.5).mean())
            out["shift_vs_clean"]["high_conf_share_of_gt_0.5sw"] = float(
                ((dev > 0.5) & hi).sum() / max(int((dev > 0.5).sum()), 1))
    return out


def make_clip_rows(cond, stems, y_te, cache, models, clean_cache):
    """每 (condition, clip) 一行，供后续配对分析/画图/复核。"""
    verdict = cache["verdict"].astype(bool)
    n = len(stems)
    pred = {}
    if verdict.any():
        probs = models.probs(cache["X"][verdict])
        pred = {k: p.argmax(1) for k, p in probs.items()}
    base_v = clean_cache["verdict"].astype(bool)
    both = verdict & base_v
    rows = []
    for i in range(n):
        r = {
            "condition": cond, "clip": stems[i], "label": int(y_te[i]),
            "verdict": int(verdict[i]),
            "n_feat": int(cache["n_feat"][i]), "n_proc": int(cache["n_proc"][i]),
            "kp_conf_mean": float(cache["Kr"][i, :, :, 2].mean()) if verdict[i] else "",
            "shift_median_sw": "",
        }
        if verdict[i] and both[i]:
            Kr_b = clean_cache["Kr"][i]
            sw = np.maximum(
                np.linalg.norm(Kr_b[:, 5, :2] - Kr_b[:, 6, :2], axis=-1), 1e-4)[:, None]
            dev = np.linalg.norm(cache["Kr"][i, :, :, :2] - Kr_b[:, :, :2], axis=-1) / sw
            r["shift_median_sw"] = round(float(np.median(dev)), 4)
        for mname in ["RF", "LSTM", "RF+LSTM"]:
            if verdict[i] and mname in pred:
                pos = int(np.searchsorted(np.flatnonzero(verdict), i))
                p = int(pred[mname][pos])
                r[f"pred_{mname}"] = p
                r[f"correct_{mname}"] = int(p == y_te[i])
            else:
                r[f"pred_{mname}"] = ""
                r[f"correct_{mname}"] = 0
        rows.append(r)
    return rows


def make_figure(results, cond_order, fig_dir, classes):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec

    plt.rcParams.update({"font.size": 8.2, "axes.titlesize": 8.8,
                         "axes.labelsize": 8.2, "legend.fontsize": 7.2,
                         "pdf.fonttype": 42, "ps.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False})
    COL = {"RF": "#0072B2", "LSTM": "#D55E00", "RF+LSTM": "#009E73"}
    MK = {"RF": "o", "LSTM": "s", "RF+LSTM": "^"}

    bright_names = ["clean", "bright_0.70", "bright_0.40", "bright_0.25"]
    blur_names = ["clean", "blur_1.5", "blur_3.0", "blur_5.0"]
    cat_names = ["clean", "patch_torso", "patch_lower", "jpeg_15"]
    y0, y1 = 0.85, 1.015

    fig = plt.figure(figsize=(10.4, 4.4))
    gs = GridSpec(2, 3, height_ratios=[3.1, 1.15], hspace=0.34, wspace=0.30)

    panels = [
        (bright_names, ["1.00", "0.70", "0.40", "0.25"], "(a) Brightness gain", "gain"),
        (blur_names, ["0", "1.5", "3.0", "5.0"], "(b) Gaussian blur", "sigma (px)"),
    ]
    for k, (names, xlab, title, xlabel) in enumerate(panels):
        ax = fig.add_subplot(gs[0, k])
        axc = fig.add_subplot(gs[1, k], sharex=ax)
        xs = list(range(len(names)))
        for mname in ["RF", "LSTM", "RF+LSTM"]:
            ys = [results[c]["models"][mname]["macro_f1"] for c in names]
            ax.plot(xs, ys, color=COL[mname], marker=MK[mname], ms=4.6, lw=1.5,
                    label=mname)
        ax.set_title(title)
        if k == 0:
            ax.set_ylabel("macro-F1 (answered clips)")
        ax.set_ylim(y0, y1)
        ax.grid(axis="y", ls=":", lw=0.5, alpha=0.7)
        ax.tick_params(labelbottom=False)
        ticks = [f"{l}\n{results[c]['n_verdict']}/{results[c]['n_clips']}"
                 for l, c in zip(xlab, names)]
        axc.set_xticks(xs)
        axc.set_xticklabels(ticks, fontsize=7.2)
        axc.tick_params(axis="y", labelsize=6.8)
        cov = [100 * results[c]["frame_coverage"] for c in names]
        axc.bar(xs, cov, width=0.52, color="0.74")
        for x, cv in zip(xs, cov):
            axc.text(x, cv + 2.0, f"{cv:.0f}", ha="center", va="bottom", fontsize=6.2,
                     color="0.30")
        axc.set_ylim(0, 118)
        axc.set_yticks([0, 50, 100])
        if k == 0:
            axc.set_ylabel("frame\ncov. (%)", fontsize=7.2)
        axc.set_xlabel(xlabel)

    # (c) patch / jpeg: grouped markers (no bars, so a non-zero y-range is honest)
    ax = fig.add_subplot(gs[0, 2])
    axc = fig.add_subplot(gs[1, 2], sharex=ax)
    xs = list(range(len(cat_names)))
    offs = {"RF": -0.16, "LSTM": 0.0, "RF+LSTM": 0.16}
    for j, mname in enumerate(["RF", "LSTM", "RF+LSTM"]):
        ys = [results[c]["models"][mname]["macro_f1"] for c in cat_names]
        ax.plot([x + offs[mname] for x in xs], ys, linestyle="none", marker=MK[mname],
                color=COL[mname], ms=5.0, label=mname)
    ax.set_title("(c) Occluding patch / JPEG")
    ax.set_ylim(y0, y1)
    ax.grid(axis="y", ls=":", lw=0.5, alpha=0.7)
    ax.tick_params(labelbottom=False)
    ticks = [f"{l}\n{results[c]['n_verdict']}/{results[c]['n_clips']}"
             for l, c in zip(["clean", "patch\ntorso", "patch\nlower", "jpeg\nq=15"],
                             cat_names)]
    axc.set_xticks(xs)
    axc.set_xticklabels(ticks, fontsize=7.2)
    axc.tick_params(axis="y", labelsize=6.8)
    cov = [100 * results[c]["frame_coverage"] for c in cat_names]
    axc.bar(xs, cov, width=0.52, color="0.74")
    for x, cv in zip(xs, cov):
        axc.text(x, cv + 2.0, f"{cv:.0f}", ha="center", va="bottom", fontsize=6.2,
                 color="0.30")
    axc.set_ylim(0, 118)
    axc.set_yticks([0, 50, 100])
    axc.set_xlabel("image-level condition")
    ax.legend(loc="lower left", frameon=False, ncol=3, columnspacing=0.9,
              handlelength=1.0, fontsize=6.9, borderaxespad=0.3)

    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(fig_dir, f"fig6_image_degradation.{ext}"),
                    bbox_inches="tight", dpi=200 if ext == "png" else None)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--stage", choices=["all", "extract", "analyze"], default="all")
    ap.add_argument("--only", default="", help="逗号分隔条件名（默认全部）")
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 条 clips（冒烟用，0=全部）")
    ap.add_argument("--force", action="store_true", help="忽略已有缓存重跑 extract")
    args = ap.parse_args()

    out_dir = os.path.abspath(args.out)
    data_dir = os.path.join(out_dir, "data")
    fig_dir = os.path.join(out_dir, "figures")
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)

    tr, te, y, classes, groups = load_test_split()
    stems = [groups[i] for i in te]
    label_names = [classes[i] for i in y[te]]
    y_te = y[te]
    if args.limit:
        stems = stems[:args.limit]
        label_names = label_names[:args.limit]
        y_te = y_te[:args.limit]
    n = len(stems)
    print(f"[数据] total={len(y)} clips; test={len(te)}; 本次跑 {n} clips; "
          f"每类 test={np.bincount(y[te], minlength=len(classes)).tolist()}")

    wanted = [c.strip() for c in args.only.split(",") if c.strip()] or [c for c, _ in CONDITIONS]
    for c in wanted:
        if c not in COND_SPEC:
            raise SystemExit(f"未知条件：{c}；可选：{[k for k, _ in CONDITIONS]}")

    # ---------------- extract ----------------
    if args.stage in ("all", "extract"):
        for name in wanted:
            cache_path = os.path.join(data_dir, f"cache_{name}.npz")
            if os.path.exists(cache_path) and not args.force:
                print(f"[extract] 已有缓存，跳过 {name}: {cache_path}")
                continue
            print(f"[extract] ==== {name} ====", flush=True)
            t0 = time.time()
            cc = extract_condition(name, stems, label_names, y_te)
            np.savez_compressed(cache_path, **cc)
            print(f"[extract] {name} 完成，用时 {time.time() - t0:.0f}s -> {cache_path}",
                  flush=True)

    # ---------------- analyze ----------------
    if args.stage in ("all", "analyze"):
        need = [c for c, _ in CONDITIONS]
        missing = [c for c in need if not os.path.exists(os.path.join(data_dir, f"cache_{c}.npz"))]
        if missing:
            print(f"[analyze] 缺缓存，跳过：{missing}")
            return
        models = Models()
        caches = {}
        for c in need:
            z = np.load(os.path.join(data_dir, f"cache_{c}.npz"), allow_pickle=True)
            caches[c] = {k: z[k] for k in z.files}
        clean_cache = caches["clean"]
        c_stems = [str(s) for s in clean_cache["stems"]]
        c_y = clean_cache["y"].astype(np.int64)
        if list(c_stems) != stems[:len(c_stems)]:
            print("[analyze] 缓存里的 clip 顺序和当前 split 不一致，停")
            return
        if any(len(caches[c]["verdict"]) != len(c_stems) for c in need):
            print("[analyze] 各条件缓存条数不一致，停")
            return
        stems, y_te = c_stems, c_y
        n = len(stems)

        # 透明诊断：clean_paired vs extract_keypoints 的 CSV 是否一致
        K_csv = load_kpt_csv(stems)
        v = clean_cache["verdict"].astype(bool)
        per_clip_diff = np.abs(clean_cache["Kr"][v] - K_csv[v]).reshape(int(v.sum()), -1).max(1)
        max_diff = float(per_clip_diff.max())
        n_diff = int((per_clip_diff > 1e-3).sum())
        print(f"[check] clean_paired verdict={int(v.sum())}/{n}; "
              f"clips differing from pose_keypoints.csv (>1e-3): {n_diff}/{int(v.sum())}; "
              f"max |Kr_clean - CSV| = {max_diff:.3f}")

        results = {}
        rows = []
        for c in need:
            results[c] = evaluate_condition(caches[c], y_te, classes, models, clean_cache)
            rows += make_clip_rows(c, stems, y_te, caches[c], models, clean_cache)

        cp_m = results["clean"]["models"]
        clean_pair_note = (
            "clean_paired re-runs YOLO on the 75 test clips only (one shared tracker backend, "
            "filename order). The original pose_keypoints.csv was extracted over all 300 clips "
            "with a persistent BoT-SORT tracker, so tracker state carried across clip boundaries "
            "makes a subset of clips differ slightly (resampling window shifts by 1-2 frames). "
            "Official clean macro-F1 on the stored split (eval_corruption.py): RF 1.000 / "
            "LSTM 0.973 / ENS 0.989; clean_paired here: RF %.3f / LSTM %.3f / ENS %.3f. "
            "All clean-vs-degraded contrasts below are paired against clean_paired (same "
            "traversal), not against the stored CSV."
            % (cp_m["RF"]["macro_f1"], cp_m["LSTM"]["macro_f1"], cp_m["RF+LSTM"]["macro_f1"])
        )
        res = {
            "meta": {
                "script": "activity_demo/eval_image_degradation.py",
                "data": "activity_demo/data/sequences/activity_data.npz (300 self-recorded clips)",
                "n_clips": int(len(y)), "n_test": int(len(stems)),
                "is_full_test_fold": bool(len(stems) == len(te)),
                "split": "stratified random, seed=42, test_size=0.25 (same as train.py/train_lstm.py)",
                "classes": classes,
                "test_per_class": {classes[i]: int((y_te == i).sum()) for i in range(len(classes))},
                "models": ["RF", "LSTM", "RF+LSTM (probability average), frozen"],
                "detector": "yolo11s-pose.pt, make_backend('yolo') defaults, one fresh backend per condition, 75 test clips in filename order",
                "feature_pipeline": "extract_keypoints.crop_and_resample (24 frames) + features.compute_features (36-d), unchanged",
                "conditions": {
                    "clean": "identity (paired baseline, re-run with same 75-clip traversal)",
                    "brightness": {"gain": [0.70, 0.40, 0.25], "op": "clip(pixel * gain, 0, 255)"},
                    "blur": {"sigma_px": [1.5, 3.0, 5.0], "op": "cv2.GaussianBlur(frame, (0,0), sigma)"},
                    "patch": {"patch_torso": "square side 0.28*H at (0.53W, 0.48H), fill gray 128 (~15% of person bbox area)",
                              "patch_lower": "square side 0.30*H at (0.55W, 0.82H), fill gray 128 (knees/ankles region)"},
                    "jpeg": {"quality": 15},
                },
                "determinism": "all degradations deterministic; no random seeds; YOLO inference deterministic",
                "clean_paired_vs_original_csv": {
                    "n_clips_differ_gt_1e-3": n_diff,
                    "n_clips_compared": int(v.sum()),
                    "max_abs_diff": max_diff,
                    "explanation": clean_pair_note,
                },
                "caveats": [
                    "no ground-truth joint coordinates: shift is vs clean YOLO output on the same frame, not true error",
                    "same subject, same room, same clothing; synthetic pixel degradation is not real environmental shift",
                    "unanswered clips (fewer than MIN_FRAMES=6 valid frames) are reported separately and also counted as errors in *_unanswered_as_error",
                ],
            },
            "conditions": results,
        }
        with open(os.path.join(data_dir, "image_degradation_eval.json"), "w") as f:
            json.dump(res, f, indent=1)

        fields = ["condition", "clip", "label", "verdict", "n_feat", "n_proc",
                  "kp_conf_mean", "shift_median_sw",
                  "pred_RF", "correct_RF", "pred_LSTM", "correct_LSTM",
                  "pred_RF+LSTM", "correct_RF+LSTM"]
        with open(os.path.join(data_dir, "image_degradation_clips.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)

        # ---- 终端汇总 ----
        hdr = (f"{'condition':<12s} {'verdict':>7s} {'cov%':>5s} {'conf':>5s} "
               f"{'F1_RF':>6s} {'F1_LST':>6s} {'F1_ENS':>6s} {'accAll':>6s} "
               f"{'shift_med':>9s} {'hi_conf>0.5':>11s}")
        print("\n" + hdr)
        print("-" * len(hdr))
        for c in need:
            r = results[c]
            m = r["models"]
            sh = r.get("shift_vs_clean", {})
            print(f"{c:<12s} {r['n_verdict']:>3d}/{n:<3d} {100*r['frame_coverage']:>5.1f} "
                  f"{(r['kp_conf_mean'] or 0):>5.3f} "
                  f"{m['RF']['macro_f1']:>6.3f} {m['LSTM']['macro_f1']:>6.3f} "
                  f"{m['RF+LSTM']['macro_f1']:>6.3f} "
                  f"{m['RF+LSTM']['accuracy_unanswered_as_error']:>6.3f} "
                  f"{sh.get('joint_frame_median_sw', float('nan')):>9.3f} "
                  f"{sh.get('high_conf_frac_gt_0.5sw', float('nan')):>11.3f}")

        make_figure(results, need, fig_dir, classes)
        print(f"\n[保存] {data_dir}/image_degradation_eval.json, image_degradation_clips.csv")
        print(f"[保存] {fig_dir}/fig6_image_degradation.pdf/.png")


if __name__ == "__main__":
    main()
