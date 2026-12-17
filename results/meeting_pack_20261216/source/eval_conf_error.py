# -*- coding: utf-8 -*-
"""
eval_conf_error.py —— Joint confidence vs joint error：Gate A 前置诊断（item 5）

== 要回答的问题（导师指南 Gate A）==
"高置信度的错误关节到底存不存在？confidence 能不能直接当误差条用？"
如果 confidence 已经很能预测误差，Idea 1（自适应关节可靠性）的前提就不成立；
如果高置信度关节照样会错，那么"用多线索重估可靠性"就有动机。

== 数据 ==
activity_demo/data/sequences/pose_keypoints.csv 的 test 折 75 条 clips（与分类器
同一折）x 24 帧 x 17 关节。只用中间帧 t=1..22（要算前后帧运动残差）→
75 x 22 x 17 = 28,050 个 joint-frame。
注意：自录数据**没有 hand-annotated ground truth**，所以"误差"只能用代理量，
两个互补的代理（都在"肩宽"单位下，与特征同一把尺子）：
  1) e_cross —— 跨估计器分歧：||p_YOLO - p_RTMPose|| / shoulder_width。
     RTMPose-S（rtmlib lightweight，COCO-17，完全不同的架构和训练数据）作为
     独立第二意见；分歧大 = 至少有一个错了。**它不是 GT**，是 proxy。
  2) e_kin   —— 时序运动学残差：||p_t - (p_{t-1}+p_{t+1})/2|| / shoulder_width，
     线性插值预测残差（与 Idea 1 的"运动预测残差"同一族）。快速动作的真运动
     也会贡献残差，所以它偏高是"不一致"，不全是"错误"。
阈值：τ = 0.5 肩宽 —— 取自本项目 benchmark 的 PCK_sw@0.5 容差（"落在半肩宽内
算对"），另报 0.25 / 1.0 做敏感性。

== 复现链 ==
阶段 extract：对 75 条 test clips 重跑一遍 YOLO（复刻 extract_keypoints.py 的
  抽帧/裁剪/重采样；并逐条核对重跑结果 == pose_keypoints.csv，容差 1e-4），
  同一批帧再跑 RTMPose，用同一套重采样下标插值到 24 帧。缓存到 npz（~3-5 分钟）。
阶段 analyze：纯统计 + 出图（秒级）。

== 输出 ==
<out>/data/conf_error_cache.npz        extract 缓存（Kr_yolo, Kr_rtm, seg_len...）
<out>/data/conf_error_joint_frames.csv 每 joint-frame 一行（clip, frame, joint, conf, e_cross, e_kin, sw）
<out>/data/conf_error_summary.json     分箱统计、AUROC、高置信错误占比、逐关节表
<out>/figures/fig5_joint_confidence_vs_error.{pdf,png}

== 运行 ==
.venv/bin/python activity_demo/eval_conf_error.py
.venv/bin/python activity_demo/eval_conf_error.py --stage analyze
.venv/bin/python activity_demo/eval_conf_error.py --force     # 强制重跑 extract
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

DATA = os.path.join(HERE, "data", "sequences", "activity_data.npz")
KPT_CSV = os.path.join(HERE, "data", "sequences", "pose_keypoints.csv")
RAW_DIR = os.path.join(HERE, "data", "raw_actions")
MODEL_PATH = os.path.join(ROOT, "yolo11s-pose.pt")
SEED, TEST_SIZE = 42, 0.25
SEQ_LEN = 24
NAMES = ["nose", "left_eye", "right_eye", "left_ear", "right_ear",
         "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
         "left_wrist", "right_wrist", "left_hip", "right_hip",
         "left_knee", "right_knee", "left_ankle", "right_ankle"]
SHORT = ["nose", "Leye", "Reye", "Lear", "Rear", "Lsh", "Rsh", "Lelb", "Relb",
         "Lwr", "Rwr", "Lhip", "Rhip", "Lkn", "Rkn", "Lank", "Rank"]
TAU_MAIN = 0.5          # PCK_sw@0.5 容差（肩宽单位）
TAU_SENS = [0.25, 0.5, 1.0]
CONF_BIN_EDGES = [0.0, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 0.995, 1.0001]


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
    """读 pose_keypoints.csv -> K (n,24,17,3)，按给定 stems 顺序。"""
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
    K = np.stack([np.stack([buf[s][t] for t in range(SEQ_LEN)]) for s in stems])
    return K


def stage_extract(out_dir, force=False):
    """按 extract_keypoints.py 的原始顺序（300 条按文件名排序、共用一个 YOLO backend）
    重跑一遍，保证每帧"是否检出人"的判定与训练 CSV 完全一致（BoT-SORT persist=True
    的 tracker 状态会跨 clip 影响低分框是否保留 —— 逐条新建 backend 反而对不上 CSV）。
    只对 test 折的 75 条 clip 额外跑 RTMPose 并缓存。
    """
    cache_path = os.path.join(out_dir, "data", "conf_error_cache.npz")
    if os.path.exists(cache_path) and not force:
        print(f"[extract] 已存在缓存，跳过：{cache_path}（--force 可重跑）")
        return
    import glob
    import cv2
    from src.pose_backends import make_backend
    from features import compute_features, kps_to_array
    from actions import label_from_filename
    from extract_keypoints import crop_and_resample, TARGET_FPS, MIN_FRAMES

    tr, te, y, classes, groups = load_test_split()
    test_stems = [groups[i] for i in te]
    test_pos = {s: k for k, s in enumerate(test_stems)}
    # 与 extract_keypoints.py 的 glob+sorted 完全相同的顺序
    all_paths = sorted(glob.glob(os.path.join(RAW_DIR, "*.mp4")) +
                       glob.glob(os.path.join(RAW_DIR, "*.mov")))
    all_stems = [os.path.splitext(os.path.basename(v))[0] for v in all_paths]
    K_csv_all = load_kpt_csv(all_stems)

    yolo = make_backend("yolo", model_path=MODEL_PATH)
    rtm = make_backend("rtmpose")

    n = len(test_stems)
    Kr_yolo = np.zeros((n, SEQ_LEN, 17, 3), dtype=np.float32)
    Kr_rtm = np.full((n, SEQ_LEN, 17, 3), np.nan, dtype=np.float32)
    seg_len = np.zeros(n, dtype=np.int32)
    n_kept = np.zeros(n, dtype=np.int32)
    v_fps_arr = np.zeros(n, dtype=np.float32)
    t0 = time.time()
    max_diff_test = 0.0
    mismatch_other = []
    rtm_missing = 0

    for k, path in enumerate(all_paths):
        stem = all_stems[k]
        label, label_name = label_from_filename(path)
        cap = cv2.VideoCapture(path)
        v_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        skip = max(1, int(round(v_fps / TARGET_FPS)))
        feats, kparrs, kept_frames = [], [], []
        idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            idx += 1
            if idx % skip != 0:
                continue
            people = yolo.process_frame(frame)
            if not people:
                continue
            f = compute_features(people[0]["keypoints"])
            if f is None:
                continue
            feats.append(f)
            kparrs.append(kps_to_array(people[0]["keypoints"]))
            kept_frames.append(frame)
        cap.release()
        if len(feats) < MIN_FRAMES:
            raise RuntimeError(f"{stem}: 有效帧太少 {len(feats)}，与 CSV 口径不一致")
        F = np.stack(feats)
        K = np.stack(kparrs)
        Fr, Kr, s, e, lo, note = crop_and_resample(F, K, label_name, SEQ_LEN)
        diff = float(np.abs(Kr - K_csv_all[k]).max())
        if stem in test_pos:
            i = test_pos[stem]
            max_diff_test = max(max_diff_test, diff)
            if diff > 1e-3:
                raise RuntimeError(f"{stem}: 重跑 keypoints 与 CSV 差 {diff:.2e}，停")
            Kr_yolo[i] = Kr
            seg_len[i] = e - s + 1
            n_kept[i] = len(feats)
            v_fps_arr[i] = v_fps
            # ---- RTMPose 同批 kept 帧 ----
            K_rtm = np.full((len(kept_frames), 17, 3), np.nan, dtype=np.float32)
            for j, fr in enumerate(kept_frames):
                ppl = rtm.process_frame(fr)
                if ppl:
                    K_rtm[j] = kps_to_array(ppl[0]["keypoints"])
                else:
                    rtm_missing += 1
            # 与 YOLO 完全相同的裁剪下标 s/e 和插值权重
            m = e - s + 1
            src = np.linspace(0, m - 1, SEQ_LEN)
            lo2 = np.floor(src).astype(int)
            hi2 = np.minimum(lo2 + 1, m - 1)
            w = (src - lo2)[:, None, None]
            Ks = K_rtm[s:e + 1]
            Kr_rtm[i] = Ks[lo2] * (1 - w) + Ks[hi2] * w
            print(f"  [test {i+1}/{n}] {stem}: kept={len(feats)} seg={seg_len[i]} "
                  f"({seg_len[i]/TARGET_FPS:.2f}s) maxdiff={diff:.1e} "
                  f"elapsed={time.time()-t0:.0f}s")
        else:
            if diff > 1e-3:
                mismatch_other.append((stem, diff))
        if (k + 1) % 50 == 0:
            print(f"  ... {k+1}/{len(all_paths)} clips scanned, elapsed={time.time()-t0:.0f}s")

    print(f"[extract] done {len(all_paths)} clips in {time.time()-t0:.0f}s; "
          f"max |rerun - csv| on test = {max_diff_test:.2e}; "
          f"non-test mismatches = {len(mismatch_other)} {mismatch_other[:3]}; "
          f"rtm missing frames = {rtm_missing}")
    print(f"[extract] segment length (frames @15fps): median={np.median(seg_len):.0f}, "
          f"p10={np.quantile(seg_len,0.1):.0f}, p90={np.quantile(seg_len,0.9):.0f}; "
          f"~{np.median(seg_len)/TARGET_FPS:.2f}s -> 1 resampled frame ~ "
          f"{np.median(seg_len)/TARGET_FPS/SEQ_LEN:.3f}s")
    np.savez(cache_path, stems=np.array(test_stems), Kr_yolo=Kr_yolo, Kr_rtm=Kr_rtm,
             seg_len=seg_len, n_kept=n_kept, v_fps=v_fps_arr,
             label=np.array([classes[yy] for yy in y[te]]),
             max_diff=float(max_diff_test), rtm_missing=int(rtm_missing),
             mismatch_other=len(mismatch_other))


def stage_analyze(out_dir):
    cache = np.load(os.path.join(out_dir, "data", "conf_error_cache.npz"),
                    allow_pickle=True)
    Kr = cache["Kr_yolo"]                    # (n,24,17,3)
    Kt = cache["Kr_rtm"]
    stems = [str(s) for s in cache["stems"]]
    n = len(stems)

    # 肩宽（归一化坐标，与特征同一把尺子）
    sw = np.linalg.norm(Kr[:, :, 5, :2] - Kr[:, :, 6, :2], axis=-1)   # (n,24)
    sw = np.maximum(sw, 1e-4)

    # 只用中间帧 t=1..22
    t_idx = np.arange(1, SEQ_LEN - 1)
    Kr_t = Kr[:, t_idx]                    # (n,22,17,3)
    Kt_t = Kt[:, t_idx]
    xyy = Kr_t[..., :2]
    xyr = Kt_t[..., :2]
    conf = Kr_t[..., 2]
    e_cross = np.linalg.norm(xyy - xyr, axis=-1) / sw[:, t_idx, None]  # (n,22,17) nan if rtm missing
    mid = 0.5 * (Kr[:, t_idx - 1, :, :2] + Kr[:, t_idx + 1, :, :2])
    e_kin = np.linalg.norm(xyy - mid, axis=-1) / sw[:, t_idx, None]

    valid = np.isfinite(e_cross)
    print(f"[analyze] joint-frames total={conf.size}  rtm-valid={valid.sum()} "
          f"({100*valid.mean():.2f}%)")

    # ---- 逐 joint-frame 表 ----
    rows = []
    for i in range(n):
        for ti, t in enumerate(t_idx):
            for j in range(17):
                rows.append((stems[i], int(t), NAMES[j],
                             float(conf[i, ti, j]),
                             float(e_cross[i, ti, j]) if valid[i, ti, j] else "",
                             float(e_kin[i, ti, j]),
                             float(sw[i, t])))
    with open(os.path.join(out_dir, "data", "conf_error_joint_frames.csv"), "w",
              newline="") as f:
        w = csv.writer(f)
        w.writerow(["clip", "frame", "joint", "conf", "e_cross", "e_kin", "sw"])
        w.writerows(rows)

    # ---- 统计 ----
    from scipy.stats import spearmanr
    from sklearn.metrics import roc_auc_score

    c = conf[valid].astype(np.float64)
    ec = e_cross[valid].astype(np.float64)
    ck = conf.ravel().astype(np.float64)
    ek = e_kin.ravel().astype(np.float64)
    summ = {
        "meta": {
            "clips": n, "frames_per_clip": int(len(t_idx)),
            "joint_frames_total": int(conf.size),
            "joint_frames_cross_valid": int(valid.sum()),
            "joints": NAMES,
            "conf_source": "YOLO11s-pose keypoint confidence (K over 24 resampled frames)",
            "e_cross": "||p_YOLO - p_RTMPose-S|| / shoulder_width (independent-estimator disagreement; NOT ground truth)",
            "e_kin": "||p_t - 0.5*(p_{t-1}+p_{t+1})|| / shoulder_width (temporal linear-interpolation residual)",
            "tau_main_sw": TAU_MAIN,
            "tau_sensitivity": TAU_SENS,
            "conf_bin_edges": CONF_BIN_EDGES,
            "segment_median_frames": int(np.median(cache["seg_len"])),
            "max_abs_diff_rerun_vs_csv": float(cache["max_diff"]),
            "rtm_missing_frames": int(cache["rtm_missing"]),
        },
        "overall": {},
    }
    for key, cc, ee, m in [("e_cross", c, ec, valid), ("e_kin", ck, ek, None)]:
        d = summ["overall"][key] = {}
        d["n"] = int(len(cc))
        d["spearman_conf_vs_err"] = float(spearmanr(cc, ee).statistic)
        for tau in TAU_SENS:
            err = ee > tau
            d[f"err_rate_tau{tau}"] = float(err.mean())
            if err.any() and (~err).any():
                # AUC = P(conf of erroneous joint < conf of reliable joint)
                d[f"auroc_conf_detects_err_tau{tau}"] = float(
                    roc_auc_score(err.astype(int), -cc))
            else:
                d[f"auroc_conf_detects_err_tau{tau}"] = None

    # 高置信度错误（用 e_cross, tau=0.5）
    hi = {}
    for thr in [0.8, 0.9, 0.95, 0.99]:
        m = c >= thr
        err = ec > TAU_MAIN
        hi[str(thr)] = {
            "n_joint_frames": int(m.sum()),
            "share_of_all_joint_frames": float(m.mean()),
            "err_rate_within": float(err[m].mean()) if m.any() else None,
            "share_of_all_erroneous": float((m & err).sum() / max(err.sum(), 1)),
            "mean_e_cross_within": float(ec[m].mean()) if m.any() else None,
        }
    summ["high_confidence_errors"] = hi

    # 分箱：conf bin -> n, median/mean/IQR e_cross, err rate, err rate e_kin
    bins = []
    for lo, hi_ in zip(CONF_BIN_EDGES[:-1], CONF_BIN_EDGES[1:]):
        m = (c >= lo) & (c < hi_)
        if not m.any():
            continue
        eb = ec[m]
        bins.append({
            "lo": lo, "hi": hi_, "n": int(m.sum()),
            "mean_conf": float(c[m].mean()),
            "median_e_cross": float(np.median(eb)),
            "q25_e_cross": float(np.quantile(eb, 0.25)),
            "q75_e_cross": float(np.quantile(eb, 0.75)),
            "mean_e_cross": float(eb.mean()),
            "err_rate_e_cross": float((eb > TAU_MAIN).mean()),
        })
    summ["bins_e_cross"] = bins

    # 逐关节
    per_joint = []
    for j, nm in enumerate(NAMES):
        mm = valid[:, :, j]
        cj = conf[:, :, j][mm].astype(np.float64)
        ej = e_cross[:, :, j][mm].astype(np.float64)
        kj = e_kin[:, :, j].ravel().astype(np.float64)
        per_joint.append({
            "joint": nm,
            "n": int(mm.sum()),
            "mean_conf": float(cj.mean()),
            "median_conf": float(np.median(cj)),
            "frac_conf_below_0.25": float((cj < 0.25).mean()),
            "median_e_cross": float(np.median(ej)),
            "p90_e_cross": float(np.quantile(ej, 0.9)),
            "err_rate_tau0.5": float((ej > TAU_MAIN).mean()),
            "median_e_kin": float(np.median(kj)),
            "spearman_conf_err": float(spearmanr(cj, ej).statistic),
        })
    summ["per_joint"] = per_joint
    summ["meta"]["segment_median_seconds_capture"] = float(np.median(cache["seg_len"]) / 15.0)

    with open(os.path.join(out_dir, "data", "conf_error_summary.json"), "w") as f:
        json.dump(summ, f, indent=1)

    # 控制台摘要
    ov = summ["overall"]["e_cross"]
    print(f"[e_cross] n={ov['n']}  spearman(conf,err)={ov['spearman_conf_vs_err']:.3f}")
    for tau in TAU_SENS:
        print(f"  tau={tau}: err_rate={ov[f'err_rate_tau{tau}']:.3f} "
              f"AUROC={ov[f'auroc_conf_detects_err_tau{tau}']}")
    for thr in ["0.8", "0.9", "0.95"]:
        h = hi[thr]
        print(f"  conf>={thr}: n={h['n_joint_frames']} within-err={h['err_rate_within']:.3f} "
              f"share_of_errs={h['share_of_all_erroneous']:.3f}")
    print("[e_kin] spearman=", round(summ["overall"]["e_kin"]["spearman_conf_vs_err"], 3),
          "err_rate tau0.5=", round(summ["overall"]["e_kin"]["err_rate_tau0.5"], 3))
    print("bin  n  mean_conf  med_e  err_rate")
    for b in bins:
        print(f"  [{b['lo']:.2f},{b['hi']:.2f}) n={b['n']:5d} conf={b['mean_conf']:.3f} "
              f"med={b['median_e_cross']:.3f} err={b['err_rate_e_cross']:.3f}")
    print("joint  med_conf  med_e  err_rate  spearman")
    for p in per_joint:
        print(f"  {p['joint']:15s} {p['median_conf']:.3f}  {p['median_e_cross']:.3f}  "
              f"{p['err_rate_tau0.5']:.3f}  {p['spearman_conf_err']:.3f}")

    make_figure(out_dir, c, ec, bins, per_joint, summ)


def make_figure(out_dir, c, ec, bins, per_joint, summ):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 9,
                         "axes.labelsize": 8.5, "legend.fontsize": 7.5,
                         "pdf.fonttype": 42, "ps.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig_dir = os.path.join(out_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    BLUE, ORANGE = "#0072B2", "#D55E00"

    fig, axes = plt.subplots(1, 3, figsize=(10.2, 2.9))

    # (a) scatter + binned median
    ax = axes[0]
    sub = np.random.RandomState(0).choice(len(c), size=min(6000, len(c)), replace=False)
    ax.scatter(c[sub], ec[sub], s=2.5, alpha=0.18, color=BLUE, linewidths=0)
    xs, med, q25, q75 = [], [], [], []
    for b in bins:
        m = (c >= b["lo"]) & (c < b["hi"])
        xs.append(b["mean_conf"]); med.append(b["median_e_cross"])
        q25.append(b["q25_e_cross"]); q75.append(b["q75_e_cross"])
    ax.plot(xs, med, color=ORANGE, marker="o", ms=4, lw=1.5, label="median (IQR)")
    ax.fill_between(xs, q25, q75, color=ORANGE, alpha=0.18, lw=0)
    ax.axhline(TAU_MAIN, color="grey", ls="--", lw=0.9)
    ax.text(0.03, TAU_MAIN * 1.12, "$\\tau$ = 0.5 sw", color="dimgrey", fontsize=7)
    ax.set_yscale("log")
    ax.set_ylim(0.003, 4)
    ax.set_xlim(0, 1.01)
    ax.set_xlabel("YOLO keypoint confidence")
    ax.set_ylabel("e$_{cross}$ = |p$_{YOLO}$ - p$_{RTM}$| / shoulder width")
    ax.set_title("(a) Confidence vs deviation from RTMPose-S")
    rho = summ["overall"]["e_cross"]["spearman_conf_vs_err"]
    ax.annotate(f"Spearman $\\rho$ = {rho:.2f}\nn = {summ['overall']['e_cross']['n']:,}",
                xy=(0.03, 0.92), xycoords="axes fraction", fontsize=7.2,
                va="top", ha="left")
    ax.legend(loc="lower left", frameon=False, handlelength=1.6)

    # (b) error rate by confidence bin with Wilson CI
    ax = axes[1]
    pos = np.arange(len(bins))
    rates = np.array([b["err_rate_e_cross"] for b in bins])
    ns = np.array([b["n"] for b in bins])
    z = 1.96
    p_hat = rates
    denom = 1 + z ** 2 / ns
    centre = (p_hat + z ** 2 / (2 * ns)) / denom
    half = z * np.sqrt(p_hat * (1 - p_hat) / ns + z ** 2 / (4 * ns ** 2)) / denom
    ax.errorbar(pos, centre * 100, yerr=half * 100, fmt="o", color=BLUE, ms=4.5,
                lw=1.4, capsize=2)
    overall = 100 * float((ec > TAU_MAIN).mean())
    ax.axhline(overall, color=ORANGE, ls="--", lw=1.0)
    ax.text(0.98, overall + 1.5, f"all = {overall:.1f}%", color=ORANGE,
            ha="right", va="bottom", fontsize=7.2)
    ax.set_xticks(pos)
    labels = []
    for k, b in enumerate(bins):
        if k == 0:
            labels.append(f"<{b['hi']:.2f}")
        elif b["hi"] > 1.0:
            labels.append(f"$\\geq${b['lo']:.2f}")
        else:
            labels.append(f"{b['lo']:.2f}–{b['hi']:.2f}")
    ax.set_xticklabels(labels, fontsize=6.3, rotation=40, ha="right",
                       rotation_mode="anchor")
    ax.set_xlabel("YOLO confidence bin")
    ax.set_ylabel("P(e$_{cross}$ > 0.5 sw)  [%]")
    ax.set_title("(b) Error rate by confidence bin")
    ax.set_ylim(0, max(85, float((centre + half).max() * 100) + 8))
    ax.grid(axis="y", ls=":", lw=0.5, alpha=0.7)

    # (c) per-joint error rate, sorted (bars), median confidence annotated
    ax = axes[2]
    order = np.argsort([p["err_rate_tau0.5"] for p in per_joint])
    rates = np.array([per_joint[k]["err_rate_tau0.5"] for k in order]) * 100
    labs = [SHORT[k] for k in order]
    mconf = [per_joint[k]["median_conf"] for k in order]
    ypos = np.arange(len(order))
    ax.barh(ypos, rates, height=0.68, color=BLUE, alpha=0.85)
    ax.set_yticks(ypos)
    ax.set_yticklabels(labs, fontsize=6.4)
    ax.set_xlabel("P(e$_{cross}$ > 0.5 sw)  [%]")
    ax.set_title("(c) Error rate per joint (median conf. in brackets)")
    ax.set_xlim(0, max(rates) * 1.55)
    for yp, rv, cf in zip(ypos, rates, mconf):
        ax.text(rv + max(rates) * 0.025, yp, f"[{cf:.2f}]", va="center",
                fontsize=5.9, color="0.35")
    ax.grid(axis="x", ls=":", lw=0.5, alpha=0.7)
    ax.set_axisbelow(True)

    fig.tight_layout(w_pad=1.4)
    fig.savefig(os.path.join(fig_dir, "fig5_joint_confidence_vs_error.pdf"),
                bbox_inches="tight")
    fig.savefig(os.path.join(fig_dir, "fig5_joint_confidence_vs_error.png"),
                dpi=200, bbox_inches="tight")
    print(f"[保存] {fig_dir}/fig5_joint_confidence_vs_error.pdf/.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "..", "results",
                                                  "meeting_pack_20261216"))
    ap.add_argument("--stage", choices=["all", "extract", "analyze"], default="all")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    out_dir = os.path.abspath(args.out)
    os.makedirs(os.path.join(out_dir, "data"), exist_ok=True)
    if args.stage in ("all", "extract"):
        stage_extract(out_dir, force=args.force)
    if args.stage in ("all", "analyze"):
        stage_analyze(out_dir)


if __name__ == "__main__":
    main()
