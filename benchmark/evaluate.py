# -*- coding: utf-8 -*-
"""
evaluate.py —— 吃 run_benchmark 产出的长格式 CSV，出跨模型对比表

用法：
    .venv/bin/python benchmark/evaluate.py benchmark/results/*.csv

指标（就是我们定好的五维评分表里的四个数据维度）：
  det_rate    检出率：有人的帧里成功出点的帧占比
  jitter_std  抖动：相邻帧位移的标准差（越小越稳）
  spike%      乱飞占比：位移 > 3×中位数的帧占比（"飞"的量化）
  mean_conf   平均置信度：该点自报的可靠程度
  ms/frame    速度：每帧平均耗时（来自 .timing.csv）

对比只在两家共有的 13 个点（SHARED_KPTS）上做——只有两边都有的点才
有得比，这是公平对比的口径。点会按部位分组展示（肩/肘/腕/髋/膝/踝/鼻），
因为不同部位的可靠性本来就不同（你的破案数据：肩 0.99、手 0.44）。
"""

import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from pose_backends import SHARED_KPTS  # noqa: E402

# 部位分组（和之前破"手乱飞"案时的分组一致，方便对照）
GROUPS = {
    "nose":     ["nose"],
    "shoulder": ["left_shoulder", "right_shoulder"],
    "elbow":    ["left_elbow", "right_elbow"],
    "wrist":    ["left_wrist", "right_wrist"],
    "hip":      ["left_hip", "right_hip"],
    "knee":     ["left_knee", "right_knee"],
    "ankle":    ["left_ankle", "right_ankle"],
}


def load_results(pattern):
    """把一个或多个 run_benchmark 的 CSV 合并成一张长表。"""
    files = sorted(glob.glob(pattern)) if "*" in pattern else [pattern]
    # 排除 .timing.csv（它是耗时表，列结构不同，不能混进关键点长表）
    files = [f for f in files if "timing" not in os.path.basename(f)]
    dfs = [pd.read_csv(f) for f in files]
    return pd.concat(dfs, ignore_index=True), files


def per_person_metrics(df_model):
    """对出现帧数最多的那个人算各点抖动（单人视频就是唯一的人）。"""
    # 防御：一个都没检出的视频（比如 MediaPipe 在俯拍停车场 0 检出）
    # 空表透视会产出 object 类型的列，后面 isnan 直接崩——先在这里挡掉
    if len(df_model) == 0 or df_model["person_id"].nunique() == 0:
        return pd.DataFrame(), 0
    # 选主角：帧数最多的 person_id（避开跟踪器短命产生的碎片 ID）
    main_pid = (df_model.groupby("person_id")["frame_idx"]
                .nunique().idxmax())
    g = (df_model[df_model["person_id"] == main_pid]
         .pivot_table(index="frame_idx", columns="kp_name",
                      values=["x", "y", "conf"]))

    rows = []
    frame_ids = g.index.to_numpy()
    dt = np.diff(frame_ids)              # 相邻帧的帧号差（有跳帧时 >1）
    for kp in SHARED_KPTS:
        try:
            # astype(float)：CSV 读回的列偶尔是 object 类型，isnan 只认 float
            x, y = (g["x"][kp].to_numpy(dtype=float),
                    g["y"][kp].to_numpy(dtype=float))
            conf = g["conf"][kp].to_numpy(dtype=float)
        except KeyError:                 # 该模型没这个点（理论上不会，防御）
            continue
        valid = ~np.isnan(x)
        if valid.sum() < 5:
            continue
        # 帧间位移（归一化坐标的欧氏距离）
        dx, dy = np.diff(x), np.diff(y)
        disp = np.sqrt(dx ** 2 + dy ** 2)
        disp = disp[~np.isnan(disp)]
        med = np.median(disp) if len(disp) else np.nan
        rows.append({
            "kp": kp,
            "conf_mean": np.nanmean(conf),
            "jitter_std": np.nanstd(disp) if len(disp) else np.nan,
            "spike%": 100 * np.mean(disp > 3 * med) if med and med > 0 else np.nan,
            "max_jump": np.nanmax(disp) if len(disp) else np.nan,
            "frames": int(valid.sum()),
        })
    return pd.DataFrame(rows), len(frame_ids)


def main():
    pattern = sys.argv[1] if len(sys.argv) > 1 else "benchmark/results/*.csv"
    df, files = load_results(pattern)
    print(f"读入 {len(files)} 个文件: {[os.path.basename(f) for f in files]}")

    # 关键口径：按 (video_name, model) 两个维度分组。
    # 为什么不能只按 model 一层分：不同视频的 frame_idx 会撞号
    # （视频A的第100帧和视频B的第100帧是两回事），
    # 而且跨视频的"相邻帧位移"会把两段不相干的画面算成一次跳动，
    # 抖动指标直接报废。多视频评测必须先按视频切干净。
    results_dir = os.path.dirname(files[0]) if files else "benchmark/results"

    summary = []          # 总表（每 视频×模型 一行）
    detail_rows = []      # 分部位明细（每 视频×模型×部位 一行）

    for video_name, df_v in df.groupby("video_name"):
        for model_name, df_m in df_v.groupby("model"):
            n_frames = df_m["frame_idx"].nunique()

            # 找该视频该模型的 .timing.csv：它记录了"处理过的总帧数"，
            # 才是 det_rate 的分母（有些帧没人，长表里就没有那些帧）
            timing_file = os.path.join(
                results_dir, f"{video_name}__{model_name}.timing.csv")
            if os.path.isfile(timing_file):
                tm = pd.read_csv(timing_file)
                total_frames = len(tm)
                ms = tm["ms"].mean()
            else:
                total_frames, ms = n_frames, float("nan")
            det_rate = n_frames / max(total_frames, 1)

            det, _ = per_person_metrics(df_m)
            if det.empty:
                # 整段视频零检出：没有可算的指标，但这一行还是要留在表里
                # （"0% 检出"本身就是最重要的实验结果，不能静默消失）
                summary.append({
                    "video": video_name, "model": model_name,
                    "det_rate": f"{det_rate * 100:.1f}%",
                    "wrist_conf": "-", "wrist_jitter": "-", "wrist_spike%": "-",
                    "ms/frame": f"{ms:.0f}" if ms == ms else "-",
                    "n_frames": n_frames,
                })
                continue
            # 分部位聚合
            det["group"] = det["kp"].map(
                {k: g for g, ks in GROUPS.items() for k in ks})
            by_group = det.groupby("group")[
                ["conf_mean", "jitter_std", "spike%", "max_jump"]].mean()
            for grp, row in by_group.iterrows():
                detail_rows.append({
                    "video": video_name, "model": model_name, "group": grp,
                    **{k: round(float(v), 4)
                       for k, v in row.items()}})

            summary.append({
                "video": video_name,
                "model": model_name,
                "det_rate": f"{det_rate * 100:.1f}%",
                "wrist_conf": f"{by_group.loc['wrist', 'conf_mean']:.3f}"
                              if "wrist" in by_group.index else "-",
                "wrist_jitter": f"{by_group.loc['wrist', 'jitter_std']:.4f}"
                                 if "wrist" in by_group.index else "-",
                "wrist_spike%": f"{by_group.loc['wrist', 'spike%']:.1f}"
                                 if "wrist" in by_group.index else "-",
                "ms/frame": f"{ms:.0f}" if ms == ms else "-",
                "n_frames": n_frames,
            })

    # ---- 打印：总表 + 分视频分部位明细 ----
    print("\n===== 总对比表（每 视频×模型 一行）=====")
    print(pd.DataFrame(summary).to_string(index=False))

    # 视频多时明细太长，只打印一段示例（完整明细看落盘的 CSV）
    first_video = summary[0]["video"] if summary else None
    for video_name in ([first_video] if first_video else []):
        rows = [r for r in detail_rows if r["video"] == video_name]
        if rows:
            print(f"\n===== 示例明细：{video_name}（完整明细见落盘 CSV）=====")
            print(pd.DataFrame(rows).drop(columns=["video"]).to_string(index=False))

    # ---- 落盘 ----
    try:
        if not os.path.isdir("results/metrics"):
            os.makedirs("results/metrics")
    except FileExistsError:
        pass  # 某些沙箱/文件系统在目录已存在时也会抛这个，忽略
    out = "results/metrics/pose_backend_comparison.csv"
    pd.DataFrame(detail_rows).to_csv(out, index=False)
    print(f"\n明细已存: {out}")


if __name__ == "__main__":
    main()
