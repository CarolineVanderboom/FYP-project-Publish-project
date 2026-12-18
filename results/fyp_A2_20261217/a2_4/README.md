# A2.4 — 选型整合：缺失自适应融合（RF + LSTM+mask）接入 live/UI 管线

**FYP Track A · 2026-12-18** · 中文审核页：`A2_4_review_zh.html` · 英文技术版：`A2_4_results_en.md`

## 一句话

把 **A2.2 缺失增强 RF** 与 **A2.3 显式可见性 mask 的 LSTM** 融合，融合权重随窗口缺失比例自适应：
正常 / 普通缺失 0.5 / 0.5；当窗口约一半以上关节-帧缺失（m ≥ 0.5）时权重交给逐帧 RF。
3 seed 均值：clean **1.000**、S1 gap10 均值 **0.997**、最差格 **0.989**、
S3 p=.50 **0.986**（固定平均 0.972）、noise σ=.30 **0.972**、patch_torso **1.000**。
已接入 `live_demo.py` / `ui_demo.py` 的 `--model missing`；300 条自录回放 305/307（99.3%，v8.11 ENS 302/307）。

## 方法：选型 + 缺失自适应权重

选型依据（A2.3 3 seed）：主时序成员 LSTM+mask（S1 最差 0.993、noise 0.972、torso 0.996）；
RF 在极端随机缺失 S3 p=.50 最强（0.986 vs LSTM+mask 0.968）；
Transformer 怕坐标噪声不入选；TCN 与 LSTM+mask 打平但噪声/异常略差，不作主成员。

```
m    = 1 − (可见关节-帧数 / (24 × 17))       # 关节不可见 → xy 两列精确为 0
w_rf = 0.5 + 0.5 · clip((m − 0.30) / (0.50 − 0.30), 0, 1)
p    = w_rf · p_RF + (1 − w_rf) · p_LSTM_mask
```

- m 的实测分布：clean 中位 0.00、最大 0.17；S1 最大 0.27（w_rf 恒 0.5）；
  S3 p=.25 窗口均值 ≈0.27；S3 p=.50 均值 ≈0.51（0.44–0.62 → w_rf≈1）。
- 默认部署：单 seed42（RF 14.5 ms + LSTM+mask 0.3 ms ≈ **16 ms/窗口**）。
- 可选：`MissingAwareFusion(seeds=(42,43,44))` 3-seed 概率平均（≈46 ms/窗口），指标略好
  （S1 worst 0.993 / S3 .50 0.988 / outlier 0.987）。

## 关键结果（macro-F1 @ 75 test）

| 方案（3 seed 均值） | Clean | S1 m gap10 | S1 w gap10 | S3 p=.10 | S3 p=.25 | S3 p=.50 | noise .30 | outlier .20 | patch_torso |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RF (A2.2) | 0.971 | 0.977 | 0.970 | 0.976 | 0.983 | 0.986 | 0.829 | 0.973 | 0.946 |
| LSTM+mask (A2.3) | 1.000 | 0.998 | 0.993 | 0.989 | 0.994 | 0.968 | 0.972 | 0.974 | 0.996 |
| RF+LSTM+mask 固定 0.5 | 1.000 | 0.997 | 0.989 | 0.994 | 0.993 | 0.972 | 0.972 | 0.982 | 1.000 |
| **RF+LSTM+mask 自适应 ★** | **1.000** | **0.997** | **0.989** | **0.994** | **0.993** | **0.986** | **0.972** | **0.982** | **1.000** |
| RF+LSTM+mask 自适应（3-seed） | 1.000 | 0.999 | 0.993 | 0.997 | 0.995 | 0.988 | 0.971 | 0.987 | 1.000 |

S3 p=.50 逐 seed 固定→自适应：0.972→0.984 / 0.969→0.987 / 0.975→0.987；seedavg 0.975→0.988。
525 个评测条目（逐条件集×start/seed）：自适应 13 条高、1 条低 0.0003、其余逐位相同。

## 整合验证

- `activity_demo/fusion_missing.py`：`MissingAwareFusion`（`probs(X)` / `predict(w)` / `explain(w)`）；
  `load_missing_aware_predictor()` 供 `live_demo.load_predictor("missing")` 使用。
- `live_demo.py` / `ui_demo.py`：`--model` 增加 `missing`（默认 both/rf/lstm 行为不变）；
  顺手修 `--debug` 落盘在段长不等时的 `np.stack` 崩溃（改 object array）。
- 识别逻辑（PersonTracker / 阈值 / 护栏 / 门控）未改，只换模型与融合。
- UI 回放冒烟（`review_reel.mp4`，`--no-window --debug`）：3 终判段 standing .607 / arms_raised .988 /
  jumping_jack .936（both 同 3 段：.617 / .792 / .896）。其余 3 段因短拼接片切镜重置（both 相同）。
- 300 条自录回放（`sim_live_check.py --all --a2-4`，同一 PersonTracker 切段）：

| 预测器 | 正确/段 | 准确率 |
|---|---:|---:|
| RF 冻结 | 300/307 | 97.7% |
| LSTM 冻结 | 300/307 | 97.7% |
| ENS 冻结（v8.11） | 302/307 | 98.4% |
| **A2.4 缺失融合** | **305/307** | **99.3%** |

A2.4 改对：`squat_021`、`biceps_curl_030`、`biceps_curl_047`；剩余错段 `arms_raised_013`、`squat_012`（ENS 也错）。

## 诚实记录

- 权重阈值（0.30/0.50）是在同一 75 条 test 的评测上定的 → S3 p=.50 的 +0.012~0.018 属乐观估计（≈1 clip），
  3 seed 同向；需 12-10 录屏 / 新数据确认。
- 自适应只在 m≥0.30 起作用，其余条件与固定平均逐位相同（无副作用）。
- 坐标"错"（S1b outlier）不是"缺"：部分 seed 融合比 RF 低最多 0.024，mask 看不出错误坐标。
- 仍是同人同房间自录、合成置零、75 test；真实环境鲁棒性未测（下一步，待审核）。

## 复现

```bash
cd /Users/zhangyihan/FYP_Confidence_Pose
.venv/bin/python activity_demo/eval_A2_4.py            # 3 seed + seedavg → eval_*.json
.venv/bin/python activity_demo/build_A2_4_report.py    # 审核页 + 图 + CSV/JSON
.venv/bin/python activity_demo/sim_live_check.py --all --a2-4
.venv/bin/python activity_demo/ui_demo.py --model missing \
  --source results/ui_recordings/review_reel.mp4 --no-window --debug
```

## 文件

| 文件 | 说明 |
|---|---|
| `A2_4_review_zh.html` | 中文审核页（结论 + 候选对比 + 权重 + 完整评测 + 回归 + 局限） |
| `A2_4_results_en.md` | 英文技术版结果（报告素材） |
| `figures/fig_A2_4_selection_fusion.{pdf,png}` | 三联图：S3 曲线 / 权重曲线 / 候选对比 |
| `a2_4_long.csv` / `a2_4_summary.json` | 长表 / 机器可读汇总 |
| `eval_{missing,missing_seed43,missing_seed44,seedavg}.json` | 3 seed + seedavg 完整评测输出 |
| `a2_4_integration.json` | 延迟实测 + UI 冒烟记录 |
| `live_regression_log.txt` | 300 条回放回归日志（rf/lstm/ens/a2_4） |
| `activity_demo/fusion_missing.py` | 缺失自适应融合模块（部署预测器） |
| `activity_demo/eval_A2_4.py` | A2.4 评测脚本 |
| `activity_demo/build_A2_4_report.py` | 报告 / 图生成 |
