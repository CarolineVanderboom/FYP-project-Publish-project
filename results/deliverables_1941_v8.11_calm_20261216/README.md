# 1941 录屏离线识别交付包（v8.11，calm display，2026-12-16）

本目录是给导师 Asad 的最终交付材料：**当时录屏的原始识别数据** + **按方案 1 重新渲染的离线回放视频** + 邮件草稿。

## 文件清单

| 文件 | 说明 |
|---|---|
| `multi_person_replay_1941_calm_v8.11.mp4` | **最终渲染版**（方案 1「calm display」）。153.9 s = 3 s 片头 + 146.4 s 录屏重跑 + 片尾摘要；1903 帧，1440×950，12.365 fps。与 `results/videos/multi_person_replay_1941.mp4` 同一份文件。 |
| `multi_person_live_1941.json` | **原始识别数据**（v8.11 `eval_multiperson_live.py --tag 1941` 逐帧落盘；0–132.6 s 计分窗口，1639 帧；含 `covered_hist / carry_pid_frames / kp_repaired_frames / pids / segs_by_side / id_events` 等）。 |
| `multi_person_live_eval_20261215.md` | v8.11 评测汇总（检出 / 跟踪 / 每人判定 / 逐段表 / 局限）。 |
| `audit_1941_v8.11_20261215.md` | v8.11 人工审计（5 条观感投诉逐条对账，注意其中"橙色"是当时旧渲染的图例，最终视频已按 calm display 改绿）。 |
| `email_to_Asad_draft.md` | 发给 Asad 的英文邮件草稿（要点：①实录版是即时摄像头识别；②只用 300 条自录样本重训、12-10 录屏不进训练集，在同一段实时录像上得到离线识别版本并达到多人识别指标）。 |

## 方案 1（calm display）改了什么 / 没改什么

- **只改显示层**：`activity_demo/render_multiperson_replay.py`（v3，2026-12-16）
  - 骨架所有线、点一律绿色实心（手腕仍红点）；`KeypointGuard` 整副顶替、局部补全、`PersonCarry` 漏检接力**不再染橙/画空心圈**。
  - 右上角固定灰底小角标：`skeleton: measured` / `repair P…` / `geom-held P…` / `carried P…`（可组合），诚实标注推断帧；标签 `[held]`、顶栏 `(+1 held)` 保留。
  - 片头/片尾图例同步更新。
- **完全未改**：`live_demo.py`、特征、RF/LSTM/upper_rf 模型、`eval_multiperson_live.py`、`multi_person_live_1941.json`、任何判定阈值/指标。重渲染后片尾统计逐项与 json 一致：
  - scored span 0–132.6 s：1639 帧，恰 2 人 **1608（98.1%）**，1 人 31，0 人 0；
  - P1 29 段 / P2 25 段，**2 个 ID、0 次切换**。
- **备份**：旧渲染脚本 `_backup/render_multiperson_replay_v8.11_orange_20261216.py`；旧橙色版视频 `_backup/multi_person_replay_1941_orange_v8.11_20261215.mp4`。
- **运行环境**：venv `.venv`；未重跑模型训练；原录屏 `~/Desktop/录屏2026-12-10 19.41.00.mov`（1.1 GB）仅只读评测、不进训练。

## 数据红线

- 训练只用 300 条自录 `activity_data.npz`（12-06 前录制，用户本人）；
- 12-10 19:41 录屏**只评测、不进训练/增强**；
- 模型仍是 v8.8 重训版（RF npz 1.000 / LSTM 0.973），v8.9–v8.11 未改模型/未重训。

## 复现命令

```bash
cd /Users/zhangyihan/FYP_Confidence_Pose
.venv/bin/python activity_demo/eval_multiperson_live.py \
  "/Users/zhangyihan/Desktop/录屏2026-12-10 19.41.00.mov" --tag 1941 --out results/metrics
.venv/bin/python activity_demo/render_multiperson_replay.py \
  "/Users/zhangyihan/Desktop/录屏2026-12-10 19.41.00.mov" --tag 1941 --score-until 132.6 \
  --out results/videos/multi_person_replay_1941.mp4
```

## SHA-256（前 20 位）

- mp4: `6b0661aa0bc5c7921605`
- json: `fb96fc26ba2d558b3ff6`
- eval md: `18907791f39cdf7b3a5f`
- audit md: `9d902a7e1a5e69d9859c`
