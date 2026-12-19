# A2.6 输入质量门控路由 + 警示（中文审核页见 `A2_6_review_zh.html`）

## 一句话
在推理最前面加 10 维无标签图像质量门控（只用训练 clips 的合成退化拟合）：
判为“重档画质”时把融合权重切向更稳的 A2.2 RF（`w_route → 1.0`），
同时输出“输入质量低（含原因）”与“可信度低（top1/margin/成员不一致）”两条警示。

## 关键数字（同一 75 条 test、A2.5 的 13 个组合退化条件）
- 门控：正常+轻档 0/525 误报（q_prob 最高 0.175 < 阈值 0.197）；重档 525/525 触发（最低 0.702）。
- 重档均值 macro-F1：ENS 0.702 → A2.4 0.726 → A2.6 0.837
  （5/7 高；overexposed 0.954 vs 0.988、stack_heavy_patch 0.891 vs 0.906 为代价；dark_blur 仍只有 0.344）。
- 正常/轻档 7 条件保持 1.000（门控 0 触发）。
- 警示：质量低 100% 罩住重档；conf_low 罩住 64/72
  个路由错误，正常/轻档误标 1–3 条/条件（都判对）。弃答变体覆盖太低，不推荐自动弃答。

## 文件
- `activity_demo/quality_gate.py`：10 维图像质量特征 + QualityMonitor（Logistic） + 原因标签。
- `activity_demo/eval_A2_6.py`：stats / fit / eval 三阶段；`--stage all` 可复现。
- `activity_demo/build_A2_6_report.py`：生成本页、英文结果、三联图、summary。
- `data/qstats_train.npz`（225 clips×14 条件统计）、`data/qstats_test.npz`（75×14）、
  `data/a2_6_eval.json`、`data/a2_6_clips.csv`、`models/quality_monitor.joblib`、`gate_train.json`。
- `figures/fig_A2_6_quality_gate.png`。

## 复现
```bash
.venv/bin/python activity_demo/eval_A2_6.py --stage all      # 统计约 6 分钟（12 进程）+ 拟合/评测 <1 分钟
.venv/bin/python activity_demo/build_A2_6_report.py
```

## 诚实局限
路由方向（低质量→RF）由 A2.5 在这套 test 上的观察启发，同套合成条件验证偏乐观；
合成门控间隔近完美，真实场景有灰区；过曝反例；dark_blur 仍弱；75 条 test、同人同屋同衣。

## 实时接入（2026-12-19，`live_ui/`）
- `activity_demo/quality_gate_live.py` + `live_demo.py`/`ui_demo.py`：`--model missing` 默认
  每帧量质量（≈1 ms）→ 最近 24 帧中位 → `q_prob≥阈值` 时 `w_route=1.0` 切 RF；HUD 橙红横幅
  `LOW INPUT QUALITY: <原因> (q=..) -> routing to RF` + 每人 `[low confidence]`
  （top1<0.60 / margin<0.20 / 成员 top1 不一致）；`--no-gate` 退回 A2.4。
- 在线 vs 离线全量核查（`eval_A2_6_online.py`，75×14=1050 clip-条件）：clip 级一致
  **1050/1050**；正常+轻档在线 low 0/525（仅 2 条瞬时窗口 low：low_frac 0.0003 / 0.0056）、
  重档 525/525；在线路由 macro-F1 与离线 A2.6 相同（重档 0.837 / 全 13 条件 0.912 / A2.4 0.726）。
- UI 端到端演示与截图见 `live_ui/README.md`、`stills/`、`demo_*_ui.mp4`。

