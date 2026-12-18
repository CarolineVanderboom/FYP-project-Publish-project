# A2.5 — 环境鲁棒性：轻量组合像素退化（2026-12-18）

对应 FYP 线清单 A2.5（环境鲁棒性）。与 S2 单轴像素退化（`results/image_degradation_20261216/`）互补：本轮把 2–4 个轻/中档退化叠加，在 YOLO 之前改帧；clean 配对基线复用 S2 的 `clean_paired` 缓存。同时评测冻结基线（RF/LSTM/ENS）与 A2.4 缺失自适应融合（seed42，部署默认）。

## 6 个组合条件

| 条件 | 组合操作（按顺序） |
|---|---|
| dim_blur | 亮度 ×0.50 → 高斯模糊 σ=2.0（室内偏暗 + 镜头虚/脏） |
| dim_noise | 亮度 ×0.45 → 高斯传感器噪声 σ=10（暗光 + 摄像头噪点） |
| warm_dim | BGR 增益 (0.75, 0.90, 1.12) → 亮度 ×0.85（暖色灯偏色 + 略暗） |
| lowres_jpeg | 0.5× 降采样→放大 → JPEG q=30（低清摄像头/距离 + 压缩） |
| dim_patch_lower | 亮度 ×0.55 → 膝/踝灰块（同 S2 patch_lower）→ JPEG q=25 |
| stack_mild | 亮度 ×0.60 → 模糊 σ=1.5 → 噪声 σ=8 → JPEG q=30（四个轻档叠加） |

## 结果摘要（macro-F1 在出结论 clip 上）

| 条件 | 出结论 | 帧覆盖% | 缺失 m% | mean w_rf | 冻结 ENS | A2.4 固定 | A2.4 自适应 ★ |
|---|---|---|---|---|---|---|---|
| clean | 75/75 | 96.1 | 1.8 | 0.500 | 0.989 | 1.000 | 1.000 |
| dim_blur | 75/75 | 96.0 | 2.2 | 0.500 | 0.989 | 1.000 | 1.000 |
| dim_noise | 75/75 | 96.1 | 2.0 | 0.500 | 0.989 | 1.000 | 1.000 |
| warm_dim | 75/75 | 96.1 | 1.9 | 0.500 | 0.989 | 1.000 | 1.000 |
| lowres_jpeg | 75/75 | 96.0 | 1.8 | 0.500 | 0.977 | 1.000 | 1.000 |
| dim_patch_lower | 75/75 | 95.7 | 3.9 | 0.500 | 0.961 | 1.000 | 1.000 |
| stack_mild | 75/75 | 96.1 | 1.9 | 0.500 | 0.989 | 1.000 | 1.000 |

- 冻结 ENS 最差：dim_patch_lower 0.961；A2.4 自适应 6 个条件全部 1.000（与固定 0.5/0.5 相同）。
- 相对冻结 ENS（自适应 − ENS）：dim+blur +0.011；dim+noise +0.011；warm+dim +0.011；lowres+jpeg +0.023；dim+patch+jpeg +0.039；stack_mild +0.011
- 像素退化诱导的窗口缺失 m 均值最高 3.9%（dim+patch+jpeg），逐 clip 最大 0.221；平均 w_rf 最高 0.500（dim+blur），0 条 clip 的 w_rf>0.5 —— 自适应分支未触发，A2.4 的 1.000 来自缺失增强重训成员（A2.4 LSTM+mask 单独全条件 1.000）。
- 组合叠加：dim_patch_lower 冻结 ENS 0.961、lowres_jpeg 0.977，低于 clean 0.989 与 S2 各轻单轴；帧覆盖 95.7–96.1%、全部 75/75 出结论。

## 局限（详见审核页 §5）

- 同一受试者/房间/衣服；合成组合退化 ≠ 真实环境证明（synthetic robustness is not proof）。
- 无关节 GT：偏移是相对 clean_paired YOLO 输出；clean_paired 与存储 CSV 有 14/75 条 tracker 差异（见 S2 README）。
- 仅 6 组预先指定的轻/中档组合，非全组合网格；噪声用固定 seed=42 按遍历帧序消耗。

## 复现

```bash
.venv/bin/python activity_demo/eval_env_degradation.py
.venv/bin/python activity_demo/eval_env_degradation.py --stage analyze
.venv/bin/python activity_demo/build_A2_5_report.py
```

## 文件

- `activity_demo/eval_env_degradation.py` — 唯一评测脚本（组合退化 + 提取 + 指标 + clip 长表）
- `data/cache_<condition>.npz` — 6 个组合条件 75 条提取缓存（X/Kr/verdict/stems/y）
- `data/env_degradation_eval.json` — 全部指标与条件定义、meta、caveats
- `data/env_degradation_clips.csv` — 每 (condition, clip) 一行：pred/correct / conf / m / shift
- `A2_5_review_zh.html` — 本审核页
- `A2_5_results_en.md` — 英文技术结果
- `a2_5_summary.json / a2_5_table.csv` — 机器可读汇总 / 平表
- `figures/fig_A2_5_env_degradation.{png,pdf}` — 三联图
- `README.md` — 目录说明与结果摘要
