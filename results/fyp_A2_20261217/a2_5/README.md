# A2.5 — 环境鲁棒性：轻量 + 重档组合像素退化（轻档 2026-12-18 / 重档 2026-12-19）

对应 FYP 线清单 A2.5（环境鲁棒性）。与 S2 单轴像素退化（`results/image_degradation_20261216/`）互补：轻档 6 个条件（2–4 个轻/中档操作叠加）在 2026-12-18 首测；重档 7 个条件（极暗/强模糊/强噪声/低清低码率/躯干与下肢遮挡/过曝/最重叠加）在 2026-12-19 补齐，目标是找检测与融合的失效边界。全部在 YOLO 之前改帧；clean 配对基线复用 S2 的 `clean_paired` 缓存。同时评测冻结基线（RF/LSTM/ENS）与 A2.4 缺失自适应融合（seed42，部署默认）。

## 13 个组合条件

| 条件 | 档位 | 组合操作（按顺序） |
|---|---|---|
| dim_blur | 轻 | 亮度 ×0.50 → 高斯模糊 σ=2.0（室内偏暗 + 镜头虚/脏） |
| dim_noise | 轻 | 亮度 ×0.45 → 高斯传感器噪声 σ=10（暗光 + 摄像头噪点） |
| warm_dim | 轻 | BGR 增益 (0.75, 0.90, 1.12) → 亮度 ×0.85（暖色灯偏色 + 略暗） |
| lowres_jpeg | 轻 | 0.5× 降采样→放大 → JPEG q=30（低清摄像头/距离 + 压缩） |
| dim_patch_lower | 轻 | 亮度 ×0.55 → 膝/踝灰块（同 S2 patch_lower）→ JPEG q=25 |
| stack_mild | 轻 | 亮度 ×0.60 → 模糊 σ=1.5 → 噪声 σ=8 → JPEG q=30（四个轻档叠加） |
| stack_heavy | 重 | 亮度 ×0.35 → 模糊 σ=3.0 → 噪声 σ=18 → JPEG q=15 → 0.5× 低清（五重叠加） |
| dark_blur | 重 | 亮度 ×0.22 → 模糊 σ=4.5 → JPEG q=15（极暗 + 强虚焦 + 重压缩） |
| noise_lowres | 重 | 亮度 ×0.30 → 噪声 σ=28 → 0.35× 低清 → JPEG q=10（极暗 + 强噪 + 低清低码率） |
| dim_patch_torso | 重 | 亮度 ×0.40 → 躯干灰块（同 S2 patch_torso）→ 模糊 σ=2.0 → JPEG q=15 |
| heavy_patch_lower | 重 | 亮度 ×0.35 → 膝/踝灰块 → 模糊 σ=2.0 → 噪声 σ=12 → JPEG q=15 |
| overexposed | 重 | 亮度 ×1.9 → 模糊 σ=2.0 → 噪声 σ=8 → JPEG q=25（过曝/逆光方向） |
| stack_heavy_patch | 重 | 亮度 ×0.35 → 模糊 σ=2.5 → 0.5× 低清 → 膝/踝灰块 → JPEG q=15（最重叠加） |

## 结果摘要（macro-F1 在出结论 clip 上）

| 条件 | 档位 | 出结论 | 帧覆盖% | 缺失 m% | mean w_rf | 冻结 ENS | A2.4 固定 | A2.4 自适应 ★ |
|---|---|---|---|---|---|---|---|---|
| clean | — | 75/75 | 96.1 | 1.8 | 0.500 | 0.989 | 1.000 | 1.000 |
| dim_blur | 轻 | 75/75 | 96.0 | 2.2 | 0.500 | 0.989 | 1.000 | 1.000 |
| dim_noise | 轻 | 75/75 | 96.1 | 2.0 | 0.500 | 0.989 | 1.000 | 1.000 |
| warm_dim | 轻 | 75/75 | 96.1 | 1.9 | 0.500 | 0.989 | 1.000 | 1.000 |
| lowres_jpeg | 轻 | 75/75 | 96.0 | 1.8 | 0.500 | 0.977 | 1.000 | 1.000 |
| dim_patch_lower | 轻 | 75/75 | 95.7 | 3.9 | 0.500 | 0.961 | 1.000 | 1.000 |
| stack_mild | 轻 | 75/75 | 96.1 | 1.9 | 0.500 | 0.989 | 1.000 | 1.000 |
| stack_heavy | 重 | 75/75 | 93.5 | 2.5 | 0.500 | 0.771 | 0.739 | 0.739 |
| dark_blur | 重 | 58/75 | 48.6 | 4.2 | 0.509 | 0.200 | 0.187 | 0.176 |
| noise_lowres | 重 | 59/75 | 51.1 | 1.4 | 0.500 | 0.527 | 0.515 | 0.515 |
| dim_patch_torso | 重 | 74/75 | 82.9 | 8.5 | 0.528 | 0.734 | 0.866 | 0.866 |
| heavy_patch_lower | 重 | 75/75 | 92.6 | 4.2 | 0.500 | 0.876 | 0.894 | 0.894 |
| overexposed | 重 | 75/75 | 95.9 | 1.8 | 0.500 | 0.960 | 0.988 | 0.988 |
| stack_heavy_patch | 重 | 75/75 | 84.1 | 6.6 | 0.500 | 0.849 | 0.906 | 0.906 |

- 轻档冻结 ENS：dim+blur 0.989；dim+noise 0.989；warm+dim 0.989；lowres+jpeg 0.977；dim+patch_low+jpeg 0.961；stack_mild 0.989；A2.4 自适应最低 1.000。
- 重档冻结 ENS 最差：dark+blur 0.200（出结论口径）/ 0.167（无结论计错）；A2.4 自适应重档最低 0.176（dark+blur），全部 13 条件最低 0.176。
- 相对冻结 ENS（自适应 − ENS，出结论口径）：dim+blur +0.011；dim+noise +0.011；warm+dim +0.011；lowres+jpeg +0.023；dim+patch_low+jpeg +0.039；stack_mild +0.011；stack_heavy -0.032；dark+blur -0.025；noise+lowres -0.012；dim+patch_torso+jpeg +0.133；heavy_patch_lower +0.018；overexposed +0.028；stack_heavy_patch +0.057
- 窗口缺失 m 均值最高 8.5%（dim+patch_torso+jpeg），逐 clip 最大 0.588（dim+patch_torso+jpeg / squat_014）；8 条 clip 的 w_rf>0.5（最高 1.000），mean w_rf 最高 0.528（dim+patch_torso+jpeg）——自适应权重只在少数重档触发（dim+patch_torso+jpeg 7 条、dark+blur 1 条），全 13 条件只改变 1 条 clip 的预测。
- 重档暴露 A2.4 反例：相对冻结 ENS 在 stack_heavy -0.032、dark+blur -0.025、noise+lowres -0.012 被反超；A2.2 RF 成员在 6/7 个重档强于 A2.3 LSTM+mask 成员（如 stack_heavy RF 0.935 vs LSTM+mask 0.703，noise_lowres 0.871 vs 0.515），但 0.5/0.5 融合被短板拖累，而 m 在噪声/低清/强模糊下几乎不涨，缺失权重无法切向 RF。重档失效边界：dark_blur 58/75 出结论、noise_lowres 59/75；最差冻结 ENS 0.200（dark_blur）。

## 局限（详见审核页 §5）

- 同一受试者/房间/衣服；合成组合退化 ≠ 真实环境证明（synthetic robustness is not proof）；重档是刻意压到失效边界的压力测试，不代表典型真实摄像头。
- 重档参数在首 4 条 test clip 上冒烟确认管线后冻结（未按标签/准确率调参），属对 test 的轻度接触；
- 无关节 GT：偏移是相对 clean_paired YOLO 输出；clean_paired 与存储 CSV 有 14/75 条 tracker 差异（见 S2 README）。
- 仅 13 组预先设计的组合（6 轻 + 7 重），非全组合网格；75 条 test，1 条 clip≈0.013 macro-F1，覆盖下降时出结论口径偏乐观，需与无结论计错口径同看。

## 复现

```bash
.venv/bin/python activity_demo/eval_env_degradation.py
.venv/bin/python activity_demo/eval_env_degradation.py --stage analyze
.venv/bin/python activity_demo/build_A2_5_report.py
```

## 文件

- `activity_demo/eval_env_degradation.py` — 唯一评测脚本（轻档 6 + 重档 7 条件 + 提取 + 指标 + clip 长表）
- `data/cache_<condition>.npz` — 13 个组合条件各 75 条提取缓存（X/Kr/verdict/stems/y）
- `data/env_degradation_eval.json` — 全部指标与条件定义、meta、caveats（轻档缓存）+重档
- `data/env_degradation_clips.csv` — 每 (condition, clip) 一行：pred/correct / conf / m / shift
- `A2_5_review_zh.html` — 本审核页
- `A2_5_results_en.md` — 英文技术结果
- `a2_5_summary.json / a2_5_table.csv` — 机器可读汇总 / 平表（含 tier 列）
- `figures/fig_A2_5_env_degradation.{png,pdf}` — 三联图（轻档 + 重档阴影区）
- `README.md` — 目录说明与结果摘要
