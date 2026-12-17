# 1941 录屏人工审计对账 —— v8.7 复跑结果（2026-12-15）

对应上一版审计 `results/audit_1941_20261215.md`（v8.6）。本轮按用户指令完成三件事并重训、重跑：

1. **受限 hold 补全**（`live_demo.py::_complete_keypoints`）：只补肘/腕/膝/踝；当前双肩必须实测；`HOLD_MAX_AGE` 150→24；新增 `HOLD_RADIUS`（elbow 2.4 / wrist 4.2 / knee 7.8 / ankle 11.0 × 尺子，300 样本 P99.5×1.15 标定），越界不补；肩/髋/头永不补。渲染只画实测点，不再画 inferred 补全点（`render_multiperson_replay.py`）。
2. **护栏加固**：`legs_fresh` 去掉髋、只认膝/踝，且贴边（`LEG_KP_BORDER=0.03`）不算 fresh；肩 y 行程窗口限定段内（`_seg_fidx0` 之后），阈值改为体尺归一化 `SHOULDER_TRIP_MIN_SW=0.5`（删旧绝对值 0.03）。
3. **重训**：`actions.py` 新增 `mask_head` / `mirror_lr` / `proportion_jitter`，RF/LSTM 各加 4 个全类增强块（每块 225 样本）。

**数据隔离**：训练只用 `activity_demo/data/sequences/activity_data.npz` 的 300 条自录样本（12-06 前录制，用户本人）。12-10 的 19:41 / 19:32 录屏**只做离线评测与人工审计，不进训练/增强**。

## 一、指标变化（v8.6 → v8.7）

| 口径 | v8.6 | v8.7 |
|---|---|---|
| npz 测试集 RF | 0.987 | **1.000** |
| npz 测试集 LSTM | 0.960 | **0.973**（squat recall 0.85，curl precision 0.94） |
| live 全量回归 ENS（`sim_live_check --all`） | 283/293 | **284/290**（RF 282、LSTM 285；段数 -3 为护栏截段边界微移，BAD 6 条全是模型低置信/错判，**无一条被腿护栏误拦**） |
| 1941 离线重跑：恰 2 人帧 | 95.1%（含终端段口径） | **1559/1810 = 86.1%**（0 人 9.4%，含 132.6s 后终端段 171 帧） |
| 1941 离线重跑：ID 切换 | 0 | **0**（2 个 pid，左右位稳定） |
| 1941 终判段（去重） | P1 21 / P2 21 | **P1 19 / P2 16**（总 40 条含 5 条 dup） |
| P2 `squat` 终判 / `pool-fail` | 6 / 1 | **1 / 11** |

## 二、用户 17 条问题逐条对账

时间为源时间（视频时间 = 源 + 3s 片头）。

| # | 用户看到的问题 | 源时间 | v8.6 | **v8.7 结果** | 结论 |
|---|---|---:|---|---|---|
| 1 | 0:19 P2 biceps curl 被误判 squat 79%（脚缺失、无 y 移动） | 15.53 | squat 0.794 | **uncertain（raw squat 0.844, pool-fail）** | ✅ 修复（不再硬判 squat） |
| 2 | 0:20 P2 右臂补成与左臂重叠 | 17.0 | 右腕 conf 0.93 的 YOLO 幻觉点（非补全） | 受限 hold 不涉及检测层；渲染不再画 inferred 点，补全不再跨屏拉线 | ⚠️ 非补全导致，检测层幻觉未变 |
| 3 | 0:22–25 arms_raised 全失败 | 20.38 / 21.67 | P1 curl 0.554 / P2 standing(routed) | P1 **biceps_curl 0.638**；P2 **uncertain（raw squat 0.856, pool-fail）** | ❌ 仍失败（模型类间混淆；P2 不再判 squat） |
| 4 | 0:29 P2 骨骼完全错乱（"蜘蛛"） | 26.5 | 肩点被 hold 旧位置 | 受限 hold：肩永不补、四肢只在半径内补；渲染只画实测点 | ✅ 机制消除（抽帧目检无蜘蛛） |
| 5 | P1/P2 shoulder press 识别全失败 | 全片 | P1 部分对、P2 curl | P1 @52.4 **shoulder_press 0.903**；P2 @58.2 **shoulder_press 0.468**（低置信）；P2 @53.7 curl 0.561 | ⚠️ 部分修复（P2 一次对但 0.468；53.7 仍误判） |
| 6 | 0:45 P2 biceps curl 仍误判 squat 79% | 41.08 | squat 0.738 | **biceps_curl 0.599** | ✅ 修复 |
| 7 | 0:51 arms_raised：P1 uncertain / P2 curl | 46.58 / 47.23 | P1 uncertain(pool-fail) / P2 curl 0.562 | P1 **uncertain（raw squat 0.724, pool-fail）**；P2 **biceps_curl 0.574** | ❌ 仍失败 |
| 8 | 0:57 press：P1 对 / P2 curl | 52.41 / 53.70 | P1 press 0.898 / P2 curl 0.556 | P1 **shoulder_press 0.903** / P2 **biceps_curl 0.561** | ⚠️ P1 对；P2 仍误判 |
| 9 | 1:01 jj：P1 no match / P2 press | 57.58 / 58.23 | P1 uncertain(raw jj 0.684) / P2 press 0.525 | P1 **jumping_jack 0.839** / P2 **shoulder_press 0.468** | ✅ P1 修复；P2 仍错（类对但置信低）；判定延迟仍在 |
| 10 | 1:07 squat：P1 对 / P2 uncertain | 62.92 / 63.57 | P1 squat 0.866 / P2 uncertain(squat 0.389) | P1 **squat 0.941** / P2 **squat 0.807** | ✅ 修复（无头增强后 P2 泛化改善） |
| 11 | P1 前 P2 后被遮挡时补全不合理乱飞 | 全片 | 无约束 hold | 受限 hold + 只画实测点 | ✅ 机制消除 |
| 12 | 1:18 curl：P1 对 / P2 错 | 74.57 / 75.05 | P1 curl 0.564 / P2 uncertain(press 0.375) | P1 该区间**无终判段**（62.9→80.6 间）；P2 **biceps_curl 0.547** | ❌ 未修复（P2 从 uncertain 变为错判 curl） |
| 13 | 全片 arms_raised 没有一个对的 | 全片 | 仅 113.06s P1 0.741 | 仍仅 **113.2s P1 arms_raised 0.713** | ❌ 未改善（1/全片）；附：1932 录屏 P2 @37.9 arms_raised 0.598 正确 |
| 14 | 1:59 前后 P2 骨骼消失几秒 | 111.85–114.03 | 幽灵过滤删（mean conf<0.35） | **幽灵过滤未改（不在 1+2+3 范围），仍消失** | ❌ 已知未修 |
| 15 | 2:01 P2 骨架变"蜘蛛"乱连 | 117.4–119.0 | 肩 hold 旧位 | 受限 hold 机制消除；该处 P2 终判 uncertain（122.9s, raw squat 0.602, pool-fail） | ✅ 骨架机制消除 |
| 16 | 2:10 P2 骨架乱飞 | 126.6–127.0 | 同上 | 同上；P2 @125.4 uncertain 0.893、@130.7 uncertain 0.617（均 pool-fail） | ✅ 骨架机制消除 |
| 17 | 整体："训练了什么狗屎模型" | — | — | 参考下节剩余失败项 | 部分修复 |

**其他变化（用户未点名但同片可见）**：P1 @5.3s uncertain 0.41 → **squat 0.90**；P1 @14.9s curl 0.816；P1 @80.6s curl 0.712；P2 @4.0s curl 0.55 → uncertain；P2 @36.2s squat 0.55 → uncertain；P2 @97.7s squat 0.83 → curl 0.54（routed-upper）；P2 @80.9s curl 0.56 → uncertain；P2 @108.7s squat 0.68 → uncertain；P1 @103.4s squat 0.47 → 0.62。

## 三、剩余失败项（诚实清单）

1. **P2（近处、头出画、腿出画、大体型）的识别仍差**：终判 16 段中 11 段是 `pool-fail` uncertain、4 段误判为 `biceps_curl`，只有 @63.6 squat 0.807 与 @58.2 press 0.468 两次命中。根因仍是训练分布只有用户一人、远处、全身；新增强（无头/比例）改善了 squat（0.389→0.807）但不足以补齐 P2。
2. **arms_raised 在 1941 全片仍只有 1 次正确**（113.2s P1 0.713）；0:22–25、0:51 两处均未认出。需要专门补 arms_raised 数据/检查与 curl 的特征可分性（T-pose 腕高、肘位置）。
3. **P2 骨架消失 111.8–114.0s**：幽灵过滤 `GHOST_CONF_MIN=0.35` 未动（不在本轮 1+2+3 范围），下一步可改为画面内点/中位数/高置信点数计分。
4. **判定延迟**：开合跳等动作要等 CALM 停稳（段长 ~25 帧≈2s）才出标签，P2 更长（段长 150 maxseg）；属事件驱动切段的固有延迟，不是识别不出。
5. **59s 附近 P1 无脊柱线**：该帧双肩 conf 低于特征门槛 0.3 → 整帧无特征，属另一机制（未处理）。
6. **0:57/1:18 等 P2 的 curl 误判**：模型类间混淆 + P2 分布外；不是护栏能拦的（手臂确实在动）。

## 四、产物与回退

- 视频（v8.7，纯实测骨架）：`results/videos/multi_person_replay_1941.mp4`（153.9s，1903 帧，1440x950）、`results/videos/multi_person_replay_1932.mp4`（171.3s，2159 帧）。
- 评测 JSON：`results/metrics/multi_person_live_1941.json`、`..._1932.json`（v8.7 覆盖；旧版在备份中）。
- 备份（v8.6 全量）：`_backup/activity_demo_v8.6_20261215_prefix/`。
- 训练报告：`activity_demo/results/train_report.md`（RF 1.000 / LSTM 0.973）。
- 手册：`项目手册.md` 已同步到 v8.7（§0/§5.3/§6.3/§6.4/§9/§12）。
