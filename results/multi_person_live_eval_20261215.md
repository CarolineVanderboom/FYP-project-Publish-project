# 多人实时演示 —— 真机双人录屏离线重放（2026-12-15，v8.11）

- **素材 = 最新一段 live demo 录屏**：`录屏2026-12-10 19.41.00.mov`（146.4 s，12.36 fps，1810 帧）。
  12-10 晚共三段录屏：18:18:31（525.6 s，含走动/坐下/终端，非干净 protocol）、19:32:12（163.8 s，早一批测试）、
  19:41:00（146.4 s，**最新**）。只交付 19:41；19:32 与更早的产物在 `_backup/earlier_test_1932/`（v8.8 数字，仅参考）。
  注（2026-12-19）：19:32 已在 v8.11 链上首次重跑（A4.1 同帧对账，`results/fyp_A4_20261219/a4_eval_1932.json`：73 段、both 去重 69 / missing 68、门控 0 帧、KP 顶替 199、carry 57），本页的 v8.8 参考数字仍作历史保留。
- **离线重放，管线与实时完全同一份代码**：`activity_demo/eval_multiperson_live.py` — 同一 `YoloPoseBackend`（YOLO11s-pose，
  `model.track`，`persist=True`）、同一幽灵过滤（v8.9 `is_ghost`：画面内 conf≥0.30 的点 <5 才判幽灵）、
  同一 `KeypointGuard`（几何体检，≤0.5 s 整副骨架顶替）、同一 **`PersonTracker`（v8.11）**、同一 RF+LSTM 集成与门控、
  同一上半身专用头（A，腿不可见域）与肘周期判据（B）。`FRAME_SKIP` 按录制 fps 自动：`≥20 → 2`，否则 `1`（本片 12.36→1 ≈ 12.4 Hz ≈ live 15 Hz）。
- **v8.11 改动（未改主模型、未重训、未动专用头；录屏只评测不训练）**：
  - **腕补全带**：腕的 hold 触发线 0.25→`WRIST_CONF_THR=0.30`（0.25–0.30 的腕以前既不补又过不了门控 → 红提示闪烁；修掉源 43.5–43.6 s 那 2 帧）；
  - **过头帧判据（`press-no-overhead`）**：`overhead_bent_frames(F)` 数段内"两臂最小肘角 >120° 且腕高于肩 0.4 尺子"的帧，终判 `shoulder_press` 且 oh < 2 → 改判 `biceps_curl`（训练集：press 71/72 oh≥2，curl 0/64、arms 0/47、standing 0/30）；
  - **显示优先级重写**：段进行中显示流式结果 `(ongoing)` / `listening`，不再挂上一段旧标签；`_update_rest`（双手垂立 >1.5 尺子连续 18 特征帧 ≈1.2–1.5 s）→ `standing`；
  - **`PersonCarry` 漏检接力**：跟踪中的人短暂漏检（<24 帧）时用最近骨架接力显示（全点 inferred→橙、`[held]`、顶栏 `(+k held)`），只影响显示不喂状态机；
  - **`KeypointGuard` `KP_RELEASE_CLEAN` 开关**（默认 1 = 与 v8.10 逐帧一致）。
- **数据隔离**：12-10 录屏仅评测；训练只用 300 条自录 `activity_data.npz`（12-06 前录制，用户本人）；主模型 v8.8 重训版未动。
- 逐帧落盘：`results/metrics/multi_person_live_1941.json`（`frame_skip: 1`，`kp_repaired_frames: 160`，`carry_pid_frames: 79`，`covered_hist`）。

## 0. 标注视频（给人看的）

- `results/videos/multi_person_replay_1941.mp4` — 153.9 s = 3 s 片头 + 146.4 s 全片 + 片尾卡；1903 帧，1440×950，纯黑画布（不含原录屏像素）。
- 由 `activity_demo/render_multiperson_replay.py` 渲染（与上面数字同管线、逐帧）。
- **v8.11 画面约定**：绿线+实心点 = 实测关键点（腕红点）；橙线+空心圈 = 补全 / KeypointGuard 顶替 / 漏检接力的推断点；
  面板：绿/黄/橙/红文字按置信度语义；`(ongoing)` = 进行中流式结果；`[held]` = 漏检接力骨架；红面板 `low conf (wrists hidden)` = 双腕不可见拒判；
  顶栏：`detected: n/2 (+k held) | ID: P1(L) P2(R) | switches: 0 | t = .. s | offline replay (v8.11)`；
  片尾摘要卡 = 检出统计 + 幽灵规则 + v8.11 三条新机制。

## 1. 检出（scored span = demo 窗口开着，0–132.6 s = 1639 帧）

| 口径 | 帧数 | 恰 2 人 | 1 人 | 0 人 |
|---|---:|---:|---:|---:|
| **19:41 scored span（0–132.6 s）** | 1639 | **1608（98.1%）** | 31（1.9%） | 0 |
| 19:41 全片（含 132.7–146.4 终端画面） | 1810 | **1609（88.9%）** | 63（3.5%） | 138（7.6%） |
| **含漏检接力 covered（全片）** | 1810 | **1664（91.9%）** | 32（1.8%） | 114（6.3%） |
| 19:41 scored span，v8.8（v8.9 之前） | 1639 | 1559（95.1%） | 80（4.9%） | 0 |
| 19:41 全片，v8.8 | 1810 | 1559（86.1%） | 81（4.5%） | 170（9.4%） |

检出与 v8.9/v8.10 完全一致（v8.11 未动检测/幽灵/跟踪）。从未出现 3 人及以上。
scored span 内单人片段：17.5–17.7 s（4 帧，YOLO raw=1）、77.1–77.2（2）、109.5（1）、111.9（1）、**112.2–114.0 s（23 帧）**——
最后一段是贴镜头那人只有 4 个画面内高置信点；v8.11 由 `PersonCarry` 全程接力显示（橙色 `[held]`）。

## 2. 跟踪 —— 2 个 ID，0 次切换

| person_id | 侧 | 存活 | 帧数 | 平均关键点 conf |
|---|---|---|---:|---:|
| P1 | L | 0.1–135.2 s | 1671 | 0.86 |
| P2 | R | 0.1–132.6 s | 1610 | 0.75 |

左右位 ID：0 次切换（L 1 段、R 1 段）。注意两人约 70 s 前后交换过左右站位，P1/P2 是**位置 ID**。

## 3. 每人判定（v8.11）

去重终判段：**54 段**（L 29 / R 25）。`KeypointGuard` 顶替 160 人帧（≈5% 人·帧）；`PersonCarry` 接力 79 人帧。
判定分布 v8.10 → v8.11：uncertain 4 → **4**；standing 7 → **6**；arms_raised 9 → **10**；shoulder_press 12 → **7**；biceps_curl 12 → **17**；squat 6；jumping_jack 4。
护栏：`routed-upper-head` 11 → **10**；`press-no-overhead` 0 → **5**；`pool-fail` 2（P2@120.6 / 124.2）；无护栏 41 → 37；`elbow-straight` 0。
概率 `p` = 终判概率；`len` = 段特征帧数（12.36 fps）。

左侧 P1（29 段）：

| @s | verdict | p | raw | len | 备注 |
|---:|---|---:|---|---:|---|
| 3.2 | squat | 0.85 | squat | 31 | |
| 13.7 | biceps_curl | 0.91 | biceps_curl | 33 | |
| 19.2 | arms_raised | 0.78 | arms_raised | 40 | |
| 24.9 | shoulder_press | 0.98 | shoulder_press | 44 | oh=9 保留 |
| 36.4 | shoulder_press | 0.58 | shoulder_press | 99 | oh=2 压线保留 |
| 37.8 / 39.4 | biceps_curl | 0.80 / 0.71 | biceps_curl | 16 / 35 | |
| 43.3 | arms_raised | 0.97 | arms_raised | 19 | |
| 45.7 | **arms_raised** | 0.89 | arms_raised | 49 | **v8.11**（v8.10: standing 0.67 routed-upper-head） |
| 51.2 | shoulder_press | 0.97 | shoulder_press | 49 | oh=16 保留 |
| 56.5 | jumping_jack | 0.76 | jumping_jack | 34 | |
| 61.7 | squat | 0.84 | squat | 37 | |
| 68.3 / 70.0 | standing | 0.58 / 0.65 | standing | 27 / 48 | 70.0 via head（同判） |
| 73.4 / 75.7 | biceps_curl | 0.79 / 0.79 | biceps_curl | 90 / 119 | |
| 78.2 | arms_raised (maxseg) | 0.96 | arms_raised | 150 | |
| 79.4 | standing | 0.68 | standing | 15 | via head（同判） |
| 85.4 | shoulder_press | 0.90 | shoulder_press | 50 | oh=9；未动 |
| 89.3 | standing | 0.57 | standing | 16 | via head（同判） |
| 92.0 | biceps_curl | 0.73 | biceps_curl | 50 | |
| 97.0 | arms_raised | 0.97 | arms_raised | 39 | |
| 101.7 / 105.4 / 106.9 | biceps_curl | 0.66 / 0.81 / 0.71 | biceps_curl | 39 / 16 / 35 | |
| 112.0 | arms_raised | 0.82 | arms_raised | 43 | |
| 119.3 | shoulder_press | 1.00 | shoulder_press | 48 | oh=14 保留 |
| 123.2 | jumping_jack | 0.77 | jumping_jack | 28 | |
| 128.2 | squat | 0.78 | squat | 35 | |

右侧 P2（25 段）：

| @s | verdict | p | raw | len | 备注 |
|---:|---|---:|---|---:|---|
| 2.8 | biceps_curl | 0.62 | biceps_curl | 35 | |
| 6.1 | uncertain | 0.49 | biceps_curl | 25 | legs_fresh 0.36 未进 head |
| 10.6 | standing | 0.56 | squat | 80 | routed-upper-head |
| 14.3 | biceps_curl | 0.55 | shoulder_press | 32 | routed-upper-head |
| 19.7 | arms_raised | 0.72 | squat | 29 | routed-upper-head |
| 26.2 | standing | 0.76 | squat | 15 | routed-upper-head |
| 34.0 | squat | 0.48 | squat | 54 | 低置信 |
| 38.5 | **biceps_curl** | 0.76 | shoulder_press | 16 | **v8.11** press-no-overhead（oh=0；v8.10: press 0.76） |
| 40.0 | **biceps_curl** | 0.56 | shoulder_press | 34 | **v8.11** press-no-overhead（oh=0；v8.10: press 0.56） |
| 45.9 | arms_raised | 0.95 | arms_raised | 36 | |
| 52.6 | shoulder_press | 0.99 | shoulder_press | 55 | oh=14 保留 |
| 57.0 | jumping_jack | 0.77 | jumping_jack | 28 | |
| 62.4 | squat | 0.70 | squat | 38 | |
| 72.5 | **biceps_curl** | 0.73 | shoulder_press | 16 | **v8.11** press-no-overhead（oh=0；v8.10: press 0.73） |
| 73.9 | **biceps_curl** | 0.59 | shoulder_press | 34 | **v8.11** 用户 1:19 投诉段（oh=0；v8.10: press 0.59） |
| 79.7 | arms_raised | 0.57 | squat | 41 | routed-upper-head |
| 86.4 | shoulder_press | 0.86 | shoulder_press | 55 | oh=17 保留 |
| 89.8 | jumping_jack | 0.75 | jumping_jack | 97 | |
| 96.8 | squat | 0.75 | squat | 48 | |
| 103.5 | uncertain | 0.46 | biceps_curl | 51 | legs_fresh 0.31 未进 head |
| 107.6 | biceps_curl | 0.57 | shoulder_press | 35 | routed-upper-head |
| 115.7 | arms_raised | 0.83 | squat | 57 | routed-upper-head |
| 120.6 | uncertain | 0.74 | squat | 97 | pool-fail |
| 124.2 | uncertain | 0.74 | squat | 142 | pool-fail |
| 129.6 | **biceps_curl** | 0.57 | shoulder_press | 29 | **v8.11** press-no-overhead（oh=0；v8.10: press 0.57） |

v8.10 → v8.11 逐段对账（6 段变化 + 其余 48 段不变）：`results/audit_1941_v8.11_20261215.md`。

## 4. 单人帧、红提示与漏检接力

- v8.8 及以前：17 点**平均** conf < 0.35 判幽灵 → 贴镜头人（头/踝出画，7 点低置信）均值 ~0.49 一抖就低于 0.35 → 被当背景删。
- **v8.9** `is_ghost()`：数画面内（0.02≤x,y≤0.98）且 conf≥0.30 的点，<5 才判幽灵（`GHOST_KP_CONF / GHOST_MIN_KPS / GHOST_MODE=mean` 回旧）。单人帧 81 → 63；剩余 23 帧（112.2–114.0）YOLO 本身只给 4 个画面内高置信点。
- **v8.11** `PersonCarry`：pid 仍存活但本帧漏检 → 用最近骨架接力显示（橙 `[held]`）≤24 帧；1941 覆盖 79 人帧（含 112.2–114.0 连续 23 帧），「含接力 2 人帧」91.9%。
- **v8.11 红提示（`low conf (wrists hidden)`）**：程序化扫视频，红标签区间从 v8.10 的 3 处 19 帧 → 2 处 17 帧
  （源 22.9–23.3 6 帧；源 131.1–131.9 11 帧=两人退场；源 43.5–43.6 的 2 帧被腕补全带消掉）。
  22.9–23.3 那 6 帧是 P1 抬臂扫过 P2 左肩（P2 左肩 conf 0.06–0.20 < 特征锚点门槛 0.30），按设计诚实拒判，见 audit §五.1。

## 5. 本测试的已知局限

- 两人相距 1.5–2 m、从不相交/遮挡——不是遮挡测试；唯一遮挡是 22.9–23.3 s 的手臂扫过肩，占 6 帧。
- P2 在 0–31 s 与 99–132 s 站得太贴镜头（头+腿出画）：v8.10 上半身专用头后多数段给出上肢池合理判定，
  但 P2@6.1 / 103.5 未进 head（legs_fresh 0.31–0.36）、@120.6 / 124.2 head 置信不够 → 4 段仍 uncertain；全身入镜仍是演示要求。
- 肘周期判据（B，`elbow-straight`）在 1941 上 0 段触发（14 段 press 都含屈肘帧，min 肘角 1.4–19.7°）；
  过头帧判据（v8.11 `press-no-overhead`）靠训练集分布（press 71/72 oh≥2、curl 0/64）与 1941 上 5 段改判验证，仍需在"真直臂过头举"测试场景复核。
- HUD 的 `(ongoing)` 是段内流式预测（每 3 特征帧刷新），终判在停稳/切段后给出；v8.11 只保证"进行中显示流式、不挂旧标签"。
- 525 s 的 18:18 录屏含走动/出画/坐下/终端 → 20 次 ID 切换，不作为干净双人测试；19:32 早批录屏在 v8.9–v8.11 期间未重跑（其 v8.8 产物在 `_backup/earlier_test_1932/`），2026-12-19 已在 A4.1 中首次在 v8.11 链上重跑（见 `results/fyp_A4_20261219/README.md`：73 段、判定差 6 等；仍不计入本页 v8.8 口径）。
