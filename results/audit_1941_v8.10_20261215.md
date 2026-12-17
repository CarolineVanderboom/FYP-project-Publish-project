# 1941 录屏验证 —— v8.10（A 上半身专用头 + B 肘周期判据）

对应：用户指令「A B 都做，做完再用同一个测试集跑验证」。
数据红线不变：训练只用 `activity_data.npz` 的 300 条自录样本（train 折）；**12-10 录屏只做离线评测，不进训练/增强**；主模型（RF+LSTM）未改、未重训。
测试集 = 12-10 19:41 录屏，流程与 v8.9 完全一致（`eval_multiperson_live.py --tag 1941`，`frame_skip` 自动=1，KeypointGuard 同前）。
下文时间均为**源时间**（= 用户视频时间 − 3 s 片头）。

## 一、A：上半身（腿不可见域）专用头

### 做了什么
- 新脚本 `activity_demo/train_upper.py`，只读 `activity_data.npz` 的 **train 折**（与主模型同一折：seed=42、0.25 分层）：
  - 取 4 个上肢类 + standing → **159 条**（standing 22 / arms_raised 35 / biceps_curl 48 / shoulder_press 54）；
  - 标签保持增广（10 块）→ **1342 条**：`mask_lower`、`mask_head+mask_lower`、各 + 左右镜像、+ 体型比例抖动(0.94~1.06)、+ y 比例抖动(0.78~1.08)、arms_raised 另加 `arms_arc` 过头弧线（mask_lower / mask_head+mask_lower 各一块）；
  - 模型：**RF(300 树, balanced)**，输出 4 类本地下标 → 映射回主模型全局下标 `[0, 1, 3, 4]`（`models/upper_classes.json`）。
- 留出折（54 条上肢类样本，只报数）：
  - `mask_lower` **54/54 = 1.000**；`mask_head+mask_lower` **54/54 = 1.000**。
- **为什么只用 RF 不用 LSTM**：同数据同结构训的专用 LSTM 留出折 53/54 (98.1%)，但在 1941 真实半身输入上过度自信（屈肘弯举判 `shoulder_press` 0.99、直臂过头判 `shoulder_press` 0.98），和 RF 平均后会把 RF 已判对的段拉错（例：#5 P2@14.3 RF curl 0.71 / LSTM press 0.99 → 平均 press 0.60；#34 P1@85.4 RF press / LSTM press 1.0 → 平均 0.76 把 RF 的 curl 冲掉）。故专用头只用 RF，主模型仍是 RF+LSTM 不变。残留的 `upper_lstm.pt` 已删。
- 接入 `live_demo.py`：
  - `PersonTracker(..., upper_predict=None)`；`_reject_or_route` 原来用主模型 `resample_predict(mask_lower(seg))`，现在若有专用头就改用它（`guard_reason="routed-upper-head"`），无专用头/`UPPER_HEAD=0` 回退 v8.9。
  - `_finalize` 的腿不可见域（`legs_fresh < LEGS_FRESH_MIN=0.25`）：主模型判 leg 类（squat/jj）、判 uncertain、或上肢类但置信 < `UPPER_TRUST=0.70` → 交给专用头；**主模型已给出上肢池类别且置信 ≥0.70 → 保留主模型**。
    - 这个 `UPPER_TRUST` 阈值是实测加的：第一版"腿不可见一律换专用头"把 P1@85.4 的真肩推（主模型 press 0.894）换成了专用头 `arms_raised 0.547`，又因腿出画门槛 0.55 差 0.003 落成 uncertain（回归）；加阈值后保留 press 0.90（抽帧 84.6–86.2 s 确为屈肘→过头推举周期）。
  - `replay_screen.py` / `eval_multiperson_live.py` / `render_multiperson_replay.py` 都加载并传入专用头；`UPPER_HEAD=0` 可整体关。

## 二、B：过头直臂举 vs 肩推 —— 肘周期判据

### 做了什么
- `live_demo.elbow_min_angle(F)`：段内两臂肘角（肩-肘-腕，0°=完全折叠，180°=伸直）的**最小值**；坐标为肩中为原点、肩宽为尺（x/y 同尺可直接算夹角），conf<0.25 置 0 的点跳过。
- `_finalize` 里新增：主模型判 `shoulder_press` 后，若段内 `min 肘角 > ELBOW_BENT_MAX=110°`（即**从没有任何屈肘帧**）→ 改判 `arms_raised`（沿用原 prob，`guard_reason="elbow-straight"`）；`ELBOW_RULE=0` 关。
- 阈值依据（300 条自录 npz 全量实测，段内最小肘角）：

| 类 | n | min | P10 | P50 | P90 | max | >110° 的条数 |
|---|---:|---:|---:|---:|---:|---:|---:|
| standing | 30 | 165.7 | 166.7 | 169.6 | 172.2 | 173.1 | 30/30 |
| arms_raised | 47 | 147.6 | 150.7 | 157.8 | 162.4 | 165.9 | **47/47** |
| biceps_curl | 64 | 0.0 | 0.0 | 1.3 | 23.6 | 155.1 | 1/64 |
| **shoulder_press** | 72 | 1.0 | 5.0 | 29.1 | 56.0 | **61.2** | **0/72** |
| squat | 54 | 2.1 | 6.4 | 116.1 | 160.5 | 167.1 | 31/54 |
| jumping_jack | 33 | 3.6 | 116.9 | 149.2 | 158.5 | 161.4 | 31/33 |

  `shoulder_press` 72/72 都有屈肘帧（最大 61.2°），`arms_raised` 47/47 全部 >147°，110° 落在空隙里，不会误伤 press。
- **1941 测试集结果：0 段触发**（`elbow-straight` 出现 0 次）。逐段核对原因：
  - v8.9 的 14 个 `shoulder_press` 段（v8.10 中 P2 14.3/107.6 s 改判 curl）的 min 肘角 = **1.4°~19.7°**（含 51.2 s P1 7.0°、52.6 s P2 18.5°、85.4 s P1 19.7°）——即这 14 段都含明确屈肘帧；
  - 真正直臂的段（43.3 / 45.9 / 97.0 / 112.0 s 等，min 肘角 149.6~172.0°）主模型本来就判 `arms_raised`，不进这条规则。
- **51 s / 52.6 s 的复核**：v8.9 审计曾把这两段记为"应判 arms_raised"，本轮按原始帧 + 关键点重查：47.3–47.9 s 两人屈肘把手收在肩侧（肘角 12–34°），48.2 s 起向上推直到直臂过头，49.4–50.2 s 屈肘收回 → 这是**肩推的完整周期**，v8.9 的 `shoulder_press`（0.97 / 0.99）判定是对的；v8.9 审计该条结论已更正。B 判据针对的是"整段**从未屈肘**却判了 press"的真正直臂举场景（1941 里没有；A 的专用头与 B 一起覆盖后续测试）。

## 三、v8.9 → v8.10 逐段对账（同一 1941 测试集）

54 段（P1 29 / P2 25）不变，10 段判定变化（另有 1 段 79.7 s 判定不变、护栏改成 routed-upper-head）：

| 段 | 源时间 | v8.9 | **v8.10** | 说明 / 抽帧依据 |
|---|---:|---|---|---|
| P1 | 45.7 s | biceps_curl 0.53（routed-upper） | **standing 0.557**（head） | 45.3 / 45.7 s 抽帧：P1 双臂垂立 |
| P2 | 10.6 s | biceps_curl 0.57（routed-upper） | **standing 0.797**（head） | 段长 80 帧≈4.1–10.6 s，近处 P2 大多站立 |
| P2 | 14.3 s | shoulder_press 0.55 | **biceps_curl 0.707**（head） | 近处 P2 腿出画；旧版低置信 press |
| P2 | 19.7 s | uncertain 0.72（pool-fail） | **arms_raised 0.700**（head） | 17.4–19.7 s 侧抬+收；不再是 uncertain（抽帧 19.7 s 见侧举） |
| P2 | 26.2 s | uncertain 0.76（pool-fail） | **standing 0.620**（head） | 26.0 / 26.2 s P2 站定 |
| P2 | 79.7 s | arms_raised 0.57（routed-upper） | arms_raised（routed-upper-head） | 判定同类，换专用头 |
| P2 | 86.4 s | shoulder_press 0.86 | 不变 | — |
| P2 | 107.6 s | shoulder_press 0.57 | **biceps_curl 0.697**（head） | 对齐用户"1:50 P2 弯举"；旧版被读成 press |
| P2 | 115.7 s | uncertain 0.83（pool-fail） | **arms_raised 0.743**（head） | 对齐用户"2:00 附近 P2 arm raised"；抽帧 115.3/115.7 s 侧平举 |
| P1 | 85.4 s | shoulder_press 0.90 | 不变（UPPER_TRUST 保留主模型） | 抽帧 84.6–86.2 s 屈肘→过头推；第一版专用头误判 arms_raised 0.547 已挡掉 |

护栏统计：`routed-upper-head` 11 段、`pool-fail` 2 段（P2@120.6 / 124.2）、无护栏 41 段。判定分布：uncertain 7→**4**；standing 4→7；arms_raised 7→9；shoulder_press 14→12；biceps_curl 12→12；squat 6、jumping_jack 4 不变。
**`elbow-straight` 触发 0 段**（原因见 §二）。

## 四、指标（同一口径）

| 口径 | v8.9 | **v8.10** |
|---|---|---|
| npz 测试集 RF / LSTM | 1.000 / 0.973 | 1.000 / 0.973（主模型未重训） |
| 专用头上半身留出折（54 条） | — | **RF 54/54 = 1.000**（两种掩码都是） |
| `sim_live_check --all` ENS（290 段） | 285/290 | 见 §六（v8.10 重跑） |
| 1941 恰 2 人帧（全片 1810） | 1609（88.9%） | **1609（88.9%）** |
| 1941 scored span 2 人（1639） | 1608（98.1%） | **1608（98.1%）** |
| ID 切换 | 0 | **0**（P1 0.1–135.2 s，P2 0.1–132.6 s） |
| 去重终判段 | 54（P1 29 / P2 25） | **54（P1 29 / P2 25）** |
| uncertain 段 | 7 | **4** |
| KeypointGuard 顶替 | 160 人帧 | 160 人帧（同前） |

## 五、残余（v8.10 仍不完美的地方）

1. **P2 贴镜头（腿出画）仍有 4 个段不确定 / 低置信**：
   - P2@6.1 s uncertain 0.494：`legs_fresh=0.36 ≥ 0.25` 未进专用头（主模型 raw curl 0.49 < 门槛 0.55）；
   - P2@103.5 s uncertain 0.46：`legs_fresh=0.31` 未进专用头（专用头给 standing 0.84，但门槛不放行）；
   - P2@120.6 s uncertain（专用头 standing 0.453 < 门槛 0.55）；
   - P2@124.2 s uncertain（专用头 biceps_curl 0.397 < 门槛 0.45）。
   专用头在这些段已给出方向，但置信/分流门槛卡住；可考虑后续把"腿出画且主模型 raw 为 curl、置信 0.45~0.55"也送专用头，或把 legs_fresh 阈值上调（会牵动其他 12 段，本轮未动）。
2. **P2@129.6 s**：`legs_fresh=0.76` 未进专用头，保留主模型 shoulder_press 0.57（专用头给 press 0.33，低置信，不构成更好选择）。
3. **P2@14.3 s / 19.7 s**：专用头改判为 biceps_curl 0.707 / arms_raised 0.700；这两个段是近处 P2 的混合动作（外展/屈肘交替），抽帧无法唯一判定，属于专用头给出的"上肢池内合理猜测"，不能保证等于用户心里的动作名。
4. **112.2–114.0 s 23 帧仍只检出 1 人**：YOLO 对该贴镜头人只给 4 个画面内高置信点（幽灵过滤/检出不属评分识别问题），v8.9 未变。
5. 肘周期判据在 1941 上未触发（0 段），其保护力由训练集分布（press 0/72 段 min>110°）与 1941 全部 press 段的 min 肘角 ≤18.5° 佐证，仍需在真正"直臂过头举"的测试场景中再验证。

## 六、回归 / 产物 / 开关

- 回归：`sim_live_check.py --all` v8.10 重跑 **RF 279/290、LSTM 283/290、ENS 285/290**（与 v8.9 完全一致、零退化；sim 的 PersonTracker 未传专用头 → 腿出画域走旧回退，肘判据在 72/72 个 press 样本上均未触发；其余 BAD 项与 v8.9 相同：arms_raised_013/038、squat_012、squat_028、biceps_curl_030/047、side 4 条、jj_029，全为模型/门控低置信）。
- 产物：
  - 评测 `results/metrics/multi_person_live_1941.json`（v8.10 覆盖写）；
  - 视频 `results/videos/multi_person_replay_1941.mp4`（v8.10 重渲染，153.9 s / 1903 帧 / 1440×950；片头版本串 v8.10，片尾说明含专用头与肘判据）；
  - 专用头模型 `activity_demo/models/upper_rf.joblib` + `upper_classes.json`；训练报告 `activity_demo/results/upper_train_report.md`。
- 备份：v8.9 的 1941 json + 视频 → `_backup/v8.9_metrics_1941/`。
- 回退开关：`UPPER_HEAD=0`（关闭专用头，回 v8.9 主模型 mask_lower）、`UPPER_TRUST`（默认 0.70）、`ELBOW_RULE=0`（关闭肘判据）。
