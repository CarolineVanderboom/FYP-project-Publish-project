# 1941 录屏复核 —— v8.9（2026-12-15 深夜）

对应：用户对 v8.8 逐条复核（11 条）+ 两个追问（"是不是 P2 站太靠边 / 补点是不是项目该做的"）。
数据红线不变：训练只用 `activity_data.npz` 的 300 条自录样本；**12-10 录屏仍只做离线评测，不进训练/增强**；本轮**没有重训模型**。
视频时间为用户口径（= 源时间 + 3 s 片头），下文表格两列都给。

## 一、根因（4 条，都可复现）

1. **回放时间基准错位（最大根因，解释了"动作和标签对不上/滞后"）**
   `live_demo.FRAME_SKIP=2` 是按 **30 fps 摄像头**（→15 特征帧/秒）设计的。12-10 录屏只有 **12.36 fps**，离线回放照搬 skip=2 只剩 **6.2 特征帧/秒** → 所有按"特征帧计数"的窗口被拉长 **2.4 倍**：`MAX_SEG=150` 帧 = 24 s（live 是 10 s）、`CALM_N=8` 帧 = 1.3 s（live 0.5 s）、`MERGE_GAP` / `REPEAT_GAP` 同理；相邻特征帧间隔 0.16 s（live 0.067 s）→ 帧间运动量被放大。
   后果：段吞并 2~4 个动作、播报晚十几秒——用户看到的"19s P2 不是 curl""25-27s P1 不是 press"很大一部分是**上一段/上上段的终判还挂在屏幕上**。
   修法：回放按录制 fps 选 skip（`rec_fps≥20→2`，否则 `1` → 12.4 Hz ≈ live 15 Hz）；`eval_multiperson_live.py` 新增 `--frame-skip`（默认自动），`render_multiperson_replay.py` 同步。**live 摄像头路径没动（仍 skip=2）。**

2. **幽灵过滤误删近处人（解释了 22–24s / 112–114s 的"闪动消失"）**
   旧判据 = 17 点**平均** conf ≥ 0.35。近处 P2 头出画（5 点 conf≈0.01~0.03）+ 踝/脚出画（2 点≈0.01），肩/肘/腕/髋全高置信时 17 点均值也只有 ~0.49，一抖跌破 0.35 就被当背景删掉（同期检测器 raw 一直 = 2）。
   修法：`is_ghost()` 改成数**画面内**（0.02≤x,y≤0.98）且 conf≥0.30 的点，**<5 才判幽灵**（`GHOST_KP_CONF=0.30 / GHOST_MIN_KPS=5 / GHOST_MODE=mean` 可回旧）。live/eval/render/replay_screen 四处同用。

3. **"骨骼乱飞 / 骨折"不是补全造成的**
   实测 v8.8 的 hold 补全只有 229 人帧且几乎全是膝/踝（左膝 156、右膝 81、左踝 65、右踝 65、**右肘 1、腕 0**）。画面里的乱飞/扭曲是 **YOLO 在 conf 0.9+ 下给出的几何崩坏**：肩宽塌缩（17.0→17.4s P2：0.32→0.13→0.05 肩宽）、手臂塌到肩旁（77.2–78.0s P2 上臂/前臂 0.33~0.40 肩宽；正常分布 P5≈0.64 / P95≈0.93）。
   修法：`KeypointGuard` 逐 pid 几何体检——肩宽/参考肩宽 ∈ [0.60,1.60]；肩中点帧间位移 ≤ 0.10（y 归一化）；上臂长/肩宽 ∈ [0.42,1.25]、前臂 ∈ [0.33,1.15]（仅当两个端点 conf≥0.5 才判）。坏帧 → 用**上次可信整副骨架**顶替（全部标 `inferred`，渲染画橙色），同一坏帧连续顶替 ≤ `SANITY_MAX_HOLD=6` 帧（≈0.5 s）后放行原始点；好帧更新参考（肩宽 EMA 0.85/0.15）。`KP_SANITY=0` 关闭。渲染恢复"绿=实测、橙=补全/顶替"。

4. **开合跳被肩 y 行程护栏误杀（解释了 P2 1:00 / 1:30 开合跳失败）**
   旧版肩 y 行程护栏对 squat 和 jj 都生效；实测 1941 P2 开合跳段肩 y 行程只有 **0.27 尺子**（P1 0.44），< 0.5 → 被拦成 pool-fail。修法：这条护栏**只拦 squat**，jj 的腿证据由 legs-unseen 护栏管。

## 二、改动清单（文件）

| 文件 | 改动 |
|---|---|
| `activity_demo/live_demo.py` | `is_ghost()` 新判据（GHOST_KP_CONF/GHOST_MIN_KPS/GHOST_MODE）；肩 y 护栏条件 `in LEG_ACTS` → `== "squat"`；新增 `KeypointGuard`（SANITY_* 常量）；主循环 `people = [... if not is_ghost(...)]`、`kps_fed, _held = kp_guard.apply(pid, kps, aspect)` 后 feed |
| `activity_demo/eval_multiperson_live.py` | `--frame-skip` 默认自动；`live_demo.FRAME_SKIP` 按录制帧率设定（evaluate 内）；接 `KeypointGuard`；report 增 `frame_skip` / `kp_repaired_frames` |
| `activity_demo/render_multiperson_replay.py` | 同上（skip 自动 + is_ghost + KeypointGuard）；骨架改画 `kps_draw`（含橙色 inferred）；版本串全改 v8.9；片头/片尾说明更新 |
| `activity_demo/replay_screen.py` | 幽灵过滤改 `is_ghost`（未接 KeypointGuard） |

## 三、指标

| 口径 | v8.8 | **v8.9** |
|---|---|---|
| npz 测试集 RF / LSTM | 1.000 / 0.973 | 1.000 / 0.973（未重训） |
| `sim_live_check --all` ENS（290 段） | 285/290 | **285/290（零退化）**；RF 279、LSTM 283；squat 52/54、jj 33/33 与 v8.8 一致，无护栏误拦 |
| 1941 恰 2 人帧（全片 1810 帧） | 1559（86.1%） | **1609（88.9%）** |
| 1941 恰 2 人帧（scored span 0–132.6 s，1639 帧） | 1559（95.1%） | **1608（98.1%）** |
| 1941 恰 1 人帧 | 81 | 63（scored span 内 31） |
| 1941 恰 0 人帧 | 170（含 132.6 s 后终端画面） | 138 |
| ID 切换 | 0 | **0**（2 个 pid：P1 0.1–135.2 s，P2 0.1–132.6 s） |
| 去重终判段 | 35（P1 19 / P2 16） | **54（P1 29 / P2 25）** |
| 段长上限 maxseg | （skip=2 等价 24 s） | 150 帧 = 12.1 s（设计值 ≈10 s） |
| KeypointGuard 顶替 | — | **160 人帧**（≈5% 人·帧） |

## 四、逐条对账（用户 11 条）

时间为「视频时间 / 源时间」；段=最终终判（`@t` 是段结束时刻，`长` 是该段帧数，12.36 fps）。

| # | 用户看到的问题 | 视频 / 源 | v8.8 | **v8.9** | 结论 |
|---|---|---|---|---|---|
| 1 | P2 biceps curl 判 uncertain | 0:19 / 16.0 s | uncertain（raw squat） | 段 11.7–14.3 s 判 `shoulder_press 0.55`；17.4–19.7 s 判 `uncertain 0.72`（raw squat, pool-fail） | ❌ 仍不对（P2 贴镜头腿出画，见 §五） |
| 2 | P2 骨骼乱飞 | 0:20 / 17.0 s | 肩宽 0.32→0.05 塌缩；只画实测点（无修复） | KeypointGuard 把坏帧换成上一可信整副骨架（橙）；抽帧 17.4 / 18.1 s 无跨屏线；17.5–17.7 s 共 4 帧是 YOLO raw=1 真没检出 | ✅ 乱飞消除 |
| 3 | P2 骨骼闪动乱飞消失 + P1 shoulder press 失败 | 0:25–27 / 22–24 s | P1 `arms_raised 0.68`（错）；P2 掉帧 | **P1 `shoulder_press 0.98` @24.9 s**（覆盖 21.4–24.9 s）✅；22–24 s **无单人帧**（全检出）✅；P2 段 @26.2 s `uncertain 0.76`（raw squat, pool-fail）❌ | P1 ✅ / 闪动 ✅ / P2 识别 ❌ |
| 4 | P1 & P2 arms_raised 全败；P2 挡 P1 导致 P1 骨架扭曲 | 0:51 / 48.0 s | P1 `curl 0.64` / P2 `curl 0.62` | 识别：P1 `shoulder_press 0.97` @51.2 s、P2 `shoulder_press 0.99` @52.6 s ❌（源帧 48.5–50.5 s P2 双臂**直举过头**，应 arms_raised）。骨架：KeypointGuard 顶替，抽帧 51.5 s 无扭曲 ✅ | 骨架 ✅ / 识别 ❌ |
| 5 | jumping jack P2 失败 | 1:00 / 57.0 s | P2 `shoulder_press 0.49` | **P2 `jumping_jack 0.77` @57.0 s**；P1 `jumping_jack 0.76` @56.5 s | ✅ |
| 6 | P1 biceps curl 失败 | 1:18 / 75.0 s | 无终判/错 | **P1 `biceps_curl 0.79` @73.4 s / 0.79 @75.7 s** | ✅ |
| 7 | P2 遮挡手臂补全"骨折" + P2 arm raised 判 uncertain | 1:20 / 77.0 s | 手臂塌缩 + uncertain | 77.2–78.0 s 坏帧整副顶替（橙），抽帧 78.5 s 骨架正常；**P2 `arms_raised 0.57` @79.7 s**（raw squat 0.57 → torso-still 护栏 → 上肢池 `arms_raised 0.606`） | ✅ |
| 8 | P1 shoulder press 失败 | 1:30 / 87.0 s | 无/错 | **P1 `shoulder_press 0.90` @85.4 s**（覆盖 81.4–85.4 s） | ✅ |
| 9 | P2 squat 判成 standing | 1:40 / 97.0 s | standing | **P2 `squat 0.75` @96.8 s**（覆盖 92.9–96.8 s）；P1 `arms_raised 0.97` @97.0 s | ✅ |
| 10 | P2 biceps curl 判 uncertain | 1:50 / 107.0 s | uncertain | P2 `uncertain 0.46` @103.5 s（raw curl 0.46 低于门槛）→ `shoulder_press 0.57` @107.6 s | ❌ 仍不对（P2 贴镜头） |
| 11 | P2 骨骼乱飞 + 识别失踪 | 1:54–2:15 / 111–132 s | 幽灵过滤删 28 帧 + 乱飞 | 检出：仅 **112.2–114.0 s（23 帧）**仍单人，其余双人（scored span 98.1%）；骨架：稳定，抽帧 110.5 / 115.5 / 121.1 / 127.6 / 130.5 s 无乱飞无骨折；识别：P2 @115.7 / 120.6 / 124.2 s `uncertain`（raw squat 0.74–0.83, pool-fail）、@129.6 s `shoulder_press 0.57` | 骨架 ✅ / 检出基本 ✅（1.5 s 极端贴镜头例外）/ 识别 ❌ |

**汇总：11 条里 6 条完整修复（2 / 5 / 6 / 7 / 8 / 9）、1 条部分修复（3：P1 press ✅ + 22–24 s 闪动 ✅，P2 该段识别 ❌）、4 条仍是模型能力问题（1 / 4 / 10 / 11 的识别；其中 11 的骨架乱飞与绝大多数"失踪"已修）。**

## 五、剩余失败项的根因（为什么还没修好）

1. **P2 贴镜头（头出画 + 腿出画，只剩肩/臂/躯干）：0–31 s 与 99–132 s 两大段**
   - raw 判 squat：`LSTM` 几乎 0.99 置信（RF 其实给 `arms_raised 0.31` / `squat 0.45`）；腿护栏拦下后 `mask_lower` 重预测**仍是 squat 0.70–0.86**；再试 `mask_head`、`mask_head+mask_lower` 三种掩码结果**完全一样** → 上肢池分流失败 → uncertain。
   - 训练侧对照：`mask_lower`（髋+腿置零）训练副本只给 4 个上肢类 + standing（`NO_HIP_ACTIONS`，`train.py:130`），squat/jj 刻意不做 → 模型对"只剩上半身"的输入仍强判 squat。这是模型能力缺口，不是护栏能补的。
   - 对照证据（同一个人、同一段录屏）：P2 **站远、全身入镜**的 31–98 s 共 13 段，**0 段 uncertain**；抽帧核对后确认对上 10 段（`shoulder_press` 38.5 / 40.0 / 72.5 / 73.9 s、`arms_raised` 45.9 / 79.7 s、`jumping_jack` 57.0 / 89.8 s、`squat` 62.4 / 96.8 s——89.8 s 那 6 s 长段在 88.0 s 抽帧见"双臂过头 + 两腿分开"的开合跳），1 段存疑（86.4 s `shoulder_press 0.86`，85.0 s 抽帧见双臂水平、可能应 arms_raised），1 段错（52.6 s `shoulder_press 0.99`，49.5 s 抽帧见直臂过头举，见下条），1 段低置信（34.0 s `squat 0.48`）。
   - 也就是说：**失败与"腿在不在画面里"高度重合**。

2. **过头直臂举 vs 肩推**（0:51 等）
   `arms_raised` 训练样本是侧平举到肩高（v8.8 加了 `arms_arc` 过头弧线 35 份）；模型把"直臂举过头"读成 `shoulder_press`（0.97–0.99）。二者区分要靠时序（推举有屈肘—伸肘周期，直臂举是单次摆起并维持），RF/LSTM 在 24 帧重采样下分辨力不足。

3. **判定延迟 / 标签滞后（结构性的）**
   事件驱动要等 CALM 停稳或 MAX_SEG，HUD 显示的是**上一段终判**（滞后 1–4 s）。v8.9 时间基准对齐后滞后已从十几秒降到 1–4 s，但没消失——看帧时请以源时间对照表 §四 为准。

## 六、两个追问的回答

**(1) "是不是 P2 站的位置过于边缘？"**
- 位置事实：P2 在 0–31 s 与 99–132 s 是**站得太靠近镜头**（肩宽像素 ~580 vs 站远时 ~300），**头在窗口上沿之外、腿/脚在窗口下沿之外**；左右方向确实偏右（cx=0.72），做侧平举时右臂会出右边界。取景窗是 live demo 的固定窗口 `(0, 66, 3024, 1964)`。
- 相关性很干净：腿/全身在窗内的 31–98 s，P2 13 段 **0 段 uncertain**、抽帧核对 10 对 / 1 错 / 1 存疑 / 1 低置信；腿出画的 0–31 / 99–132 s，P2 几乎全错或 uncertain。
- 所以：是**站得太近（半身出画）**，不只是"靠边"；系统在没证据时已经拒判 uncertain（不再硬判 squat 79%），这是对的行为。现场要求：**两人都站进演示框、全身入镜**（live 已有 [legs off] / "step back" 提示）。

**(2) "这种情况的骨骼点补充是不是项目应该做到的？"**
- **已经做的**：① 受限 hold 只补肘/腕/膝/踝（半径 ≤ 2.4 / 4.2 / 7.8 / 11.0 尺子、龄 ≤ 24 帧、双肩必须实测）；② v8.9 `KeypointGuard` 对坏帧做 ≤ 0.5 s 的整副骨架顶替（橙=推断、绿=实测，肉眼可辨）。
- **不应该做的**：一个人 80% 出画（只剩 4~6 个高置信画面内点）时，去"补"出头、腿、脚 8~10 个点等于编造——这样的骨架不携带动作证据，再拿去分类只会制造假阳性（v8.6 前的"蜘蛛线"、squat 79% 都是这么来的）。
- **工程上正确的做法**：检测"人没进窗/只露半身"→ 拒判 + 提示站回框内。现在已做到拒判（uncertain）；提示文案可在 live HUD 上补一句 "full body in frame"。

## 七、产物与备份

- 视频 `results/videos/multi_person_replay_1941.mp4`：v8.9，153.9 s，1903 帧，1440×950；片头注明 v8.9 + `green = measured / orange = repaired/inferred`，片尾显示 scored 1608/1639 = 98.1%。
- 评测 `results/metrics/multi_person_live_1941.json`：含 `frame_skip: 1`、`kp_repaired_frames: 160`。
- 备份：v8.8 的 1941 json + 视频 → `_backup/v8.8_metrics_1941/`；较早测试 1932 产物 → `_backup/earlier_test_1932/`；v8.7 及更早不变。
- 回归：`sim_live_check --all` ENS **285/290**（v8.8 同，零退化）。
