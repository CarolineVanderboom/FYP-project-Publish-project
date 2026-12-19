# FYP Track A / A1 — 简单 UI（方案 A：OpenCV 原生窗口 + HUD 增强）

状态：A1.1 选型（2026-12-17 上午）→ A1.2 实现与两轮审核（同日下午）→ A1.3 演示录制（本目录）。
入口脚本：`activity_demo/ui_demo.py`（新增文件，不改 `live_demo.py`、模型、阈值、特征）。

## 这一层做什么

在现有 `live_demo` 的 OpenCV 窗口上只加**显示 / 控制**三件东西，识别逻辑与 `live_demo.main`
逐行同构：

1. 顶部状态条：左 = `persons: N (+N held)`，右 = `fps · 模型名 · 推理延迟 ms · 帧号`；
   录制时追加 `● REC mm:ss`，暂停时显示 `PAUSED`。
2. 每人头顶标签（深色半透明底）：`P{id} 动作名 置信度` + `[legs off]` / `[wrists held]` /
   `[wrists at TOP edge!]` / `[held]` / `(xN)`。
3. 底部快捷键条 + 当前输入源文件名。

快捷键：`SPACE` 暂停/继续 · `R` 录制开关 · `S` 截图 · `1` 摄像头 · `2` 视频（`--video` 指定）·
`Q` / `ESC` 退出。

## 怎么跑

```bash
cd /Users/zhangyihan/FYP_Confidence_Pose

# 1) 摄像头（首次需要 macOS 隐私设置给终端/IDE 摄像头权限）
.venv/bin/python activity_demo/ui_demo.py --source 0

# 2) 视频文件：17 秒快速回归（6 类各 1 条 clip）
.venv/bin/python activity_demo/ui_demo.py --source results/ui_recordings/review_reel.mp4

# 3) 视频文件：2 分 38 秒演示素材（6 类 × 9 条 clip）
.venv/bin/python activity_demo/ui_demo.py --source results/ui_recordings/demo_reel_6actions.mp4

# 4) 无窗口回放并录制（自动化/出片）
.venv/bin/python activity_demo/ui_demo.py --source results/ui_recordings/demo_reel_6actions.mp4 \
    --no-window --record

# 5) 重新生成演示素材（确定性：每类排序后等间隔取 N 条）
.venv/bin/python activity_demo/make_demo_reel.py --per-class 9 \
    --out results/ui_recordings/demo_reel_6actions.mp4
```

其它参数：`--model {both,rf,lstm}`、`--debug`（终判段落盘 npz，同 live_demo）、
`--max-frames N`（处理 N 帧后退出）。

## 本目录文件

| 文件 | 说明 |
|---|---|
| `A1_ui_demo_6actions_157s.mp4` | **A1.3 演示视频**：4729 帧 / 157.6 s / 30 fps，2 分 38 秒；无窗口模式 `--record` 输出（HUD 与窗口模式完全同一套绘制代码） |
| `demo_reel_6actions.mp4` | 演示素材（clean 无 HUD）：6 类各 9 条自录 clip 按类分组拼接，157.6 s；`make_demo_reel.py --per-class 9` 生成 |
| `A1_ui_smoke_review_reel_17s.mp4` | 17 s 快速回归输出（6 类各 1 条 clip），`review_reel.mp4` 的录屏 |
| `review_reel.mp4` | 17 s 快速回归素材（`make_demo_reel.py --per-class 1` 生成） |
| `stills/01_standing.jpg` … `06_jumping_jack.jpg` | 演示视频每类静帧各 1 张（1280×720） |

注：`*.mp4` 在 `.gitignore` 里不入 git，视频文件只保存在本机磁盘；git 跟踪 README 与 stills。

## 两轮审核修掉的问题

1. **SPACE 变成"按一下走一帧"**（用户一审）：
   macOS OpenCV 把一次 SPACE 的按下/抬起都作为 `waitKey` 事件返回，旧代码 `paused = not paused`
   连翻两次（暂停 → 恢复 1 帧 → 又暂停）。修法：0.25 s 防抖 `PAUSE_DEBOUNCE`；且暂停时改为
   在**同一窗口**（统一窗口名 `WIN`）显示冻结帧 + `PAUSED` 条，等待从 1 ms 降到 30 ms。
   模拟按键回归：暂停期间 52 个循环 0 帧推进、恢复后连续播放、10 ms 内重复事件被忽略。
2. **橙色"飞出去"的骨架**（用户二审）：
   橙色 = `inferred`（推断）约定，本身是有意的（hold 补全的手腕小圈 / 整副接力骨架）。
   真问题是两种**同一个人叠出两副骨架**：
   - BoT-SORT 偶尔给同一个人换了新 ID，旧 ID 在 `MAX_MISSED=45` 帧内未销号，`PersonCarry`
     继续把它当"漏检的人"画橙色 `[held]` 冻结骨架（位置是旧坐标，叠在绿骨架旁边）→
     显示层去重 `is_shadow_duplicate()`：carried 外框与当帧实测人骨架 `IoU > 0.20` 或
     carried 框被覆盖 `> 50%` 视为同一身体残影，不画、不计入 `(+N held)`。
   - 拼接素材的硬切镜让人"瞬移"，旧 ID 在新场景拖橙色残影 → 视频文件模式切镜检测：
     64×36 灰度缩略图帧间平均绝对差 `> 20`（实测镜内 ≤ 8、切镜 28–54）时重置
     `trackers / carry / keypoint_guard`；**摄像头模式不做**，避免误触发。
   插桩验证（17 s 素材 513 帧）：`PersonCarry` 共触发 24 次 carried，22 次被重叠去重丢弃
   （帧 348–369 原会叠橙色骨架的区段），2 次（346–347，切镜后头两帧还没检出）按"短暂漏检
   接力"保留。演示视频 54 个切镜全部触发重置，6 类静帧无残影。

## 已知边界 / 说明

- 判定逻辑、模型、阈值、特征、`activity_data.npz` 一律未改；UI 只读现成管线状态。
- 窗口模式按源 30 fps 节奏播放；处理速度约 20–25 fps（1280×720，YOLO11s-pose + RF + LSTM），
  慢于源帧率时会略慢放（视频本身无声，无同步问题）。无窗口录制不等待节奏，约 23 fps 出片。
- `(+N held)` 与橙色骨架是 v8.11 设计语义："人暂时漏检时先用上一帧姿态顶着并明说这是推断"，
  最长 `CARRY_MAX=24` 帧；不是 bug，去重后只在真的是"另一个没检出的人"时出现。
- 双人素材 `results/handoff_20261216/FYP_handoff_20261216/videos/01_live_recording_1941_realtime.mp4`
  （146 s，12.4 fps）按原样也可跑，但画面里烧了旧录屏 HUD，会重影；**A3 双人多动作 UI 演示**
  已改为用 `activity_demo/make_multiperson_reel.py` 合成的双人并排素材录制，产物/说明见
  `results/fyp_A3_20261219/README.md`（`A3_ui_demo_multiperson_30s.mp4`，18/18 逐段核对）。
  真实摄像头双人同录仍待在可用摄像头环境补录（`ui_demo.py --model missing --source 0`）。
