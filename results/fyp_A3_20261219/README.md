# FYP Track A / A3 —— 双人多动作实时 UI 演示（2026-12-19）

状态：A3 已产出，等用户审核；未改模型/特征/阈值/训练数据（冻结基线 v8.11 + A2.6 `--model missing` 原样复用）。

## 这一步做什么

清单 A3：**多 人、多动作实时演示**——复用已验证的多人实时管线（12-10 19:41 真机双人录屏离线重放：
54 段、每人一个动作、0 ID 切换，见 `results/multi_person_live_eval_20261215.md`），在 `ui_demo` 的
简单 UI 里同时呈现**两个人做不同动作**。

本环境没有可用摄像头，因此演示素材用**两段单人自录 clip 左右并排**合成（同一被试的两次单人
录制，不是真两人同录；见下方"诚实局限"）。UI 本身同时支持 `--source 0` 摄像头、`--source <video>`
视频、`--video <path>` 切换、录制/暂停/截图（A1），在真实摄像头下用同一命令即可演示。

## 文件与复现

| 文件 | 说明 |
|---|---|
| `activity_demo/make_multiperson_reel.py` | **新增**：合成双人双动作素材生成器（按人物中心裁切 640×720 竖幅、3 场景×3 轮、每场景尾垫 30 帧静止、产出 manifest） |
| `activity_demo/eval_A3_multiperson.py` | **新增**：与 `ui_demo.py` 同构的离线核对（检测人数/ID 稳定/逐段真值/护栏/门控） |
| `A3_multiperson_source.avi` | 合成输入（1280×720，30 fps，891 帧 = 29.7 s，FFV1 无损；~250 MB，未入 git） |
| `A3_ui_demo_multiperson_30s.mp4` | **演示视频**：`ui_demo --model missing --no-window --record` 输出（891 帧，30 fps，~17 MB，未入 git） |
| `a3_reel_manifest.json` | 素材清单：3 场景的左右 clip/真值/人物中心/帧区间 |
| `a3_eval.json` / `a3_eval.log` | `--model missing`（A2.6 最终链）逐段核对结果与日志 |
| `a3_eval_both.json` | `--model both`（默认融合基线）复核结果（同样 18/18） |
| `a3_ui_debug.npz` | `ui_demo.py --debug` 的 18 个终判段原始记录 |
| `ui_run.log` / `a3_eval.log` | 录制/核对运行日志（`.log` 默认为 gitignore；可在本机查看） |
| `stills/01..06_*.jpg` | 6 张关键截图（见下） |

### 复现命令

```bash
cd /Users/zhangyihan/FYP_Confidence_Pose

# 1) 生成双人双动作素材 + 清单（确定性；YOLO 只用来找每段人物中心）
.venv/bin/python activity_demo/make_multiperson_reel.py \
    --out results/fyp_A3_20261219/A3_multiperson_source.avi \
    --meta results/fyp_A3_20261219/a3_reel_manifest.json

# 2) 用 UI 录制（A2.6 最终链；无窗口模式与窗口模式同一套 HUD 绘制）
.venv/bin/python activity_demo/ui_demo.py --model missing \
    --source results/fyp_A3_20261219/A3_multiperson_source.avi \
    --no-window --record --debug
#   输出：results/ui_recordings/ui_YYYYmmdd_HHMMSS.mp4（本 README 视频已拷为 A3_ui_demo_multiperson_30s.mp4）

# 3) 逐段核对（复用同一管线；模型可选 missing / both）
.venv/bin/python activity_demo/eval_A3_multiperson.py \
    --source results/fyp_A3_20261219/A3_multiperson_source.avi \
    --meta results/fyp_A3_20261219/a3_reel_manifest.json \
    --json results/fyp_A3_20261219/a3_eval.json

# 真实摄像头演示（有摄像头时）：
.venv/bin/python activity_demo/ui_demo.py --model missing --source 0
```

## 演示内容（3 场景 × 3 轮，每轮两人同时做**不同**动作）

| 场景 | 帧区间 | 左（真值） | 右（真值） | 每轮 |
|---|---|---:|---:|---|
| 1 | 0–299 | `squat_001`（squat） | `biceps_curl_001`（biceps_curl） | 3 轮，动作占 ~90 帧，尾垫 30 帧 |
| 2 | 300–590 | `jumping_jack_001`（jumping_jack） | `shoulder_press_001`（shoulder_press） | 3 轮 |
| 3 | 591–890 | `arms_raised_001`（arms_raised） | `squat_002`（squat） | 3 轮 |

画面：每人一个 640×720 竖幅（原 clip 不缩放，按人物中心横坐标裁切，避免半身/裁臂/黑边），
左右并排 1280×720；场景间硬切（`ui_demo` 的切镜检测在帧 300/591 重置跟踪 2 次，与 A1 多段
演示素材同机制）。每个场景内重复同一对动作，动作之间自然回落站立让状态机停稳终判。

## 关键结果（`a3_eval.json`，2 人场景逐段核对）

- **18 个终判段 18/18 正确（100%）**：场景 1 左 3/3 squat、右 3/3 biceps_curl；场景 2 左 3/3
  jumping_jack、右 3/3 shoulder_press；场景 3 左 3/3 arms_raised、右 3/3 squat。
  置信度范围 88%–99%（`--model missing`；`--model both` 复核同样 18/18）。
- **场景内 ID 稳定**：每场景左右各 1 个 pid、**0/0 次切换**（切镜后按规则重置，PID 重新分配：
  场景 1 P1/P2、场景 2 P2/P3、场景 3 P2/P4；这是拼接素材切镜重置的预期行为）。
- **检出**：恰 2 人帧 300/300、289/291、298/300（合计 887/891 = **99.6%**），其余 4 帧为 1 人
  （总 1 人 4 帧、0 人 0 帧）；PersonCarry 接力 0 帧；无重复播报（`dup=False`）、结尾无未终判段。
- **A2.6 质量门控不干扰干净输入**：门控 low **0 帧**、q_prob 最大 < 0.0001（干净无退化合成输入
  不应触发）；默认 `--model missing` 即带门控与双警示。
- **吞吐**：本机 CPU 无窗口录制 891 帧约 44 s（≈20 fps，含 mp4v 写盘；2 人同帧），与 A1 单人
  ~20–25 fps 同量级（瓶颈仍是 YOLO 检测/跟踪）。
- 护栏/置信度警示：本演示 18 段全部 `guard=None`、`conf_low=False`（干净输入正常判定）；
  `[low confidence]` / 质量横幅路径的验证见 A2.6 `live_ui/` 记录。

### 6 张关键截图（`stills/`）

- `01_scene1_both_locked_squat_vs_biceps_curl.jpg` — 场景 1 双人同时锁定：P2 squat 95%、P1 biceps_curl 99%
- `02_scene1_ongoing_squat_vs_biceps_curl.jpg` — 动作流式阶段 `(ongoing)` 标签
- `03_scene2_jumping_jack_vs_shoulder_press.jpg` — 场景 2：P2 jumping_jack 90%（锁定）+ P3 shoulder_press 97%（ongoing）
- `04_scene2_round2_listening.jpg` — 下一轮 `listening...` 收集段 + 左人锁定标签
- `05_scene3_both_ongoing_arms_raised_vs_squat.jpg` — 场景 3：P2 arms_raised 99% + P4 squat 99%（均 ongoing）
- `06_scene3_arms_locked_squat_ongoing.jpg` — 场景 3：P2 arms_raised 88%（锁定）+ P4 listening

## UI 展示（A1 最小 HUD，未加新控件）

- 顶栏 `persons: 2`（左绿）；右侧 `fps · RF+LSTM_mask(missing+quality-gate,seed42) · 推理 ms · f帧号`，
  录制时加 `● REC mm:ss`；底栏为快捷键（SPACE/R/S/1/2/Q）与输入源文件名。
- 每人头顶标签 `P{pid} 动作 置信度`：动作中显示 `(ongoing)`/`listening (n)`，停稳后锁定显示；每人独立
  颜色；同一帧两人各显示各自的动作与置信度（见 stills 01/03/05）。
- 本步未改 `ui_demo.py`、`live_demo.py`（仅在 A2.6 已有 `missing+banner+conf_low` 基础上使用）。

## 诚实局限（答辩/汇报请主动说）

- **合成双人，不是真机双人同录**：`A3_multiperson_source.avi` 是同一被试的两段单人 clip 左右并排
  （同一人在画面里出现两次），仅演示"多人管线 + UI 同时展示不同动作"，不证明真实两人同框的跟踪/
  互遮挡；真实两人验证见 12-10 19:41 录屏离线重放（54 段、0 ID 切换、2 人检出 88.9%/含接力 91.9%，
  但那不是 UI 录屏，且画面烧了旧 HUD 不能直接重录）。
- **素材来自自录库**：3 场景的 6 条 clip 均来自 `activity_demo/data/raw_actions/`（训练/演示库，同一
  被试/房间/灯光）；不是 held-out 测试集，18 段 100% 只说明"管线对这类输入能同时正确并排输出"，
  **不能**当成对公开多人数据集的准确率，也不能与论文自建集上的 87%/91% 比较。
- **场景间 ID 重置**：为避免拼接硬切造成橙色残影，`ui_demo` 在检测到切镜时重置跟踪；所以跨场景
  pid 会重分配（P2 在三个场景分别对应左/左/左，右从 P1→P3→P4）。单个场景内 ID 稳定。
- **无真实摄像头/无新采集**：本会话没有可用摄像头；真实摄像头演示命令如上，界面同样支持
  `--source 0`，但本轮没有真实摄像头录屏。质量门控/双警示在多人+退化下未做联合压力测试。
- **6 类闭集**：standing/arms_raised/squat/biceps_curl/shoulder_press/jumping_jack；不是通用动作识别。

## 与已有工作对照（按用户 2026-12-19 定向规则）

见 `prior_work/A3_multiperson_multi_action_demo.md`：检索 3 组（1 deep + 2 lite），同方向开源
系统已很成熟（CV-ZMH/human-action-recognition、irmakoz1/live_multiperson_keypoint_action_recognition、
Jash/Human-Action-Detection-for-Multi-Person、kevinkepha/Human-Activity-Recognition-and-Pose-Tracking-Suite、
Efficient Multi-Person Action Recognition using YOLOv7-Pose 论文、ZenPose 等）；A3 不主张算法新颖，
记录 2 条机制/工程层面差异与全部不可比/未占优项（合成双人、无公开基准、无同硬件速度对比、UI 简化等）。
