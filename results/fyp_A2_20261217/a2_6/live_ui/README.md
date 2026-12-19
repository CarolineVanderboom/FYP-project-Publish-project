# A2.6 实时接入：画质门控路由 + 双警示（live_demo / ui_demo）

> 把 `results/fyp_A2_20261217/a2_6/` 的离线门控接进实时演示。默认随 `--model missing`
> 自动开启，`--no-gate` 退回 A2.4（无门控/警示）。

## 1. 行为（用户看到什么）

- **每帧 YOLO 之前**算 10 维无标签图像质量统计（720p 实测 ≈1 ms/帧），在最近 **24 帧**
  滚动窗口取逐维中位数 → `q_prob`（`models/quality_monitor.joblib`，阈值 `0.197`）。
- `q_prob ≥ 0.197` → `quality_low = True`：
  - 融合权重 `w_route = 1.0`（整窗交给更稳的 A2.2 RF 成员；**未触发时 w_route = w_rf(m)，
    与 A2.4 逐位一致**）；
  - HUD 顶部出现橙红横幅（英文，OpenCV 绘制）：
    `LOW INPUT QUALITY: dark, blurry, compressed/low-res  (q=0.97)  -> routing to RF`
- 每次融合预测附带**可信度警示**：融合后 `top1 < 0.60` 或 `top1 - top2 < 0.20` 或
  RF 与 LSTM+mask 两成员 top-1 不一致 → 该人头顶标签追加 `[low confidence]`
  （只提示不自动弃答；A2.6 已测弃答覆盖 15–88%、无结论计错更差）。
- 顶部条右侧模型名显示 `RF+LSTM_mask(missing+quality-gate,seed42)` 以确认门控在线。
- 切输入源 / 视频切镜会 `gate.reset()` 清空滚动缓冲；暂停时不读帧也不更新门控。

## 2. 改了哪些代码

| 文件 | 改动 |
|---|---|
| `activity_demo/quality_gate_live.py`（新） | `OnlineQualityGate`（滚动 24 帧 / 预热 6 帧；`push_frame`/`snapshot`/`banner_text`/`reset`）；`GatedMissingFusion`（A2.4 两成员概率 + `w_route` 路由 + `conf_low` 计算 + `last` 诊断）；`gate_from_argv`；`REASON_EN`；自检 `__main__` |
| `activity_demo/live_demo.py` | `load_predictor(which, n_cls, gate=None)` 给 `missing` 加门控包装（`predict._gate_impl`）；`--no-gate`；每帧 `gate.push_frame(frame)`；`feed` 后把 `conf_low` 写到 `tr.conf_low`；标签 `[low confidence]`；`draw_quality_banner()` + `put_text(..., warn=)` |
| `activity_demo/ui_demo.py` | 同上接入（`--no-gate`、`gate_from_argv`、每帧 push、`reset_pipeline` 清空、标签与 carried 标签加 `[low confidence]`、`draw_quality_banner(y0=48)`） |
| `activity_demo/eval_A2_6_online.py`（新） | 75 test × 14 条件下逐帧回放在线滚动门控，与离线整段门控对账 + 在线路由 macro-F1 |
| `activity_demo/live_demo.py` `PersonTracker.__init__` | 增加显示状态 `self.conf_low = False` |

## 3. 验证（做了什么、结果如何）

### 3.1 公式/一致性单测
- 12 个 `stack_heavy` 窗口（A2.5 缓存）：`GatedMissingFusion.predict` 与
  `w_route*p_RF+(1-w_route)*p_LSTM_mask` 公式 12/12 一致；
  `gate_low=False` 时与 A2.4 默认 8/8 逐窗一致（`w_route=0.5`，概率差 <1e-6）。
- `ui_demo --model missing` vs `--no-gate` 跑同一段干净输入：debug npz 的
  `F/pid/verdict/prob/raw/ankle_bad` **逐位相同**（biceps_curl 0.9964）。
- `live_demo` 侧：载入 `load_predictor('missing', 6, gate=gate)` 后 `_gate_impl` 存在；
  用真实 stack_heavy 帧推 24 帧后 `gate.low=True, q=0.97, reasons=[过暗,压缩/低清]`，
  predict 给出 `w_route=1.0`、`q_prob=0.97`。

### 3.2 在线 vs 离线全量核查（`eval_A2_6_online.py`，75 clips × 14 条件 = 1050 clip-条件）
- 在线 clip 级决策（预热后 ≥50% 帧 low）与离线整段中位判定 **1050/1050 一致**
  （每条件均 75/75）。
- 正常+轻档 7 条件：在线 low 片段 **0/525**；重档 7 条件：**525/525**（每条件 75/75）。
  逐帧 mean low_frac：重档 1.00，正常+轻档 ≈0.00。
  **2 条正常/轻档 clip 出现过瞬时 low 窗口**（dim_blur 1 条 low_frac=0.0003、
  dim_patch_lower 1 条 low_frac=0.0056）——瞬时单窗口不足以形成 clip 级触发，
  但提示真实灰区存在，阈值需真实摄像头重标。
- 用在线决策替换离线 `q_low` 后重算路由 macro-F1：**与离线 A2.6 完全相同**——
  重档均值 **0.837**（vs A2.4 0.726）、13 条件均值 **0.912**（A2.6 离线 0.912），
  各条件逐一相同（多 seed 缓存成员概率未变，只换门控开关）。

### 3.3 UI 端到端演示（`demo_*_ui.mp4` / `stills/`）
输入是 3 条 test clip 循环 3 次（`biceps_curl_005×3`）在 YOLO 前合成退化后写入
**FFV1 无损**视频，用 `ui_demo.py --model missing --no-window --record --debug` 跑：

| 输入 | 门控/HUD | 识别结果（debug） |
|---|---|---|
| `loop_clean` | 无横幅 | 2 段终判 biceps_curl 0.996 / 0.996（与 `--no-gate` 相同） |
| `loop_dim_blur`（轻档） | **无横幅**（q_med 0.024） | 2 段终判 biceps_curl 0.996 / 0.996 |
| `loop_stack_heavy`（重档） | 横幅 `q=0.97`，`routing to RF` | 片段内检测到人并流式 `biceps_curl (ongoing) 80%`；本 clip 无终判段（见局限） |
| `loop_noise_lowres`（重档） | 横幅 `q=1.00` | 末段 YOLO 丢人（`persons: 0 (+1 held)`），无预测——警示仍在起作用 |
| `loop_overexposed`（重档） | 横幅 `q=1.00`（过曝/模糊/压缩） | 2 段终判 biceps_curl 0.97 / 0.98；流式帧可见 `standing (ongoing) 53% [low confidence]` |

关键截图：
- `stills/still_stack_heavy_routed.jpg`：重档横幅 + 流式 `biceps_curl (ongoing) 80%`（已切 RF）
- `stills/still_overexposed_lowconf.jpg`：过曝横幅 + `standing (ongoing) [low confidence] 53%`
- `stills/still_noise_lowres_noperson.jpg`：噪声重档横幅 + 人丢失（detector failure）
- `stills/still_clean_no_banner.jpg` / `stills/still_dim_blur_no_banner.jpg`：干净/轻档无横幅
- 录像：`demo_clean_ui.mp4`、`demo_dim_blur_ui.mp4`、`demo_stack_heavy_ui.mp4`、
  `demo_noise_lowres_ui.mp4`、`demo_overexposed_ui.mp4`（各 960×540、前 6 s、mp4v 重编码交付）

## 4. 局限 / 诚实声明
- 演示输入是合成退化 + 3 条 test clip 循环；**没有在真实摄像头/换房间/换光现场验证**
  （本轮无摄像头环境；`ui_demo` 视频文件路径与 `live_demo` 共用同一 `OnlineQualityGate`/
  `GatedMissingFusion` 代码，仅逐帧来源不同）。
- 交付 mp4 重编码会让退化帧的压缩统计再次变化：试过把 `stack_heavy`/`dim_blur` 写成
  mp4v 再读，`dim_blur` 的 q 中位从 0.024 抬到 0.095、30% 帧越过阈值（误报）→ 演示输入
  因此用 FFV1 无损。**真实摄像头码流/机位换了之后，阈值和参考分位数必须重标定**。
- `stack_heavy` / `noise_lowres` 在这 3 条 clip 上检测器掉人（无终判段）；这是 A2.5 重档
  覆盖下降的同一失效边界，不是门控能修复的；A2.6 离线 75 条 test 的 macro-F1（0.837）
  才是正式口径。
- 门控/警示是工程接线与验证，不是新算法；A2.6 离线结论的偏乐观声明（路由方向由同套 test
  启发、合成条件间隔过干净）原样适用。
- 弃答开关未接入（按 A2.6 结论只警示不弃答）；如以后接弃答，需先重标 `CONF_P_TOP=0.60`、
  `CONF_MARGIN=0.20`。

## 5. 复现命令
```bash
# 演示（干净 / 轻档 / 重档）——输入视频用 /tmp 生成（见 eval_A2_6_online.py 或 README 说明）
.venv/bin/python activity_demo/ui_demo.py --model missing --source /tmp/a26_demo/loop_stack_heavy.avi \
  --no-window --record --debug --max-frames 270          # 看 demo_loop_stack_heavy.log
.venv/bin/python activity_demo/ui_demo.py --model missing --no-gate --source <任何视频>  # 退回 A2.4
.venv/bin/python activity_demo/eval_A2_6_online.py       # 全量在线 vs 离线核查（≈100 s，12 进程）
.venv/bin/python activity_demo/quality_gate_live.py      # 单 clip 干净/退化滚动读数自检
```
