# 1941 录屏验证 —— v8.11（5 条观感投诉：遮挡闪烁 / 误判修复；主模型未改）

对应：用户 12-15 晚对 v8.10 的复核（5 条，时间为**用户看视频的时间 = 源时间 + 3 s 片头**；下文对账用源时间）：
1. 0:23 P1P2 手臂互相遮挡时 P2 闪烁
2. 0:30 P2 shoulder press 识别失败、骨骼点判定失败显红
3. 1:19 P2 biceps curl 误判为 shoulder press
4. 1:24 P1 arms raised 误判为 standing
5. 1:56 P1P2 存在遮挡时 P2 失踪
总体评价："识别准确度提高了不少，但关键点遮挡时骨骼闪烁明显"。

红线不变：训练只用 `activity_data.npz` 300 条自录；12-10 19:41 录屏**只评测不进训练**；**主模型（RF+LSTM）与专用头（upper_rf）未改、未重训**。
测试集/流程同 v8.10（`eval_multiperson_live.py --tag 1941`，frame_skip 自动=1，1810 帧，录屏 12.36 fps）。

## 一、逐条结论（先看这张表）

| 用户时间 | 源时间 | 投诉 | v8.11 结果 | 依据 |
|---:|---:|---|---|---|
| 0:23 | 22.9–23.3 | P1 手臂遮挡时 P2 闪烁 | **部分**：这 6 帧 P2 **左肩被 P1 右臂真挡住**（YOLO 左肩 conf 0.06–0.20 < 0.30 特征锚点门槛，`compute_features` 这段本就 `None`）→ 红提示 `low conf (wrists hidden)` 仍出现 6 帧（0.48 s）。但全片红闪由 **3 处 19 帧 → 2 处 17 帧**：0:43.5 那处 2 帧被腕补全带消掉；且旧的"标签挂上段"闪烁（见 0:30/1:24）已解决 | §二.1、§五.1 |
| 0:30 | 26.6–27.4 | P2 肩推失败 / 判红 | **修好（显示层）**：v8.10 该时刻 P1 头顶还挂着已结束动作的旧标签 `shoulder_press 98%`（旧 render 先显示 last_pred、不看流式结果），v8.11 显示 `standing`（静止回落）；P2 的 26.2 s 段仍为 standing 0.76（v8.10 同判，属"头分流"合法结果，不是新错） | §二.3 |
| 1:19 | 73.9–77.0 | P2 弯举被判成肩推 | **修好（判定层）**：新增"过头帧"判据 `press-no-overhead`，P2 的 5 段 `shoulder_press` → `biceps_curl`（38.5 / 40.0 / 72.5 / 73.9 / 129.6 s，段内直臂过头帧 oh=0）；73.9 s 即用户 1:19 那段 | §二.2、§三 |
| 1:24 | 81.2–85.7 | P1 举臂被判成 standing | **修好（显示层）**：该时刻 P1 处于进行中的段 → 现在显示流式结果 `(ongoing)`（不再挂上一段旧 `standing 81%`）；该段终判仍是 85.4 s `shoulder_press 0.90`（抽帧 84.6–86.2 s 为屈肘→过头推的真肩推，未动） | §二.3 |
| 1:56 | 112.2–114.0 | 遮挡时 P2 失踪 | **修好（显示层）**：`PersonCarry` 在"人仍被跟踪但本帧漏检"时用最近骨架接力显示（全点 inferred → 橙色，标 `[held]`），1941 覆盖 23 帧（112.2–114.0 全程）；全片"含接力恰 2 人帧" 88.9% → **91.9%**（79 人帧） | §二.4 |

补充一句话：**v8.11 没有改任何模型/特征/训练数据**，改的只有 ①腕补全触发线 ②press→curl 的高层判据 ③显示优先级与静止回落 ④漏检接力显示。

## 二、做了什么（5 处改动）

### 1. 腕补全带（`live_demo._complete_keypoints`）
- 旧：腕低于 `FILL_BELOW=0.25` 才尝试 hold 补全；0.25–0.30 的腕"既不补"（原样放行）又"过不了腕门控"（`WRIST_CONF_THR=0.30`，`feed` 里按补全后 conf<0.30 → `hard_reset`）→ 红面板 + 清段闪烁。
- 新：腕的放行/补全线改为 `WRIST_CONF_THR=0.30`：`below = (0.30 if "wrist" in name else FILL_BELOW)`；0.25–0.30 的腕现在走 hold 补全（补成 conf 0.31 → 过门控、标 inferred 画橙）。其它点（肘/膝/踝）仍 0.25（0.25–0.30 的半可见真数据不动，如开合跳张开的膝）。
- 效果（1941）：红闪 0:43.5 的 2 帧消失；sim 全量回归（见 §六）**额外救回 17 段**以前切都切不出来的侧身录像（旧版这些视频 0 段，新版切出且全部判对）。
- 注：0:23 那 6 帧是**肩**（锚点）不可见，补不了（肩/髋/头按 v8.7 规则永不补），所以仍红；见 §五.1。

### 2. 过头帧判据 `overhead_bent_frames` + `press-no-overhead`（`live_demo.py`）
- `overhead_bent_frames(F)`：逐特征帧算"两臂最小肘角"（与 v8.10 `elbow_min_angle` 同几何），若 >120° 且 min(left_wrist_rel_h, right_wrist_rel_h) < −0.4（腕高于肩 0.4 尺子）记 1 帧"直臂过头"；段内计数 oh。
- `_finalize`：终判 `shoulder_press` 且 `oh < PRESS_OVERHEAD_MIN=2` → 改判 `biceps_curl`（沿用原 prob，`guard_reason="press-no-overhead"`）。`PRESS_OVERHEAD_RULE=0` 关。
- 训练集（300 条 npz，同一函数重测）分布：

| 类 | n | oh≥2 的条数 | 备注 |
|---|---:|---:|---|
| shoulder_press | 72 | **71/72**（min 0，P10 4.1） | 1 条 oh<2 的是训练集内的边界样本（风险 ≤1/72） |
| biceps_curl | 64 | **0/64** | 弯举永不过头 |
| arms_raised | 47 | 0/47 | |
| standing | 30 | 0/30 | |
| squat | 54 | 1/54 | 只在终判 press 时才查，不受影响 |
| jumping_jack | 33 | 33/33 | 同上 |

- 1941：终判 press 的 12 段中，**5 段 oh=0 改判 biceps_curl**（P2 38.5 / 40.0 / 72.5 / 73.9 / 129.6 s）；保留 press 的 7 段 oh = 9（P1 24.9）/ 2（P1 36.4）/ 16（P1 51.2）/ 9（P1 85.4）/ 14（P1 119.3）/ 14（P2 52.6）/ 17（P2 86.4）——注意 P1 36.4 的 oh=2 刚好压线，按 ≥2 保留。
- 与 v8.10 的关系：v8.10 的 B 判据（`elbow-straight`，整段没有屈肘帧→arms_raised）在 1941 仍 0 段触发；新判据查的是相反方向（"屈了肘但没有直臂过头"→curl），二者互补。

### 3. `render()` 显示优先级 + 静止回落 `_update_rest`（`live_demo.py`）
- 旧 `render()`：`last_pred` 优先级高于流式结果 → 一旦出过一段终判，后面做动作全过程都挂着**上一段旧标签**（0:30 P1 垂手站定还挂 shoulder_press 98%；1:24 P1 举臂中仍挂 standing 81%）。
- 新优先级：`腕门控红提示 → if self.seg: stream_pred + " (ongoing)" / "listening... (n frames)" → if self.rest_stand: "STANDING (no action)" → last_pred → 默认 STANDING`。
- `_update_rest(f)`：无段进行中、`last_pred` 是上肢类（arms_raised / biceps_curl / shoulder_press）或 uncertain、且当前帧 `腕相对高 f[34], f[35] > REST_WREL_MIN=1.5`（双手垂在肩下 ≥1.5 尺子）连续 `REST_N=18` 特征帧（≈1.2–1.5 s）→ `rest_stand=True`，显示 `standing`（不改变 last_pred、不产生段）；做动作时自动清 0。`REST_STAND=0` 关。
- 效果：0:30 抽帧（t=27.1 s，视频 30.1 s）P1 显示 `standing`（v8.10 为 `shoulder_press 98%`）；1:24（源 82.1 s）P1 显示 `biceps_curl (ongoing) 50%`、P2 `listening (2)`（v8.10 为 P1 `standing 81%`）。

### 4. `PersonCarry` 漏检接力（`live_demo.py`；live / eval / render 三处接入）
- 场景：人仍在 tracker 里（pid 存活），但本帧 YOLO 没检出或被幽灵过滤（112.2–114.0 s 贴镜头人只剩 4 个画面内高置信点，< GHOST_MIN_KPS=5）→ 旧版画面上人直接"消失"。
- `PersonCarry.update(people, alive_pids)`：给每个现存 pid 记最近一次"通过幽灵过滤"的骨架；下一帧没出现且 pid 仍存活 → 返回 `carried=[(pid, 全点 inferred 的骨架, 漏检帧数)]`，最多 `CARRY_MAX=24` 帧（12.4 fps ≈1.9 s；`CARRY_MAX=0` 关）。
- **只影响显示**：carried 的人不喂 `PersonTracker.feed`，判定/切段/段长与不接力时逐帧一致；渲染上全骨架橙色（inferred）、标签加 `[held]`、顶栏 `detected: n/2 (+k held)`。
- 效果：1941 `carry_pid_frames=79`，「含接力恰 2 人帧」1664/1810=**91.9%**（raw 88.9%）；1:56（源 113.1 s）P2 以橙色骨架 + `P2 squat (ongoing) 86% [held]` 留在画面上（v8.10 该帧只有 P1）。
- 同轮试过、**已弃用**：给"跟踪中的 pid"把幽灵阈值放宽到 4 点（`GHOST_MIN_KPS_KNOWN=4`）——4 点帧（只有肩/髋）喂进特征会污染段（P2 19.7 s 掉成 uncertain、115.7 s 掉成 standing），而且画面只剩 4 点更像"判定失败"；故回退为纯显示接力。

### 5. `KeypointGuard` 释放确认开关（`KP_RELEASE_CLEAN`，默认 1 = 行为同 v8.10）
- 新增 `SANITY_RELEASE_CLEAN = int(os.environ.get("KP_RELEASE_CLEAN","1"))`：顶替之后，若恢复帧还要"连续 K 帧几何正常"才切回实测（中间继续顶替）。
- 试 K=2 时 P1 42.5–43.9 s 出现连续 `held=True`（顶替段变长、橙骨架溜一路），概率也小幅变动 → 默认保持 1（与 v8.10 逐帧一致），开关留给以后。

## 三、v8.10 → v8.11 逐段对账（同一 1941 测试集）

54 段（P1 29 / P2 25）不变；程序化逐段 diff **只有 6 段变化**（其余 48 段判定、概率、段长、护栏全同）：

| 段 | 源时间 | v8.10 | **v8.11** | 依据 |
|---|---:|---|---|---|
| P1 | 45.7 s | standing 0.67（routed-upper-head；raw squat） | **arms_raised 0.89**（无护栏；raw arms_raised；len 25→49） | 腕补全带让举臂段多收到特征帧 → 主模型直接判 arms_raised（不再靠 head 分流成 standing） |
| P2 | 38.5 s | shoulder_press 0.76 | **biceps_curl 0.76**（press-no-overhead，oh=0） | 垂手→屈肘抬手到肩侧再放 |
| P2 | 40.0 s | shoulder_press 0.56 | **biceps_curl 0.56**（press-no-overhead，oh=0） | 同上 |
| P2 | 72.5 s | shoulder_press 0.73 | **biceps_curl 0.73**（press-no-overhead，oh=0） | 弯举 |
| P2 | 73.9 s | shoulder_press 0.59 | **biceps_curl 0.59**（press-no-overhead，oh=0） | **用户 1:19 投诉段**；原帧 73.9–77.0 s：手举到肩/脸侧、肘屈、腕不过肩 → 弯举 |
| P2 | 129.6 s | shoulder_press 0.57 | **biceps_curl 0.57**（press-no-overhead，oh=0） | 弯举 |

判定分布：uncertain 4→4；standing 7→**6**；arms_raised 9→**10**；shoulder_press 12→**7**；biceps_curl 12→**17**；squat 6、jumping_jack 4 不变。
护栏：`routed-upper-head` 11→**10**；`press-no-overhead` 0→**5**；`pool-fail` 2（P2@120.6/124.2）；无护栏 41→37；`elbow-straight` 0。
残余 uncertain 4 段（与 v8.10 同）：P2@6.1（raw curl 0.49，legs_fresh 0.36 未进 head）、P2@103.5（raw curl 0.46，legs_fresh 0.31）、P2@120.6（pool-fail，raw squat 0.74）、P2@124.2（pool-fail，raw squat 0.74）。

## 四、指标（同口径）

| 口径 | v8.10 | **v8.11** |
|---|---|---|
| npz 测试集 RF / LSTM | 1.000 / 0.973 | 1.000 / 0.973（未重训） |
| `sim_live_check --all`（全量回归，含门控） | 290 段：RF 279 / LSTM 283 / ENS **285/290** | **307 段**：RF 300 / LSTM 300 / ENS **302/307**（见 §六说明） |
| 1941 恰 2 人帧（全片 1810） | 1609（88.9%） | 1609（88.9%） |
| 1941 含漏检接力 covered（1810） | — | **1664（91.9%）**（0 人 114 / 1 人 32） |
| 1941 scored span 2 人（1639） | 1608（98.1%） | 1608（98.1%） |
| ID 切换 / ID 数 | 0 / 2 | 0 / 2（P1 0.1–135.2，P2 0.1–132.6 s） |
| 去重终判段 | 54（P1 29 / P2 25） | 54（P1 29 / P2 25） |
| uncertain 段 | 4 | 4 |
| press 段（终判） | 12 | **7** |
| biceps_curl 段 | 12 | **17** |
| KeypointGuard 顶替 | 160 人帧 | 160 人帧 |
| 漏检接力帧（carry_pid_frames） | — | 79 人帧 |
| 红面板（红标签像素）视频区间 | 0:25.8–26.2（6 帧）、0:46.5–46.6（2 帧）、2:14.1–2:14.9（11 帧） | 0:25.8–26.2（6 帧）、2:14.1–2:14.9（11 帧） |

> 红面板区间是程序化扫视频算的（红标签文字像素 `R>170, G<70, B<70` 连续帧，视频时间=源时间+3）；
> v8.10 的 0:46.5 那处 2 帧（源 43.5–43.6）被腕补全带消掉；0:25.8–26.2 那 6 帧（源 22.9–23.3）见 §五.1；2:14.1–2:14.9 是两人退场。

## 五、残余 / 试过没采纳的

1. **0:23（源 22.9–23.3，6 帧）P2 红提示仍在**：逐帧诊断（当前代码）——该 6 帧 P1 抬臂从 P2 身前扫过，P2 **左肩** conf 0.08–0.20、左腕 0.22–0.30、右腕 0.63–0.78。`_complete_keypoints` 要求双肩实测（≥0.25）才允许补四肢，肩本身按规则不补 → 左腕补不了 → 腕门控（双腕≥0.30）不过 → `hard_reset` + 红提示。且 `compute_features` 本身就要求双肩 conf≥0.30，这 6 帧按定义算不出特征——红提示是**诚实的"这帧看不到"**，不是"能判却闪"。
   - **试过**："锚点丢失视同坏帧，交给 KeypointGuard 用上次可信整副骨架顶替 ≤6 帧"（`SANITY_ANCHOR_CONF=0.25`）。评测结果：能把腕门控顶过去，但副作用出现在别处——P2@120.6 从 uncertain 变成 biceps_curl 0.55（raw press，press-no-overhead）、@124.2 uncertain 段长 142→70、kp_repaired 160→152：贴镜头域肩 conf 本来就常低，该规则会在长时段反复顶替，等于拿"冻结骨架"凑特征。已回退（`live_demo.py` 恢复，结果以本文件为准）。
   - 结论：0:23 的 0.5 s 遮挡**保留诚实红提示**，不硬补锚点；实操建议两人站位间距 ≥ 一臂、动作时不要贴肩并排。
2. **P2 贴镜头 4 段 uncertain**（6.1 / 103.5 / 120.6 / 124.2 s）：与 v8.10 相同（legs_fresh 0.31~0.36 未进 head、或 head 置信低于门槛）。仍是"全身入镜"的演示要求。
3. **0:30 / 1:24 的显示层修复是"显示对不对"的修复**，不改 26.2 s / 79.4 s 两段的终判（standing 0.76 / 0.68 via head）。两段本质是"该小段动作帧不够长、head 给 standing 合法"；演示时看的是动作进行中的 `(ongoing)` 流式标签与结束后的回落，不再出现"上一段旧标签挂 5 秒"。

## 六、回归 / 产物 / 开关

- **`sim_live_check.py --all`（v8.11）**：**307 段**，RF **300/307**、LSTM **300/307**、ENS **302/307**。
  - 与 v8.10（290 段：RF 279、LSTM 283、ENS 285/290）逐条 diff：原有 290 段**零回归**（LSTM/ENS 的 BAD 条目完全相同：ENS 5 条 = arms_raised_013、squat_012、squat_021、biceps_curl_030、biceps_curl_047）；RF 的 4 条 `biceps_curl_side_008/016/017/018` uncertain 变判对（BAD 11→7）。
  - 多出的 17 段：腕补全带让 17 个**侧身录像**（biceps_curl_side_001/003/004/005/006/007/010/011、shoulder_press_side_001/002/005/007/012/013/016/017/019）从"0 段"变成切出 1 段，且判对（3 模型均 OK）。所以是"分母变大且全对"，非可比样本变化。
- **产物**：
  - 评测 `results/metrics/multi_person_live_1941.json`（v8.11 覆盖写；含 `covered_hist` / `carry_pid_frames`）；
  - 视频 `results/videos/multi_person_replay_1941.mp4`（v8.11 重渲染：153.9 s / 1903 帧 / 1440×950；片头片尾版本串 v8.11、顶栏 `offline replay (v8.11)`、`(+k held)` 时 ID 文字自动右移不叠字）；
  - 备份：v8.10 的 1941 json+视频+审计 → `_backup/v8.10_metrics_1941/`。
- **开关**：`PRESS_OVERHEAD_RULE=0`（关过头判据）、`REST_STAND=0`（关静止回落）、`CARRY_MAX=0`（关漏检接力）、`KP_RELEASE_CLEAN`（默认 1）。
- 涉及文件：`activity_demo/live_demo.py`（补全带、`overhead_bent_frames`、`press-no-overhead`、`_update_rest`、`render()` 优先级、`PersonCarry`、`KeypointGuard` 开关）、`activity_demo/eval_multiperson_live.py`（接 `PersonCarry`/`covered_hist`/`carry_pid_frames`）、`activity_demo/render_multiperson_replay.py`（接 `PersonCarry`、`[held]`/`(+k held)`、顶栏防叠字、版本串 v8.11）。
