# Activity Demo — 多动作识别（导师 11-20 会议后的版本）

**这次改版的核心**：数据从"10 秒保持姿势"改成"一次完整动作 = 一个样本"。
导师 11-20 原话：`This is a static pose, there is no change. This is not a data set.`
LSTM 学的是变化过程，喂静态姿势等于喂它一堆一样的照片。

## 六个动作

| 键 | 文件名前缀 | 动作 | 要点 |
|---|---|---|---|
| 1 | `standing` | 站立静止 | 静止类（负样本），双手下垂不动 |
| 2 | `arms_raised` | 双臂平举 | 下垂 → 抬到与肩同高 → 放下 |
| 3 | `squat` | 深蹲 | 站直 → 蹲到大腿近水平 → 站起 |
| 4 | `biceps_curl` | 弯举 | 手臂下垂 → 屈肘收拳到肩前 → 放下 |
| 5 | `shoulder_press` | 肩推 | 手在肩侧 → 上推至手臂伸直 → 收回 |
| 6 | `jumping_jack` | 开合跳 | 并脚垂手 → 跳开 + 双臂上举 → 跳回 |

加动作只改一处：`actions.py` 的 `ACTIONS` 列表，其它四个脚本自动跟着变。

## 跑一遍（5 步）

```bash
# 都在 FYP_Confidence_Pose/ 目录下执行

# 1. 录制：按数字键选动作，进入连拍模式（每次动作单独一个 mp4）
.venv/bin/python activity_demo/record.py

# 2. 提骨架 + 出 CSV + 骨架截图
.venv/bin/python activity_demo/extract_keypoints.py

# 3. RF 基线（多分类）
.venv/bin/python activity_demo/train.py

# 4. LSTM（导师要的时序模型，2 层）
.venv/bin/python activity_demo/train_lstm.py

# 5. 实时演示
.venv/bin/python activity_demo/live_demo.py --model lstm
```

每个动作目标 **30~50 次**，少于 30 次 LSTM 会抖。

## 录制三条红线

1. **每次从静止开始**：站好不动 → 做动作 → 回到起始姿势。不要摆好姿势再按录制。
2. **全身入画**：头顶到脚都在画面里，手举起来也不出框；离摄像头 2~2.5 米，镜头平视。
3. **要有变化**：站左/站右、稍近/稍远、快做/慢做。全一样的数据 = 模型背答案。

`record.py` 每段录完打印 `motion=`：小于 1.2 说明这段几乎没动，删掉重录。

## 数据长什么样

```
data/raw_actions/squat_007.mp4      ← 一次深蹲 = 一个训练样本
        ↓ extract_keypoints.py
data/sequences/activity_data.npz    ← X: (N, 24, 36)  y: (N,)  classes: 6 个名字
data/sequences/pose_features.csv    ← 36 维特征表，每帧一行（导师要的 CSV）
data/sequences/pose_keypoints.csv   ← 17 点 x,y(归一化0~1),conf 表
vis/*.jpg                           ← 骨架画在画面上的截图（质检/演示用）
```

**24 帧怎么来的**：先按运动量裁掉动作前后的静止段，再把动作段均匀重采样成 24 帧。
导师要求"一次动作给 LSTM 不超过 20~25 帧"，24 在范围内。

## 文件说明

| 文件 | 作用 |
|---|---|
| `actions.py` | 动作标签唯一真相（名字/按键/颜色/文件名解析） |
| `record.py` | 按次录制：一次动作一个 mp4，连拍模式，带 motion 自检 |
| `extract_keypoints.py` | 一视频一样本：提点 → 裁静止段 → 重采样 24 帧 → npz + 2 个 CSV + 截图 |
| `train.py` | 随机森林多分类基线，存 `models/rf_model.joblib` + `classes.json` |
| `train_lstm.py` | 2 层 LSTM 多分类（导师指定模型），同切分与 RF 对比 |
| `live_demo.py` | 实时识别：骨架 + 动作名 + 置信度 + confidence 门控 |
| `features.py` | 36 维视角不变特征（减髋/肩中心、除肩宽） |
| `vis.py` | 骨架可视化（回应导师"别只看 CSV"） |

## 回滚到改动前（v1）

```bash
./_backup/restore_v1.sh        # 先预览会改什么
./_backup/restore_v1.sh --yes  # 真回滚（会删掉新录的视频，先拷走！）
```

## 已知风险（答辩会被问）

- **切分**：现在 1 个视频 = 1 个样本，"按视频分组切分"退化成随机切分。
  同一个人、同一间屋子录的，train/test 共享光照背景，准确率偏乐观。
  对策：找第二个人录 10 次做外部验证。
- **RF vs LSTM**：RF 把 24 帧拍扁成一张"长照片"，学不到顺序，只是基线/保底。
  LSTM 打不过 RF，说明数据里没有时序信息（还是动作幅度不够）。
- **单人**：画面多人时只取第一个人。
