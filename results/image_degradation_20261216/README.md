# 图像级（像素级）退化鲁棒性评测 — 2026-12-16

## 这是什么

对应 Asad 2026-12-13 指南 §7 "Controlled degradation protocol" 表格最后一行
**Image-level degradation — Occluding patch, blur or reduced brightness; rerun YOLO, retain original clip labels**，
以及 Gate C 的 "realistic image-level validation"。

item 4（`eval_corruption.py`）只做了 36 维**特征空间**退化（= 表格里的 Wrong coordinates 行）；
本实验是**独立单文件** `activity_demo/eval_image_degradation.py`：在 YOLO 之前改像素、重跑检测器，
再由冻结的 RF / LSTM / 集成分类。不 import `live_demo`，不改模型、阈值、特征、`activity_data.npz`
或任何已交付文件。以后毕设 / 论文彻底分流时，这个文件可以原样带过去，只改 `CONDITIONS` 和 `degrade()`。

管线分层（退化是骨骼提取之前的独立数据处理层，带开关）：

```
取帧/抽帧 -> [PreprocessLayer 开关：clean=关 / 退化=开] -> YOLO 骨骼提取
          -> 24 帧裁剪重采样 + 36 维特征 -> 冻结 RF/LSTM（集成=概率平均）
```

`PreprocessLayer.enabled=False`（`clean`）原样返回同一帧；`enabled=True` 按条件 spec 退化后再送 YOLO。
clean 与退化条件共享同一条代码路径，唯一变量是开关层的 `enabled` 和 `spec`。

## 控制变量

| 项 | 固定值 |
|---|---|
| 数据 | 300 条自录的 test 折 75 条（同 `train.py` / `train_lstm.py`：分层随机，seed=42，225/75；test 每类 8/12/13/16/18/8） |
| 检测器 | `yolo11s-pose.pt`，`make_backend("yolo")` 默认设置；每个条件新建一个 backend，75 条按文件名顺序共用一个 tracker |
| 下游 | 同一 24 帧裁剪/重采样（`extract_keypoints.crop_and_resample`）+ 36 维特征；冻结的 `rf_model.joblib` / `lstm_model.pt`；集成 = 概率平均（与 `live_demo` "both" 一致）；不重训、不调阈值 |
| 随机性 | 全部退化确定性，无随机种子 |

| 族 | 条件 | 定义 |
|---|---|---|
| clean | `clean` | 原帧（配对基线 `clean_paired`，同一 75 条遍历重跑） |
| 亮度 | `bright_0.70 / 0.40 / 0.25` | `clip(pixel × gain, 0, 255)`（档位对齐 ML CW 的 1.00 / 0.75 / 0.40 思路） |
| 模糊 | `blur_1.5 / 3.0 / 5.0` | `cv2.GaussianBlur(frame, (0,0), sigma)`，σ 单位 px（1280×720） |
| 遮挡片 | `patch_torso` / `patch_lower` | 固定位置、固定大小、填灰 128 的方块。torso: 边 0.28H，中心 (0.53W, 0.48H) ≈ 人体框面积 15%；lower: 边 0.30H，中心 (0.55W, 0.82H) 盖膝/踝。位置由 test 折 clean 关键点统计定（肩 y≈0.39H、髋 0.58H、膝 0.74H、踝 0.88H、x 中位≈0.53–0.55W）；0.35H 的躯干块会直接把检测器打到漏检，粒度太粗，故取 0.28H / 0.30H |
| 压缩 | `jpeg_15` | `cv2.imencode('.jpg', q=15)` 再解码 |

## 结果（macro-F1 在出判定的 clips 上；verdict = 有效帧 ≥ 6；cov = 有特征帧 / 抽帧数）

| condition | verdict | frame cov % | mean kp conf | F1 RF | F1 LSTM | F1 ENS | acc_all ENS | shift med (sw) | hi-conf shift>0.5sw |
|---|---|---|---|---|---|---|---|---|---|
| clean | 75/75 | 96.1 | 0.925 | 0.988 | 0.977 | 0.989 | 0.987 | 0.000 | 0.0% |
| bright_0.70 | 75/75 | 96.1 | 0.923 | 1.000 | 0.977 | 0.989 | 0.987 | 0.009 | 0.9% |
| bright_0.40 | 75/75 | 96.1 | 0.921 | 1.000 | 0.989 | 0.989 | 0.987 | 0.023 | 2.1% |
| bright_0.25 | 75/75 | 96.0 | 0.918 | 1.000 | 0.989 | 0.989 | 0.987 | 0.034 | 3.0% |
| blur_1.5 | 75/75 | 96.0 | 0.922 | 0.982 | 0.989 | 0.989 | 0.987 | 0.021 | 2.7% |
| blur_3.0 | 75/75 | 96.0 | 0.916 | 0.969 | 0.974 | 0.989 | 0.987 | 0.045 | 3.7% |
| blur_5.0 | 75/75 | 96.1 | 0.908 | 0.975 | 0.974 | 0.974 | 0.973 | 0.074 | 4.4% |
| patch_torso | 74/75 | 90.0 | 0.882 | 0.947 | 0.902 | 0.934 | 0.920 | 0.025 | 5.6% |
| patch_lower | 75/75 | 95.9 | 0.891 | 0.971 | 0.974 | 0.989 | 0.987 | 0.020 | 4.6% |
| jpeg_15 | 75/75 | 96.0 | 0.926 | 0.982 | 0.961 | 0.974 | 0.973 | 0.045 | 5.4% |

`shift` = 与 `clean_paired` 同一帧、同一关节的欧氏距离 / clean 肩宽；`hi-conf shift>0.5sw` = 条件里 conf ≥ 0.9 的关节-帧中偏移 > 0.5 肩宽的比例。
（自录数据无关节 GT，shift 是相对 clean YOLO 输出的变化，不是真误差。）

## 主要发现

1. **纯像素的亮度和模糊几乎不影响冻结分类器**：亮到 0.25 倍 RF 仍 1.000、LSTM 0.989、ENS 0.989；
   blur σ=5 px 时 ENS 0.974；JPEG q=15 时 ENS 0.974。检测覆盖几乎不掉（96% 左右），
   与 item 4 特征空间的整侧 1 s dropout → RF 0.799 / LSTM 0.517 形成鲜明对比。
2. **唯一明显掉点的是遮挡片**：`patch_torso` 下 `biceps_curl_014` 整条 45 帧全部漏检（0 有效帧，记无结论），
   `arms_raised` 召回 LSTM 0.50 / ENS 0.67，ENS macro-F1 0.934；而 `patch_lower`（盖膝/踝）ENS 仍是 0.989。
3. **置信度在像素退化下同样不是误差条**：条件平均 conf 从 0.925 只降到 0.908–0.926（patch 到 0.88–0.89），
   但关节偏移明显变大（blur σ=5 中位 0.074、p90 0.384 肩宽；patch_torso p90 0.456）；
   conf ≥ 0.9 的关节-帧里仍有 2.7–5.6% 偏移超过 0.5 肩宽（patch_torso 最高 5.6%），
   与 item 5 自然条件 4.2% 同一量级——Gate A 的"高置信而偏"现象在图像级压力下继续存在。
4. **诚实的边界**：
   - `clean_paired`（只跑 75 条 test、共享 tracker）与原始 300 条 `pose_keypoints.csv` 有 **14/75 条 clip 略有差异**
     （resample 窗口漂 1–2 帧，max 0.434 肩宽）：BoT-SORT `persist=True` 的 tracker 状态跨 clip 传递。
     官方 clean macro-F1 为 RF 1.000 / LSTM 0.973 / ENS 0.989；这里的 `clean_paired` 为 RF 0.988 / LSTM 0.977 / ENS 0.989。
     所有 clean-vs-degraded 对比都用同一遍历的 `clean_paired` 作配对基线。
     要完全消除这点差异，可把全部 300 条按原顺序跑（每条件约 8 分钟，10 个条件约 80 分钟）。
   - 仍是同一受试者、同一间屋、同一衣服；合成像素退化不等于真实环境变化（Asad 原文：Synthetic robustness is not proof）。
   - 无 GT 关节，只有相对 clean 的偏移。
   - `*_unanswered_as_error` 字段（JSON 里）按"无结论=错"的保守口径给出；`acc_all ENS` 列即此口径。

## 复现

```bash
# 全量（10 条件 × 75 clips，约 22 分钟）
.venv/bin/python activity_demo/eval_image_degradation.py

# 只用缓存重算指标和图（秒级）
.venv/bin/python activity_demo/eval_image_degradation.py --stage analyze

# 冒烟（3 条 clip、指定条件、写到临时目录）
.venv/bin/python activity_demo/eval_image_degradation.py --out /tmp/smoke --limit 3 --only clean,bright_0.40
```

## 文件

- `activity_demo/eval_image_degradation.py` — 唯一代码文件（`CONDITIONS` + `degrade()` 为扩展点）
- `data/cache_<condition>.npz` — 每条件 75 条的 X(75,24,36)、Kr(75,24,17,3)、verdict、帧计数、stems、y
- `data/image_degradation_eval.json` — 全部指标、条件定义、meta 与 caveats
- `data/image_degradation_clips.csv` — 每 (condition, clip) 一行（pred / correct / conf / shift）
- `figures/fig6_image_degradation.{pdf,png}` — 2×3 图：上排 macro-F1（三条模型线/点），下排 frame coverage
- `README.md` — 本文件

## 如果要给论文分支（paper branch）扩展

- 整个文件只依赖 `features.compute_features`、`extract_keypoints.crop_and_resample`、`src.pose_backends.make_backend`、
  `actions.label_from_filename` 和两个冻结模型文件，不依赖 `live_demo` 的状态机 / 阈值 / GPIO。
- 加新退化：在 `CONDITIONS` 里加 `("name", ("kind", param))`，在 `degrade()` 加一个分支即可；
  其余（缓存、指标、CSV、图）自动覆盖。
- 换压缩/模糊参数只改 `CONDITIONS`，`--stage analyze` 重算很快；重跑 YOLO 才会走 `extract`。
- 换测试集（如 Penn Action）时，只需改 `load_test_split()` / `load_kpt_csv()` 与 `RAW_DIR`，特征与分类器接口不变。
