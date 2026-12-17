# MoveNet 接入说明（跑之前看这里）

## 为什么走 ONNX 而不是官方 TFLite

MoveNet 官方只发 **TFLite / TF Hub** 两种格式，而 TensorFlow 装不上 Python 3.14。
所以用第三方转好的 ONNX 版本 + 你已有的 `onnxruntime`（已装）。
精度和 TFLite 版基本一致，不用装 TF 那一大堆依赖。

## 第 1 步：下载模型文件（一次就够）

```bash
# 在项目根目录 FYP_Confidence_Pose 下
mkdir -p models
curl -L -o models/movenet_lightning.onnx \
  "https://huggingface.co/Xenova/movenet-singlepose-lightning/resolve/main/onnx/model.onnx"
ls -lh models/movenet_lightning.onnx     # 约 9.4 MB 就对了
```

如果 curl 也失败，浏览器打开上面那个链接手动下载，放到 `models/` 下即可。

## 第 2 步：跑

```bash
.venv/bin/python benchmark/run_benchmark.py --backend movenet
```

## 第 3 步：看前两行输出（很重要）

初始化时会打印模型真实的输入/输出形状，例如：

```
[movenet] 输入: input [1, 192, 192, 3]
[movenet] 输出: output_0 [1, 1, 17, 3]
```

对照检查三件事：

| 检查项 | 正常 | 不对怎么办 |
|---|---|---|
| 输入尺寸 | (1, 192, 192, 3) 或 (1, 256, 256, 3) | 代码自动读取，无需改 |
| 输出最后一维 | 2 或 3（3 = 带分数） | 2 表示不带分数，conf 列会填 1.0，报告里要标注"该列不可比" |
| 首帧体检 | 不报警 | 报警就按提示加 `--movenet-scale 0-255` 重跑 |

如果修改后仍有异常，用 `--movenet-order xy` 再试（个别导出会把 [y,x] 转成 [x,y]）。

## MoveNet 与前三个模型的三点关键差别（写进对比报告，别漏）

1. **单人模型**：singlepose 每帧最多 1 个人，画面里有多个时只给"最像主角"的那个。
   所以 `person_id` 恒为 0；它天然不具备多目标能力（要多人得用 multipose 版）。
2. **输出顺序是 [y, x]**，不是 [x, y]——最经典的踩坑点，代码里已按原生顺序处理。
3. **输入尺度不统一**：不同 ONNX 导出有的是 0~1，有的是 0~255。
   尺度选错**不会报错**，只会输出垃圾坐标，所以加了首帧体检。

## 可选：thunder 版（更大更准）

把上面 URL 里的 `movenet-singlepose-lightning` 换成 `movenet-singlepose-thunder`
（同样有 `onnx/model.onnx`），文件约 40MB，输入 256×256，代码同样自动读取尺寸。
