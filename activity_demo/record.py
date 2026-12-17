# -*- coding: utf-8 -*-
"""
record.py —— 按"一次动作"录制训练视频（导师要求的数据格式）

== 为什么要改 ==
旧版是"按一下 s，录 10 秒保持不动的姿势"。导师看了直接指出这是
static pose（静态姿势），LSTM 没有序列可学，所以结果不会好。原话：
  "Lstm only works when you have a sequence ... this is a static pose,
   there is no change. This is not a data set."
新版：按一次键 = 录一次完整动作（起 -> 做 -> 回），一次动作 = 一个 mp4 = 一个训练样本。

== 怎么用 ==
.venv/bin/python activity_demo/record.py

窗口里按数字键选动作（见 actions.py）：
  1 站立静止   2 双臂平举   3 深蹲
  4 弯举       5 肩推       6 开合跳
侧面专录（2026-12-06 补：导师 12/3 指出 squat/curl/press 缺侧面角度）：
  7 深蹲-侧面   8 弯举-侧面   9 肩推-侧面
坐姿专录（2026-12-07 补：现场实测导师坐姿做动作时误判 squat——
          坐姿形态是 300 站姿样本的分布外盲区）：
  a 坐姿-平举   b 坐姿-弯举   c 坐姿-肩推
q / ESC 退出

按下数字键后进入"连拍模式"：3 秒准备倒计时 -> 自动录 3 秒一次动作 ->
1.5 秒间隙（回到起始姿势）-> 自动录下一次 …… 一直录到按 ESC 或 q 为止。
每次动作单独存一个文件，编号自动递增。目标：每个动作 30~50 次。

== 侧面数据怎么存、怎么用 ==
1~6 存 data/raw_actions/（正面，直接进训练）；
7~9 存 data/raw_actions_side/（侧面，先隔离）。侧面文件名是
{squat|biceps_curl|shoulder_press}_side_{编号}.mp4——带 side 后缀，
拷进 raw_actions/ 混训时不会覆盖同名正面文件，extract 的
label_from_filename 也能正确认出类别（按名字包含关系兜底）。
流程：侧面录完 → 用 extract --raw-dir data/raw_actions_side 出骨架截图质检
→ 合格的拷进 data/raw_actions/ → 重跑 extract + train 混入重训。

== 坐姿数据怎么存、怎么用 ==
a/b/c 存 data/raw_actions_sitting/（坐姿，先隔离）。文件名是
{arms_raised|biceps_curl|shoulder_press}_sit_{编号}.mp4——带 sit 后缀，
拷进 raw_actions/ 混训不撞号，label_from_filename 的名字包含兜底
照样解析出正确类别。流程同侧面：录完 → extract --raw-dir
data/raw_actions_sitting 出骨架截图质检 → 合格拷进 raw_actions/ →
重跑 extract + train。

== 为什么坐姿只有上肢三类（重要）==
坐姿下腿折叠的静态形态本身接近蹲底，若录"squat 坐姿版"等于亲手
制造类别混淆源；开合跳坐姿物理上不存在。所以坐姿只补判别信息
在手臂上的三类——这正好覆盖现场翻车场景（导师坐着做 press/curl）。
squat/jj 坐姿/腿折叠段的拒判由推理端腿部判据护栏兜底（v8）。

== 三条硬要求（数据质量的红线）==
1. 每次都要"从静止开始"：站好不动 -> 开始做 -> 做完回到起始姿势。
   不要摆好姿势再按录制，那样又变成静态姿势了。
2. 全身入画（头顶到脚，手举起来也不出框），离摄像头 2~2.5 米，镜头平视。
3. 30~50 次之间要有变化：站左/站右/稍微近一点远一点、快做/慢做。
   全都一模一样的数据，模型只会背答案，导师一问泛化就露馅。

== 录完会告诉你什么 ==
每段录完打印 motion（画面变化量）。motion 太小 = 这段几乎没动，
建议删掉重录——这是当场就能发现数据不好的自检，不用等训练完才发现。
"""
import os
import glob
import time

import cv2

from actions import ACTIONS, KEY2IDX

HERE = os.path.dirname(os.path.abspath(__file__))
# 朋友模式（2026-12-10，unseen subject 测试集采集）：FRIEND=1 启动，
# 正面 1~6 键全部存 raw_actions_friend/（与训练集物理隔离，永不进训练）。
# 用途：跨被试泛化评测——训练集只有本人，朋友数据纯当考题。
FRIEND_DIR = os.path.join(HERE, "data", "raw_actions_friend")
FRIEND_MODE = os.environ.get("FRIEND", "0") != "0"
RAW_DIR = FRIEND_DIR if FRIEND_MODE else os.path.join(
    HERE, "data", "raw_actions")   # 新版数据单独放，不污染数据/raw 里的旧 10 秒数据
SIDE_DIR = os.path.join(HERE, "data", "raw_actions_side")  # 侧面数据隔离区：质检合格后再拷进 raw_actions 混训
SIT_DIR = os.path.join(HERE, "data", "raw_actions_sitting")  # 坐姿数据隔离区（同侧面套路）
W, H = 1280, 720

# ---- 侧面专录（2026-12-06）----
# 为什么不给 actions.py 加新类别：actions.py 是"类别真相"（6 类不变，模型不动），
# 侧面只是同一动作的另一个拍摄视角 = 数据采集变体，不是新标签。
# label 带 _side 后缀 → 拷进 raw_actions/ 不撞号；label_from_filename
# 兜底逻辑（名字包含）照样能解析出正确类别。
# 只开导师点名的三个动作（squat/curl/press 侧面缺失最严重）。
SIDE_ACTIONS = [
    {"key": "7", "label": "squat_side", "name": "squat",
     "zh": "深蹲-侧面",
     "hint": "侧身站（左肩或右肩朝镜头），站直->下蹲->站起；全身入镜"},
    {"key": "8", "label": "biceps_curl_side", "name": "biceps_curl",
     "zh": "弯举-侧面",
     "hint": "侧身站，手臂下垂->屈肘->放下；远离镜头那侧手臂别被身体挡死"},
    {"key": "9", "label": "shoulder_press_side", "name": "shoulder_press",
     "zh": "肩推-侧面",
     "hint": "侧身站，双手肩侧->上推过头顶->收回；手腕全程不出上边框"},
]
SIDE_KEY2ACTION = {a["key"]: a for a in SIDE_ACTIONS}

# ---- 坐姿专录（2026-12-07，v8 录屏诊断后补）----
# 动机：12/7 现场实测，导师坐着做 press/curl 时特征量纲崩坏（腿 y 35 vs
# 训练站姿 ~13，坐姿+侧身让肩宽归一分母失真）→ 误判 squat 0.79。300 个
# 样本全是"站姿"，坐姿形态是真实分布外盲区。
# 只开上肢三类：坐姿 squat 咬合蹲底形态（自造混淆源），jj 坐姿不存在。
# 按键用 a/b/c（数字 1~9 已被正面+侧面占满）。
SIT_ACTIONS = [
    {"key": "a", "label": "arms_raised_sit", "name": "arms_raised",
     "zh": "坐姿-平举",
     "hint": "坐稳，双手垂在腿侧 -> 抬起到肩同高 -> 放下；头到腰全程入镜"},
    {"key": "b", "label": "biceps_curl_sit", "name": "biceps_curl",
     "zh": "坐姿-弯举",
     "hint": "坐稳，手臂垂 -> 屈肘收到肩前 -> 放下；上身保持正直"},
    {"key": "c", "label": "shoulder_press_sit", "name": "shoulder_press",
     "zh": "坐姿-肩推",
     "hint": "坐稳，双手肩侧 -> 上推过头顶 -> 收回；手别出上边框"},
]
SIT_KEY2ACTION = {a["key"]: a for a in SIT_ACTIONS}

DUR = 3.0          # 一次动作录 3 秒（够慢动作做完；快的动作会多出静止尾巴，extract 会自动裁掉）
COUNTDOWN = 3      # 第一次开始前的准备时间
GAP = 1.5          # 两次动作之间的间隙（回到起始姿势）
MOTION_WARN = 1.2  # 画面变化量低于这个值 = 几乎没动，提示重录
WIN = "record  (1-6=front, 7-9=side, a-c=sitting, q=quit)"


def next_index(label, raw_dir):
    """已有的最大编号 +1（用 max 而不是 count，删过文件也不会重号覆盖）。"""
    idxs = []
    for p in glob.glob(os.path.join(raw_dir, f"{label}_*.mp4")):
        stem = os.path.splitext(os.path.basename(p))[0]
        tail = stem.rsplit("_", 1)[-1]
        if tail.isdigit():
            idxs.append(int(tail))
    return max(idxs) + 1 if idxs else 1


def _hud(frame, lines, color=(0, 255, 255), bar=None):
    """在预览画面上画提示（只画在显示副本上，绝不写进训练视频）。"""
    out = frame.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 30 * len(lines) + 16), (0, 0, 0), -1)
    for i, (txt, col, scale) in enumerate(lines):
        cv2.putText(out, txt, (18, 34 + 30 * i), cv2.FONT_HERSHEY_SIMPLEX,
                    scale, col, 2, cv2.LINE_AA)
    if bar is not None:
        frac, bar_col = bar
        h, w = out.shape[:2]
        cv2.rectangle(out, (0, h - 18), (w, h), (30, 30, 30), -1)
        cv2.rectangle(out, (0, h - 18), (int(w * frac), h), bar_col, -1)
    return out


def countdown(cap, title, hint, seconds):
    """倒计时，给时间跑位/回到起始姿势。

    返回 (是否继续, 实测采集帧率)。帧率必须实测：摄像头标称 30fps，
    实际常常只有 18~25fps；如果按 30 写进视频，动作会被快放，序列时间就错了。
    """
    t0 = time.time()
    n = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            return False, 30.0
        n += 1
        elapsed = time.time() - t0
        remain = max(0.0, seconds - elapsed)
        lines = [
            (f"{title}  in {remain:.1f}s", (0, 180, 255), 1.1),
            (hint, (255, 255, 255), 0.7),
            ("c=cancel   esc=stop session", (180, 180, 180), 0.6),
        ]
        cv2.imshow(WIN, _hud(frame, lines, bar=(1 - remain / max(seconds, 1e-6), (0, 180, 255))))
        k = cv2.waitKey(1) & 0xFF
        if k in (ord("c"), 27):
            return False, 30.0
        if remain <= 0:
            break
    fps = n / max(elapsed, 1e-6)
    return True, float(min(max(fps, 10.0), 60.0))


def record_rep(cap, label, idx, action_zh, fps=30.0, raw_dir=RAW_DIR):
    """录一次动作。返回 (帧数, motion 变化量)。motion 用于当场判断"有没有动"。"""
    path = os.path.join(raw_dir, f"{label}_{idx:03d}.mp4")
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    if not writer.isOpened():
        print(f"[错误] 打不开写入器：{path}")
        return 0, 0.0

    t0 = time.time()
    n, motion_sum = 0, 0.0
    prev_gray = None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        elapsed = time.time() - t0
        if elapsed >= DUR:
            break

        writer.write(frame)          # 先写干净帧（不带任何 HUD 文字），再画预览
        n += 1

        small = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (160, 90))
        if prev_gray is not None:
            motion_sum += float(cv2.absdiff(small, prev_gray).mean())
        prev_gray = small

        remain = DUR - elapsed
        lines = [
            (f"REC  {action_zh}  {label}_{idx:03d}", (0, 0, 255), 1.0),
            (f"{remain:.1f}s left   MOVE NOW - do one full rep", (0, 255, 255), 0.8),
        ]
        cv2.imshow(WIN, _hud(frame, lines, bar=(elapsed / DUR, (0, 0, 255))))
        k = cv2.waitKey(1) & 0xFF
        if k in (ord("q"), 27):
            break

    writer.release()
    motion = motion_sum / max(n - 1, 1)
    return n, motion


def run_session(cap, a, raw_dir):
    """连拍模式：一次按键，连录这个动作的很多次，直到用户按 ESC/q。
    a：动作描述 dict（正面用 actions.ACTIONS 的条目，侧面用 SIDE_ACTIONS
    的条目，结构一致：label/name/zh/hint）。"""
    label = a.get("label", a["name"])   # 正面条目没有 label 字段，用 name
    idx = next_index(label, raw_dir)
    existing = len(glob.glob(os.path.join(raw_dir, f"{label}_*.mp4")))
    print(f"\n[连拍] {a['zh']} ({label})  已有 {existing} 次，从 {label}_{idx:03d}.mp4 开始")
    print(f"[要点] {a['hint']}")
    print(f"[存到] {raw_dir}")
    print("       每次都要从静止开始，做完回起始姿势；ESC/q 结束这个动作")

    ok0, fps = countdown(cap, f"READY: {a['zh']}", a["hint"], COUNTDOWN)
    if not ok0:
        print("[取消] 没开始")
        return 0

    saved, weak = 0, []
    while True:
        n, motion = record_rep(cap, label, idx, a["zh"], fps, raw_dir)
        if n == 0:
            break
        saved += 1
        flag = ""
        if motion < MOTION_WARN:
            flag = "  <-- 变化太小，建议删掉重录"
            weak.append(f"{label}_{idx:03d}.mp4")
        print(f"  #{saved:<2d} {label}_{idx:03d}.mp4  {n} 帧 @{fps:.0f}fps  motion={motion:.1f}{flag}")
        idx += 1

        # 间隙：回到起始姿势；顺便重新实测一次帧率（光线变化时帧率会掉）
        ok_g, fps2 = countdown(cap, f"next rep #{saved + 1}",
                               "回到起始姿势，准备", GAP)
        if not ok_g:
            break
        fps = fps2

    print(f"[本轮完成] {a['zh']} 录了 {saved} 次")
    if weak:
        print(f"[注意] 这 {len(weak)} 段动作幅度太小，建议检查后重录：{', '.join(weak)}")
    return saved


def main():
    os.makedirs(RAW_DIR, exist_ok=True)
    os.makedirs(SIDE_DIR, exist_ok=True)
    os.makedirs(SIT_DIR, exist_ok=True)
    # RECORD_SRC 可指向一个视频文件做无摄像头自测（默认 0 = 摄像头）
    src = os.environ.get("RECORD_SRC", "0")
    cap = cv2.VideoCapture(int(src) if src.isdigit() else src)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
    if not cap.isOpened():
        print("[错误] 摄像头打不开。检查 macOS 隐私设置：系统设置 -> 隐私与安全性 -> 摄像头")
        return

    print("=" * 68)
    print(" 按一次键 = 连录这个动作的每一次（每次一个 mp4，每次一个训练样本）")
    for a in ACTIONS:
        print(f"   {a['key']} = {a['zh']:<8s} ({a['name']})")
    print(" 侧面专录（存 raw_actions_side/，质检后再拷进 raw_actions/ 混训）：")
    for a in SIDE_ACTIONS:
        print(f"   {a['key']} = {a['zh']:<10s} ({a['label']})")
    print(" 坐姿专录（存 raw_actions_sitting/，质检后再拷进 raw_actions/ 混训）：")
    for a in SIT_ACTIONS:
        print(f"   {a['key']} = {a['zh']:<10s} ({a['label']})")
    print("   q / ESC = 退出")
    print(f" 正面存到 {RAW_DIR}")
    print(f" 侧面存到 {SIDE_DIR}")
    print(f" 坐姿存到 {SIT_DIR}")
    print("=" * 68)
    print("[红线] 全身入画（头顶到脚、举手不出框），离摄像头 2~2.5 米，镜头平视")
    print("[红线] 每次从静止开始 -> 做动作 -> 回起始姿势；不要摆好姿势再录")
    print("[红线] 侧面：侧身对镜头（左肩或右肩朝镜头），同样全身入镜")
    print("[红线] 坐姿：镜头对准头到膝盖（腿可出画，上肢类有腿缺失增强），椅子稳固")

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        lines = [("front: 1=stand 2=arms 3=squat 4=curl 5=press 6=jack",
                  (0, 255, 255), 0.66),
                 ("side: 7=squat 8=curl 9=press   (saved separately)",
                  (170, 160, 255), 0.66),
                 ("sit:  a=arms  b=curl  c=press  (head-to-knee framing)",
                  (150, 220, 150), 0.66),
                 ("WHOLE BODY IN FRAME?  head-to-feet, hands never cut off",
                  (0, 255, 0), 0.62)]
        if FRIEND_MODE:
            lines.insert(0, ("*** FRIEND MODE: saving to raw_actions_friend "
                             "(test-only, never trained) ***", (0, 0, 255), 0.70))
        cv2.imshow(WIN, _hud(frame, lines))
        k = cv2.waitKey(1) & 0xFF
        if k in (ord("q"), 27):
            break
        key = chr(k)
        if key in KEY2IDX:
            run_session(cap, ACTIONS[KEY2IDX[key]], RAW_DIR)
        elif key in SIDE_KEY2ACTION:
            run_session(cap, SIDE_KEY2ACTION[key], SIDE_DIR)
        elif key in SIT_KEY2ACTION:
            run_session(cap, SIT_KEY2ACTION[key], SIT_DIR)

    cap.release()
    cv2.destroyAllWindows()

    files = sorted(glob.glob(os.path.join(RAW_DIR, "*.mp4")))
    print(f"\n[总结] {RAW_DIR} 共 {len(files)} 段")
    for a in ACTIONS:
        c = len(glob.glob(os.path.join(RAW_DIR, f"{a['name']}_*.mp4")))
        need = max(0, 30 - c)
        tail = "OK" if c >= 30 else f"还差 {need} 次"
        print(f"  {a['zh']:<8s} {c:>3d} 次   {tail}")

    side_files = sorted(glob.glob(os.path.join(SIDE_DIR, "*.mp4")))
    if side_files:
        print(f"\n[总结] {SIDE_DIR} 共 {len(side_files)} 段（侧面，目标每动作 10~20 次）")
        for a in SIDE_ACTIONS:
            c = len(glob.glob(os.path.join(SIDE_DIR, f"{a['label']}_*.mp4")))
            print(f"  {a['zh']:<10s} {c:>3d} 次")
        print("  [下一步] 质检：.venv/bin/python activity_demo/extract_keypoints.py"
              " --raw-dir data/raw_actions_side --no-csv")
        print("           （看 vis/ 里 *_side_* 的骨架截图；合格后拷进"
              " data/raw_actions/ 重跑 extract + train 混训）")

    sit_files = sorted(glob.glob(os.path.join(SIT_DIR, "*.mp4")))
    if sit_files:
        print(f"\n[总结] {SIT_DIR} 共 {len(sit_files)} 段（坐姿，目标每动作 10~20 次）")
        for a in SIT_ACTIONS:
            c = len(glob.glob(os.path.join(SIT_DIR, f"{a['label']}_*.mp4")))
            print(f"  {a['zh']:<10s} {c:>3d} 次")
        print("  [下一步] 质检：.venv/bin/python activity_demo/extract_keypoints.py"
              " --raw-dir data/raw_actions_sitting --no-csv")
        print("           （看 vis/ 里 *_sit_* 的骨架截图；合格后拷进"
              " data/raw_actions/ 重跑 extract + train 混训）")
    print("\n下一步：.venv/bin/python activity_demo/extract_keypoints.py")


if __name__ == "__main__":
    main()
