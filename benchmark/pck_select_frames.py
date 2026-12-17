#!/usr/bin/env python3
"""PCK frame selection + extraction.

Picks frames with reliable YOLO detections across the 3 usable videos,
extracts them as JPGs for manual annotation, saves the YOLO predictions
for those frames (so pck_compute.py can compare GT vs prediction), and
generates a self-contained HTML annotation tool in the same folder.

Run:  .venv/bin/python benchmark/pck_select_frames.py
"""
import cv2, os, json
import pandas as pd

ROOT = "/Users/zhangyihan/FYP_Confidence_Pose"
CSV_DIR = os.path.join(ROOT, "benchmark/results")
VID_DIR = os.path.join(ROOT, "data/raw_videos")
OUT_DIR = os.path.join(ROOT, "data/pck_frames")
os.makedirs(OUT_DIR, exist_ok=True)

VIDEOS = ["Shoplifting001_x264", "Stealing002_x264", "Fighting002_x264"]
# 13 COCO keypoints used in the selection report comparison (no eyes/ears)
KP13 = ["nose", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
        "left_wrist", "right_wrist", "left_hip", "right_hip", "left_knee",
        "right_knee", "left_ankle", "right_ankle"]
N_PER_VIDEO = 8  # 8 x 3 = 24 frames


def pick_main_person(df):
    """person_id with the most frames (stable main subject)."""
    counts = df.groupby("person_id")["frame_idx"].nunique().sort_values(ascending=False)
    return int(counts.index[0])


def select_frames(df, pid, n):
    """Sample n frames for this person, preferring high-confidence reliable joints,
    then time-spreading the choice."""
    sub = df[df.person_id == pid]
    rel = sub[sub.kp_name.isin(["left_shoulder", "right_shoulder", "left_hip", "right_hip"])]
    quality = rel.groupby("frame_idx")["conf"].mean().sort_values(ascending=False)
    top = quality.head(40).index.sort_values().tolist()
    if len(top) <= n:
        chosen = top
    else:
        step = len(top) / n
        chosen = [top[int(i * step)] for i in range(n)]
    return sorted(int(f) for f in chosen)


def extract_frame(video, frame_idx):
    cap = cv2.VideoCapture(os.path.join(VID_DIR, video + ".mp4"))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ret, frame = cap.read()
    cap.release()
    if not ret:
        return None
    return frame


def build_html(frames):
    """Self-contained HTML annotator. frames = list of {stem, jpg, kps}."""
    items = json.dumps([{"stem": f["stem"], "jpg": f["stem"] + ".jpg"} for f in frames])
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>PCK keypoint annotator</title>
<style>
body {{ font-family: -apple-system, sans-serif; margin: 16px; background:#fafafa; }}
#wrap {{ max-width: 820px; margin: 0 auto; }}
h2 {{ font-size: 16px; }}
#status {{ font-size: 13px; color: #444; margin: 8px 0; }}
#canvas-wrap {{ position: relative; display: inline-block; }}
canvas {{ border: 1px solid #ccc; background:#000; cursor: crosshair; }}
#kpname {{ font-size: 14px; font-weight: 600; margin: 8px 0; color: #c0392b; }}
button {{ font-size: 13px; padding: 6px 12px; margin: 4px 4px 4px 0; cursor: pointer; }}
.hint {{ font-size: 12px; color: #777; margin-top: 6px; }}
code {{ background:#eee; padding:1px 4px; border-radius:3px; }}
</style>
</head>
<body>
<div id="wrap">
<h2>PCK keypoint annotator</h2>
<div id="status"></div>
<div id="kpname"></div>
<div id="canvas-wrap"><canvas id="cv" width="480" height="360"></canvas></div>
<div>
  <button onclick="markInvisible()">Mark invisible / skip (N)</button>
  <button onclick="prevFrame()">&laquo; Prev</button>
  <button onclick="nextFrame()">Next &raquo;</button>
  <button onclick="exportJSON()">Export GT JSON</button>
</div>
<div class="hint">Click the highlighted keypoint on the image. Order: nose, shoulders, elbows, wrists, hips, knees, ankles (left then right). Use <code>N</code> or the button if the joint is not visible. Progress auto-saves to localStorage.</div>
</div>
<script>
const KP13 = ["nose","left_shoulder","right_shoulder","left_elbow","right_elbow","left_wrist","right_wrist","left_hip","right_hip","left_knee","right_knee","left_ankle","right_ankle"];
const FRAMES = {items};
const IMG_W = 480, IMG_H = 360;
let GT = JSON.parse(localStorage.getItem("pck_gt") || "{{}}");
let idx = parseInt(localStorage.getItem("pck_idx") || "0", 10);
let kpi = 0;
const cv = document.getElementById("cv");
const ctx = cv.getContext("2d");
const img = new Image();
let scale = 1;

function loadFrame() {{
  idx = Math.max(0, Math.min(FRAMES.length - 1, idx));
  localStorage.setItem("pck_idx", idx);
  kpi = 0;
  const f = FRAMES[idx];
  img.onload = () => {{
    scale = Math.min(IMG_W / img.width, IMG_H / img.height);
    cv.width = img.width * scale;
    cv.height = img.height * scale;
    redraw();
  }};
  img.src = f.jpg;
  if (!GT[f.stem]) GT[f.stem] = {{ keypoints: [] }};
}}

function redraw() {{
  ctx.drawImage(img, 0, 0, cv.width, cv.height);
  const f = FRAMES[idx];
  const data = GT[f.stem] && GT[f.stem].keypoints || [];
  // draw already-marked points
  for (const p of data) {{
    ctx.fillStyle = p.visible ? "#2ecc71" : "#999";
    ctx.beginPath();
    ctx.arc(p.x * cv.width, p.y * cv.height, 4, 0, 2 * Math.PI);
    ctx.fill();
    ctx.fillStyle = "#000";
    ctx.font = "9px sans-serif";
    ctx.fillText(p.name, p.x * cv.width + 6, p.y * cv.height + 3);
  }}
  // highlight current target
  if (kpi < KP13.length) {{
    const done = data.length;
    document.getElementById("kpname").textContent =
      "Frame " + (idx + 1) + "/" + FRAMES.length + "  -  Click: " + KP13[kpi] + "  (" + (done) + "/" + KP13.length + " done)";
  }} else {{
    document.getElementById("kpname").textContent =
      "Frame " + (idx + 1) + "/" + FRAMES.length + "  -  all 13 done, press Next";
  }}
}}

cv.onclick = (e) => {{
  if (kpi >= KP13.length) return;
  const r = cv.getBoundingClientRect();
  const x = (e.clientX - r.left) / cv.width;
  const y = (e.clientY - r.top) / cv.height;
  const f = FRAMES[idx];
  if (!GT[f.stem]) GT[f.stem] = {{ keypoints: [] }};
  GT[f.stem].keypoints.push({{ name: KP13[kpi], x: +x.toFixed(4), y: +y.toFixed(4), visible: true }});
  kpi++;
  save();
  redraw();
}};

function markInvisible() {{
  if (kpi >= KP13.length) return;
  const f = FRAMES[idx];
  GT[f.stem].keypoints.push({{ name: KP13[kpi], x: -1, y: -1, visible: false }});
  kpi++;
  save(); redraw();
}}

function save() {{ localStorage.setItem("pck_gt", JSON.stringify(GT)); }}
function prevFrame() {{ if (kpi < KP13.length && !confirm("This frame has only " + kpi + "/13 points. Go back anyway?")) return; idx--; loadFrame(); }}
function nextFrame() {{ if (kpi < KP13.length && !confirm("This frame has only " + kpi + "/13 points. Skip ahead anyway?")) return; idx++; loadFrame(); }}

function exportJSON() {{
  const blob = new Blob([JSON.stringify(GT, null, 2)], {{ type: "application/json" }});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "gt_annotations.json";
  a.click();
}}

document.addEventListener("keydown", (e) => {{
  if (e.key === "n" || e.key === "N") markInvisible();
}});
loadFrame();
</script>
</body>
</html>
"""


def main():
    predictions = {}
    frames_meta = []
    for v in VIDEOS:
        csv = os.path.join(CSV_DIR, f"{v}__yolo11s-pose.csv")
        df = pd.read_csv(csv)
        df = df[df.kp_name.isin(KP13)]
        if df.empty:
            print(f"WARN: {v} has no rows for the 13 keypoints, skipping")
            continue
        pid = pick_main_person(df)
        frames = select_frames(df, pid, N_PER_VIDEO)
        print(f"{v}: main person={pid}, selected {len(frames)} frames: {frames}")
        sub = df[(df.person_id == pid) & (df.frame_idx.isin(frames))]
        for fidx in frames:
            frame = extract_frame(v, fidx)
            if frame is None:
                print(f"  WARN: could not read frame {fidx} of {v}")
                continue
            stem = f"{v}__f{fidx}__p{pid}"
            cv2.imwrite(os.path.join(OUT_DIR, stem + ".jpg"), frame)
            kps = {}
            for _, row in sub[sub.frame_idx == fidx].iterrows():
                kps[row.kp_name] = {"x": float(row.x), "y": float(row.y), "conf": float(row.conf)}
            predictions[stem] = {
                "video": v, "frame_idx": int(fidx), "person_id": int(pid),
                "keypoints": kps
            }
            frames_meta.append({"stem": stem})

    with open(os.path.join(OUT_DIR, "yolo_predictions.json"), "w") as f:
        json.dump(predictions, f, indent=2)

    # self-contained HTML annotator next to the images
    html = build_html(frames_meta)
    with open(os.path.join(OUT_DIR, "pck_annotate.html"), "w") as f:
        f.write(html)

    print(f"\nDone. {len(frames_meta)} frames -> {OUT_DIR}")
    print(f"Open: {OUT_DIR}/pck_annotate.html  (in a browser)")
    print(f"After annotating, export gt_annotations.json into {OUT_DIR}/")
    print(f"Then run: .venv/bin/python benchmark/pck_compute.py")


if __name__ == "__main__":
    main()
