# Email draft (final) — sending the code/data/video package to Asad

**To:** Dr Mujtaba Asad
**Subject:** FYP — current code, data and the two 10 Dec videos (before our next meeting)

---

Hi Asad,

Ahead of our next supervision meeting I have put my current code and data together with the two
10 Dec videos in the two links below. You mentioned you had not seen the actual code and data yet,
so this is the real v8.11 system rather than a summary — details are in `README_FOR_ASAD.md` inside
the zip.

Links:
- `[OneDrive link — FYP_handoff_20261216.zip]` (41 MB: the working code, the 300 self-recorded
  clips, the trained models, the per-clip train/test split, the offline replay video, the raw replay
  JSON and the evaluation/audit reports).
- `[OneDrive link — 录屏2026-12-10 19.41.00.mov]` (original 3024×1964 screen recording, 1.1 GB;
  the zip also contains a 1280×832 copy of it for quick viewing).

What is in it:
1. **The two videos from the 10 Dec 19:41 session** — (a) the real-time screen recording
   (camera → on-screen skeletons and per-person labels) and (b) the same recording re-processed
   offline with the current pipeline on a black canvas, whose verdicts match the JSON exactly.
2. **Code, data and models** — the working pipeline, the 300 self-recorded clips
   (`activity_data.npz`), the trained models, the raw replay JSON and the evaluation/audit reports.
   The raw clip mp4s (452 MB) are not bundled — happy to share them too if useful.

One point on the data: the 12-10 recording is evaluation only — training used only my 300
self-recorded clips (225/75 stratified split, seed 42). On the same recording the offline replay
gives two-person detection of 1608/1639 = 98.1% in the scored span (2 IDs, 0 ID switches), with
54 finalised action segments and 4 abstentions.

I am also preparing the items on your "For your next supervision meeting" list and will bring them
to the meeting.

Happy to walk through any part of it at the meeting.

Best,
Yihan

---

## 发送提示（这段不要粘进邮件）
- 两个链接都已放进邮件后，删掉上面带方括号的占位符文字，只留链接。
- 发之前用无痕窗口点一遍两个链接，确认 Asad 的账号能打开（OneDrive 共享权限：组织内可查看 /
  或指定他的邮箱；确认 1.1 GB 那个上传已完成而不是"正在同步"）。
- 最后一句"preparing the items..."只在确实准备带那 5 样去开会时保留；如果某样（比如两张图）
  还做不出来，可改成 "I am also going through the list in your 'For your next supervision
  meeting' section and will bring what I have to the meeting."
- 不要再往这封邮件里塞 gap statement / comparison matrix / 两张图 —— 那是会上材料，不是会前阅读，
  而且其中两张图还没做出来。
