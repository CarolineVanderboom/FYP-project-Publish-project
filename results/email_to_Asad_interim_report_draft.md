# Email draft — sending the interim report to Asad for review

**To:** Dr Mujtaba Asad
**Subject:** FYP interim report — draft for your review (submission 22 Dec, 15:00)
**Attachment:** `COMP3050_Interim_Report_YihanZhang_20616645.pdf` (21 pages, 4,723 words)

---

Dear Dr Asad,

Attached is the draft of my COMP3050 interim report, which is due on Tuesday 22 December at 15:00. I would be very grateful for any comments you have before I submit it.

The report is structured around what has been built and evaluated so far, plus the plan for the second half:

- **Completed work.** The real-time multi-person prototype (YOLO11s-pose with tracking, 36-d windowed pose features, RF + LSTM ensemble and an event-driven segmentation state machine). On held-out clips from my 300 self-recorded clips the models score 1.000 (RF) and 0.973 (LSTM); the report states clearly that these are same-subject, same-room results. The 10 December two-person recording is used as evaluation only and gives 98.1% both-person detection over the scored span (2 IDs, 0 ID switches) with 54 finalised action segments. I have also summarised the occlusion probe and the limitations this exposes.
- **Plan for the rest of the year.** One focused direction — adaptive joint reliability, i.e. weighting each landmark by its estimated reliability rather than treating all 17 keypoints equally — with a concrete week-four gate and a risk table, followed by evaluation on an external dataset and the dissertation schedule.

I would particularly value your view on three points:

1. Whether the balance between completed work and forward plan matches what is expected at interim stage.
2. Whether adaptive joint reliability is the right single focus, and whether the week-four gate and success criteria are sensible or too ambitious.
3. Whether any claim in the evaluation is stated too strongly or needs a comparison / failure case added.

If you could send comments by Sunday 20 December, that would leave me time to revise before the deadline. I am also happy to bring a printed copy to our next meeting if that is easier.

Thank you for your time.

Best regards,
Yihan Zhang
Student ID: 20616645
BSc Computer Science and Artificial Intelligence
scyyz32@nottingham.edu.cn

---

## 发送提示（这段不要粘进邮件）
- 直接把 `interim_report/COMP3050_Interim_Report_YihanZhang_20616645.pdf` 作为附件拖进邮件即可（131 KB，附件没问题，不用传 OneDrive）。
- 不必附 Overleaf zip / 源码，除非他回信要；报告封面/声明里的邮箱和字数已是最终版。
- 三个问题是有意给他"可操作的审阅点"：若时间紧他只回一条也能改；如果不想显得催，可把"by Sunday 20 December"改成"before the deadline if at all possible"。
- 截止：**12 月 22 日（周二）15:00**，留 20 日（周日）作为自己修改缓冲。
