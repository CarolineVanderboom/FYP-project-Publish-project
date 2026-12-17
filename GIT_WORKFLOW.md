# Git 工作流（2026-12-17 建立）

项目根：`/Users/zhangyihan/FYP_Confidence_Pose`

## 分支约定

- `main`：**冻结基线** = 2026-12-17 状态（v8.11 管线、300 条自录数据与模型、interim report、会议材料包、image degradation 评测）。只读对照用，不直接在上面开发。
- `fyp`：**Track A（FYP）** —— 按 project proposal 做：缺失关键点鲁棒方法、简单 UI、多人多动作实时 demo。
- `paper-idea1`：**Track B（论文）** —— Penn Action 可行性、GT 关节级评测、Gate A、Idea 1 多线索可靠性。

## 规则

1. 开发只在自己的分支上修改和 commit；`main` 保持冻结。
2. 两个分支改**不重叠**的文件优先；共享文件（`src/pose_backends.py`、`activity_demo/features.py`、`extract_keypoints.py`、`actions.py`、`activity_demo/models/`）如果要改，只在一个分支改，另一个需要时手动复制或 cherry-pick，避免自动 merge。
3. 里程碑打 tag：如 `fyp-ui-v1`、`paper-gateA`。
4. `.gitignore` 已排除：`.venv/`、原始视频目录（`raw_actions*`、`data/raw_videos`）、`_backup/`、`activity_demo/vis/`、`results/videos/`、handoff 压缩包与副本、日志、`__pycache__`。这些只留在本机磁盘，不进 git。
5. 想同时开两个工作目录（一边 FYP 一边 paper，不用切分支）：

```bash
git worktree add ../FYP_Confidence_Pose_paper paper-idea1
```

## 常用命令

```bash
git status
git branch -a
git switch fyp            # 切到 FYP 分支
git switch paper-idea1    # 切到论文分支
git add -A && git commit -m "fyp: add simple UI shell"
git log --oneline --graph --all
```
