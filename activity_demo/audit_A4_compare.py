# -*- coding: utf-8 -*-
"""
audit_A4_compare.py —— A4 真实录屏缺失/遮挡验证：对账表 + 统计归档

读取 eval_A4_real_occlusion.py 的 JSON（both = 冻结 v8.11 基线，
missing = A2.6 当前默认缺失感知链），逐段匹配（pid + t_end + 段长），
输出：
  1. 两模型判定/护栏/重复播报差异段；
  2. 人工抽帧核对后的真值与结果分类（救回 / 退化 / 都错 / 混合长段）；
  3. 按段窗口缺失率 m 分层的统计；
  4. 真实录屏上「不完整帧」episode 统计（半身 / 贴镜头 / 遮挡）。

用法:
  .venv/bin/python activity_demo/audit_A4_compare.py
"""
import json
import os
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT_DIR = os.path.join(ROOT, "results", "fyp_A4_20261219")

# ---- 人工抽帧核对（只列判定发生变化的段；证据见 results/fyp_A4_20261219/stills/）----
GT = {
    "1941": {
        2: {"gt": "standing", "evidence": "P2 4.1-6.1s 双臂下垂站立（cy Δ0.028；头/踝出画）",
            "outcome": "rescued", "tag": "abstain→correct"},
        25: {"gt": "standing", "evidence": "P1 66.1-68.3s 静止站立（双臂垂放）",
             "outcome": "degraded", "tag": "correct→abstain"},
        53: {"gt": "biceps_curl", "evidence": "P2 127.1-127.7s 屈肘抬手至肩侧（同 audit_1941_v8.11 §二.2 129.6s 弯举）",
             "outcome": "degraded", "tag": "correct→abstain"},
    },
    "1932": {
        26: {"gt": "standing", "evidence": "P2 49.2-52.0s 站立不动（cy Δ0.049，双腿站直）",
             "outcome": "degraded", "tag": "abstain→wrong"},
        31: {"gt": "standing", "evidence": "P2 58.7-60.9s 站立不动（双臂垂放）",
             "outcome": "degraded", "tag": "abstain→wrong"},
        37: {"gt": "arms_raised", "evidence": "P2 72.4-75.6s 双臂直举过头→放下，腿并拢无跳（踝 y 恒 0.95、膝距 0.06）",
             "outcome": "both_wrong", "tag": "wrong→wrong"},
        40: {"gt": "mixed", "evidence": "P1 75.5-87.0s 长段含站立+深蹲(79.6-80.4s)+开合跳(83.6-84.4s)，无单一真值",
             "outcome": "ambiguous", "tag": "single-label vs abstain"},
        54: {"gt": "arms_raised", "evidence": "P1 104.7-106.5s 双臂直举过头（侧平举/上举），无屈肘弯举",
             "outcome": "degraded", "tag": "correct→wrong"},
        57: {"gt": "biceps_curl", "evidence": "P1 113.7-115.3s 双臂屈肘抬至肩高再放下（弯举一次）",
             "outcome": "rescued", "tag": "abstain→correct"},
    },
}


def load(tag):
    with open(os.path.join(OUT_DIR, f"a4_eval_{tag}.json"), encoding="utf-8") as f:
        return json.load(f)


def main():
    audit = {}
    lines = []
    for tag in ("1941", "1932"):
        d = load(tag)
        b = d["segments"]["both"]
        m = d["segments"]["missing"]
        assert len(b) == len(m)
        assert all(x["pid"] == y["pid"] and abs(x["t_end"] - y["t_end"]) < 1e-6
                   and x["seg_len"] == y["seg_len"] for x, y in zip(b, m))
        uniq = [(i, x, y) for i, (x, y) in enumerate(zip(b, m)) if not x["dup"]]
        diffs = []
        for i, (x, y) in enumerate(zip(b, m)):
            if x["verdict"] != y["verdict"] or str(x["guard"]) != str(y["guard"]) or x["dup"] != y["dup"]:
                g = GT[tag].get(i, {})
                diffs.append({
                    "idx": i, "pid": x["pid"], "t_end": x["t_end"], "len": x["seg_len"],
                    "m_full": x["m_full"], "vis_anchor": x["vis_anchor"],
                    "vis_lower": x["vis_lower"], "vis_head": x["vis_head"],
                    "vis_wrist": x["vis_wrist"],
                    "dup": [x["dup"], y["dup"]],
                    "base": {"verdict": x["verdict"], "prob": x["prob"], "raw": x["raw"],
                             "guard": x["guard"], "reason": x["reason"]},
                    "miss": {"verdict": y["verdict"], "prob": y["prob"], "raw": y["raw"],
                             "guard": y["guard"], "reason": y["reason"], "diag": y["diag"]},
                    "gt": g.get("gt"), "evidence": g.get("evidence"),
                    "outcome": g.get("outcome"), "change": g.get("tag"),
                })
        # strata by baseline window missing ratio
        strata = {"m=0": [], "0<m<0.30": [], "m>=0.30": []}
        for i, x, y in uniq:
            key = "m=0" if x["m_full"] == 0 else ("0<m<0.30" if x["m_full"] < 0.30 else "m>=0.30")
            strata[key].append((x, y))
        st_out = {}
        for k, rows in strata.items():
            vd = sum(1 for x, y in rows if x["verdict"] != y["verdict"])
            conf_low = sum(1 for x, y in rows if y["diag"] and y["diag"]["conf_low"])
            st_out[k] = {"n": len(rows), "verdict_diff": vd,
                         "conf_low_missing": conf_low,
                         "both_uncertain": sum(1 for x, y in rows if x["verdict"] == "uncertain" and y["verdict"] == "uncertain")}
        # outcome tallies
        outc = Counter(z["outcome"] for z in diffs if z["outcome"])
        # episodes
        eps = d["summary"]["episodes"]
        ep_info = {}
        for pid, lst in eps.items():
            total_frames = sum(e["frames"] for e in lst)
            longest = max(lst, key=lambda e: e["frames"]) if lst else None
            ep_info[pid] = {"n_episodes": len(lst), "frames": total_frames,
                            "longest": {"t0": longest["t0"], "t1": longest["t1"],
                                        "frames": longest["frames"],
                                        "low_names": longest["low_names"]}
                            if longest else None}
        gate = d["summary"]["gate"]
        conf_low_n = sum(1 for i, x, y in uniq if y["diag"] and y["diag"]["conf_low"])
        audit[tag] = {
            "video": d["video"], "duration_s": d["duration_s"],
            "n_segments": len(b), "n_uniq_both": len(uniq),
            "n_uniq_missing": sum(1 for y in m if not y["dup"]),
            "n_dups_both": sum(1 for x in b if x["dup"]),
            "n_dups_missing": sum(1 for y in m if y["dup"]),
            "verdict_diffs": sum(1 for i, x, y in uniq if x["verdict"] != y["verdict"]),
            "guard_diffs": sum(1 for i, x, y in uniq if str(x["guard"]) != str(y["guard"])),
            "conf_low_missing": conf_low_n,
            "gate": gate,
            "kp_repaired_frames": d["summary"]["kp_repaired_frames"],
            "carry_pid_frames": d["summary"]["carry_pid_frames"],
            "held_frames": d["summary"]["n_held_frames"],
            "episodes": ep_info,
            "strata": st_out,
            "outcomes": dict(outc),
            "diffs": diffs,
        }
        lines.append(f"== {tag} ==")
        lines.append(json.dumps({k: v for k, v in audit[tag].items() if k != "diffs"},
                                ensure_ascii=False, indent=1))
        for z in diffs:
            lines.append(
                f"#{z['idx']} P{z['pid']} @{z['t_end']}s len={z['len']} m={z['m_full']} | "
                f"B:{z['base']['verdict']} {z['base']['prob']} raw={z['base']['raw']} g={z['base']['guard']} | "
                f"M:{z['miss']['verdict']} {z['miss']['prob']} raw={z['miss']['raw']} g={z['miss']['guard']} | "
                f"GT={z['gt']} outcome={z['outcome']} ({z['change']}) | {z['evidence']}")

    with open(os.path.join(OUT_DIR, "a4_audit.json"), "w", encoding="utf-8") as f:
        json.dump(audit, f, ensure_ascii=False, indent=1)
    txt = "\n".join(lines)
    with open(os.path.join(OUT_DIR, "a4_audit.txt"), "w", encoding="utf-8") as f:
        f.write(txt)
    print(txt)


if __name__ == "__main__":
    main()
