# -*- coding: utf-8 -*-
"""Generate pilot_numbers.tex (LaTeX macros for items 1 and 5) from
data/conf_error_summary.json so the documents cannot drift from the data.

Run: .venv/bin/python results/meeting_pack_20261216/source/make_pilot_numbers.py
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
SUMM = os.path.join(HERE, "..", "data", "conf_error_summary.json")

s = json.load(open(SUMM))
ov = s["overall"]["e_cross"]
hi = s["high_confidence_errors"]
kin = s["overall"]["e_kin"]
lines = [
    "% auto-generated from data/conf_error_summary.json (eval_conf_error.py)",
    r"\newcommand{\pilotRho}{%.2f}" % ov["spearman_conf_vs_err"],
    r"\newcommand{\pilotAUC}{%.2f}" % ov["auroc_conf_detects_err_tau0.5"],
    r"\newcommand{\pilotErrAll}{%.1f}" % (100 * ov["err_rate_tau0.5"]),
    r"\newcommand{\pilotHiRate}{%.1f}" % (100 * hi["0.9"]["err_rate_within"]),
    r"\newcommand{\pilotHiShare}{%.0f}" % (100 * hi["0.9"]["share_of_all_erroneous"]),
    r"\newcommand{\pilotHiN}{%s}" % f"{hi['0.9']['n_joint_frames']:,}".replace(",", "{,}"),
    r"\newcommand{\pilotN}{28{,}050}",
    r"\newcommand{\pilotRhoKin}{%.2f}" % kin["spearman_conf_vs_err"],
    r"\newcommand{\pilotAUCKin}{%.2f}" % kin["auroc_conf_detects_err_tau0.5"],
]
out = os.path.join(HERE, "pilot_numbers.tex")
open(out, "w").write("\n".join(lines) + "\n")
print("wrote", out)
