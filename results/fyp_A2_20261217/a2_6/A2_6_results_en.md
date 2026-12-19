# A2.6 Input-quality-gated fusion + low-quality / low-confidence warnings

- Date: 2026-12-19
- Same 75 test clips and the 13 combined pixel-degradation conditions as A2.5.
- Gate trained ONLY on 225 train clips × 14 synthetic conditions (GroupKFold OOF, threshold = negative-FPR ≤0.005, threshold=0.197, OOF AUC=1.000).
- Route: `w_route=max(w_rf_m(m), 1.0 if quality_low else 0.5)`; `p_route=w_route*p_RF(A2.2)+(1-w_route)*p_LSTM_mask(A2.3)`.
- Confidence-low (pre-registered): `ptop<0.60 or margin<0.20 or RF_top!=LSTM_mask_top`.

## Headline

- Test gate: normal+light 0/525 flagged (max q_prob 0.175 < 0.197); heavy 525/525 flagged (min q_prob 0.702).
- Mean macro-F1 (light 6): ENS 0.982, A2.4 1.000, A2.6 1.000.
- Mean macro-F1 (heavy 7): ENS 0.702, A2.4 0.726, A2.6 0.837.
- Mean macro-F1 (all 13 degraded): ENS 0.832, A2.4 0.853, A2.6 0.912.

## Heavy tier (answered-clip macro-F1)

| condition | verdict | frozen ENS | A2.4 adaptive | A2.6 gate | A2.6 unanswered-as-error | conf-low caught errors |
|---|---|---|---|---|---|---|
| stack_heavy | 75/75 | 0.771 | 0.739 | 0.935 | 0.935 | 6/6 |
| dark_blur | 58/75 | 0.200 | 0.176 | 0.344 | 0.300 | 30/36 |
| noise_lowres | 59/75 | 0.527 | 0.515 | 0.871 | 0.783 | 8/8 |
| dim_patch_torso | 74/75 | 0.734 | 0.866 | 0.912 | 0.907 | 7/7 |
| heavy_patch_lower | 75/75 | 0.876 | 0.894 | 0.949 | 0.949 | 4/4 |
| overexposed | 75/75 | 0.960 | 0.988 | 0.954 | 0.954 | 3/3 |
| stack_heavy_patch | 75/75 | 0.849 | 0.906 | 0.891 | 0.891 | 6/8 |

- conf_low: caught 64/72 routed errors; false flags on clean+light: 15/525 (all correct predictions, conservative rule).
- Abstention on conf_low yields ~100% accuracy on answered heavy clips in 5/7 conditions but coverage drops to 15–88% and unanswered-as-error is much worse than answering; recommend warnings as advisory rather than auto-refusal.
- Counter-examples: overexposed (A2.6 0.954 vs A2.4 0.988) and stack_heavy_patch (0.891 vs 0.906); dark_blur remains 0.344 (58/75 answered).

## Caveats

- route direction (low quality -> trust RF more) was motivated by A2.5 test observations; same synthetic test conditions -> optimistic, not new-data validation
- gate threshold calibrated on train-clip synthetic degradations only; test clips never used for fitting
- same person/room/clothing synthetic degradations, NOT real-environment proof
- test clips n=75; one clip ≈ 0.013 macro-F1; heavy conditions with low coverage must be read with unanswered-as-error
- Gate separation on synthetic test is near-perfect (normal max 0.175 vs heavy min 0.702); real-world image quality is continuous and will have a grey zone — recalibrate on real recordings.
