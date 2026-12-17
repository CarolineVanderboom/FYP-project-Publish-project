# Activity demo — training report

- Samples: 300 (one sample = one full repetition)
- Classes: standing, arms_raised, squat, biceps_curl, shoulder_press, jumping_jack
- Per-class counts: {'standing': 30, 'arms_raised': 47, 'squat': 54, 'biceps_curl': 64, 'shoulder_press': 72, 'jumping_jack': 33}
- Split: stratified random (1 sample per video -> grouping degenerates) (train=225, test=75)
- Augmentation (2026-12-07 rebalanced, symmetric across all 6 classes after a live field failure showed leg-missing forms were squat/jumping_jack-exclusive and hijacked every verdict): +225 each of leg-frozen (hold-completion form), leg-zeroed, leg-frozen+crop-stretched, leg-zeroed+crop-stretched, ankle-masked (knees visible), and swapped-legs (hallucinated leg trajectories) copies for ALL classes; +225 each of head-masked, head-masked+hip-leg-masked, left-right mirrored, and proportion-jittered (0.94-1.06) copies added 2026-12-15 (all classes; label-preserving transforms of the training clips only -- no frames from the 12-10 evaluation recordings); +159 hip+leg-masked copies for upper-body/standing classes only (squat/jumping_jack deliberately excluded -- their discriminative signal is entirely in legs/hips, so a fully-blind lower body should yield uncertain, enforced by the inference-side guard; +228 overhead-clipped copies (wrist pinned at top edge; classes: arms_raised, shoulder_press, jumping_jack); +225 y-scale-jittered copies (all classes, y columns & wrist-relative-height x0.78-1.08, camera/elevation mismatch) and +35 arms_arc copies for arms_raised only (lateral-raise frames rotated 20-85 deg about the shoulder into a diagonal/overhead straight-arm arc; v8.8, all from the 300 training clips only)
- Model: RandomForest(300 trees, balanced)
- Input: 864-d = 24 frames x 36 features

## Results

Accuracy: **1.000**

```
                precision    recall  f1-score   support

      standing       1.00      1.00      1.00         8
   arms_raised       1.00      1.00      1.00        12
         squat       1.00      1.00      1.00        13
   biceps_curl       1.00      1.00      1.00        16
shoulder_press       1.00      1.00      1.00        18
  jumping_jack       1.00      1.00      1.00         8

      accuracy                           1.00        75
     macro avg       1.00      1.00      1.00        75
  weighted avg       1.00      1.00      1.00        75

```

Confusion matrix (rows=true, cols=pred), labels=['standing', 'arms_raised', 'squat', 'biceps_curl', 'shoulder_press', 'jumping_jack']:

```
[[ 8  0  0  0  0  0]
 [ 0 12  0  0  0  0]
 [ 0  0 13  0  0  0]
 [ 0  0  0 16  0  0]
 [ 0  0  0  0 18  0]
 [ 0  0  0  0  0  8]]
```

> Caveat: train/test come from the same person / room / session,
> so this number is optimistic w.r.t. a new subject.


## LSTM (supervisor-specified temporal model, v2)

- Same data, same split as RF (seed=42)
- Model: LSTM(input 36 -> hidden 64, 2 layers) -> dropout -> fc(6)
- Input: 24 frames sampled uniformly over one repetition
- Augmentation (2026-12-15): same symmetric blocks as RF plus head-masked / head-masked+hip-leg-masked / left-right mirrored / proportion-jittered copies of the training clips, plus v8.8 y-scale-jitter (x0.78-1.08) and arms_arc (arms_raised only, 20-85 deg overhead arc) (no frames from the 12-10 evaluation recordings)
- Training: per-epoch temporal-jitter augmentation (random 0-2 frame head/tail trim + re-resample + Gaussian noise 0.012) simulating the live-path rendering, plus validation early-stopping (patience=120)

Accuracy: **0.973**

```
                precision    recall  f1-score   support

      standing       1.00      1.00      1.00         8
   arms_raised       1.00      1.00      1.00        12
         squat       1.00      0.85      0.92        13
   biceps_curl       0.94      1.00      0.97        16
shoulder_press       0.95      1.00      0.97        18
  jumping_jack       1.00      1.00      1.00         8

      accuracy                           0.97        75
     macro avg       0.98      0.97      0.98        75
  weighted avg       0.97      0.97      0.97        75

```

Confusion matrix (rows=true, cols=pred), labels=['standing', 'arms_raised', 'squat', 'biceps_curl', 'shoulder_press', 'jumping_jack']:

```
[[ 8  0  0  0  0  0]
 [ 0 12  0  0  0  0]
 [ 0  0 11  1  1  0]
 [ 0  0  0 16  0  0]
 [ 0  0  0  0 18  0]
 [ 0  0  0  0  0  8]]
```
