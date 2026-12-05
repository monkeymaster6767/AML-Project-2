# AML 2026 — Task 2 (Mitral Valve Segmentation) — Handoff / Current State

Context for a fresh agent (new machine / new session). Task overview lives in
`README.md`; this file records **what was changed, what was tried, the results,
and what's next**.

## Task & data (recap)

- Segment the mitral valve in echo videos. Test set provides **video only** (no
  box), so the submission model must localize + segment from video alone.
- Metric = **median IoU over test videos** (per-video IoU pooled over the 3
  annotated frames). CV mirrors this.
- Data: 46 amateur (112×112, non-expert labels), 19 expert (~600×900, expert
  labels), 20 test. Only 3 labeled frames/video.
- Valve is tiny: ~0.6% of expert frame pixels. This is the core problem.

## Code changes made this session

All in `src/aml2026/models/solution.py` (the `unet` model) unless noted.

1. **Aspect-ratio-preserving resize + zero-pad** (was squashing to square).
   `_pad_params` / `_resize_pad` scale the long side to `size`, pad the short
   side with 0, and `predict` crops the pad back off before upsampling.
2. **Motion feature** — optional 2nd input channel `|frame − temporal_median|`,
   percentile-clipped. (`motion` param.)
3. **Loss dispatch** — `bce`, `dice`, `tversky`, `bce_dice`, `bce_tversky`
   (`_criterion`). Tversky params `alpha`/`beta`; `smooth`; `loss_weight` scales
   the overlap term vs BCE; `pos_weight` reweights the BCE positive class;
   `clip_grad` clips gradient norm.
4. **Normalization** — `norm` param: `"percentile"` (default; clip 0.5–99.5% →
   [0,1]), `"standardize"`, `"none"` (/255).
5. **Amateur pretraining** — `pretrain_amateur` (inline), `pretrain_epochs`,
   `pretrain_lr`, and `pretrained_path` (load a saved checkpoint at start of
   `fit`). Amateur items are loaded once and cached (`_AMATEUR_CACHE`).
6. **Weight-init seeding** (`torch.manual_seed(seed)` before building the net)
   + seeded DataLoader generator for reproducibility.
7. **Box-crop training + coarse-to-fine inference** — `crop` / `crop_margin`.
   Train-time crops around the **label** bbox (per-frame, not the static `box`,
   which only covers the first labeled frame and doesn't track the moving
   valve). Test-time: coarse full-frame pass → threshold → bbox+margin → fine
   pass on crop → paste back, with full-frame fallback if nothing found.

Also in this session:
- `src/aml2026/validation.py`: `dump_val_predictions`, overlay PNGs, `.npz`
  dumps, animated GIFs (`_save_video_gif`). `cross_validate` now takes
  `dump_dir` and `gif`.
- `scripts/validate.py`: `--dump-dir` and `--gif` flags.
- Installed `matplotlib` + `scikit-image` (already declared in `pyproject.toml`
  under the `viz` extra).

## `unet` model params (with current defaults)

```
size=256, epochs=50, batch_size=8, lr=1e-4, base=32, threshold=0.5,
seed=0, verbose=True, motion=False, loss="bce", alpha=0.7, beta=0.3,
smooth=1.0, loss_weight=1.0, clip_grad=0.0, pos_weight=1.0,
norm="percentile", pretrain_amateur=False, pretrain_epochs=20,
pretrain_lr=1e-3, pretrained_path=None, crop=False, crop_margin=0.4
```

Note: `lr` was flipped to `1e-4` (finetune default); `pretrain_lr` defaults to
`1e-3`.

## Experiment log (5-fold CV, expert only, 19 videos)

| config | median IoU | notes |
|---|---|---|
| baseline `bce`, size 256 | **0.423** (mean 0.364) | under-segmentation (recall ~0.4–0.6) |
| `bce_tversky` α=0.7 β=0.3 | ~0.35 | fixed recall but **unstable** — one fold diverged (fp/tp 10×); recovered the 2 catastrophic misses |
| `bce_dice` pos_weight=30 loss_weight=0.5 clip=1.0 | 0.335 (mean 0.338) | more stable; still one over-seg outlier + under-seg on hard videos |
| + `norm` percentile + inline amateur pretrain | 0.306 | heavy over-segmentation (fp/tp 2.7×) |
| **`pretrained_path` (amateur bce pretrain) → finetune** | **0.470** (mean 0.449) | **best so far**; balanced (fp/tp 0.9×) |

Best current config:

```bash
# 1) pretrain amateur (full-frame, plain BCE)
python scripts/train.py --model unet --datasets amateur \
    --params '{"epochs":20,"size":256,"lr":1e-3,"loss":"bce"}' \
    --output checkpoints/unet_amateur.pkl

# 2) CV finetune + eval (loads amateur weights, finetunes expert)
python scripts/validate.py --model unet --folds 5 --datasets expert \
    --params '{"epochs":30,"size":256,"loss":"bce_dice","pos_weight":30,"loss_weight":0.5,"clip_grad":1.0,"pretrained_path":"checkpoints/unet_amateur.pkl"}' \
    --dump-dir submissions/cv_dump
```

## Key findings / decisions

- **BCE under extreme class imbalance under-segments.** Tversky/Dice fixed the
  recall, but Tversky has a **degenerate over-prediction attractor** (its FP
  penalty is β-downweighted and saturates), so it's unstable — which fold
  diverges is random. `pos_weight` on BCE is the *stable* way to fix
  under-segmentation (BCE's FP penalty `-log(1-p)` is unbounded).
- **Normalization matters**: videos range from mean intensity ~18 (dark,
  `R82Q2AL9P7`) to ~51–61 (bright, `RZ9W7OK2EO`). A fixed `/255` gives very
  different dynamic ranges. `norm="percentile"` addresses this.
- **Persistent hard videos**: `R82Q2AL9P7` (darkest, largest valve) and
  `RZ9W7OK2EO` (brightest, largest valve) consistently under-segment across
  every loss. `RZ9W7OK2EO` still ~0.07 even in the best run.
- **Motion** showed 6× motion/background separation on the labels, but adding it
  as a channel *hurt* the score empirically. De-prioritized.
- **Amateur vs expert**: amateur is 112×112 with the valve at ~1.0% of frame;
  expert ~600×900 with valve at ~0.6%. Big domain/resolution gap → amateur
  pretrain is a coin-flip; it helped in the best run (0.470 vs 0.335 dice-only).
- **Box is train-only** (test has none) and is a *static* rectangle from the
  first labeled frame, so it doesn't track the moving valve. Use the label bbox
  for train-time cropping instead.
- **`unet_pretrained.pkl` = amateur-pretrain → expert-finetune (final model)**;
  submit it with `make_submission.py`. `unet_amateur.pkl` = amateur-only, use as
  `pretrained_path` for CV (avoids leakage; `unet_pretrained.pkl` already saw
  all 19 expert videos).

## Useful commands

```bash
# CV with dumps + GIFs
python scripts/validate.py --model unet --folds 5 --datasets expert \
    --params '<json>' --dump-dir submissions/cv_dump --gif

# train final model
python scripts/train.py --model unet --datasets expert \
    --params '<json>' --output checkpoints/unet.pkl

# submission
python scripts/make_submission.py --load checkpoints/unet.pkl --output submissions/submission.csv

# analyze a dump (per-video tp/fp/fn + median)
python - <<'PY'
import numpy as np, csv, glob
rows = list(csv.DictReader(open('submissions/cv_dump/per_video.csv')))
iou = [float(r['iou']) for r in rows]
print('median', np.median(iou), 'mean', np.mean(iou))
for r in sorted(rows, key=lambda r: float(r['iou'])):
    print(f"{r['name']:12s} iou={r['iou']}  tp={r['tp']} fp={r['fp']} fn={r['fn']}")
PY
```

## Next steps (in priority order)

1. **Evaluate box-crop** (just implemented, not yet benchmarked) — add
   `"crop":true,"crop_margin":0.4` to the finetune config.
2. **Shape prior** (deferred): keep-largest-connected-component + hole-fill as
   cheap post-processing on the mask.
3. **Attention U-Net** (deferred): cheap (~10–25% overhead), helps suppress
   background (the over-segmentation failure mode).
4. Maybe a per-video adaptive threshold (global 0.5 can't serve both under- and
   over-segmenting videos).
