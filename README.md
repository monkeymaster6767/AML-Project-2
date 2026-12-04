# ETH AML 2026 — Project Task 2 (Mitral Valve Segmentation)

Experiment repo for the Kaggle competition `eth-aml-2026-project-task-2`.

## Task

Segment the mitral valve in echocardiography videos: given a video
`(H, W, T)` (uint8), predict a binary mask of the same shape where `True` marks
mitral-valve pixels. The test set provides **only the video** (no bounding box),
so a submission model must segment the valve from the video alone.

Training data provides, per video:

| key       | type                          | meaning                                    |
|-----------|-------------------------------|--------------------------------------------|
| `name`    | str                           | unique video id                            |
| `video`   | ndarray `(H, W, T)` uint8     | the video                                  |
| `box`     | ndarray `(H, W)` bool         | bounding box around the valve (train only) |
| `label`   | ndarray `(H, W, T)` bool      | ground-truth mask (sparse, 3 frames)       |
| `frames`  | list[int]                     | the 3 annotated frame indices              |
| `dataset` | str                           | `"amateur"` / `"expert"`                   |

Only the 3 frames in `frames` are annotated. The `amateur` videos are low
resolution and labeled by non-experts; the `expert` videos are high resolution
and labeled by cardiologists. **The test set is evaluated on expert labels
only**, so it is up to you how much (if any) of the amateur data to train on.

## Data facts (measured)

| | amateur | expert | test |
|---|---|---|---|
| videos | 46 | 19 | 20 |
| resolution | 112×112 | 579–731 × 600–863 | 582–732 × 612–1007 |
| frames (T) | 109–334 | 54–159 | 39–125 |
| annotated frames | 3/video (138 total) | 3/video (57 total) | none |
| box size (px) | 805–1998 | 15k–46k | none |
| valve size (fg px/frame) | 51–223 | 1962–8413 | — |

Key takeaways:

1. **The test set is expert-resolution** (`~600–1000` wide), matching the
   *expert* train videos — the amateur 112×112 videos are a big domain/resolution
   gap.
2. **The valve is tiny** — ~2845 px out of ~450k in expert frames (≈0.6%), so
   this is a small-object / severe class-imbalance problem, and IoU punishes
   over- and under-segmentation.
3. **Supervision is sparse** — only 195 labeled frames total (3 per video), which
   argues for temporal propagation / semi-supervised methods over a pure
   per-frame CNN.
4. **No prompt at test** — the box is train-only, so the model must *localize*
   the valve itself (semantic-segmentation framing, not first-frame VOS).

## Evaluation

The competition metric is the **median Jaccard index (IoU) over all test
videos**, where each video's IoU is computed over its full segmentation mask
(pooled across all frames). Validation mirrors this by computing a per-video
IoU pooled over the annotated frames and taking the median across videos.

## Submission format

Each video's full `(H, W, T)` mask is flattened in C order (time axis fastest)
and run-length encoded. Each contiguous run of `True` pixels becomes one CSV row:

```csv
id,value
E9AHVWGBUF_0,"[8835416, 1]"
E9AHVWGBUF_1,"[8835519, 1]"
```

- `id` = `{name}_{run_index}` (0-based, ordered by position; `i` is arbitrary,
  it only needs to be unique)
- `value` = `"[start, length]"`

The reference `data/sample.csv` and the provided `task3.ipynb` use this format
(verified round-trip in `src/aml2026/encoding.py`).

## Setup

```bash
cd "AML Project 1"
uv venv
uv pip install .            # install aml2026 + deps (numpy, pandas, tqdm)
uv pip install ".[train]"   # add torch for the U-Net model
```

Download the competition data (train/test pickles):

```bash
python scripts/download_data.py          # downloads data/train.pkl, data/test.pkl
# or: kaggle competitions download -c eth-aml-2026-project-task-2 -f train.pkl -p data
```

The scripts add `src/` to `sys.path` themselves, so they work even without a
package install. You can also point scripts at another data directory with
`--data-dir PATH` (or the `AML_DATA_DIR` env var). On Kaggle Notebooks the data
dir is auto-detected (see below).

> **macOS / iCloud note:** if `import aml2026` fails after `uv pip install -e .`,
> the `.pth` file may have been flagged hidden by iCloud. Either use a plain
> `uv pip install .`, or run:
> `chflags nohidden .venv/lib/python3.12/site-packages/*.pth`

## Workflow

### 1. Cross-validate a model

```bash
python scripts/validate.py --model frame_diff --params '{"threshold": 40}' --folds 5
python scripts/validate.py --model frame_diff --datasets expert --folds 5   # expert videos only
python scripts/validate.py --model unet --quick                            # fast-tinkering preset
```

Prints the per-fold median IoU and the overall `median / mean ± std`.
`--metric` can be `iou`, `dice`, `precision`, or `recall`.

### Fast experimentation (tinkering)

Don't run architecture search on the full set — use a subset. Speed knobs, in
order of impact:

| knob | effect |
|---|---|
| `--params '{"size": 96}'` | input resolution (quadratic speedup) |
| `--params '{"epochs": 3}'` | just to catch crashes/wiring |
| `--max-videos 8` | cap training videos (deterministic) |
| `--folds 2`, `--datasets expert` | fewer, better-matched videos |

`--quick` bundles all of these (`folds=2`, `max-videos=8`, `datasets=expert`,
`epochs=3`, `size=96`); any explicitly-passed flag or `--params` key still wins.

The three-stage loop:

```bash
# 1) smoke test (~5 sec): does it run / does loss drop?
python scripts/validate.py --model unet --quick

# 2) real signal (~min): trust the IoU here
python scripts/validate.py --model unet --folds 5 --datasets expert \
    --params '{"epochs": 30, "size": 256}'

# 3) final model
python scripts/train.py --model unet --datasets expert \
    --params '{"epochs": 100, "size": 256}' --output checkpoints/unet.pkl
```

The dataset is small (195 labeled frames), so the cost is `epochs × folds ×
size`, not data size. You can do ~90% of architecture search locally on MPS.

### 2. Train a model (optional)

```bash
python scripts/train.py --model my_model --params '{"lr": 1e-3}' --output checkpoints/my_model.pkl
```

Models whose `fit()` is a no-op (all built-in baselines) skip this step.

### 3. Create a submission

```bash
# from a registered model + params
python scripts/make_submission.py --model frame_diff --params '{"threshold": 40}' \
    --output submissions/submission.csv

# from a saved model
python scripts/make_submission.py --load checkpoints/my_model.pkl \
    --output submissions/submission.csv
```

### 4. Submit to Kaggle

```bash
python scripts/submit.py --file submissions/submission.csv --message "frame_diff"
```

Runs `kaggle competitions submit -c eth-aml-2026-project-task-2 -f ... -m ...`.
Submissions are limited, so don't burn them on baselines.

## Adding a new model

Drop a file in `src/aml2026/models/` (or anywhere importable). The only
requirements: subclass `BaseModel`, implement `predict(video, box=None) ->
(H, W, T) bool`, and (optionally) `fit(train_items)`.

```python
import numpy as np
from aml2026.models import BaseModel, register

@register("my_model")          # optional; lets you use --model my_model
class MyModel(BaseModel):
    def __init__(self, threshold: float = 30.0, **kwargs):
        super().__init__(**kwargs)
        self.threshold = threshold

    def fit(self, train_items):   # optional: video/box/label/frames per item
        return self

    def predict(self, video, box=None):
        return np.abs(video.astype(np.float32) - np.median(video, axis=-1, keepdims=True)) > self.threshold
```

Reference it two ways:

- **Module path** (zero friction, no registration needed):
  `--model aml2026.models.my_model:MyModel`
- **Registry name**: add `from .my_model import MyModel` to
  `src/aml2026/models/__init__.py`, then `--model my_model`.

Built-in models:

| name | file | notes |
|---|---|---|
| `empty` | `models/baselines.py` | all-False (pipeline sanity check) |
| `frame_diff` | `models/baselines.py` | pixels differing from first/median frame |
| `median_bg` | `models/baselines.py` | pixels far from per-pixel temporal median |
| `box_fill` | `models/baselines.py` | fills the box (validation only) |
| `unet` | `models/solution.py` | 2D U-Net, trained, frame-by-frame |

The interface contract is in `models/base.py` (`BaseModel`, `@register`, and the
`MODEL_REGISTRY`).

## Running in the cloud

The dataset is small enough that a Mac MPS GPU suffices for most runs, but for
long clean training you can use free GPU notebooks.

### Kaggle Notebooks (easiest for this competition)

- Create a notebook from the competition page and enable a **GPU T4/P100**.
- The data is already mounted at `/kaggle/input/eth-aml-2026-project-task-2/`;
  `config.py` auto-detects it, so no `--data-dir` needed.
- `torch`, `numpy`, `pandas`, `tqdm`, and the `kaggle` CLI are preinstalled and
  pre-authenticated.
- Setup is just:

```python
!git clone https://github.com/<you>/<repo>.git
%cd <repo>
!python scripts/validate.py --model unet --quick
!python scripts/train.py --model unet --datasets expert --params '{"epochs":100}' --output checkpoints/unet.pkl
!python scripts/make_submission.py --load checkpoints/unet.pkl --output submissions/submission.csv
!python scripts/submit.py --file submissions/submission.csv --message "kaggle unet"
```

Caveat: the VM is ephemeral. Mount Google Drive (or use `/kaggle/working` +
"Save Version") to persist checkpoints; re-clone/`git pull` each session to sync
code changes.

### Google Colab

Same idea, but the data is **not** pre-mounted, so you must provide your Kaggle
API key (`kaggle.json`) and download the pickles each session:

```python
!git clone https://github.com/<you>/<repo>.git && cd <repo>
!pip install -q torch numpy pandas tqdm
from google.colab import files
!mkdir -p ~/.kaggle
files.upload()                    # upload kaggle.json, then:
!mv kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json
!kaggle competitions download -c eth-aml-2026-project-task-2 -f train.pkl -p data
!kaggle competitions download -c eth-aml-2026-project-task-2 -f test.pkl -p data
!python scripts/train.py --model unet --params '{"epochs":60}' --output checkpoints/unet.pkl
```

There is no clean public "Colab API" to link a repo and auto-spend GPU hours —
it's manual notebook work. For rapid architectural iteration, local MPS is
usually faster to edit; use cloud for long/final runs.

## Suggested reading

**Medical / small-object segmentation (foundation)**
- U-Net — Ronneberger et al. 2015
- nnU-Net — Isensee et al. 2021 (auto-configured pipeline, great recipe to copy)
- DeepLabV3+ — Chen et al. 2018 (atrous conv / ASPP for multi-scale context)
- MONAI — standard framework for medical-imaging training loops/losses/augmentation

**Losses for imbalanced segmentation**
- Dice loss — Milletari et al. 2016 (V-Net)
- Tversky / Focal-Tversky — Salehi et al. 2017; Focal loss — Lin et al. 2017
- Practical default: `BCE + Dice` combined

**Video object segmentation (temporal / propagation)**
- STCN — Cheng et al. 2021; XMem — Cheng & Schwing 2022; Space-Time Memory — Oh et al. 2019
- Note: these assume a first-frame mask; since test has none, pair them with an
  auto-generated initial mask (e.g. your 2D segmentation) and propagate/refine.

**Echocardiography domain**
- EchoNet-Dynamic — Ouyang et al. 2020 (cardiac ultrasound segmentation/tracking)
- Search "mitral valve segmentation deep learning" for anatomy-specific work

**Practical (not papers):** speckle-noise / elastic-deformation augmentation,
test-time augmentation, and leave-one-video-out validation for the small expert set.

## Notes

- The graded metric is the median IoU over test videos; the CV loop reports it
  directly (per-video IoU pooled over annotated frames, then the median).
- Test predictions are generated with `box=None`; models that require a box
  cannot be used for submission.
- `data/*.pkl` is gitignored (large, Kaggle-provided).
