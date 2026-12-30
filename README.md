<p align="center"><img alt="rsna-aneurysm banner" src="docs/images/banner.svg" width="100%"></p>

# rsna-aneurysm

English | [日本語](README.ja.md)

A solution for [RSNA Intracranial Aneurysm Detection](https://www.kaggle.com/competitions/rsna-intracranial-aneurysm-detection) (Kaggle 2025).
After `pip install`, preprocessing, training and inference each run with a single command.

**Kaggle Private LB: 0.804** (Public 0.779, late submission after the competition ended)

The solution is an average of two 2.5D CNNs:
- **exp016**: EfficientNet-B2, trained in two stages — the image encoder is trained first and then frozen, and a bidirectional GRU over slices is trained on top
- **exp017**: EfficientNet-B3, single stage
- Both use a per-series crop around the head (96 slices × 256px) and fairly strong data augmentation
- Inference uses horizontal-flip and zoom (0.9 / 1.0 / 1.1×) TTA

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/architecture-dark.svg">
  <img alt="Inference pipeline: DICOM, preprocessing, two 2.5D CNNs, flip and zoom TTA, 14 probabilities" src="docs/images/architecture-light.svg" width="100%">
</picture>

5-fold CV is 0.813 (without TTA). See [Results](#results) for details and [Reproducing the best solution](#reproducing-the-best-solution) for the steps.

## Task and metric

- For each brain CTA / MRA / MRI series, predict whether an aneurysm is present, and whether one is present at each of 13 locations
- Metric: weighted mean of the AUCs of the 14 labels ("Aneurysm Present" has weight 13, each location has weight 1)

## Installation

```bash
pip install "rsna-aneurysm[train] @ git+https://github.com/t5kit/rsna-intracranial-aneurysm-detection"
```

- The `[train]` extra installs torch and timm, which the image models need. It is not needed for the metadata-only baseline
- Configs (labels, metric, per-experiment settings) ship with the package, so you can pass short names such as `--exp exp007`

For development, clone the repository and use [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/t5kit/rsna-intracranial-aneurysm-detection && cd rsna-intracranial-aneurysm-detection
uv sync --extra train
uv run pytest
```

- The tests use only synthetic data, so they run without the competition data or a GPU (about 5 minutes on a laptop CPU)
- Tests that compare our metric with Kaggle's official metric are skipped unless you save the official metric code
  (from the competition's metric notebook) to `data/external/official_metric.py` or point `RSNA_OFFICIAL_METRIC` to it

## Data

The data is not included in this repository.

1. Join the competition on Kaggle and accept the rules
2. Create an API token under Kaggle Settings → API (`kaggle auth login` or `~/.kaggle/kaggle.json`)
3. Run `rsna-aneurysm download` to fetch the CSVs. Use `--all` to fetch everything including the images (very large)

By default the data is expected in `data/raw/` under the current directory.
Set the environment variable `RSNA_DATA_ROOT` if it is elsewhere.
`RSNA_PROCESSED_ROOT` sets where preprocessed data goes, and `RSNA_OUTPUT_ROOT` sets where training outputs go.

## Usage

Running these in order reproduces everything end to end. Run the image steps on a machine with a GPU (e.g. a Kaggle Notebook).

```bash
rsna-aneurysm split                              # create and fix the CV split (folds.csv); run once
rsna-aneurysm preprocess --exp exp007 --n-jobs 4 # convert DICOM to 64-slice × 256px volumes
rsna-aneurysm localize-slices --exp exp007       # map aneurysm locations (train_localizers.csv) to slice indices
rsna-aneurysm series-geometry --exp exp007       # find which image axis is the patient's left-right (used for flips)
rsna-aneurysm train --exp exp007                 # train and evaluate with CV (weights in outputs/<experiment>/fold*.pt)
rsna-aneurysm predict --exp exp007 --series-root <DICOM folder> --out submission.csv
rsna-aneurysm results                            # list recorded experiments
```

- `predict` runs inference on each series folder under `--series-root`. It applies the same preprocessing as training on the fly and averages the per-fold models
- `predict --fold 0` runs inference on train fold 0 and prints the score against the labels. Use it to check that inference straight from DICOM matches the CV score
- On a Kaggle Notebook, add `--paths kaggle` to use the Kaggle paths

### Reproducing the best solution

These steps build the Private 0.804 setup (exp016 + exp017). Times were measured on a Kaggle Notebook (GPU T4 × 2, 4 CPU cores).

```bash
rsna-aneurysm split                                   # once
rsna-aneurysm preprocess --exp exp015 --n-jobs 4      # 96 slices × 256px, head crop (CPU ~2 h, ~16 GB)
rsna-aneurysm localize-slices --exp exp015
rsna-aneurysm series-geometry --exp exp015

# One process per fold (see "Training memory" below)
for k in 0 1 2 3 4; do
  rsna-aneurysm train --exp exp015 --folds $k   # stage 1: EfficientNet-B2 (~2.8 h per fold)
  rsna-aneurysm train --exp exp016 --folds $k   # stage 2: freeze the exp015 encoder, train the GRU (~1.2 h per fold)
  rsna-aneurysm train --exp exp017 --folds $k   # EfficientNet-B3, single stage (~4 h per fold)
done
```

Each run records its own fold score. To get the 5-fold CV, merge the out-of-fold predictions with
`rsna-aneurysm merge-oof --exp exp016 outputs/exp016_cnn25d_z96_headcrop_gru2stage/oof_fold*.csv`.

- Training takes **about 40 GPU hours** in total (exp015: 14 h, exp016: 6 h, exp017: 20 h).
  With Kaggle's free GPU quota (30 h/week), split it over two weeks or run each fold in a separate notebook
- For a lighter run, exp015 + exp016 alone (~20 h) reaches Private 0.793 (flip TTA only)
- exp016 loads the stage-1 weights from `<RSNA_OUTPUT_ROOT>/exp015_cnn25d_z96_headcrop/fold{fold}.pt` (under `outputs/` by default).
  If you run the steps above in order, they are found automatically. Each fold uses the stage-1 weights of the same fold, so validation data does not leak into training
- Results vary slightly with random seeds and GPU differences

Inference averages the weights of both experiments equally (5 folds × 2 = 10 models) and applies zoom TTA:

```python
from rsna_aneurysm.config import load_config
from rsna_aneurysm.predict import build_ensemble

predictor = build_ensemble(
    [
        (load_config("exp016"), ["outputs/exp016_cnn25d_z96_headcrop_gru2stage"], 0.5),
        (load_config("exp017"), ["outputs/exp017_cnn25d_z96_headcrop_b3"], 0.5),
    ],
    tta_scales=[1.0, 0.9, 1.1],  # zoom TTA (each scale is also averaged with its horizontal flip)
)
```

To get zoom TTA when running a single experiment with `rsna-aneurysm predict --exp ...`,
add `tta_scales: [1.0, 0.9, 1.1]` under `predict:` in its config.

### Submitting to Kaggle

This is a code competition: the evaluation API (`kaggle_evaluation`) passes series folders one at a time.
Pass a function built with `rsna_aneurysm.predict.kaggle_predict_fn` to the API server.

```python
import kaggle_evaluation.rsna_inference_server
from rsna_aneurysm.config import load_config
from rsna_aneurysm.predict import Predictor, kaggle_predict_fn, submission_columns

cfg = load_config("exp007", paths="kaggle")
fn = kaggle_predict_fn(
    lambda: Predictor.from_config(cfg, ["<weights folder>"]),  # weights load on the first series
    # for the best solution, pass a function that returns build_ensemble(..., tta_scales=[1.0, 0.9, 1.1]) instead
    series_timeout=60,  # if a series takes over 60 s, return the training positive rates
    total_budget=7.5 * 3600,  # after 7.5 h in total, return positive rates for the rest
    columns=submission_columns(cfg),  # required: the official metric matches columns by position, not by name
)
server = kaggle_evaluation.rsna_inference_server.RSNAInferenceServer(fn)
server.serve()
```

- Runs without internet (uses the torch, timm and pydicom preinstalled on Kaggle)
- Inference speed (Kaggle GPU): about 1.8 s per series for one EfficientNet-B2; about 14 s per series for the best solution (10 models × 6 TTA views), and scoring finishes within 6 hours. DICOM files are read with 8 threads in parallel
- The time limits keep a submission from failing by exceeding the runtime limit. The number of series skipped by the limits is logged

### Training memory

When training on two GPUs (`DataParallel`), memory kept growing during training (about 2.6 GB per epoch with EfficientNet-B2).
The cause was glibc creating a memory arena for each thread that `DataParallel` spawns on every forward pass, which fragments memory.
With `DataParallel`, the number of arenas is capped at 2 and memory is returned to the OS with `malloc_trim` after each epoch (training results are unchanged).
This fixed the growth in a CPU reproduction, but memory still grows when training on two GPUs (another cause, under investigation). Train each fold in a separate process (e.g. `rsna-aneurysm train --exp exp007 --folds 1`).

## Results

Fold-0 scores (metric as in [Task and metric](#task-and-metric)). Each experiment changes one thing.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/scores-dark.svg">
  <img alt="Fold-0 score by experiment, from 0.635 to 0.820" src="docs/images/scores-light.svg" width="100%">
</picture>

| Experiment | Change | Fold 0 |
|---|---|---|
| exp000 | Logistic regression on metadata (age, sex, modality) | 0.635 (5-fold CV 0.641) |
| exp001 | 2.5D EfficientNet-B0, 64 slices × 256px, 10 epochs | 0.656 |
| exp002 | 5 epochs | 0.663 |
| exp003 | Auxiliary per-slice loss (uses location info) | 0.663 |
| exp004 | Positive weight 50 in the auxiliary loss | 0.709 |
| exp005 | Horizontal flip (left/right labels swapped too) | 0.705 |
| exp006 | 8 epochs | 0.738 (5-fold CV 0.723) |
| exp007 | EfficientNet-B2 | 0.744 |
| exp008 | Crop around the head before resizing to 256px | 0.753 |
| exp009 | In-plane rotation (±25°, probability 0.5) | 0.762 (5-fold CV 0.768) |
| exp009 + TTA | Horizontal-flip TTA at inference (training unchanged) | 0.771 |
| exp010 | 64 → 96 slices (no TTA) | 0.771 |
| exp011 | Bidirectional GRU over slices (did not help) | 0.757 |
| exp012 | Smoothed (Gaussian) auxiliary targets (no TTA) | 0.774 |
| exp013 | Stronger augmentation (scale, shift, brightness; no TTA) | 0.783 |
| exp014 | Freeze the exp013 encoder and train only a GRU (two-stage) | 0.786 |
| exp015 | Crop to each series' head bounding box (from exp013, single stage) | 0.788 |
| exp016 | Freeze the exp015 encoder and train only a GRU (two-stage) | 0.794 (5-fold CV 0.799) |
| exp017 | exp015 with EfficientNet-B3 (single stage) | 0.792 (5-fold CV 0.794) |
| exp016 + exp017 | Average of the two probabilities | 0.811 (5-fold CV 0.813) |
| exp016 + exp017 + zoom TTA | Average over 0.9 / 1.0 / 1.1× at inference (training unchanged) | **0.820** |

Tried but not used in the final setup (fold 0):

| Experiment | Change | Fold 0 | Why not used |
|---|---|---|---|
| exp018 | Two-stage GRU on top of exp017 (B3) | 0.789 | Worse than exp017 |
| exp019 | exp017 with 6 epochs | 0.780 | Worse |
| exp020 | ConvNeXt-nano as the image model | 0.753 | Worse |
| exp021 | 96 → 128 slices | 0.794 | +0.001–0.004 in the ensemble, but about 2× training and inference time |
| exp022 | Transformer instead of GRU in exp016 | 0.797 | Nearly the same predictions as exp016; no gain in the ensemble |

Kaggle submissions (late submissions after the competition ended, all with flip TTA):

| Model | Weights | Public | Private |
|---|---|---|---|
| exp009 | Single fold-0 model | 0.694 | 0.737 |
| exp009 | Average of 5 folds | 0.732 | 0.768 |
| exp016 | Average of 5 folds | 0.766 | 0.793 |
| exp016 + exp017 | Average of 5 folds × 2 | 0.773 | 0.801 |
| exp016 + exp017 + exp009 | Weights 0.4 / 0.4 / 0.2 (no change) | 0.773 | 0.801 |
| exp016 + exp017 + zoom TTA | Average of 5 folds × 2, 0.9 / 1.0 / 1.1× | **0.779** | **0.804** |

The approach, decisions and things that did not work are recorded in [experiments/strategy.md](experiments/strategy.md) (in Japanese).

## Layout

```
├── src/rsna_aneurysm/
│   ├── cli.py              # the rsna-aneurysm command
│   ├── config.py           # layers configs: base → paths → exp
│   ├── dataio/             # CSV and DICOM loading
│   ├── models/             # models (selected by model.type)
│   ├── evaluation/         # metric and CV split (fixed)
│   ├── preprocess.py / localizer.py / geometry.py
│   └── train.py / predict.py / tracking.py
├── configs/                # shipped in the wheel
│   ├── base.yaml           # labels, metric, CV
│   ├── paths/              # local.yaml / kaggle.yaml
│   └── exp/                # per-experiment configs
├── experiments/            # results.jsonl, strategy.md
├── scripts/kaggle_job.py   # dev tool to run tests, preprocessing and training on Kaggle Notebooks from a local machine
├── tests/                  # tests that use only synthetic data
└── data/                   # data directory (not committed)
```

Code comments, CLI help messages and experiment notes are written in Japanese.

## About the CV split

Inspecting the DICOM tags showed that PatientID and StudyInstanceUID are unique for every series (due to anonymization).
The CV is therefore a 5-fold split at the series level, stratified by "Aneurysm Present" (with a fixed seed, so it is reproducible).

## License

The code is licensed under [Apache-2.0](LICENSE). The competition data and weights trained on it are not included.
Use of the data is subject to the competition rules.
