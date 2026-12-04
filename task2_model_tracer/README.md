# Task 2 — Model Tracer

Classify known image provenance classes and identify outliers. The tracer
extracts color statistics, luminance quantiles, spatial block means,
gradients, FFT energy, and DCT coefficients. It averages logistic regression
and Gaussian naive Bayes probabilities and rejects samples whose standardized
features exceed a calibrated distance from every known-class centroid.

## Installation and execution

From the repository root on macOS or Linux, use Python 3.12–3.14.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m task2_model_tracer.main --help
python -m task2_model_tracer.main demo --count 12 --seed 18
```

The offline demo generates textures with distinct frequencies and orientations,
plus randomized outliers. For a local study, supply labeled directories such
as `data/tracer/VAR-d16/` and `data/tracer/RAR-B/` with at least two known
classes and four images per known class. Supported labels are
`VAR-d16`, `VAR-d20`, `VAR-d24`, `VAR-d30`, `RAR-B`, `RAR-L`, `RAR-XL`,
`RAR-XXL`, and optional `Outlier`. Use a separate labeled dataset for
evaluation and a single file or directory for predictions.

```bash
python -m task2_model_tracer.main train --dataset data/tracer --output reports/local-tracer
python -m task2_model_tracer.main evaluate reports/local-tracer/tracer.skops data/tracer-heldout
python -m task2_model_tracer.main predict reports/local-tracer/tracer.skops data/unlabeled
python -m pip install -r requirements-dev.txt
python -m pytest tests/test_model_tracer.py
```

## Outputs and interpretation

The demo writes `reports/tracer/tracer.skops`, `tracer.json`, and
`predictions.csv`. Training reserves seeded calibration and held-out splits
within each known class. Outliers go directly to evaluation. Independent
evaluation writes the same report and prediction format to
`reports/tracer-evaluation/`; prediction alone writes `reports/predictions.csv`.
The JSON includes an actual-row, predicted-column confusion matrix, accuracy,
macro precision, recall and F1, and per-class scores. The CSV records each
prediction, outlier distance, and best known-class probability before
rejection. Labeled runs also record the actual class.

Demo scores measure separation of procedural textures tagged with competition
labels. Real VAR/RAR attribution requires independently labeled,
representative generator outputs. Keep duplicate or related images together
when splitting local data. Load only trusted checkpoints with the dependency
versions used for training.
