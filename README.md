# CISPA T18 — Trustworthy AI Research

This repository contains a CPU-based retrospective of three research challenges
from the European Championship in Trustworthy AI in Stockholm, Sweden, in
February 2026. Team 18 took part in the Stockholm event on 14–15 February,
organized by the CISPA Helmholtz Center for Information Security.
[CISPA championship](https://cispa.de/en/cispa-hackathon-championship)

The original source code is no longer available.

## Team 18

Team 18 was a multidisciplinary team combining software engineering, artificial
intelligence, data science, and business strategy. We acknowledge Team 18
collectively for its collaborative work at the championship. The code in this
repository was written afterward from retained challenge specifications and
published research.

| Team Member | Background | Areas of Expertise |
| --- | --- | --- |
| Matvii Krylov | Software Systems Development, SETU | Software Engineering, Programming |
| Riyad Mehdiyev | Data Scientist & Product Owner | Data Science, Artificial Intelligence, Product Development |
| Naomi Prandies  | M.Sc. in Business Intelligence and Data Science | Machine Learning, AI Agents, LLMs, NLP, Data Visualization, Business Strategy |

- Matvii Krylov — [GitHub](https://github.com/Safrolomancer)
- Riyad Mehdiyev — [LinkedIn](https://www.linkedin.com/in/riyad-mehdiyev)

## Research objectives

The experiments measure how much visual information survives downsampling, how
well image descriptors identify known provenance classes in a held-out sample,
and how floating-point precision and BLAS implementations affect numerical
outputs and prediction agreement.

### Task 1 — Data Reconstruction and Privacy Evaluation

The local baseline generates seeded geometric images or loads explicitly public
images supplied by the researcher. It normalizes images to RGB in `[0, 1]`,
produces low-resolution observations with Lanczos downsampling, and reconstructs
them by upsampling. A second workflow scores locally supplied pairs. Both write
per-image measurements, aggregate statistics, an NPZ of the evaluated pairs,
and a reference, reconstruction, and absolute-error contact sheet.

Mean squared error (MSE) and structural similarity (SSIM) compare aligned
pairs. Diversity is reported as mean per-pixel standard deviation and mean
pairwise RMS distance on 8×8 RGB thumbnails, using a seeded sample of up to
256 images per batch. With a single image, pairwise diversity is undefined and
reported as `null`.

### Task 2 — Model Tracer

The original challenge classes were `VAR-d16`, `VAR-d20`, `VAR-d24`, `VAR-d30`,
`RAR-B`, `RAR-L`, `RAR-XL`, `RAR-XXL`, and `Outlier`. The built-in
demonstration uses procedural textures with those class labels. For a real
provenance study, supply locally labeled images from the relevant generators.

The tracer uses color statistics, luminance quantiles, block means, gradients,
FFT radial energy, and low-frequency DCT coefficients. It averages logistic
regression and Gaussian naive Bayes class probabilities. A distance threshold
rejects inputs as `Outlier` when their standardized features are too far from
all known-class centroids.

Training makes a seeded split within each known class, reserving 20% each
(rounded down, at least one sample) for threshold calibration and held-out
evaluation. Images labeled `Outlier` go directly to evaluation. Outputs include
a checkpoint, a row-by-column actual-versus-predicted confusion matrix, accuracy,
macro precision, recall and F1, per-class scores, and CSV predictions.
The macro scores average over labels that occur in the references or predictions.
The reported known-class probability is the ensemble's maximum probability
before outlier rejection.

### Task 3 — Chimera

The benchmark runs square matrix multiplications on the same seeded Gaussian
operands in float32 and float64. It compares NumPy and available OpenBLAS or BLIS
CBLAS implementations, recording the NumPy build backend, detected BLAS
runtimes, machine epsilon, and timing statistics across repeated runs.
Full-matrix errors use NumPy float64 as the reference. Sampled dot products
also use `math.fsum` with float64 products to check summation error.

For each row, the maximum among the first eight output columns defines the
predicted class of a synthetic linear model. The JSON and CSV reports include
prediction agreement across backends and precisions on the seeded inputs.
The benchmark asks recognized BLAS runtimes to use one thread and records
detected runtime settings.

## Implementation architecture

- [Task 1 — Data Reconstruction and Privacy Evaluation](task1_data_reconstruction/README.md)
  handles local image datasets, reconstruction, and paired-image metrics.
- [Task 2 — Model Tracer](task2_model_tracer/README.md) handles image features,
  training, outlier detection, and evaluation.
- [Task 3 — Chimera](task3_chimera/README.md) handles GEMM, BLAS discovery, and
  numerical and timing comparisons.
- `common/` provides shared image, CLI, and report utilities. `tests/` includes
  unit and integration coverage and the original CLI smoke scenarios.
- `research.py` provides the original commands, the self-test, and report
  aggregation.

## Quick Start

Run these commands from the repository root with Python 3.12–3.14 on macOS or
Linux. Once installed, the demos run offline on a CPU with seeded synthetic data.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

python -m task1_data_reconstruction.main demo --count 16 --size 64 --downscale 4 --seed 18
python -m task2_model_tracer.main demo --count 12 --seed 18
python -m task3_chimera.main demo --sizes 64 256 --repeats 5 --seed 18
```

Each module defaults to its demo when invoked without arguments. Use `--help`
for the command list and `demo --help` for demo options. The default output
directories are `reports/privacy/`, `reports/tracer/`, and `reports/chimera/`.

## Command-line usage

Combine the three JSON reports using the compatibility entry point.

```bash
python research.py report reports/privacy/privacy.json reports/tracer/tracer.json reports/chimera/chimera.json
```

Use a local directory of public images or an NPZ archive with an `images`
array for the reconstruction baseline. For evaluation, use an NPZ with
`originals` and `reconstructions` arrays in matching order and dimensions.
Archives accept nonempty `NHW` or `NHWC` arrays with 1, 3, or 4 channels.
Use `uint8` or floating-point values in `[0, 1]`. Grayscale is expanded to RGB
and alpha is composited over black. Images are resized to the requested square
size before scoring. Common image formats include JPEG, PNG, BMP, TIFF, and WebP.

```bash
python -m task1_data_reconstruction.main reconstruct --source data/public-images --output reports/public-privacy
python -m task1_data_reconstruction.main validate-npz reports/privacy/paired-images.npz
python -m task1_data_reconstruction.main evaluate reports/privacy/paired-images.npz
```

For tracer training, store images under class directories such as
`data/tracer/VAR-d16/` and `data/tracer/RAR-B/`. Provide at least two known
classes and four images per known class. An `Outlier/` class is optional.
Use a separate labeled dataset to evaluate a saved checkpoint and load
checkpoints only from trusted sources.

```bash
python -m task2_model_tracer.main train --dataset data/tracer --output reports/local-tracer
python -m task2_model_tracer.main evaluate reports/local-tracer/tracer.skops data/tracer-heldout
python -m task2_model_tracer.main predict reports/local-tracer/tracer.skops data/unlabeled
```

Chimera discovers optional system BLAS libraries when the platform loader can
find them. You can also pass paths to trusted local OpenBLAS and BLIS shared
libraries with `--openblas-library` and `--blis-library`. Both require the
32-bit integer CBLAS interface. For BLIS builds, enable CBLAS support. If an
optional backend is absent, Chimera records it as unavailable and runs NumPy.

## Tests

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -ra
python -m ruff check .
python -m ruff format --check .
python research.py self-test
```

Set `CISPA_OPENBLAS_LIBRARY` and `CISPA_BLIS_LIBRARY` to the paths of compatible
shared libraries to include the explicit two-library smoke check. The test
reports a skip when either path is unset.

## Reproducibility and limitations

Record the input dataset, command arguments, seed, package versions, machine,
and BLAS configuration for each run. Keep duplicate or related images together
when preparing external tracer splits. Image batches are processed in memory.
Timings vary with hardware, system load, and backend configuration. Use the
dependency versions that produced a tracer checkpoint when loading it.

Training-data leakage and formal privacy guarantees require separate evaluation.
The tracer's provenance performance and outlier threshold require validation on
representative generator outputs. Chimera results apply to the local hardware,
backends, and seeded inputs tested.

## Scientific references

1. Wen et al. USENIX Security 2025. [SoK: Data Reconstruction Attacks Against Machine Learning Models: Definition, Metrics, and Benchmark](https://www.usenix.org/conference/usenixsecurity25/presentation/wen)
2. Tian et al. NeurIPS 2024. [Visual Autoregressive Modeling: Scalable Image Generation via Next-Scale Prediction](https://proceedings.neurips.cc/paper_files/paper/2024/hash/9a24e284b187f662681440ba15c416fb-Abstract-Conference.html)
3. Zhao et al. ICLR 2026. [Data Provenance for Image Auto-Regressive Generation](https://proceedings.iclr.cc/paper_files/paper/2026/hash/5a1667459d0cdeb2fe6b2f0dffc5cb9d-Abstract-Conference.html)
4. Yu et al. ICCV 2025. [Randomized Autoregressive Visual Generation](https://openaccess.thecvf.com/content/ICCV2025/papers/Yu_Randomized_Autoregressive_Visual_Generation_ICCV_2025_paper.pdf)
5. Möller et al. ICML 2025. [Adversarial Inputs for Linear Algebra Backends](https://proceedings.mlr.press/v267/moller25a.html)
