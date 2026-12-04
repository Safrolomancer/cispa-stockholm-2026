# Task 1 — Data Reconstruction and Privacy Evaluation

Measure how much visual information survives downsampling. The baseline
normalizes images to RGB in `[0, 1]`, downsamples them with Lanczos, and
reconstructs them by upsampling. Paired evaluation scores independent
reconstructions against their aligned references.

## Installation and execution

From the repository root on macOS or Linux, use Python 3.12–3.14.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m task1_data_reconstruction.main --help
python -m task1_data_reconstruction.main demo --count 16 --size 64 --downscale 4 --seed 18
python -m task1_data_reconstruction.main validate-npz reports/privacy/paired-images.npz
python -m task1_data_reconstruction.main evaluate reports/privacy/paired-images.npz --size 64
```

The demo generates reproducible geometric images and runs offline. For local
experiments, use explicitly public images or synthetic images only. An input
directory can contain JPEG, PNG, BMP, TIFF, or WebP files. An NPZ for
reconstruction contains an `images` array. A paired NPZ contains `originals`
and `reconstructions` with matching counts, heights and widths.
Use nonempty NHW or NHWC arrays with 1, 3 or 4 channels and `uint8` or finite
floating-point pixels in `[0, 1]`. Grayscale expands to RGB and alpha is
composited over black.

```bash
python -m task1_data_reconstruction.main reconstruct --source data/public-images --output reports/public-privacy
python -m pip install -r requirements-dev.txt
python -m pytest tests/test_data_reconstruction.py
```

## Outputs and interpretation

The demo writes `reports/privacy/`. Paired evaluation defaults to
`reports/privacy-evaluation/`. Each run writes `privacy.json` with aggregate
MSE, SSIM, and diversity, `images.csv` with per-pair MSE and SSIM,
`paired-images.npz` with the evaluated arrays, and `comparison.png` showing
the first eight reference, reconstruction, and absolute-error tiles.
`validate-npz` checks the archive and prints the normalized array shapes.
The tests verify generated pixels, metrics, and report contents.

Lower MSE and higher SSIM indicate greater reconstruction fidelity. Diversity
uses per-pixel standard deviation and pairwise RMS distances between up to
256 sampled 8×8 RGB thumbnails. Pairwise diversity is undefined for one image.
The benchmark holds the input and downsampling process under experimental
control. Training-data leakage and formal privacy guarantees require separate
evaluation, and image batches must fit in memory.
