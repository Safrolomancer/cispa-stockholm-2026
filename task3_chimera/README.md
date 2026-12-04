# Task 3 — Chimera

Measure how floating-point precision and BLAS implementations affect numerical
outputs and synthetic predictions. The benchmark reuses the same seeded
Gaussian operands for each backend and precision. Each output row predicts the
class with the largest value in its first eight columns.

## Installation and execution

From the repository root on macOS or Linux, use Python 3.12–3.14.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m task3_chimera.main --help
python -m task3_chimera.main demo --sizes 64 256 --repeats 5 --seed 18
```

No datasets or network access are needed after installation. NumPy always
runs. OpenBLAS and BLIS run when discoverable or supplied explicitly. Use
trusted shared libraries with 32-bit BLAS integers and CBLAS enabled.

```bash
python -m task3_chimera.main demo --openblas-library /path/to/libopenblas.so --blis-library /path/to/libblis.so --output reports/chimera-all-blas
python -m pip install -r requirements-dev.txt
python -m pytest tests/test_chimera.py
```

Use your platform's library paths, typically ending in `.dylib` on macOS or
`.so` on Linux.

## Outputs and interpretation

The default directory `reports/chimera/` contains `chimera.json` with backend
and runtime information, `chimera.csv` with numerical and timing measurements,
and `agreement.csv` with pairwise prediction agreement. Full-matrix
mean and maximum absolute error and relative Frobenius error use NumPy float64
as the reference. Sampled dot products also compare against `math.fsum` with
float64 products. Timing summarizes repeated calls after a warm-up. It depends
on the local CPU, runtime, and system load. The benchmark requests one thread
from recognized BLAS runtimes. Backend availability and results depend on the
local installation, and consistency measurements apply to the generated inputs.
