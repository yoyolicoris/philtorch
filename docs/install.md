# Installation

PhilTorch requires its compiled `philtorch._C` extension; there is no pure-PyTorch fallback when the extension is missing.

| Route | Platforms | Kernels | Python | PyTorch |
| --- | --- | --- | --- | --- |
| PyPI wheel | Linux x86_64 (manylinux_2_28), macOS 14+ arm64, Windows AMD64 | CPU, plus LTI and LPV recurrences on MPS on macOS, in float32, float16, bfloat16, int64, complex64 and complex32 (macOS 15+ from PyTorch 2.15) | 3.11 on, the Pythons its PyTorch has wheels for | 2.12 or newer |
| CUDA wheel, from the [PhilTorch index](https://yoyolicoris.github.io/philtorch/) | Linux x86_64 (manylinux_2_28) | CPU and CUDA | 3.11 on, the Pythons its PyTorch has wheels for | 2.12 or newer, one wheel per CUDA major version; see [CUDA wheels](#cuda-wheels) |
| Source build | Any platform with a C++ toolchain | CPU, MPS, or CUDA | 3.11+ | 2.12 or newer |

## PyPI wheels

```bash
python -m pip install philtorch
```

Wheels contain no CUDA kernels.
The wheels use PyTorch's stable ABI and are tested from PyTorch 2.12 to the newest release.
For CUDA on Linux, use the [CUDA wheels](#cuda-wheels).

## CUDA wheels

Linux wheels with CUDA kernels are published on a separate package index rather than PyPI.
Wheel tags don't record which CUDA version a wheel is for, and PyPI rejects the local version labels that do (e.g. `+cu13`).
There is one index per CUDA major version.
Its wheel uses PyTorch's stable ABI and is tested from PyTorch 2.12 to the newest release built for that CUDA major.
Install PyTorch first, then install PhilTorch from the index of its CUDA major:

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cu132
python -m pip install philtorch --index-url https://yoyolicoris.github.io/philtorch/whl/cu13/
```

To find the CUDA version of an installed PyTorch, run `python -c "import torch; print(torch.__version__, torch.version.cuda)"`.
For example, `2.15.0+cu132 13.2` matches `whl/cu13/`.
On Linux, `pip install torch` from PyPI installs PyTorch's default CUDA build; the command above shows which.

<!-- cuda-index-table:start -->
| CUDA | Index |
| --- | --- |
| 13 | [`whl/cu13/`](https://yoyolicoris.github.io/philtorch/whl/cu13/) |
| 12 | [`whl/cu12/`](https://yoyolicoris.github.io/philtorch/whl/cu12/) |
<!-- cuda-index-table:end -->

The index URLs are relative to `https://yoyolicoris.github.io/philtorch/`, which lists every index, including the per-PyTorch indexes of earlier releases.

- **Requirements:** a Python your PyTorch has wheels for, an NVIDIA GPU with compute capability 7.5, 8.x, 9.0, 10.x or 12.x, and a PyTorch built for CUDA 12.9 or newer, with a driver that supports its CUDA version.
- **PyTorch:** each wheel requires `torch >= 2.12.0`, so pip keeps the PyTorch you installed.
- **Mismatches:** `import philtorch` raises an `ImportError` if the installed PyTorch has no CUDA support, uses a different CUDA major version, or uses a CUDA older than 12.9, such as PyTorch's `cu126` builds.
- **Development builds:** every push to `dev` that passes CI replaces the wheels of a development index, which holds only the latest `dev` build.
  After installing PyTorch as above, install from it with `--pre`:

  ```bash
  python -m pip install --pre philtorch --index-url https://yoyolicoris.github.io/philtorch/whl/dev/cu13/
  ```

- **Use `--index-url`, not `--extra-index-url`:** with PyPI also searched, pip installs PyPI's CPU-only wheel whenever it is a newer release than the CUDA build in the index, without warning.

## Source builds

Install PyTorch first with the [PyTorch installation selector](https://pytorch.org/get-started/locally/), then build PhilTorch against it without build isolation:

```bash
python -m pip install "setuptools>=77.0.3" "setuptools_scm>=8"
python -m pip install --no-binary=philtorch --no-build-isolation philtorch
```

The build compiles a CUDA extension when `torch.cuda.is_available()` is true and `CUDA_HOME` is set, and a CPU-only C++ extension otherwise.
On a headless build server with no visible GPU, set `PHILTORCH_FORCE_CUDA=1` to compile the CUDA extension anyway.
In that case the installed PyTorch must be a CUDA build, and `TORCH_CUDA_ARCH_LIST` must also be set to the target architectures (e.g. `TORCH_CUDA_ARCH_LIST="8.0 8.6"`), because there is no GPU to infer them from.
On macOS, the build also compiles the MPS kernels.
Set `PHILTORCH_DISABLE_OPENMP=1` to build without OpenMP's SIMD hints (`-fopenmp-simd`), for a compiler that lacks them.

For an editable install from Git:

```bash
git clone --branch main https://github.com/yoyolicoris/philtorch.git
cd philtorch
python -m pip install torch  # Choose the correct CPU or CUDA build first.
python -m pip install "setuptools>=77.0.3" "setuptools_scm>=8"
python -m pip install --editable . --no-build-isolation
```

Package versions come from Git tags through [`setuptools_scm`](https://setuptools-scm.readthedocs.io/), so keep the tag metadata when building from a checkout.

## Development version

Development builds from `dev` are published to TestPyPI.
TestPyPI hosts no current PyTorch, so install it from PyPI first, then PhilTorch alone from TestPyPI, as a wheel:

```bash
python -m pip install "torch>=2.12"
python -m pip install -U --pre --no-deps --only-binary=philtorch -i https://test.pypi.org/simple/ philtorch
```
