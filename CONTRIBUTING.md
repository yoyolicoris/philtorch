# Contributing to PhilTorch

Thank you for helping improve PhilTorch.
Keep contributions focused and easy to review, and keep the numerical behaviour of filters unless a change is intended and documented.

## Before starting

- Check the [issue tracker](https://github.com/yoyolicoris/philtorch/issues) and [project roadmap](https://github.com/users/yoyolicoris/projects/5) for related work.
- For a bug, open a report with a minimal reproduction.
- For a new API or a substantial behaviour change, open a feature request first, to agree the scope.
- Keep unrelated refactors, formatting, documentation rewrites, generated files and unneeded dependency changes out of the pull request.

## Development setup

PhilTorch uses [Pixi](https://pixi.sh/).

```bash
git clone https://github.com/yoyolicoris/philtorch.git
cd philtorch
git switch dev
pixi install
```

Branch from the latest `dev`, with a prefix such as `fix/`, `feat/`, `docs/`, `test/` or `ci/`:

```bash
git pull --ff-only origin dev
git switch -c <type>/<short-description>
```

## Testing and formatting

Run the tests your change exercises, selected by name (node IDs or `-k`).
CI runs the full suite.
If a test cannot run on your platform, say so in the pull request.

```bash
pixi run pytest tests/test_lti_lfilter.py::test_time_invariant_filter
```

CI runs Ruff and checks for import cycles with Pylint's `cyclic-import`.
Pixi pins the same versions:

```bash
pixi run ruff check .
pixi run ruff format --check .
pixi run cycles
```

## Spelling

Write British English, with *-ise* spellings (*normalise*, *behaviour*, *centre*), in names, docstrings, comments, messages and documentation.
Fix older American spellings when a change touches that code, not in a pull request of their own.
Words from elsewhere keep their spelling: PyTorch, NumPy and SciPy names such as `torch.nn.functional.normalize`, quotations and cited titles.
Markdown files have one sentence per line.
`tests/test_guides.py` keeps this file, `README.md`, `AGENTS.md` and `CLAUDE.md` within 2,500 words each.

## Docstrings

Public functions follow [PyTorch's docstring conventions](https://github.com/pytorch/pytorch/blob/main/CONTRIBUTING.md#writing-documentation): Google style, with math in reStructuredText.
See `philtorch/mat.py` for examples.

- **Summary:** one imperative line ("Return …", "Compute …") ending with a period.
- **Line length:** at most 80 characters, to fit Jupyter's pop-ups.
- **Math:** write inline math as `` :math:`...` `` and equations in a `.. math::` block.
  Use a raw `r"""` docstring, so the backslashes survive.
  Write shapes as math, such as `` :math:`(*, N, M)` ``, where `*` is zero or more batch dimensions.
- **References:** `` :attr:`x` `` for arguments, `` :func:`philtorch.lti.lfilter` `` for functions, double backticks for other code.
  Single backticks render italic, not as code.
- **Citations:** cite as `` `Title`_ (Author, Year) `` in the text, with the target `` .. _Title: URL `` at the end of the docstring.
  Escape a colon in the title as `\:`, which needs a raw docstring.
  Name one or two authors (`Smith and Gossett`), or the first of three or more with `et al.`.
  Link the published version (a DOI or the proceedings) rather than a preprint.
- **Args:** `name (type): description`, with a lowercase description.
  Use PyTorch's types: `tuple of int`, `Tensor or None`, `str` not `string`.
  Add `optional` after the type of an argument with a default, and end its description with `Default: ...`.
- **Returns and Raises:** give the shapes, and the dtype and device when they aren't the input's.
  List the exceptions bad input triggers.
  - Name the type in full: `Tensor`, `tuple of Tensor`, or `Tensor or tuple of Tensor` when an optional argument adds outputs, never a bare `tuple`.
  - With an initial state `zi`, the final state is returned only when `zi` is given.
    Give its shape, and say whether a shared `zi` gives one final state per signal.
  - Say when an output can be empty, such as a direct term of a filter with fewer zeros than poles.
- **Package conventions:** state them in Args, next to the argument they concern: `a` without its leading 1, and shapes batch first and time second.
  Don't mention the missing `axis` argument.
- **Differences from SciPy:** a function that shares its name with a SciPy one, such as `lfilter` or `filtfilt`, states each difference that changes how a call is written or what it returns, in one sentence: "Unlike :func:`scipy.signal.lfilter_zi`, this function takes ``(a, b)``."
  Other functions follow PhilTorch's own conventions and don't compare themselves with SciPy, NumPy or MATLAB.
- **Examples:** add an `Example::` block of doctests where it helps; they assume `torch` is imported.
  Start each case with a comment stating it in the docstring's notation, such as `# (1 + z^-1) / (1 - 0.5 z^-1)`.
  Add the module to `MODULES` in `tests/test_docstrings.py`, which runs every example, or for Triton code to `CUDA_MODULES` in `tests/test_docstrings_cuda.py`, which runs on CUDA machines only.
  Load a module with `importlib.import_module` when a function of the same name shadows it, as `philtorch.align.dtw` does.

### Content

- **What, not how.** Say what the function computes and returns: the formula, shapes, dtypes, errors, and caveats that change the output or its accuracy.
  Leave out how it computes when the user can't see it: kernels, scans, solves, chunking.
  The equation a result solves is a what.
- **Enough to use it.** Give what a caller needs to call the function and read its result, and cite the paper or book for the theory.
  Use a symbol only for what the function takes, returns or computes, and words for what the caller handles alone.
- **Numbers by example, not in the text.** Measured errors, timings and speed-ups go in pull requests and issue artifacts.
  State accuracy qualitatively, as SciPy's `sosfilt` does ("designed to minimize numerical precision errors for high-order filters").
  - An example may show the stabler of two ways to compute something, as NumPy's `expm1` does: comment the right value, then print both ways on a case where they plainly differ.
  - Don't show tolerances or thresholds, such as `atol`.
- **Notes the user can act on.** A `Note:` states the cost of an option the user chooses, or a difference from a same-named SciPy function that changes a call or its output.
  It doesn't state a limitation that no argument avoids.
  It doesn't repeat Args, Returns, Raises, the main text or a package convention.
  A docstring has at most one `Note:`.
- **Say it once.** State a point that functions share, such as an argument's layout or a precision caveat, on one of them, and refer to it from the others: "as in :func:`sosfilt`".
  Likewise, Args don't restate what Raises checks, such as dtypes, a shared dtype and device, or matching batch sizes.
  They give what Raises can't: shapes, meaning and sharing.
- **Every argument explained.** After any edit, a trim included, read the docstring as a first-time user would.
  Every argument says what it does, every pronoun has an antecedent, every citation has its target, and no sentence is a fragment.
- **Consistent with neighbours.** Use the notation and structure of the docstrings of related functions, and check them before writing.

### Notation

Filter equations follow Julius O. Smith's *Introduction to Digital Filters with Audio Applications*, cited as `` `Introduction to Digital Filters with Audio Applications`_ (Smith, 2007) ``.
Write signals with brackets.

| Symbol | Meaning |
|---|---|
| `x[n]`, `y[n]` | input and output at sample `n` |
| `H(z) = B(z) / A(z)` | transfer function, in powers of `z^{-1}` only |
| `b_i`, `a_j`; `i`, `j` | numerator and denominator coefficients; the indices of their sums, and of an FIR sum: `y[n] = sum_{i=0}^{M} b_i x[n - i]` |
| `M`, `M_b`, `M_a` | the order (of a recursion, a numerator, a denominator) |
| `K`, `l` | the number of second-order sections, and their index, `l = 1, ..., K` |
| `g` | a direct gain |
| `F(z)`, `f_i` | the FIR part of an expansion, and its coefficients |
| `r_i`, `p_i`, `j_i` | residues, poles and powers of a partial fraction expansion, one per term |
| `U`, `m_i`, `r_{ij}` | the number of distinct poles of an expansion, their multiplicities, and the residue of pole `i` at power `j` |
| `k_m`, `v_m`; `m` | the reflection and ladder coefficients of a lattice, and its stage index: `k_1, ..., k_M`, `v_0, ..., v_{M_b}` |
| `A_m(z)`, `\tilde{A}_m(z)` | the stage-`m` polynomial of a lattice and its backward polynomial `z^{-m} \overline{A_m(1 / \bar{z})}` |
| `e_m[n]`, `\tilde{e}_m[n]` | the forward and backward signals of lattice stage `m` |
| `M'` | `\max(M, M_b)`, the number of stages of a lattice-ladder |
| `c_m` | `\sqrt{1 - \|k_m\|^2}`, the gain of normalised lattice stage `m`; `c_j` for junction `j` of a normalised waveguide |
| `S`, `j` | the number of waveguide sections and its junction index, `j = 0, ..., S`; in `sos2tf`, `sos2ss` and `sosfilt`, the flat number of sections of all the filters |
| `R_j`, `L_j`; `R'_j`, `L'_j` | the right-going wave arriving at junction `j` and the left-going one arriving at `j - 1` of a waveguide; the right- and left-going waves leaving junction `j` |
| `g_i` | the gain of section `i` of a waveguide; `g` is a direct gain |
| `D` | a delay in samples |
| `\text{batch}` | the batch size in a docstring that also uses `B` for a matrix or `B(z)` for a polynomial, such as those of the state-space functions and `tf2latc`; `B` elsewhere |
| `\gamma_i`, `\Gamma(z)` | per-line filters of a delay network, and their diagonal transfer function |

`k` is only an index, never a gain or a coefficient, except in two groups of functions.
`residuez` and `invresz` use `k` for the direct term.
The lattice and waveguide functions (`latcfilt`, `latcfir`, `rc2poly`, `poly2rc`, `latc2tf`, `tf2latc`, `wg2ss`, and `waveguide` in `lti` and `lpv`) use `k` for the reflection coefficients.
Where an argument such as `delayed_form` selects between two forms, show both equations, not one parameterised equation.
Write a cascade as a plain product over its sections, `H(z) = \prod_{l=1}^{K} ...`, with no intermediate `H_l(z)`.
Give a product or sum explicit bounds, not a condition subscript such as `\prod_{j < k}`.

## Pull requests

Open pull requests against `dev`, not `main`, with a body that follows `.github/pull_request_template.md`.
Add tests for new behaviour, or explain why none apply.
## PyTorch updates

The `update-pytorch` workflow (`.github/workflows/update-pytorch.yml`) runs every Monday and from the Actions tab ("Run workflow"), and never merges or approves anything.

- **The pull request.** The workflow commits the script's changes to `bot/pytorch-update` and opens a pull request against `dev`, listing what to check by hand.
  Don't push to that branch: the next update overwrites it.
  Make follow-ups after merging.
  To decline an update, close its pull request; the next Monday opens a new one while the update still applies.
- **The script.** `scripts/update_torch_matrix.py` rewrites:
  - `torch_matrix.json`: the floor and three newest torch minors, their CUDA versions and newest Pythons, and the CUDA architectures, read through `scripts/torch_matrix.py`.
  - The Python versions in `pyproject.toml` (`requires-python`, the classifiers, Ruff's target), at CPython end of life.
  - The CUDA table of `docs/install.md`.
- **CI on it.** The workflow's token starts no workflows, so **close and reopen the pull request to run CI**.
  The CUDA build and GPU smoke test run on the newest torch and CUDA only.
  This needs "Allow GitHub Actions to create and approve pull requests" on, under Settings, Actions, General.
- **The floor.** `MIN_TORCH` in `build_support.py` is the oldest torch the wheels support.
  The wheels are built on it and require it, and CI tests it with the three newest minors.
  A new minor leaves it alone.
  Raise it, with `TORCH_TARGET_VERSION` in `philtorch/csrc/stable_support.h`, only when:
  - the code needs a stable API the floor lacks;
  - the floor torch can't build a wheel PhilTorch ships (such as for a supported Python), or the CI image can't install it;
  - PyTorch ends stable-ABI compatibility for the floor.
- **The issue.** When a new minor's release notes are published, `scripts/pytorch_release_impact.py` opens an issue "PyTorch X.Y release impact".
  It links the notes and adds a brief summary of what changed, how it affects PhilTorch and what to do.
  GitHub Copilot CLI writes the summary, run without tools on the notes, and it can be wrong, so check it against the notes.
  Without the token below, the issue has the link only.
- **The Copilot token.** Copilot CLI can't use `GITHUB_TOKEN`, as the repository belongs to a user.
  Create a fine-grained personal access token at github.com/settings/personal-access-tokens/new, owned by your personal account and with the "Copilot Requests" account permission.
  Store it as the repository secret `COPILOT_GITHUB_TOKEN`.
  The repository variable `COPILOT_MODEL` picks the model (default `auto`).

To update by hand, run `python scripts/update_torch_matrix.py`, which edits the files in place.
For the issue, run `scripts/pytorch_release_impact.py --prepare DIR` (with `GH_TOKEN` set), then `copilot -p "$(cat DIR/prompt.md)" -s --available-tools=none --deny-tool=shell --deny-tool=write --deny-tool=url --disable-builtin-mcps > DIR/summary.md` from an empty directory, then `--post DIR --summary-file DIR/summary.md --dry-run`, which prints the issue instead of opening it.

## Releasing

Releases are cut from `dev`.
setuptools_scm takes the version from the latest `v*` tag reachable from the commit being built, so the tag must be on a commit that `dev` contains.

1. Pick the `dev` commit to release and check that its CI, including the TestPyPI upload, has passed.
2. Fast-forward `main` to that commit:

   ```bash
   git fetch origin
   git push origin <sha>:main
   ```

   This needs a role that can bypass the `release` ruleset.
   If Git refuses the push as not a fast-forward, `main` has a commit `dev` lacks: merge `main` into `dev` with a merge commit first.
3. Publish a GitHub Release with a new three-part `vX.Y.Z` tag on the same commit, e.g. `v0.6.0` rather than `v0.6`:

   ```bash
   gh release create vX.Y.Z --target "$(git rev-parse <sha>)" --generate-notes
   ```

   `--target` needs the full 40-character SHA: GitHub rejects an abbreviated one.

   The release runs `build-wheels.yml`, which builds and tests the CPU wheels and the sdist, builds the docs and calls `build-cuda-wheels.yml`.
   After all of that passes, it uploads to PyPI, for tags starting with `v0.` or `v1.`.
   The CUDA wheels take under an hour:
   - `build-cuda-wheels.yml` builds one wheel per CUDA major in `torch_matrix.json` and tests each on every torch/CUDA build of its major on a Modal GPU.
     `build-wheels.yml` attaches them to the release only if every CPU and CUDA build and test passes.
   - `deploy-cuda-index.yml` then rebuilds the CUDA wheel index on GitHub Pages from every release's assets.

   If a job fails, re-run it from the Actions tab.
   A published release's assets are never replaced.
   So a re-run skips files already on the release and on PyPI, and the CUDA upload refuses a wheel whose contents differ.
   A failure that needs a code change needs a new patch release.

   To rebuild the index without a release, run "Deploy CUDA wheel index" from the Actions tab.

   `dev` builds bump the tag's last component: after `v0.6.0`, they are `0.6.1.devN`.
   A two-part tag breaks this, because later `dev` builds can sort below older TestPyPI uploads.

Never merge a pull request into `main`.
GitHub creates a new commit for every merge method, even rebase, so the tag would land outside `dev`'s history.
Builds from `dev` would then fall back to the previous version.
