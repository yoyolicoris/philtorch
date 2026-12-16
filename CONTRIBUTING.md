# Contributing to PhilTorch

Thank you for helping improve PhilTorch. Contributions should stay focused, be easy to review, and preserve the numerical behaviour of the affected filters unless a change is explicitly intended and documented.

## Before starting

- Check the [issue tracker](https://github.com/yoyolicoris/philtorch/issues) and [project roadmap](https://github.com/users/yoyolicoris/projects/5) for related work.
- For a bug, open a bug report with a minimal reproduction.
- For a new API or a substantial behaviour change, open a feature request before implementation so the scope can be agreed first.
- Keep unrelated refactors, formatting changes, and documentation rewrites out of the same pull request.

## Development setup

PhilTorch uses [Pixi](https://pixi.sh/) to describe its development environment.

```bash
git clone https://github.com/yoyolicoris/philtorch.git
cd philtorch
git switch dev
pixi install
```

Create a branch from the latest `dev` branch:

```bash
git pull --ff-only origin dev
git switch -c <type>/<short-description>
```

Use a descriptive prefix such as `fix/`, `feat/`, `docs/`, `test/`, or `ci/`.

## Testing and formatting

Run the test suite through the Pixi environment:

```bash
pixi run python -m pytest
```

For a focused change, run the smallest relevant test file while iterating, then run the full suite before requesting review when practical. If a test cannot be run on your platform, state that clearly in the pull request.

Python lint and formatting are enforced by Ruff in CI, which checks the whole repository, and import cycles among philtorch's modules by Pylint's `cyclic-import`. The Pixi environment provides the same pinned versions, so run the same commands through it:

```bash
pixi run ruff check .
pixi run ruff format --check .
pixi run cycles
```

Apply formatting only to files in the scope of your change.

## Spelling

Write British English, with *-ise* spellings (*normalise*, *behaviour*, *centre*): names, docstrings, comments, messages and documentation. Some older comments and private names are still in American spelling; update them when a change touches that code, not in a pull request of their own. Names and words from elsewhere keep theirs: those of PyTorch, NumPy and SciPy, such as `torch.nn.functional.normalize`, quotations, and the titles of cited papers.

## Docstrings

Public functions follow [PyTorch's docstring conventions](https://github.com/pytorch/pytorch/blob/main/CONTRIBUTING.md#writing-documentation): Google style, rendered by Sphinx's Napoleon extension, with math written in reStructuredText. See `philtorch/mat.py` for examples.

- **Summary:** start with a one-line summary in the imperative mood ("Return …", "Compute …") that ends with a period.
- **Line length:** keep docstring lines within 80 characters, so they fit in Jupyter's documentation pop-ups.
- **Math:** write inline math with `` :math:`...` `` and equations, such as a filter's recurrence, in a `.. math::` block. Use a raw `r"""` docstring so the backslashes survive.
- **Shapes:** write tensor shapes as math, for example `` :math:`(*, N, M)` ``, where `*` is zero or more batch dimensions.
- **References:** refer to arguments with `` :attr:`x` ``, to functions with `` :func:`philtorch.lti.lfilter` ``, and to other code with double backticks. Sphinx renders single backticks as italics, not code.
- **Citations:** cite a paper or book as `` `Title`_ (Author, Year) `` in the text, and put its target, `` .. _Title: URL ``, at the end of the docstring, escaping a colon in the title as `\:`, which needs a raw `r"""` docstring. Name one author or two (`Smith and Gossett`), and the first of three or more with `et al.`. Link the published version, a DOI or the proceedings, rather than a preprint when one exists.
- **Args:** write each argument as `name (type): description`, with a lowercase description. Follow PyTorch's type rules: `tuple of int`, `Tensor or None`, `str` rather than `string`, and `optional` after the type for an argument with a default, whose description ends with `Default: ...`.
- **Returns and Raises:** give the shapes and, when they aren't simply the input's, the dtype and device. List the exceptions a caller can trigger with bad input.
  - Name the type in full: `Tensor`, `tuple of Tensor`, or `Tensor or tuple of Tensor` when an optional argument adds outputs. Never write a bare `tuple`.
  - With an initial state `zi`, the function returns the final state only when `zi` is given. Say so, with its shape and whether a shared `zi` gives one final state per signal.
  - Say when an output can be empty, such as a direct term of a filter with fewer zeros than poles.
- **Package conventions:** state them in Args, next to the argument they concern: `a` without its leading 1, and shapes batch first and time second. Don't repeat them in a Note, and don't mention the missing `axis` argument.
- **Differences from SciPy and NumPy:** compare as PyTorch does with NumPy. Write either one sentence ("This computes what :func:`scipy.signal.dlsim` does with ``x0=zi``."), or one sentence per difference that changes how a call is written or what it returns. Where it helps, add how to recover SciPy's behaviour ("Unlike :func:`numpy.vander`, this function returns the powers of :attr:`x` in ascending order."). Don't write paragraphs of explanation.
- **Examples:** add an `Example::` block with doctest examples where it helps; like PyTorch's, they assume `torch` is imported. Add the module to `MODULES` in `tests/test_docstrings.py`, which runs every example. Start each case with a comment stating it in the docstring's notation, such as `# (1 + z^-1) / (1 - 0.5 z^-1)`.

### Content

PyTorch's conventions fix a docstring's form. Its content follows these rules.

- **What, not how.** Say what the function computes and returns: the formula, shapes, dtypes, errors, and the caveats that change the output or its accuracy. Leave out how it is computed when that changes nothing the user sees: kernels, scans, trees of products, solves, chunking. A definition of what is returned, such as the equation the result solves, is a what: keep it when only the computation changes.
- **Enough to use it.** Give what a caller needs to call the function and read its result, at the depth of its SciPy, NumPy or PyTorch counterpart, and cite the paper or book for the theory behind its terms. Name with a symbol only what the function takes, returns or computes; describe in words anything the caller handles alone, such as a physical quantity to scale by.
- **Numbers by example, not in the text.** Measured errors, timings and speed-ups go in pull requests and issue artifacts. State accuracy qualitatively in the text, as SciPy's `sosfilt` does ("designed to minimize numerical precision errors for high-order filters").
  - Where the function is the stabler of two ways to compute something, an example may show it as NumPy's `expm1` does: say the right value in a comment, then run both ways on a case where the difference is plain and print each one's output.
  - Don't show tolerances or thresholds, such as `atol` or `err < 1e-6`.
- **Notes the user can act on.** A `Note:` states a difference from SciPy or NumPy that changes a call or its output, or the cost of an option the user chooses.
  - It doesn't state a limitation that no argument avoids.
  - It doesn't repeat Args, Returns, Raises, the main text, or a package convention.
  - A docstring has at most one `Note:` block.
- **Say it once.** When functions share a point, state it on one of them and refer to it from the others: "as in :func:`sosfilt`". Examples of a shared point are an argument's layout or a precision caveat. Within a docstring too: Args don't restate what Raises checks, such as the dtypes, a shared dtype and device, or matching batch sizes, and give what Raises can't, such as shapes, meaning and sharing. The main text states each point once.
- **Every argument explained.** After any edit, including a trim, read the docstring as a first-time user would. Every argument should say what it does, every pronoun should have an antecedent, and every citation should have its target. Leave no sentence fragments.
- **Consistent with neighbours.** Use the notation and structure of the docstrings of related functions. Check them before writing.

### Notation

Filter equations follow Julius O. Smith's *Introduction to Digital Filters with Audio Applications*, cited as `` `Introduction to Digital Filters with Audio Applications`_ (Smith, 2007) ``. Write signals with brackets.

| Symbol | Meaning |
|---|---|
| `x[n]`, `y[n]` | input and output at sample `n` |
| `H(z) = B(z) / A(z)` | transfer function, in powers of `z^{-1}` only |
| `b_i`, `a_j`; `i`, `j` | numerator and denominator coefficients; the indices of their sums, as in `lfilter`, and of an FIR sum: `y[n] = sum_{i=0}^{M} b_i x[n - i]` |
| `M`, `M_b`, `M_a` | the order (of a recursion, a numerator, a denominator) |
| `K`, `l` | the number of second-order sections, and their index, `l = 1, ..., K` |
| `g` | a direct gain |
| `F(z)`, `f_i` | the FIR part of an expansion, and its coefficients |
| `r_i`, `p_i`, `j_i` | residues, poles and powers of a partial fraction expansion, one entry per term, as in `residuez` |
| `U`, `m_i`, `r_{ij}` | the number of poles of an expansion listed once each, their multiplicities, and the residue of pole `i` at power `j`, as in `pfefilt` |
| `k_m`, `v_m`; `m` | the reflection and ladder coefficients of a lattice, and the index of its stages: `k_1, ..., k_M` and `v_0, ..., v_{M_b}`, as in `latcfilt` |
| `A_m(z)`, `\tilde{A}_m(z)` | the polynomial of stage `m` of a lattice and its backward polynomial `z^{-m} \overline{A_m(1 / \bar{z})}`, as in `rc2poly` |
| `e_m[n]`, `\tilde{e}_m[n]` | the forward and backward signals of stage `m` of a lattice, as in `latcfilt` |
| `M'` | `\max(M, M_b)`, the number of stages of a lattice-ladder, as in `latcfilt` |
| `c_m` | `\sqrt{1 - \|k_m\|^2}`, the gain of stage `m` of a normalised lattice, as in `latcfilt`; `c_j` for junction `j` of a normalised waveguide, as in `waveguide` |
| `S`, `j` | the number of sections of a waveguide, and the index of its junctions, `j = 0, ..., S`, as in `waveguide`; `S` is the flat number of sections of all the filters in `sos2tf`, `sos2ss` and `sosfilt` |
| `R_j`, `L_j`; `R'_j`, `L'_j` | the right-going wave arriving at junction `j` and the left-going wave arriving at junction `j - 1` of a waveguide; the right- and left-going waves leaving junction `j`, as in `waveguide` |
| `g_i` | the gain of section `i` of a waveguide, as in `waveguide`; `g` is a direct gain |
| `D` | a delay in samples |
| `\text{batch}` | the batch size in the docstrings of the state-space functions (`state_space`, `state_space_recursion`, `diag_state_space`, `delay_state_space`, `cascade_ss`, `sos2ss`, `latcfilt`, `wg2ss`, `waveguide`), which take, return or show a matrix `B`, and in `tf2latc`, which shows a polynomial `B(z)`; `B` elsewhere |
| `\gamma_i`, `\Gamma(z)` | per-line filters of a delay network, and their diagonal transfer function, as in `delay_state_space` |

`k` is only an index, never a gain or a coefficient. The exceptions are the functions that mirror SciPy (`residuez`, `invresz`), which keep SciPy's `k` for the direct term, and the lattice and waveguide functions (`latcfilt`, `latcfir`, `rc2poly`, `poly2rc`, `latc2tf`, `tf2latc`, `wg2ss`, and `waveguide` in `lti` and `lpv`), which use `k` for the reflection coefficients, as MATLAB does for lattices. Where a function has two forms selected by an argument, such as `delayed_form`, show both equations rather than one parameterised equation. Write a cascade as a plain product over its sections, `H(z) = \prod_{l=1}^{K} ...`, with no intermediate `H_l(z)`. Give a product or sum explicit bounds, not a condition subscript such as `\prod_{j < k}`.

## Pull requests

Open pull requests against `dev`, not `main`. A pull request should:

- explain the problem and the chosen solution;
- link the relevant issue when one exists;
- include tests for behaviour changes or explain why tests are not applicable;
- document user-visible API or behaviour changes;
- avoid generated files, unrelated cleanup, and dependency changes unless required by the stated scope;
- pass the applicable CI checks.

Maintainers may ask for a larger proposal to be split into smaller pull requests. This keeps review precise and makes regressions easier to isolate.

## PyTorch updates

The `update-pytorch` workflow (`.github/workflows/update-pytorch.yml`) runs every Monday and from the Actions tab ("Run workflow"). It never merges or approves anything.

- **The pull request.** `scripts/update_torch_matrix.py` rewrites, from PyPI, download.pytorch.org, PyTorch's release branches and the CPython release cycle: `torch_matrix.json` (the floor torch minor and the three newest, their CUDA versions and newest Pythons, and the CUDA architectures), which the wheel and docs workflows and Read the Docs read through `scripts/torch_matrix.py`, `requires-python`, the Python classifiers and Ruff's target version in `pyproject.toml` (at CPython end of life), and the README's CUDA table. When that changes a file, the workflow commits it to `bot/pytorch-update` and opens a pull request against `dev`; its body lists what to check by hand. Don't push to that branch: the next update overwrites it. Make follow-ups after merging. If you close the pull request to decline it, the next Monday opens a new one while the update still applies.
- **The floor.** `MIN_TORCH` in `build_support.py` is the oldest torch the wheels support: they are built on it and require it, and CI tests it with the three newest minors. It stays put when a new minor ships. Raise it, with `TORCH_TARGET_VERSION` in `philtorch/csrc/stable_support.h`, only when one of these holds:
  - the code needs a stable API that the floor lacks;
  - the floor torch can't build a wheel PhilTorch ships, such as for a Python it supports, or the CI image can't install it;
  - PyTorch ends its stable-ABI compatibility for the floor.
- **CI on it.** The workflow's token starts no workflows on the pull request, so **close and reopen it to run CI**, which includes the CUDA build and the GPU smoke test, on the newest torch with its newest CUDA only (a release tests every pair). This needs "Allow GitHub Actions to create and approve pull requests" on, under Settings, Actions, General.
- **The issue.** Once the release notes of a new minor release are published, which can be days after its wheels, `scripts/pytorch_release_impact.py` opens an issue "PyTorch X.Y release impact": a link to the notes and a brief summary from GitHub Copilot CLI, run without tools on the notes, of what changed upstream, how it affects PhilTorch and what to do now. The summary can be wrong: check it against the notes before acting. Without the token below, the issue has the link only; if Copilot fails, no issue is opened and the next run tries again.
- **The Copilot token.** The repository belongs to a user, so Copilot CLI cannot use the workflow's `GITHUB_TOKEN`. Create a fine-grained personal access token at github.com/settings/personal-access-tokens/new, with your personal account as the resource owner and the "Copilot Requests" account permission, and store it as the repository secret `COPILOT_GITHUB_TOKEN`. The run counts against that account's Copilot plan, at about one request per PyTorch minor release. The repository variable `COPILOT_MODEL` picks the model (default `auto`).

To run it by hand, run `python scripts/update_torch_matrix.py`, which edits the files in place. For the issue, run `scripts/pytorch_release_impact.py --prepare DIR` (with `GH_TOKEN` set), then `copilot -p "$(cat DIR/prompt.md)" -s --available-tools=none --deny-tool=shell --deny-tool=write --deny-tool=url --disable-builtin-mcps > DIR/summary.md` from an empty directory, then `--post DIR --summary-file DIR/summary.md --dry-run`, which prints the issue instead of opening it.

## Releasing

Releases are cut from `dev`. The package version comes from the latest `v*` tag reachable from the commit being built (setuptools_scm), so the release tag must be on a commit that `dev` contains.

1. Pick the `dev` commit to release and check that its CI, including the TestPyPI upload, has passed.
2. Fast-forward `main` to that commit:

   ```bash
   git fetch origin
   git push origin <sha>:main
   ```

   This needs a role that can bypass the `release` ruleset. If Git refuses because the push is not a fast-forward, `main` has a commit `dev` lacks: merge `main` into `dev` with a merge commit first.
3. Publish a GitHub Release with a new three-part `vX.Y.Z` tag on the same commit, e.g. `v0.6.0` rather than `v0.6`:

   ```bash
   gh release create vX.Y.Z --target "$(git rev-parse <sha>)" --generate-notes
   ```

   `--target` needs the full 40-character SHA: GitHub rejects an abbreviated one with "Release.target_commitish is invalid".

   Publishing the release runs `build-wheels.yml`, which builds and tests the CPU wheels and the sdist, builds the docs and calls `build-cuda-wheels.yml`. It uploads to PyPI only after all of them have passed, for tags starting with `v0.` or `v1.`. The CUDA wheels take under an hour:
   - `build-cuda-wheels.yml` builds one CUDA wheel per CUDA major in `torch_matrix.json`, tests each on every torch/CUDA build of its major on a Modal GPU, alongside the CPU wheels. `build-wheels.yml` then attaches them to the release, and none unless every CPU and CUDA build and test passes.
   - `deploy-cuda-index.yml` then rebuilds the CUDA wheel index on GitHub Pages from every release's assets, once `build-wheels.yml` has succeeded.

   If a job fails, re-run it from the Actions tab. The CUDA upload skips wheels already on the release with the same contents and refuses different ones, because a published release's assets are never replaced, and the PyPI upload skips files already there. A failure that needs a code change needs a new patch release.

   To rebuild the index without a release, for example after deleting one, run "Deploy CUDA wheel index" from the Actions tab.

   setuptools_scm versions `dev` builds by bumping the tag's last component. After `v0.6.0`, `dev` builds as `0.6.1.devN`, and versions keep increasing whichever release comes next. A two-part tag breaks that: after `v0.5`, `dev` built as `0.6.devN`, and once `v0.5.1` came out, the newer `0.5.2.devN` builds sorted below those older TestPyPI uploads.

Do not merge a pull request into `main`. GitHub creates a new commit for every merge method, even rebase, so the tag would land on a commit outside `dev`'s history. Builds from `dev` would then fall back to the previous version, as happened with `v0.5`.
