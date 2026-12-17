import pytest
import torch
import torch.nn.functional as F

from philtorch import lpv, lti

F64 = torch.float64
C128 = torch.complex128


def _reflection(*shape: int, dtype: torch.dtype) -> torch.Tensor:
    """Reflection coefficients of magnitude below 0.9."""
    k = 0.9 * (2 * torch.rand(*shape, dtype=F64) - 1)
    if dtype.is_complex:
        k = k * torch.polar(torch.ones_like(k), 6.28 * torch.rand(*shape, dtype=F64))
    return k.to(dtype)


def _lattice(k, x, v=None, zi=None, normalised=False):
    """A loop over the samples and stages of the lattice, with k of shape (B, N, M).

    A tensor ``v`` of shape (B, N, L) selects the lattice-ladder, with k padded
    with zeros to L - 1 stages; ``None`` the FIR lattice. Returns the output and
    the backward signals of stages 0, ..., M - 1 at the last step.
    """
    B, N, _ = k.shape
    M = k.size(-1) if v is None else max(k.size(-1), v.size(-1) - 1)
    k = F.pad(k, (0, M - k.size(-1)))
    back = x.new_zeros(B, M) if zi is None else zi
    ys = []
    for n in range(N):
        kn = k[:, n]
        stages = [None] * (M + 1)
        if v is None:
            fwd = stages[0] = x[:, n]
            for m in range(1, M + 1):
                km = kn[:, m - 1]
                fwd, stages[m] = fwd + km * back[:, m - 1], km.conj() * fwd + back[:, m - 1]
            ys.append(fwd)
        else:
            fwd = x[:, n]
            for m in range(M, 0, -1):
                km = kn[:, m - 1]
                if normalised:
                    c = (1 - km.abs() ** 2).sqrt()
                    prev = c * fwd - km * back[:, m - 1]
                    stages[m] = km.conj() * fwd + c * back[:, m - 1]
                else:
                    prev = fwd - km * back[:, m - 1]
                    stages[m] = km.conj() * prev + back[:, m - 1]
                fwd = prev
            stages[0] = fwd
            ys.append((v[:, n] * torch.stack(stages, -1)[:, : v.size(-1)]).sum(-1))
        back = torch.stack(stages[:M], -1)
    return torch.stack(ys, 1), back


@pytest.mark.parametrize("dtype", [F64, C128])
@pytest.mark.parametrize("normalised", [False, True])
@pytest.mark.parametrize("Mb", [0, 5], ids=["short", "long"])
def test_lpv_latcfilt_matches_reference(dtype, normalised, Mb):
    B, N, M = 3, 40, 3
    k = _reflection(B, N, M, dtype=dtype)
    v = torch.randn(B, N, Mb + 1, dtype=dtype)
    x = torch.randn(B, N, dtype=dtype)
    zi = torch.randn(B, max(M, Mb), dtype=dtype)
    y, zf = lpv.latcfilt(k, v, x, zi, normalised=normalised)
    y_ref, zf_ref = _lattice(k, x, v, zi, normalised)
    torch.testing.assert_close(y, y_ref)
    torch.testing.assert_close(zf, zf_ref)


@pytest.mark.parametrize("normalised", [False, True])
def test_lti_latcfilt_matches_reference(normalised):
    B, N, M, L = 3, 40, 3, 6
    k = _reflection(M, dtype=C128)
    v = torch.randn(B, L, dtype=C128)
    x = torch.randn(B, N, dtype=C128)
    zi = torch.randn(B, L - 1, dtype=C128)
    y, zf = lti.latcfilt(k, v, x, zi, normalised=normalised)
    y_ref, zf_ref = _lattice(k.expand(B, N, M), x, v.unsqueeze(1).expand(B, N, L), zi, normalised)
    torch.testing.assert_close(y, y_ref)
    torch.testing.assert_close(zf, zf_ref)


@pytest.mark.parametrize("dtype", [F64, C128])
@pytest.mark.parametrize("normalised", [False, True])
@pytest.mark.parametrize("L", [2, 4, 6], ids=["short", "full", "long"])
@pytest.mark.parametrize("shared", ["k", "v"])
def test_latc2ss_runs_the_lattice_through_state_space(dtype, normalised, L, shared):
    # M = 3 stages, and a ladder of M_b = 1, 3 or 5
    B, N, M = 3, 40, 3
    k = _reflection(*([] if shared == "k" else [B]), M, dtype=dtype)
    v = torch.randn(*([] if shared == "v" else [B]), L, dtype=dtype)
    x = torch.randn(B, N, dtype=dtype)
    states = max(M, L - 1)
    zi = torch.randn(B, states, dtype=dtype)
    A, B_, C, D = lti.latc2ss(k, v, normalised)
    shapes = [(B, states, states), (B, states), (B, states), (B,)]
    assert [t.shape for t in (A, B_, C, D)] == shapes
    y, zf = lti.state_space(A, x, B_, C, D, zi=zi)
    k_t = k.expand(B, M)[:, None].expand(B, N, M)
    v_t = v.expand(B, L)[:, None].expand(B, N, L)
    y_ref, zf_ref = _lattice(k_t, x, v_t, zi, normalised)
    torch.testing.assert_close(y, y_ref)
    torch.testing.assert_close(zf, zf_ref)


def test_lti_latcfir_matches_lfilter():
    B, N, M = 3, 40, 4
    k = _reflection(B, M, dtype=F64)
    x = torch.randn(B, N, dtype=F64)
    b = F.pad(lti.rc2poly(k), (1, 0), value=1)
    torch.testing.assert_close(lti.latcfir(k, x), lti.lfilter(b, x.new_empty(B, 0), x))


def test_lti_latcfir_matches_reference():
    B, N, M = 3, 40, 4
    k = _reflection(M, dtype=C128)
    x = torch.randn(B, N, dtype=C128)
    zi = torch.randn(M, dtype=C128)
    y, zf = lti.latcfir(k, x, zi)
    y_ref, zf_ref = _lattice(k.expand(B, N, M), x, zi=zi.expand(B, M))
    torch.testing.assert_close(y, y_ref)
    torch.testing.assert_close(zf, zf_ref)


def test_lpv_latcfir_matches_reference():
    B, N, M = 3, 40, 4
    k = _reflection(B, N, M, dtype=C128)
    x = torch.randn(B, N, dtype=C128)
    zi = torch.randn(B, M, dtype=C128)
    y, zf = lpv.latcfir(k, x, zi)
    y_ref, zf_ref = _lattice(k, x, zi=zi)
    torch.testing.assert_close(y, y_ref)
    torch.testing.assert_close(zf, zf_ref)


@pytest.mark.parametrize("unroll_factor", [1, 4])
def test_unroll_factor_matches_default(unroll_factor):
    B, N, M = 2, 20, 3
    k = _reflection(B, N, M, dtype=F64)
    v = torch.randn(B, N, M + 1, dtype=F64)
    x = torch.randn(B, N, dtype=F64)
    torch.testing.assert_close(
        lpv.latcfilt(k, v, x, normalised=True, unroll_factor=unroll_factor),
        lpv.latcfilt(k, v, x, normalised=True),
    )
    torch.testing.assert_close(
        lti.latcfilt(k[:, 0], v[:, 0], x, unroll_factor=unroll_factor),
        lti.latcfilt(k[:, 0], v[:, 0], x),
    )


@pytest.mark.parametrize("unroll_factor", [None, 1, 3])
def test_pure_gain(unroll_factor):
    B, N = 2, 5
    x = torch.randn(B, N, dtype=F64)
    v = torch.randn(B, 1, dtype=F64)
    empty = x.new_empty(B, 0)
    y, zf = lti.latcfilt(x.new_empty(B, 0), v, x, empty, unroll_factor=unroll_factor)
    torch.testing.assert_close(y, v * x)
    assert zf.shape == (B, 0)
    y, zf = lpv.latcfilt(
        x.new_empty(B, N, 0), v.unsqueeze(1).expand(B, N, 1), x, empty, unroll_factor=unroll_factor
    )
    torch.testing.assert_close(y, v * x)
    assert zf.shape == (B, 0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("normalised", [False, True])
def test_latcfilt_half_precision_model(dtype, normalised):
    # an impulse of one step returns D and B, built in float32 and rounded once
    torch.manual_seed(0)
    B, M = 2, 8
    k = _reflection(B, M, dtype=dtype)
    v = torch.randn(B, M + 1).to(dtype)
    x = torch.ones(B, 1, dtype=dtype)
    y, zf = lti.latcfilt(k, v, x, normalised=normalised)
    y_full, zf_full = lti.latcfilt(k.float(), v.float(), x.float(), normalised=normalised)
    torch.testing.assert_close(y, y_full.to(dtype), rtol=0, atol=0)
    torch.testing.assert_close(zf, zf_full.to(dtype), rtol=0, atol=0)


def test_fir_without_stages():
    B, N = 2, 5
    x = torch.randn(B, N, dtype=F64)
    empty = x.new_empty(B, 0)
    for y, zf in (lti.latcfir(empty, x, empty), lpv.latcfir(x.new_empty(B, N, 0), x, empty)):
        torch.testing.assert_close(y, x)
        assert y is not x
        assert zf.shape == (B, 0)


def test_no_steps():
    B, M = 2, 3
    x = torch.empty(B, 0, dtype=F64)
    zi = torch.randn(B, M, dtype=F64)
    k, v = _reflection(M, dtype=F64), torch.randn(M + 1, dtype=F64)
    for y, zf in (
        lti.latcfilt(k, v, x, zi),
        lti.latcfilt(k, v, x, zi, normalised=True),
        lpv.latcfilt(k.expand(B, 0, M), v.expand(B, 0, M + 1), x, zi),
        lti.latcfir(k, x, zi),
        lpv.latcfir(k.expand(B, 0, M), x, zi),
    ):
        assert y.shape == (B, 0)
        torch.testing.assert_close(zf, zi)


def test_unbatched_inputs_give_unbatched_outputs():
    N, M = 10, 3
    k = _reflection(M, dtype=F64)
    v = torch.randn(M + 1, dtype=F64)
    x = torch.randn(N, dtype=F64)
    zi = torch.randn(M, dtype=F64)
    y, zf = lti.latcfilt(k, v, x, zi)
    y_batched, zf_batched = lti.latcfilt(k, v, x[None], zi)
    assert y.shape == (N,) and zf.shape == (M,)
    torch.testing.assert_close(y, y_batched[0])
    torch.testing.assert_close(zf, zf_batched[0])
    y, zf = lti.latcfir(k, x, zi)
    y_batched, zf_batched = lti.latcfir(k, x[None], zi)
    assert y.shape == (N,) and zf.shape == (M,)
    torch.testing.assert_close(y, y_batched[0])
    torch.testing.assert_close(zf, zf_batched[0])


def test_lpv_latcfilt_shared_and_unbatched():
    # B differs from N, so that a batch is never read as the steps.
    B, N, M = 3, 40, 3
    k = _reflection(N, M, dtype=C128)
    v = torch.randn(N, 1, dtype=C128)
    x = torch.randn(B, N, dtype=C128)
    zi = torch.randn(M, dtype=C128)
    y_ref, zf_ref = _lattice(k.expand(B, N, M), x, v.expand(B, N, 1), zi.expand(B, -1))
    y, zf = lpv.latcfilt(k, v, x, zi)
    assert zf.shape == (B, M)
    torch.testing.assert_close(y, y_ref)
    torch.testing.assert_close(zf, zf_ref)
    y, zf = lpv.latcfilt(k, v, x[0], zi)
    assert y.shape == (N,) and zf.shape == (M,)
    torch.testing.assert_close(y, y_ref[0])
    torch.testing.assert_close(zf, zf_ref[0])
    y = lpv.latcfilt(k, v, x[0])
    assert y.shape == (N,)


def test_lpv_latcfir_shared_and_unbatched():
    B, N, M = 3, 40, 4
    k = _reflection(N, M, dtype=C128)
    x = torch.randn(B, N, dtype=C128)
    zi = torch.randn(M, dtype=C128)
    y_ref, zf_ref = _lattice(k.expand(B, N, M), x, zi=zi.expand(B, -1))
    y, zf = lpv.latcfir(k, x, zi)
    assert zf.shape == (B, M)
    torch.testing.assert_close(y, y_ref)
    torch.testing.assert_close(zf, zf_ref)
    y, zf = lpv.latcfir(k, x[0], zi)
    assert y.shape == (N,) and zf.shape == (M,)
    torch.testing.assert_close(y, y_ref[0])
    torch.testing.assert_close(zf, zf_ref[0])
    assert lpv.latcfir(k, x[0]).shape == (N,)


@pytest.mark.parametrize(("with_zi", "shared"), [(True, False), (False, False), (True, True)])
def test_lpv_latcfilt_as_many_signals_as_steps(with_zi, shared):
    """The state-space reading of a (B, N, M) matrix as (N, Q, M) must not
    take B = N signals for steps."""
    B = N = M = 3
    coeff_shape = (N,) if shared else (B, N)
    k = _reflection(*coeff_shape, M, dtype=C128)
    v = torch.randn(*coeff_shape, M + 1, dtype=C128)
    x = torch.randn(B, N, dtype=C128)
    zi = torch.randn(B, M, dtype=C128) if with_zi else None

    def run(rows):
        out = lpv.latcfilt(
            k if shared else k[rows],
            v if shared else v[rows],
            x[rows],
            zi=None if zi is None else zi[rows],
        )
        return out if with_zi else (out,)

    batched = run(slice(None))
    one_by_one = [run(slice(i, i + 1)) for i in range(B)]
    for j, y in enumerate(batched):
        torch.testing.assert_close(y, torch.cat([out[j] for out in one_by_one]))
