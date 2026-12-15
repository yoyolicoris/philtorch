import numpy as np
import pytest
import torch
from scipy import signal

from philtorch.lpv import allpole as lpv_allpole
from philtorch.lpv import fir as lpv_fir
from philtorch.lpv import lfilter

from ._cases import time_varying_coeffs


def test_fir_defaults_to_transposed():
    b = torch.randn(2, 17, 3)
    x = torch.randn(2, 17)

    assert torch.allclose(lpv_fir(b, x), lpv_fir(b, x, transpose=True))


@pytest.mark.parametrize("B", [1, 8])
@pytest.mark.parametrize("T", [64])
# Order 9 runs the vectorized dot of the CPU kernel.
@pytest.mark.parametrize("order", [1, 2, 4, 9])
def test_allpole_inverse(B: int, T: int, order: int):
    """Test all-pole filter inverse operation"""
    a = torch.randn(B, T, order).double()
    a = a / a.abs().sum(dim=-1, keepdim=True).clamp(min=1e-6)  # Ensure stability
    x = torch.randn(B, T).double()
    zi = torch.randn(B, order).double()

    # Apply all-pole filter
    y, _ = lpv_allpole(a, x, zi=zi)

    # Inverse all-pole filter
    b = torch.cat([torch.ones(B, T, 1), a], dim=-1)  # FIR coefficients from all-pole
    x_reconstructed, _ = lpv_fir(b, y, zi=zi, transpose=False)

    assert x.shape == x_reconstructed.shape, "Reconstructed signal shape mismatch"
    assert torch.allclose(x, x_reconstructed), "Reconstructed signal mismatch"


@pytest.mark.parametrize("B", [1, 8])
@pytest.mark.parametrize("T", [64])
@pytest.mark.parametrize("order", [1, 2, 4])
def test_fir_inverse(B: int, T: int, order: int):
    """Test FIR filter inverse operation"""
    a = torch.randn(B, T, order).double()
    a = a / a.abs().sum(dim=-1, keepdim=True).clamp(min=1e-6)
    g0 = torch.randn(B, T, 1).double()
    b = torch.cat([g0, a * g0], dim=-1)
    x = torch.randn(B, T).double()
    zi = torch.zeros(B, order).double()

    # Apply FIR filter
    y, _ = lpv_fir(b, x, zi=zi, transpose=False)

    # Inverse FIR filter
    x_reconstructed, _ = lpv_allpole(a, y / g0.squeeze(2), zi=zi)
    assert x.shape == x_reconstructed.shape, "Reconstructed signal shape mismatch"
    assert torch.allclose(x, x_reconstructed), "Reconstructed signal mismatch"


def test_linearity_property():
    """Test linearity: filter(a*x1 + b*x2) = a*filter(x1) + b*filter(x2)"""
    B, T = 2, 50
    b, a = time_varying_coeffs(B, T, 2, 1)
    b, a = b.double(), a.double()

    x1 = torch.randn(B, T).double()
    x2 = torch.randn(B, T).double()

    alpha, beta = 0.7, 1.3
    x_combined = alpha * x1 + beta * x2

    y1 = lfilter(b, a, x1, form="df1")
    y2 = lfilter(b, a, x2, form="df1")
    y_combined = lfilter(b, a, x_combined, form="df1")

    # Extract tensor from tuple if necessary
    if isinstance(y1, tuple):
        y1 = y1[0]
    if isinstance(y2, tuple):
        y2 = y2[0]
    if isinstance(y_combined, tuple):
        y_combined = y_combined[0]

    y_expected = alpha * y1 + beta * y2

    # Check linearity within reasonable tolerance
    assert torch.allclose(y_combined, y_expected)


def test_zero_input_zero_output():
    """Test that zero input produces zero output (assuming zero initial conditions)"""
    B, T = 2, 50
    b, a = time_varying_coeffs(B, T, 2, 1)
    x = torch.zeros(B, T)

    y = lfilter(b, a, x, form="df1")

    if isinstance(y, tuple):
        y = y[0]

    assert torch.allclose(y, torch.zeros_like(y))


def test_batch_independence():
    """Test that different batches are processed independently"""
    B, T = 3, 50

    # Create different coefficients for each batch
    b = torch.randn(B, T, 3) * 0.1
    a = torch.randn(B, T, 2) * 0.1

    # Create different inputs for each batch
    x = torch.randn(B, T)

    # Process all batches together
    y_batch = lfilter(b, a, x, form="df1")

    if isinstance(y_batch, tuple):
        y_batch = y_batch[0]

    # Process each batch individually
    y_individual = []
    for i in range(B):
        y_i = lfilter(b[i : i + 1], a[i : i + 1], x[i : i + 1], form="df1")
        if isinstance(y_i, tuple):
            y_i = y_i[0]
        y_individual.append(y_i)

    y_individual = torch.cat(y_individual, dim=0)

    # Results should be identical
    assert torch.allclose(y_batch, y_individual)


@pytest.mark.parametrize("transpose", [True, False])
@pytest.mark.parametrize("filt", [lpv_fir, lpv_allpole])
def test_zi_continuation(filt, transpose: bool):
    """Test that final state can be used to continue filtering"""
    B, T = 2, 27
    b, a = time_varying_coeffs(B, T, 3, 3)
    b, a = b.double(), a.double()
    if filt == lpv_fir:
        coef = b
    else:
        coef = a
    x = torch.randn(B, T).double()

    # First pass with initial conditions
    zi = torch.randn(B, 3).double() * 0.1
    y1, zf1 = filt(coef, x, zi=zi, transpose=transpose)

    y2 = []
    for xn, coef_n in zip(x.chunk(3, dim=1), coef.chunk(3, dim=1)):
        yn, zf = filt(coef_n, xn, zi=zi, transpose=transpose)
        zi = zf
        y2.append(yn)
    y2 = torch.cat(y2, dim=1)

    assert y1.shape == y2.shape, "Output shape mismatch between passes"
    assert torch.allclose(y1, y2), "Output mismatch between passes"
    assert torch.allclose(zf1, zf), "Final state mismatch between passes"


@pytest.mark.parametrize("transpose", [True, False])
def test_fir_one_tap(transpose: bool):
    x = torch.randn(2, 10, dtype=torch.float64)
    b = torch.full((2, 10, 1), 2.0, dtype=torch.float64)
    assert torch.allclose(lpv_fir(b, x, transpose=transpose), 2 * x)
    y, zf = lpv_fir(b, x, zi=x.new_zeros(2, 0), transpose=transpose)
    assert torch.allclose(y, 2 * x)
    assert zf.shape == (2, 0)


@pytest.mark.parametrize("backend", ["ssm", "torchlpc"])
@pytest.mark.parametrize("form", ["df1", "tdf1"])
def test_zi_rejected_for_direct_form_one(backend: str, form: str):
    b = torch.ones(2, 10, 3, dtype=torch.float64)
    a = torch.full((2, 10, 2), 0.1, dtype=torch.float64)
    x = torch.ones(2, 10, dtype=torch.float64)
    with pytest.raises(ValueError, match="does not take zi"):
        lfilter(b, a, x, zi=torch.zeros(2, 2, dtype=torch.float64), form=form, backend=backend)


@pytest.mark.parametrize("N", [2, 5, 9])
def test_tdf_fir_state_with_signals_shorter_than_the_order(N: int):
    # With N < M, part of zi is still in the final state.
    rng = np.random.default_rng(0)
    b = rng.standard_normal(6)  # M = 5
    x = rng.standard_normal((2, N))
    zi = rng.standard_normal((2, 5))
    y, zf = lpv_fir(
        torch.from_numpy(np.broadcast_to(b, (2, N, 6)).copy()),
        torch.from_numpy(x),
        zi=torch.from_numpy(zi),
        transpose=True,
    )
    y_ref, zf_ref = signal.lfilter(b, [1], x, zi=zi)
    assert np.allclose(y.numpy(), y_ref)
    assert np.allclose(zf.numpy(), zf_ref)


def _tdf1_reference(b, a, x):
    """Transposed direct form I, updating each state with the coefficients at
    that step: an all-pole section, then an FIR section."""
    B, N = x.shape
    M = a.size(-1)
    s = [x.new_zeros(B) for _ in range(M + 1)]
    r = [x.new_zeros(B) for _ in range(b.size(-1))]
    ys = []
    for n in range(N):
        w = x[:, n] + s[0]
        s = [s[k + 1] - a[:, n, k] * w for k in range(M)] + [x.new_zeros(B)]
        ys.append(b[:, n, 0] * w + r[0])
        r = [r[k + 1] + b[:, n, k + 1] * w for k in range(b.size(-1) - 1)] + [x.new_zeros(B)]
    return torch.stack(ys, 1)


@pytest.mark.parametrize("backend", ["ssm", "torchlpc"])
def test_tdf1_time_varying(backend: str):
    # The ssm backend used to apply each a[n] one step late.
    gen = torch.Generator().manual_seed(0)
    b = torch.randn(2, 16, 4, dtype=torch.float64, generator=gen) * 0.4
    a = torch.randn(2, 16, 3, dtype=torch.float64, generator=gen) * 0.2
    x = torch.randn(2, 16, dtype=torch.float64, generator=gen)
    y = lfilter(b, a, x, form="tdf1", backend=backend)
    assert torch.allclose(y, _tdf1_reference(b, a, x))


@pytest.mark.parametrize("N", [1, 2, 3, 6])
@pytest.mark.parametrize("with_zi", [True, False])
def test_tdf_allpole_signals_shorter_than_the_order(N: int, with_zi: bool):
    gen = torch.Generator().manual_seed(0)
    a = torch.randn(2, N, 3, dtype=torch.float64, generator=gen) * 0.2
    x = torch.randn(2, N, dtype=torch.float64, generator=gen)
    zi = (
        torch.randn(2, 3, dtype=torch.float64, generator=gen)
        if with_zi
        else torch.zeros(2, 3, dtype=torch.float64)
    )

    # w[n] = x[n] + s_1; s_k <- s_{k+1} - a_k[n] w[n], starting from zi
    s = list(zi.unbind(1)) + [x.new_zeros(2)]
    ys = []
    for n in range(N):
        w = x[:, n] + s[0]
        s = [s[k + 1] - a[:, n, k] * w for k in range(3)] + [x.new_zeros(2)]
        ys.append(w)

    if with_zi:
        y, zf = lpv_allpole(a, x, zi=zi, transpose=True)
        assert torch.allclose(zf, torch.stack(s[:3], 1))
    else:
        y = lpv_allpole(a, x, transpose=True)
    assert torch.allclose(y, torch.stack(ys, 1))


@pytest.mark.parametrize("N", [1, 2, 3, 6])
def test_df_allpole_state_with_signals_shorter_than_the_order(N: int):
    # With N < M, part of zi is still in the final state.
    gen = torch.Generator().manual_seed(0)
    a = torch.randn(2, N, 3, dtype=torch.float64, generator=gen) * 0.2
    x = torch.randn(2, N, dtype=torch.float64, generator=gen)
    zi = torch.randn(2, 3, dtype=torch.float64, generator=gen)  # y[-1], y[-2], y[-3]

    history = list(zi.flip(1).unbind(1))  # oldest first
    for n in range(N):
        history.append(x[:, n] - sum(a[:, n, k] * history[-1 - k] for k in range(3)))

    y, zf = lpv_allpole(a, x, zi=zi)
    assert torch.allclose(y, torch.stack(history[3:], 1))
    assert torch.allclose(zf, torch.stack(history[-3:], 1).flip(1))


@pytest.mark.parametrize("backend", ["ssm", "torchlpc"])
def test_df2_continues_from_a_short_chunk(backend: str):
    # b is shorter than a, so torchlpc's final state comes from allpole.
    gen = torch.Generator().manual_seed(0)
    b = torch.randn(1, 6, 2, dtype=torch.float64, generator=gen) * 0.4
    a = torch.randn(1, 6, 3, dtype=torch.float64, generator=gen) * 0.2
    x = torch.randn(1, 6, dtype=torch.float64, generator=gen)
    zi = torch.randn(1, 3, dtype=torch.float64, generator=gen)

    y_all, _ = lfilter(b, a, x, zi=zi, form="df2", backend=backend)
    y_head, zf = lfilter(b[:, :2], a[:, :2], x[:, :2], zi=zi, form="df2", backend=backend)
    y_tail, _ = lfilter(b[:, 2:], a[:, 2:], x[:, 2:], zi=zf, form="df2", backend=backend)
    assert torch.allclose(torch.cat([y_head, y_tail], 1), y_all)


@pytest.mark.parametrize("backend", ["ssm", "torchlpc"])
def test_lfilter_shared_zi_gives_one_state_per_signal(backend: str):
    b = torch.ones(8, 3, dtype=torch.float64)
    a = torch.full((8, 2), 0.1, dtype=torch.float64)
    y, zf = lfilter(
        b,
        a,
        torch.ones(4, 8, dtype=torch.float64),
        zi=torch.zeros(2, dtype=torch.float64),
        form="df2",
        backend=backend,
    )
    assert y.shape == (4, 8)
    assert zf.shape == (4, 2)


# B differs from N, M and the number of taps: a state-space reading of a batch
# as the steps would give a different result.
_B, _N, _M = 3, 7, 2


def _shared_case(taps: int, with_zi: bool):
    """Shared coefficients (N, taps), batched x and a shared zi, and the
    same call with the coefficients and zi expanded to the batch."""
    gen = torch.Generator().manual_seed(0)
    c = 0.3 * torch.randn(_N, taps, generator=gen, dtype=torch.float64)
    x = torch.randn(_B, _N, generator=gen, dtype=torch.float64)
    zi = torch.randn(_M, generator=gen, dtype=torch.float64) if with_zi else None
    return c, x, zi


@pytest.mark.parametrize("transpose", [True, False])
@pytest.mark.parametrize("filt", [lpv_fir, lpv_allpole])
def test_fir_and_allpole_shared_coefficients(filt, transpose: bool):
    c, x, zi = _shared_case(_M + (filt is lpv_fir), with_zi=True)
    y, zf = filt(c, x, zi=zi, transpose=transpose)
    expected_y, expected_zf = filt(
        c.expand(_B, -1, -1), x, zi=zi.expand(_B, -1), transpose=transpose
    )
    assert zf.shape == (_B, _M)
    torch.testing.assert_close(y, expected_y)
    torch.testing.assert_close(zf, expected_zf)


@pytest.mark.parametrize("with_zi", [True, False])
@pytest.mark.parametrize("transpose", [True, False])
@pytest.mark.parametrize("filt", [lpv_fir, lpv_allpole])
def test_fir_and_allpole_unbatched(filt, transpose: bool, with_zi: bool):
    c, x, zi = _shared_case(_M + (filt is lpv_fir), with_zi)
    out = filt(c, x[0], zi=zi, transpose=transpose)
    expected = filt(
        c.expand(_B, -1, -1), x, zi=None if zi is None else zi.expand(_B, -1), transpose=transpose
    )
    if not with_zi:
        assert out.shape == (_N,)
        torch.testing.assert_close(out, expected[0])
        return
    assert out[0].shape == (_N,)
    assert out[1].shape == (_M,)
    torch.testing.assert_close(out[0], expected[0][0])
    torch.testing.assert_close(out[1], expected[1][0])


@pytest.mark.parametrize("form", ["df2", "tdf1"])
@pytest.mark.parametrize("backend", ["ssm", "torchlpc"])
def test_lfilter_unbatched_and_shared_inputs(backend: str, form: str):
    gen = torch.Generator().manual_seed(1)
    b = torch.randn(_N, _M + 1, generator=gen, dtype=torch.float64)
    a = 0.2 * torch.randn(_N, _M, generator=gen, dtype=torch.float64)
    x = torch.randn(_B, _N, generator=gen, dtype=torch.float64)
    zi = torch.randn(_M, generator=gen, dtype=torch.float64) if form == "df2" else None

    def call(b, a, x, zi):
        return lfilter(b, a, x, zi=zi, form=form, backend=backend)

    expand = None if zi is None else zi.expand(_B, -1)
    expected = call(b.expand(_B, -1, -1), a.expand(_B, -1, -1), x, expand)
    shared = call(b, a, x, zi)
    unbatched = call(b, a, x[0], zi)
    if zi is None:
        shared, unbatched, expected = (shared,), (unbatched,), (expected,)
    for s, u, e in zip(shared, unbatched, expected):
        torch.testing.assert_close(s, e)
        assert u.shape == e.shape[1:]
        torch.testing.assert_close(u, e[0])


def test_torchlpc_backend_takes_half_precision():
    gen = torch.Generator().manual_seed(0)
    b = torch.randn(1, 8, 2, generator=gen).half()
    a = (0.4 * torch.rand(1, 8, 2, generator=gen)).half()
    x = torch.randn(1, 8, generator=gen).half()
    y = lfilter(b, a, x, backend="torchlpc")
    assert y.dtype == torch.float16
    expected = lfilter(*(t.double() for t in (b, a, x)), backend="torchlpc")
    torch.testing.assert_close(y.double(), expected, rtol=2e-2, atol=2e-2)


def test_allpole_rejects_dtypes_the_kernels_do_not_take():
    a = torch.zeros(1, 4, 1, dtype=torch.float8_e4m3fn)
    x = torch.zeros(1, 4, dtype=torch.float8_e4m3fn)
    with pytest.raises(NotImplementedError, match="lpc takes float16, bfloat16, float32"):
        lpv_allpole(a, x)


@pytest.mark.parametrize("transpose", [True, False])
def test_allpole_order_zero_has_an_empty_state(transpose: bool):
    x = torch.randn(3, 5)
    y, zf = lpv_allpole(torch.zeros(3, 5, 0), x, zi=torch.zeros(3, 0), transpose=transpose)
    assert torch.equal(y, x)
    assert zf.shape == (3, 0)


@pytest.mark.parametrize("backend", ["ssm", "torchlpc"])
@pytest.mark.parametrize("with_zi", [True, False])
def test_lfilter_pure_gain(backend: str, with_zi: bool):
    b, x = torch.randn(3, 5, 1), torch.randn(3, 5)
    zi = torch.zeros(3, 0) if with_zi else None
    out = lfilter(b, torch.zeros(3, 5, 0), x, zi=zi, backend=backend)
    y, zf = out if with_zi else (out, None)
    assert torch.allclose(y, b[..., 0] * x)
    assert zf is None or zf.shape == (3, 0)
