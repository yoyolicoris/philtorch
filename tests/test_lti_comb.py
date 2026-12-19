import pytest
import torch

from philtorch.lti import comb_filter, lfilter


@pytest.mark.parametrize(
    ("delay", "zi_shape"),
    [
        (1, None),
        (5, None),
        (13, (13,)),
        (5, (5, 5)),
    ],
)
@pytest.mark.parametrize("batch_a", [True, False])
def test_comb_filter(delay, batch_a, zi_shape):
    B = 5
    T = 97

    # Generate random coefficients and signal
    if batch_a:
        a = torch.rand(B).double() * 2 - 1
    else:
        a = torch.rand(1).double() * 2 - 1
    x = torch.randn(B, T).double()
    zi = torch.randn(*zi_shape).double() if zi_shape else None

    if not batch_a:
        padded_a = torch.cat([torch.zeros(delay - 1), a])
        a = a[0]
    else:
        padded_a = torch.cat([torch.zeros((B, delay - 1)), a.unsqueeze(1)], dim=-1)

    comb_y = comb_filter(a, delay, x, zi=zi)
    lfilter_y = lfilter(torch.ones(B, 1).double(), padded_a, x, zi=zi, form="df2")
    if zi is not None:
        lfilter_y, lfilter_zf = lfilter_y
        comb_y, comb_zf = comb_y
        assert torch.allclose(comb_zf, lfilter_zf), torch.max(torch.abs(comb_zf - lfilter_zf))

    assert torch.allclose(comb_y, lfilter_y), torch.max(torch.abs(comb_y - lfilter_y))


@pytest.mark.parametrize("with_zi", [True, False])
def test_shared_and_unbatched_inputs(with_zi: bool):
    B, N, D = 5, 11, 3
    gen = torch.Generator().manual_seed(0)
    a = torch.rand((), generator=gen, dtype=torch.float64)
    x = torch.randn(B, N, generator=gen, dtype=torch.float64)
    zi = torch.randn(D, generator=gen, dtype=torch.float64) if with_zi else None
    expected = comb_filter(a.expand(B), D, x, zi=None if zi is None else zi.expand(B, -1))
    # batched signals with the shared a and zi, and one unbatched signal
    torch.testing.assert_close(comb_filter(a, D, x, zi=zi), expected)
    first = tuple(t[0] for t in expected) if with_zi else expected[0]
    torch.testing.assert_close(comb_filter(a, D, x[0], zi=zi), first)


def test_delay_one_returns_final_state():
    x = torch.randn(2, 10, dtype=torch.float64)
    a = torch.tensor([0.4, -0.3], dtype=torch.float64)
    y, zf = comb_filter(a, 1, x, zi=torch.zeros(2, 1, dtype=torch.float64))
    assert torch.allclose(y, comb_filter(a, 1, x))
    assert torch.equal(zf, y[:, -1:])


def test_delay_zero_raises():
    with pytest.raises(ValueError, match="delay must be a positive integer"):
        comb_filter(torch.tensor(0.4), 0, torch.randn(2, 10))


@pytest.mark.parametrize("N", [3, 5, 12])
def test_final_state_reaches_into_zi(N: int):
    # With fewer samples than the delay, the final state still holds part of zi.
    delay = 5
    x = torch.randn(1, N, dtype=torch.float64)
    zi = torch.randn(1, delay, dtype=torch.float64)
    a = torch.tensor(0.4, dtype=torch.float64)
    y, zf = comb_filter(a, delay, x, zi=zi)

    history = list(zi[0].flip(0))  # oldest first: y[-D], ..., y[-1]
    for n in range(N):
        history.append(x[0, n] - a * history[-delay])
    assert torch.allclose(y[0], torch.stack(history[delay:]))
    assert torch.allclose(zf[0], torch.stack(history[-delay:]).flip(0))
