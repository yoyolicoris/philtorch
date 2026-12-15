import pytest
import torch

from philtorch import lpv, lti

F64 = torch.float64
FILTERS = [pytest.param(lti.waveguide, id="lti"), pytest.param(lpv.waveguide, id="lpv")]
TIGHT = dict(rtol=1e-12, atol=1e-12)


def _index(*junctions: int) -> torch.Tensor:
    return torch.tensor(junctions, dtype=torch.long)


def _indices(S: int) -> dict[str, torch.Tensor]:
    """4 inputs and 8 outputs, at junctions of both parities."""
    return dict(
        right_in_idx=_index(0, 3),
        left_in_idx=_index(2, S),
        out_idx=_index(S, 1, 2, 0),
        right_out_idx=_index(1, S),
        left_out_idx=_index(0, 3),
    )


def _uniform(*shape: int, low: float, high: float) -> torch.Tensor:
    return low + (high - low) * torch.rand(*shape, dtype=F64)


def _reflection(*shape: int) -> torch.Tensor:
    return _uniform(*shape, low=-0.9, high=0.9)


def _gain(*shape: int) -> torch.Tensor:
    return _uniform(*shape, low=0.9, high=1.0)


def _steps(waveguide, T: int) -> tuple[int, ...]:
    """The time dimension of a filter's coefficients: lpv has one, lti none."""
    return (T,) if waveguide is lpv.waveguide else ()


def _reference(
    k,
    x,
    gain=None,
    zi=None,
    normalised=False,
    right_in_idx=None,
    left_in_idx=None,
    out_idx=None,
    right_out_idx=None,
    left_out_idx=None,
):
    """Both wave classes of the chain, every junction scattering on every half step.

    k is (B, T, S + 1), gain (B, T, S), x (B, T, P) and zi (B, S). The wave R[:, j]
    arrives at junction j from the left and L[:, j + 1] from the right; a section
    delays a wave by one half step. Even junctions act at the first half step of a
    sample, odd ones at the second, with the coefficients of the sample. The state
    is the waves that arrive at the even junctions at the start of a sample: entry
    q - 1 is R_q for even q and L_q for odd q, q = 1, ..., S.
    """
    B, T, S1 = k.shape
    S = S1 - 1
    if gain is None:
        gain = k.new_ones(B, T, S)
    inputs = [(j, "R") for j in (right_in_idx if right_in_idx is not None else [])]
    inputs += [(j, "L") for j in (left_in_idx if left_in_idx is not None else [])]
    outputs = [(j, "sum") for j in (out_idx if out_idx is not None else [])]
    outputs += [(j, "R") for j in (right_out_idx if right_out_idx is not None else [])]
    outputs += [(j, "L") for j in (left_out_idx if left_out_idx is not None else [])]
    R, L = k.new_zeros(2, B, S + 2)
    q = torch.arange(1, S + 1)
    even = q % 2 == 0
    if zi is not None:
        R[:, q[even]] = zi[:, q[even] - 1]
        L[:, q[~even]] = zi[:, q[~even] - 1]
    y = k.new_zeros(B, T, len(outputs))
    for n in range(2 * T):
        t = n // 2
        R_next, L_next = torch.zeros_like(R), torch.zeros_like(L)
        for j in range(S + 1):
            kj = k[:, t, j]
            rr, ll = ((1 - kj**2).sqrt(),) * 2 if normalised else (1 + kj, 1 - kj)
            R_out = rr * R[:, j] - kj * L[:, j + 1]
            L_out = kj * R[:, j] + ll * L[:, j + 1]
            if j % 2 == n % 2:
                for p, (junction, wave) in enumerate(inputs):
                    if junction == j and wave == "R":
                        R_out = R_out + x[:, t, p]
                    if junction == j and wave == "L":
                        L_out = L_out + x[:, t, p]
                for q, (junction, wave) in enumerate(outputs):
                    if junction == j:
                        y[:, t, q] = {
                            "sum": (1 + kj) * R[:, j] + ll * L[:, j + 1],
                            "R": R[:, j],
                            "L": L[:, j + 1],
                        }[wave]
            if j < S:
                R_next[:, j + 1] = gain[:, t, j] * R_out
            if j > 0:
                L_next[:, j] = gain[:, t, j - 1] * L_out
        R, L = R_next, L_next
    return y, torch.where(even, R[:, 1 : S + 1], L[:, 1 : S + 1])


@pytest.mark.parametrize("normalised", [False, True], ids=["kelly-lochbaum", "normalised"])
@pytest.mark.parametrize("S", [5, 6])
@pytest.mark.parametrize("waveguide", FILTERS)
def test_waveguide_matches_the_half_step_chain(waveguide, S, normalised):
    torch.manual_seed(0)
    B, T = 2, 40
    k, gain = _reflection(B, *_steps(waveguide, T), S + 1), _gain(B, *_steps(waveguide, T), S)
    x, zi = torch.randn(B, T, 4, dtype=F64), torch.randn(B, S, dtype=F64)
    indices = _indices(S)
    y, zf = waveguide(k, x, gain=gain, zi=zi, normalised=normalised, **indices)

    def over_time(t):
        return t if waveguide is lpv.waveguide else t[:, None].expand(-1, T, -1)

    y_ref, zf_ref = _reference(
        over_time(k),
        x,
        over_time(gain),
        zi,
        normalised,
        **{n: i.tolist() for n, i in indices.items()},
    )
    assert y.shape == (B, T, 8)
    torch.testing.assert_close(y, y_ref, **TIGHT)
    torch.testing.assert_close(zf, zf_ref, **TIGHT)


@pytest.mark.parametrize("waveguide", FILTERS)
def test_unrolled_recursion_matches_the_default(waveguide):
    torch.manual_seed(0)
    B, T, S = 2, 40, 5
    k, gain = _reflection(B, *_steps(waveguide, T), S + 1), _gain(B, *_steps(waveguide, T), S)
    x, zi = torch.randn(B, T, 4, dtype=F64), torch.randn(B, S, dtype=F64)
    indices = _indices(S)
    y, zf = waveguide(k, x, gain=gain, zi=zi, **indices)
    y4, zf4 = waveguide(k, x, gain=gain, zi=zi, unroll_factor=4, **indices)
    torch.testing.assert_close(y4, y, **TIGHT)
    torch.testing.assert_close(zf4, zf, **TIGHT)


def test_lti_waveguide_matches_lpv_waveguide_with_coefficients_repeated_over_time():
    torch.manual_seed(0)
    B, T, S = 3, 30, 5
    k, gain = _reflection(B, S + 1), _gain(B, S)
    x, zi = torch.randn(B, T, 4, dtype=F64), torch.randn(B, S, dtype=F64)
    indices = _indices(S)
    y, zf = lti.waveguide(k, x, gain=gain, zi=zi, normalised=True, **indices)

    def repeat(t):
        return t[:, None].expand(-1, T, -1)

    y_lpv, zf_lpv = lpv.waveguide(
        repeat(k), x, gain=repeat(gain), zi=zi, normalised=True, **indices
    )
    torch.testing.assert_close(y, y_lpv, **TIGHT)
    torch.testing.assert_close(zf, zf_lpv, **TIGHT)


@pytest.mark.parametrize("batched", ["k", "gain", "zi"])
@pytest.mark.parametrize("waveguide", FILTERS)
def test_each_argument_batched_on_its_own_matches_runs_per_signal(waveguide, batched):
    # B = T = Q, so that a shared tensor read as batched, or a shared state-space
    # matrix read as one per signal, gives a wrong result or an error
    torch.manual_seed(0)
    B = T = Q = 3
    S = 5
    indices = dict(right_in_idx=_index(0, 2), left_in_idx=_index(3, 5), out_idx=_index(1, 4, 5))
    args = dict(
        k=_reflection(B, *_steps(waveguide, T), S + 1),
        gain=_gain(B, *_steps(waveguide, T), S),
        zi=torch.randn(B, S, dtype=F64),
    )
    args = {name: t if name == batched else t[0] for name, t in args.items()}
    x = torch.randn(B, T, 4, dtype=F64)
    k, gain, zi = args["k"], args["gain"], args["zi"]
    y, zf = waveguide(k, x, gain=gain, zi=zi, **indices)
    assert y.shape == (B, T, Q) and zf.shape == (B, S)
    for b in range(B):
        k_b, gain_b, zi_b = (t[b] if name == batched else t for name, t in args.items())
        y_b, zf_b = waveguide(k_b, x[b], gain=gain_b, zi=zi_b, **indices)
        torch.testing.assert_close(y[b], y_b, **TIGHT)
        torch.testing.assert_close(zf[b], zf_b, **TIGHT)


def test_lpv_waveguide_matches_a_junction_loop_in_volume_velocity_waves():
    # A tract of S sections of areas a_0, ..., a_{S-1} between a glottis and lips, in the
    # volume-velocity form: a junction of reflection r, w = r (R + L), R <- R - w, L <- L + w.
    # Its left-going waves are the negatives of the chain's, so the chain has k = -r inside.
    torch.manual_seed(0)
    T, S = 200, 8
    glottis, lips = 0.75, -0.85
    t = torch.arange(T, dtype=F64)[:, None]
    area = 1.5 + 0.5 * torch.sin(0.05 * t + torch.arange(S, dtype=F64))
    r = (area[:, :-1] - area[:, 1:]) / (area[:, :-1] + area[:, 1:])
    x = torch.randn(T, dtype=F64)

    R, L = torch.zeros(2, S, dtype=F64)  # the waves in each section
    y_ref = torch.zeros(T, dtype=F64)
    for n in range(2 * T):
        R_next, L_next = torch.zeros(S, dtype=F64), torch.zeros(S, dtype=F64)
        w = r[n // 2] * (R[:-1] + L[1:])
        R_next[1:], L_next[:-1] = R[:-1] - w, L[1:] + w
        R_next[0] = glottis * L[0] + (x[n // 2] if n % 2 == 0 else 0.0)
        L_next[-1] = lips * R[-1]
        if n % 2 == S % 2:
            y_ref[n // 2] = R[-1]  # the wave the lips receive
        R, L = R_next, L_next

    ends = torch.tensor([glottis, -lips], dtype=F64).expand(T, 2)
    k = torch.cat([ends[:, :1], -r, ends[:, 1:]], 1)
    y = lpv.waveguide(k, x[:, None], right_in_idx=_index(0), right_out_idx=_index(S))
    torch.testing.assert_close(y[:, 0], y_ref, rtol=1e-10, atol=1e-10 * float(y_ref.abs().max()))


@pytest.mark.parametrize("waveguide", FILTERS)
def test_no_steps_returns_the_initial_state(waveguide):
    torch.manual_seed(0)
    B, S = 2, 5
    k = _reflection(B, *_steps(waveguide, 0), S + 1)
    zi = torch.randn(B, S, dtype=F64)
    y, zf = waveguide(k, torch.empty(B, 0, 4, dtype=F64), zi=zi, **_indices(S))
    assert y.shape == (B, 0, 8)
    torch.testing.assert_close(zf, zi, rtol=0, atol=0)


@pytest.mark.parametrize("waveguide", FILTERS)
def test_no_input_index_runs_from_the_initial_state(waveguide):
    torch.manual_seed(0)
    B, T, S = 2, 12, 5
    k = _reflection(B, *_steps(waveguide, T), S + 1)
    zi = torch.randn(B, S, dtype=F64)
    y, zf = waveguide(k, torch.empty(B, T, 0, dtype=F64), zi=zi, out_idx=_index(1, 4))
    y_ref, zf_ref = waveguide(
        k, torch.zeros(B, T, 1, dtype=F64), right_in_idx=_index(0), zi=zi, out_idx=_index(1, 4)
    )
    torch.testing.assert_close(y, y_ref, **TIGHT)
    torch.testing.assert_close(zf, zf_ref, **TIGHT)


def test_without_an_output_index_every_junction_is_output():
    torch.manual_seed(0)
    B, T, S = 2, 12, 5
    k, x = _reflection(B, T, S + 1), torch.randn(B, T, 1, dtype=F64)
    y = lpv.waveguide(k, x, right_in_idx=_index(0))
    assert y.shape == (B, T, S + 1)
    torch.testing.assert_close(
        y, lpv.waveguide(k, x, right_in_idx=_index(0), out_idx=torch.arange(S + 1)), **TIGHT
    )


def test_a_junction_listed_twice_sums_its_inputs_and_repeats_its_output():
    torch.manual_seed(0)
    B, T, S = 2, 12, 5
    k, x = _reflection(B, T, S + 1), torch.randn(B, T, 2, dtype=F64)
    y = lpv.waveguide(k, x, right_in_idx=_index(2, 2), out_idx=_index(3, 3))
    y_once = lpv.waveguide(k, x.sum(-1, keepdim=True), right_in_idx=_index(2), out_idx=_index(3))
    torch.testing.assert_close(y[..., :1], y_once, **TIGHT)
    torch.testing.assert_close(y[..., 1:], y_once, **TIGHT)


def test_wg2ss_in_half_precision_is_the_single_precision_model_rounded_once():
    torch.manual_seed(0)
    B, S = 2, 5
    k, gain = _reflection(B, S + 1).half(), _gain(B, S).half()
    half = lti.wg2ss(k, gain=gain, normalised=True, **_indices(S))
    single = lti.wg2ss(k.float(), gain=gain.float(), normalised=True, **_indices(S))
    for h, s in zip(half, single):
        assert h.dtype == torch.float16
        torch.testing.assert_close(h, s.half(), rtol=0, atol=0)
