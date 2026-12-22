import pytest
import torch
import torch.nn.functional as F

from philtorch import lpv, lti

F64 = torch.float64
FILTERS = [pytest.param(lti.waveguide, id="lti"), pytest.param(lpv.waveguide, id="lpv")]
TIGHT = dict(rtol=1e-12, atol=1e-12)


def _index(*junctions: int) -> torch.Tensor:
    return torch.tensor(junctions, dtype=torch.long)


def _indices(S: int) -> dict[str, torch.Tensor]:
    """5 inputs and 9 outputs, at junctions of both parities, with a junction
    listed twice among the inputs and among the outputs."""
    return dict(
        right_in_idx=_index(0, 3, 3),
        left_in_idx=_index(2, S),
        out_idx=_index(S, 1, 2, 0, 2),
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

    k is (B, T, S + 1), gain (B, T, S), x (B, T, F) and zi (B, S). The wave R[:, j]
    arrives at junction j from the left and L[:, j + 1] from the right; a section
    delays a wave by one half step. Even junctions take their inputs and outputs at
    the first half step of a sample, odd ones at the second, with the coefficients of
    the sample. The state is the waves that arrive at the even junctions at the start
    of a sample: entry i - 1 is R_i for even i and L_i for odd i, i = 1, ..., S.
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
    i = torch.arange(1, S + 1)
    even = i % 2 == 0
    if zi is not None:
        R[:, i[even]] = zi[:, i[even] - 1]
        L[:, i[~even]] = zi[:, i[~even] - 1]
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
                # junction 0's wave variable is read from section 1, R'_0 + L_1
                total = (1 - kj) * L[:, 1] if j == 0 else (1 + kj) * R[:, j] + ll * L[:, j + 1]
                for q, (junction, wave) in enumerate(outputs):
                    if junction == j:
                        y[:, t, q] = {
                            "sum": total,
                            "R": R[:, j],
                            "L": L[:, j + 1],
                        }[wave]
            if j < S:
                R_next[:, j + 1] = gain[:, t, j] * R_out
            if j > 0:
                L_next[:, j] = gain[:, t, j - 1] * L_out
        R, L = R_next, L_next
    return y, torch.where(even, R[:, 1 : S + 1], L[:, 1 : S + 1])


@pytest.mark.parametrize("S", [5, 6])
@pytest.mark.parametrize(
    ("waveguide", "normalised"),
    # the junction form is wg2ss's, which both filters share
    [
        pytest.param(lti.waveguide, False, id="lti-kelly-lochbaum"),
        pytest.param(lpv.waveguide, True, id="lpv-normalised"),
    ],
)
def test_waveguide_matches_the_half_step_chain(waveguide, S, normalised):
    torch.manual_seed(0)
    B, T = 2, 40
    k, gain = _reflection(B, *_steps(waveguide, T), S + 1), _gain(B, *_steps(waveguide, T), S)
    x, zi = torch.randn(B, T, 5, dtype=F64), torch.randn(B, S, dtype=F64)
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
    assert y.shape == (B, T, 9)
    torch.testing.assert_close(y, y_ref, **TIGHT)
    torch.testing.assert_close(zf, zf_ref, **TIGHT)


@pytest.mark.parametrize("batched", ["k", "gain", "zi"])
@pytest.mark.parametrize("waveguide", FILTERS)
def test_each_argument_batched_on_its_own_matches_runs_per_signal(waveguide, batched):
    # B = T = P, so that a shared tensor read as batched, or a shared state-space
    # matrix read as one per signal, gives a wrong result or an error
    torch.manual_seed(0)
    B = T = P = 3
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
    assert y.shape == (B, T, P) and zf.shape == (B, S)
    for b in range(B):
        k_b, gain_b, zi_b = (t[b] if name == batched else t for name, t in args.items())
        y_b, zf_b = waveguide(k_b, x[b], gain=gain_b, zi=zi_b, **indices)
        torch.testing.assert_close(y[b], y_b, **TIGHT)
        torch.testing.assert_close(zf[b], zf_b, **TIGHT)


@pytest.mark.parametrize(
    ("waveguide", "B", "N", "out_idx", "with_zi"),
    [
        pytest.param(lti.waveguide, 2, 0, None, True, id="no-steps"),
        pytest.param(lpv.waveguide, 0, 6, None, True, id="no-signals"),
        pytest.param(lti.waveguide, 2, 6, _index(), False, id="no-outputs"),
    ],
)
def test_empty_input_gives_an_empty_output(waveguide, B, N, out_idx, with_zi):
    torch.manual_seed(0)
    S = 5
    k = _reflection(*_steps(waveguide, N), S + 1)
    zi = torch.randn(S, dtype=F64) if with_zi else None
    x = torch.empty(B, N, 1, dtype=F64)
    out = waveguide(k, x, out_idx=out_idx, zi=zi)
    y = out[0] if with_zi else out
    assert y.shape == (B, N, S + 1 if out_idx is None else 0)
    if with_zi:  # the initial state, one per signal
        torch.testing.assert_close(out[1], zi.expand(B, S), rtol=0, atol=0)


@pytest.mark.parametrize("waveguide", FILTERS)
def test_without_indices_runs_from_the_initial_state_and_outputs_every_junction(waveguide):
    torch.manual_seed(0)
    B, T, S = 2, 12, 5
    k = _reflection(B, *_steps(waveguide, T), S + 1)
    zi = torch.randn(B, S, dtype=F64)
    x = torch.empty(B, T, 0, dtype=F64)
    # no output index either: every junction's wave variable is output
    y, zf = waveguide(k, x, right_in_idx=None, out_idx=None, zi=zi)
    k_t = k if k.dim() == 3 else k[:, None].expand(-1, T, -1)
    y_ref, zf_ref = _reference(k_t, x, zi=zi, out_idx=list(range(S + 1)))
    torch.testing.assert_close(y, y_ref, **TIGHT)
    torch.testing.assert_close(zf, zf_ref, **TIGHT)


def test_wg2ss_of_an_empty_batch_with_no_input_or_output():
    # unsigned indices, which wg2ss casts before checking their range
    no_index = torch.tensor([], dtype=torch.uint16)
    A, B, C, D = lti.wg2ss(_reflection(0, 6), right_in_idx=no_index, out_idx=no_index)
    assert (A.shape, B.shape, C.shape, D) == ((0, 5, 5), (0, 5, 0), (0, 0, 5), None)


def test_wg2ss_in_half_precision_is_the_single_precision_model_rounded_once():
    torch.manual_seed(0)
    B, S = 2, 5
    k, gain = _reflection(B, S + 1).half(), _gain(B, S).half()
    half = lti.wg2ss(k, gain=gain, normalised=True, **_indices(S))
    single = lti.wg2ss(k.float(), gain=gain.float(), normalised=True, **_indices(S))
    for h, s in zip(half, single):
        assert h.dtype == torch.float16
        torch.testing.assert_close(h, s.half(), rtol=0, atol=0)


@pytest.mark.parametrize("waveguide", FILTERS)
def test_default_is_an_input_at_junction_0_and_output_at_junction_S(waveguide):
    torch.manual_seed(0)
    B, T, S = 2, 12, 5
    k = _reflection(B, *_steps(waveguide, T), S + 1)
    x = torch.randn(B, T, 1, dtype=F64)
    k_t = k if k.dim() == 3 else k[:, None].expand(-1, T, -1)
    y_ref, _ = _reference(k_t, x, right_in_idx=[0], out_idx=[S])
    torch.testing.assert_close(waveguide(k, x), y_ref, **TIGHT)


@pytest.mark.parametrize("normalised", [False, True])
@pytest.mark.parametrize("S", [4, 5])
def test_waveguide_with_total_reflection_at_junction_S_is_the_all_pole_lattice(S, normalised):
    torch.manual_seed(0)
    B, T = 2, 40
    k, x = _reflection(B, S + 1), torch.randn(B, T, dtype=F64)
    k[:, S] = 1
    y = lti.waveguide(k, x[..., None], out_idx=None, right_out_idx=-1, normalised=normalised)

    inner = k[:, 1:S]
    gain = ((1 - inner**2).sqrt() if normalised else 1 + inner).prod(1, keepdim=True)
    delayed = F.pad(x, (S // 2, 0))[:, :T]
    y_ref = lti.latcfilt(k[:, :S].flip(1), gain, delayed)
    torch.testing.assert_close(y[..., 0], y_ref, **TIGHT)
