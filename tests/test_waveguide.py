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


def _over_time(waveguide, t: torch.Tensor, steps: int) -> torch.Tensor:
    """k or gain as _reference takes them: lti's repeated over the steps."""
    return t if waveguide is lpv.waveguide else t[:, None].expand(-1, steps, -1)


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
    half_rate=False,
):
    """Both waves of every section of the chain, one native step at a time.

    k is (B, T, S + 1), gain (B, steps, S), one row per step, x (B, T, F) and zi
    (B, 2S). The wave R[:, j] arrives at junction j from the left and L[:, j + 1]
    from the right; a section delays a wave by one step. Every junction takes its
    inputs and outputs on every step, steps = T, and the state is the right-going
    waves of the sections, then the left-going ones.

    With half_rate, steps = 2T and zi is (B, S). Even junctions take their inputs and
    outputs at the first step of a sample, odd ones at the second, with the
    coefficients of the sample. The state is the waves that arrive at the even
    junctions at the start of a sample: entry i - 1 is R_i for even i and L_i for odd
    i, i = 1, ..., S.
    """
    B, T, S1 = k.shape
    S = S1 - 1
    steps = 2 * T if half_rate else T
    if gain is None:
        gain = k.new_ones(B, steps, S)
    inputs = [(j, "R") for j in (right_in_idx if right_in_idx is not None else [])]
    inputs += [(j, "L") for j in (left_in_idx if left_in_idx is not None else [])]
    outputs = [(j, "sum") for j in (out_idx if out_idx is not None else [])]
    outputs += [(j, "R") for j in (right_out_idx if right_out_idx is not None else [])]
    outputs += [(j, "L") for j in (left_out_idx if left_out_idx is not None else [])]
    R, L = k.new_zeros(2, B, S + 2)
    i = torch.arange(1, S + 1)
    even = i % 2 == 0
    if zi is not None and half_rate:
        R[:, i[even]], L[:, i[~even]] = zi[:, i[even] - 1], zi[:, i[~even] - 1]
    elif zi is not None:
        R[:, i], L[:, i] = zi[:, :S], zi[:, S:]
    y = k.new_zeros(B, T, len(outputs))
    for n in range(steps):
        t = n // 2 if half_rate else n
        R_next, L_next = torch.zeros_like(R), torch.zeros_like(L)
        for j in range(S + 1):
            kj = k[:, t, j]
            rr, ll = ((1 - kj**2).sqrt(),) * 2 if normalised else (1 + kj, 1 - kj)
            R_out = rr * R[:, j] - kj * L[:, j + 1]
            L_out = kj * R[:, j] + ll * L[:, j + 1]
            if not half_rate or j % 2 == n % 2:
                for p, (junction, wave) in enumerate(inputs):
                    if junction == j and wave == "R":
                        R_out = R_out + x[:, t, p]
                    if junction == j and wave == "L":
                        L_out = L_out + x[:, t, p]
                # junction 0's wave variable is read with 1 - k_0 in both forms
                total = (1 - kj) * L[:, 1] if j == 0 else (1 + kj) * R[:, j] + ll * L[:, j + 1]
                for q, (junction, wave) in enumerate(outputs):
                    if junction == j:
                        y[:, t, q] = {
                            "sum": total,
                            "R": R[:, j],
                            "L": L[:, j + 1],
                        }[wave]
            if j < S:
                R_next[:, j + 1] = gain[:, n, j] * R_out
            if j > 0:
                L_next[:, j] = gain[:, n, j - 1] * L_out
        R, L = R_next, L_next
    if not half_rate:
        return y, torch.cat([R[:, i], L[:, i]], 1)
    return y, torch.where(even, R[:, 1 : S + 1], L[:, 1 : S + 1])


# the parity of the number of steps matters at the native rate only
@pytest.mark.parametrize(("T", "half_rate"), [(1, False), (40, False), (41, False), (40, True)])
@pytest.mark.parametrize("S", [1, 5, 6])
@pytest.mark.parametrize(
    ("waveguide", "normalised"),
    # the junction form is that of the matrices, which both filters share
    [
        pytest.param(lti.waveguide, False, id="lti-kelly-lochbaum"),
        pytest.param(lpv.waveguide, True, id="lpv-normalised"),
    ],
)
def test_waveguide_matches_the_chain(waveguide, normalised, S, T, half_rate):
    torch.manual_seed(0)
    B = 2
    gain_steps = 2 * T if half_rate else T
    indices = _every_junction(S) if S == 1 else _indices(S)
    F = indices["right_in_idx"].numel() + indices["left_in_idx"].numel()
    P = sum(indices[f"{n}out_idx"].numel() for n in ("", "right_", "left_"))
    k = _reflection(B, *_steps(waveguide, T), S + 1)
    gain = _gain(B, *_steps(waveguide, gain_steps), S)
    x = torch.randn(B, T, F, dtype=F64)
    zi = torch.randn(B, S if half_rate else 2 * S, dtype=F64)
    y, zf = waveguide(k, x, gain=gain, zi=zi, normalised=normalised, half_rate=half_rate, **indices)

    y_ref, zf_ref = _reference(
        _over_time(waveguide, k, T),
        x,
        _over_time(waveguide, gain, gain_steps),
        zi,
        normalised,
        **{n: i.tolist() for n, i in indices.items()},
        half_rate=half_rate,
    )
    assert y.shape == (B, T, P)
    torch.testing.assert_close(y, y_ref, **TIGHT)
    torch.testing.assert_close(zf, zf_ref, **TIGHT)


@pytest.mark.parametrize(("T", "half_rate"), [(3, False), (6, False), (3, True)])
@pytest.mark.parametrize("batched", ["k", "gain", "zi"])
@pytest.mark.parametrize("waveguide", FILTERS)
def test_each_argument_batched_on_its_own_matches_runs_per_signal(waveguide, batched, T, half_rate):
    # B = P = 3, and T = 3 or half of T = 3, so that a shared tensor read as batched,
    # or a shared state-space matrix read as one per signal, gives a wrong result or
    # an error
    torch.manual_seed(0)
    B = P = 3
    S = 5
    M = S if half_rate else 2 * S
    indices = dict(right_in_idx=_index(0, 2), left_in_idx=_index(3, 5), out_idx=_index(1, 4, 5))
    args = dict(
        k=_reflection(B, *_steps(waveguide, T), S + 1),
        gain=_gain(B, *_steps(waveguide, 2 * T if half_rate else T), S),
        zi=torch.randn(B, M, dtype=F64),
    )
    args = {name: t if name == batched else t[0] for name, t in args.items()}
    x = torch.randn(B, T, 4, dtype=F64)
    k, gain, zi = args["k"], args["gain"], args["zi"]
    y, zf = waveguide(k, x, gain=gain, zi=zi, half_rate=half_rate, **indices)
    assert y.shape == (B, T, P) and zf.shape == (B, M)
    for b in range(B):
        k_b, gain_b, zi_b = (t[b] if name == batched else t for name, t in args.items())
        y_b, zf_b = waveguide(k_b, x[b], gain=gain_b, zi=zi_b, half_rate=half_rate, **indices)
        torch.testing.assert_close(y[b], y_b, **TIGHT)
        torch.testing.assert_close(zf[b], zf_b, **TIGHT)

    # a batch of one with an unbatched x: the result is batched
    args[batched] = args[batched][:1]
    k, gain, zi = args["k"], args["gain"], args["zi"]
    y, zf = waveguide(k, x[0], gain=gain, zi=zi, half_rate=half_rate, **indices)
    assert y.shape == (1, T, P) and zf.shape == (1, M)


@pytest.mark.parametrize("half_rate", [False, True])
@pytest.mark.parametrize(
    ("waveguide", "B", "N", "out_idx", "with_zi"),
    [
        pytest.param(lti.waveguide, 2, 0, None, True, id="no-steps"),
        pytest.param(lpv.waveguide, 0, 6, None, True, id="no-signals"),
        pytest.param(lti.waveguide, 2, 6, _index(), False, id="no-outputs"),
    ],
)
def test_empty_input_gives_an_empty_output(waveguide, B, N, out_idx, with_zi, half_rate):
    torch.manual_seed(0)
    S = 5
    M = S if half_rate else 2 * S
    k = _reflection(*_steps(waveguide, N), S + 1)
    zi = torch.randn(M, dtype=F64) if with_zi else None
    x = torch.empty(B, N, 1, dtype=F64)
    out = waveguide(k, x, out_idx=out_idx, zi=zi, half_rate=half_rate)
    y = out[0] if with_zi else out
    assert y.shape == (B, N, S + 1 if out_idx is None else 0)
    if with_zi:  # the initial state, one per signal
        torch.testing.assert_close(out[1], zi.expand(B, M), rtol=0, atol=0)


@pytest.mark.parametrize("half_rate", [False, True])
@pytest.mark.parametrize("waveguide", FILTERS)
def test_without_indices_runs_from_the_initial_state_and_outputs_every_junction(
    waveguide, half_rate
):
    torch.manual_seed(0)
    B, T, S = 2, 12, 5
    k = _reflection(B, *_steps(waveguide, T), S + 1)
    zi = torch.randn(B, S if half_rate else 2 * S, dtype=F64)
    x = torch.empty(B, T, 0, dtype=F64)
    # no output index either: every junction's wave variable is output
    y, zf = waveguide(k, x, right_in_idx=None, out_idx=None, zi=zi, half_rate=half_rate)
    y_ref, zf_ref = _reference(
        _over_time(waveguide, k, T),
        x,
        zi=zi,
        out_idx=list(range(S + 1)),
        half_rate=half_rate,
    )
    torch.testing.assert_close(y, y_ref, **TIGHT)
    torch.testing.assert_close(zf, zf_ref, **TIGHT)


def _every_junction(S: int) -> dict[str, torch.Tensor]:
    """An input and an output of every kind at every junction that has it."""
    return dict(
        right_in_idx=_index(*range(S)),
        left_in_idx=_index(*range(1, S + 1)),
        out_idx=_index(*range(S + 1)),
        right_out_idx=_index(*range(1, S + 1)),
        left_out_idx=_index(*range(S)),
    )


@pytest.mark.parametrize("half_rate", [False, True])
@pytest.mark.parametrize("normalised", [False, True])
@pytest.mark.parametrize("S", [1, 5])
def test_wg2ss_of_each_step_runs_the_chain(S, normalised, half_rate):
    torch.manual_seed(0)
    T, indices = 12, _every_junction(S)
    M, repeats = (S, 2) if half_rate else (2 * S, 1)
    k, gain = _reflection(T, S + 1), _gain(T, S)
    x, zi = torch.randn(1, T, 2 * S, dtype=F64), torch.randn(1, M, dtype=F64)
    A, B, C, D = lti.wg2ss(k, gain=gain, normalised=normalised, half_rate=half_rate, **indices)
    assert A.shape == (T, M, M) and (half_rate or D.count_nonzero() == 0)
    y, zf = lpv.state_space(A, x, B, C, D, zi=zi)
    y_ref, zf_ref = _reference(
        k[None],
        x,
        gain.repeat_interleave(repeats, 0)[None],
        zi,
        normalised,
        **{n: i.tolist() for n, i in indices.items()},
        half_rate=half_rate,
    )
    torch.testing.assert_close(y, y_ref, **TIGHT)
    torch.testing.assert_close(zf, zf_ref, **TIGHT)


@pytest.mark.parametrize("half_rate", [False, True])
def test_wg2ss_of_an_empty_batch_with_no_input_or_output(half_rate):
    # unsigned indices, which wg2ss casts before checking their range
    no_index = torch.tensor([], dtype=torch.uint16)
    k = _reflection(0, 6)
    A, B, C, D = lti.wg2ss(k, right_in_idx=no_index, out_idx=no_index, half_rate=half_rate)
    M = 5 if half_rate else 10
    assert (A.shape, B.shape, C.shape, D) == ((0, M, M), (0, M, 0), (0, 0, M), None)


@pytest.mark.parametrize("half_rate", [False, True])
def test_wg2ss_in_half_precision_is_the_single_precision_model_rounded_once(half_rate):
    torch.manual_seed(0)
    B, S = 2, 5
    k, gain = _reflection(B, S + 1).half(), _gain(B, S).half()
    options = dict(normalised=True, half_rate=half_rate, **_indices(S))
    half = lti.wg2ss(k, gain=gain, **options)
    single = lti.wg2ss(k.float(), gain=gain.float(), **options)
    for h, s in zip(half, single):
        assert h.dtype == torch.float16
        torch.testing.assert_close(h, s.half(), rtol=0, atol=0)


@pytest.mark.parametrize("waveguide", FILTERS)
def test_default_is_an_input_at_junction_0_and_output_at_junction_S(waveguide):
    torch.manual_seed(0)
    B, T, S = 2, 12, 5
    k = _reflection(B, *_steps(waveguide, T), S + 1)
    x = torch.randn(B, T, 1, dtype=F64)
    y_ref, _ = _reference(_over_time(waveguide, k, T), x, right_in_idx=[0], out_idx=[S])
    torch.testing.assert_close(waveguide(k, x), y_ref, **TIGHT)


@pytest.mark.parametrize(("S", "normalised"), [(4, False), (5, True)])
def test_waveguide_with_total_reflection_at_junction_S_is_the_all_pole_lattice(S, normalised):
    torch.manual_seed(0)
    B, T = 2, 40
    k, x = _reflection(B, S + 1), torch.randn(B, T, dtype=F64)
    k[:, S] = 1
    y = lti.waveguide(
        k, x[..., None], out_idx=None, right_out_idx=-1, normalised=normalised, half_rate=True
    )

    inner = k[:, 1:S]
    gain = ((1 - inner**2).sqrt() if normalised else 1 + inner).prod(1, keepdim=True)
    delayed = F.pad(x, (S // 2, 0))[:, :T]
    y_ref = lti.latcfilt(k[:, :S].flip(1), gain, delayed)
    torch.testing.assert_close(y[..., 0], y_ref, **TIGHT)


@pytest.mark.parametrize("S", [1, 4, 5])
@pytest.mark.parametrize("waveguide", FILTERS)
def test_half_rate_is_the_native_chain_at_alternate_steps(waveguide, S):
    torch.manual_seed(0)
    B, N, indices = 2, 20, _every_junction(S)
    inputs = torch.cat([indices["right_in_idx"], indices["left_in_idx"]])
    outputs = torch.cat([indices[f"{n}out_idx"] for n in ("", "right_", "left_")])
    steps = _steps(waveguide, 2 * N)
    k, gain = _reflection(B, *steps, S + 1), _gain(B, *steps, S)
    # every junction gets an input at every step, also those that half rate never takes
    x, zi = torch.randn(B, 2 * N, 2 * S, dtype=F64), torch.randn(B, 2 * S, dtype=F64)
    y, zf = waveguide(k, x, gain=gain, zi=zi, **indices)

    def taken(t, junctions):
        """The columns of t at steps 2n + (j mod 2) of their junctions j."""
        return torch.where(junctions % 2 == 0, t[:, 0::2], t[:, 1::2])

    j = torch.arange(S)
    state = torch.where(j % 2 == 0, S + j, j)  # f_j^- for an even j, f_j^+ for an odd one
    k_half = taken(k, torch.arange(S + 1)) if steps else k
    y_half, zf_half = waveguide(
        k_half, taken(x, inputs), gain=gain, half_rate=True, zi=zi[:, state], **indices
    )
    torch.testing.assert_close(y_half, taken(y, outputs), **TIGHT)
    torch.testing.assert_close(zf_half, zf[:, state], **TIGHT)


def test_native_transfer_function():
    torch.manual_seed(0)
    S = 5
    k, x = _reflection(S + 1), torch.randn(1, 60, dtype=F64)
    k[S] = 1
    y = lti.waveguide(k, x[..., None], out_idx=None, right_out_idx=-1)
    a = lti.rc2poly(k[:S].flip(0))
    a = torch.stack([torch.zeros_like(a), a], -1).flatten()  # A_S(z^2)
    b = F.pad((1 + k[1:S]).prod()[None], (S, 0))
    torch.testing.assert_close(y[..., 0], lti.lfilter(b, a, x), **TIGHT)


@pytest.mark.parametrize("waveguide", FILTERS)
def test_half_precision_signals_of_an_odd_length(waveguide):
    torch.manual_seed(0)
    B, T, S = 2, 5, 3
    k, x = _reflection(B, *_steps(waveguide, T), S + 1).half(), torch.randn(B, T, 1).half()
    zi = torch.randn(B, 2 * S).half()
    single = waveguide(k.float(), x.float(), zi=zi.float())
    for h, s in zip(waveguide(k, x, zi=zi), single):
        assert h.dtype == torch.float16
        torch.testing.assert_close(h.float(), s, rtol=0, atol=2e-2)
