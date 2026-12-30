import pytest
import torch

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


def _every_junction(S: int) -> dict[str, torch.Tensor]:
    """An input and an output of every kind at every junction that has it."""
    return dict(
        right_in_idx=_index(*range(S)),
        left_in_idx=_index(*range(1, S + 1)),
        out_idx=_index(*range(S + 1)),
        right_out_idx=_index(*range(1, S + 1)),
        left_out_idx=_index(*range(S)),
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
    right_in_idx=(),
    left_in_idx=(),
    out_idx=(),
    right_out_idx=(),
    left_out_idx=(),
    half_rate=False,
):
    """Both waves of every section of the chain, one native step at a time.

    k is (B, T, S + 1), gain (B, steps, S), one row per step, x (B, T, F) and zi
    (B, 2S). right[:, j] is f_j^+, which arrives at junction j, and left[:, j] is f_j^-,
    which arrives at junction j - 1; a section delays a wave by one step.

    Without half_rate, steps = T, and every junction takes its inputs and outputs on
    every step. The state is the waves that arrive at the even junctions, f_1^-, f_2^+,
    f_3^-, ..., then those that arrive at the odd ones, f_1^+, f_2^-, f_3^+, ...

    With half_rate, steps = 2T and zi is (B, S). Even junctions take their inputs and
    outputs at the first step of a sample, odd ones at the second, with the
    coefficients of the sample. The state is the first S entries of the one above, at
    the start of a sample.
    """
    B, T, S = k.size(0), k.size(1), k.size(2) - 1
    steps = 2 * T if half_rate else T
    if gain is None:
        gain = k.new_ones(B, steps, S)
    # every input and output of each junction, in columns 0 to S
    right_in, left_in, y, right_out, left_out = k.new_zeros(5, B, T, S + 1)
    for p, j in enumerate(right_in_idx):
        right_in[..., j] += x[..., p]
    for p, j in enumerate(left_in_idx, len(right_in_idx)):
        left_in[..., j] += x[..., p]
    right, left = k.new_zeros(2, B, S + 2)
    j = torch.arange(1, S + 1)
    even = j % 2 == 0
    if zi is not None:
        h_e, h_o = zi[:, :S], zi.new_zeros(B, S) if half_rate else zi[:, S:]
        right[:, j], left[:, j] = torch.where(even, h_e, h_o), torch.where(even, h_o, h_e)
    for n in range(steps):
        t = n // 2 if half_rate else n
        right_next, left_next = torch.zeros_like(right), torch.zeros_like(left)
        for i in range(S + 1):
            ki, fr, fl = k[:, t, i], right[:, i], left[:, i + 1]
            rr, ll = ((1 - ki**2).sqrt(),) * 2 if normalised else (1 + ki, 1 - ki)
            to_right, to_left = rr * fr - ki * fl, ki * fr + ll * fl
            if not half_rate or i % 2 == n % 2:
                to_right, to_left = to_right + right_in[:, t, i], to_left + left_in[:, t, i]
                # junction 0's wave variable is read with 1 - k_0 in both forms
                y[:, t, i] = (1 + ki) * fr + (1 - ki if i == 0 else ll) * fl
                right_out[:, t, i], left_out[:, t, i] = fr, fl
            if i < S:
                right_next[:, i + 1] = gain[:, n, i] * to_right
            if i > 0:
                left_next[:, i] = gain[:, n, i - 1] * to_left
        right, left = right_next, left_next
    outputs = ((y, out_idx), (right_out, right_out_idx), (left_out, left_out_idx))
    y = torch.cat([t[..., list(idx)] for t, idx in outputs], -1)
    h_e = torch.where(even, right[:, j], left[:, j])
    h_o = torch.where(even, left[:, j], right[:, j])
    return y, h_e if half_rate else torch.cat([h_e, h_o], 1)


# an odd number of steps runs the halves and then the last step at the native rate
@pytest.mark.parametrize(("T", "half_rate"), [(41, False), (40, True)])
@pytest.mark.parametrize(
    ("waveguide", "S"),
    # both filters share the matrices, whose bands are empty for S = 1
    [
        pytest.param(lti.waveguide, 1, id="lti-1"),
        pytest.param(lti.waveguide, 6, id="lti-6"),
        pytest.param(lpv.waveguide, 6, id="lpv-6"),
    ],
)
def test_normalised_waveguide_matches_the_chain(waveguide, S, T, half_rate):
    torch.manual_seed(0)
    B = 2
    gain_steps = 2 * T if half_rate else T
    indices = _every_junction(S) if S == 1 else _indices(S)
    F = indices["right_in_idx"].numel() + indices["left_in_idx"].numel()
    k = _reflection(B, *_steps(waveguide, T), S + 1)
    gain = _gain(B, *_steps(waveguide, gain_steps), S)
    x = torch.randn(B, T, F, dtype=F64)
    zi = torch.randn(B, S if half_rate else 2 * S, dtype=F64)
    y, zf = waveguide(k, x, gain=gain, zi=zi, normalised=True, half_rate=half_rate, **indices)

    y_ref, zf_ref = _reference(
        _over_time(waveguide, k, T),
        x,
        _over_time(waveguide, gain, gain_steps),
        zi,
        True,
        **indices,
        half_rate=half_rate,
    )
    torch.testing.assert_close(y, y_ref, **TIGHT)
    torch.testing.assert_close(zf, zf_ref, **TIGHT)


@pytest.mark.parametrize(
    ("batched", "T", "half_rate"),
    [("k", 7, False), ("gain", 7, False), ("zi", 7, False), ("gain", 3, True)],
)
@pytest.mark.parametrize("waveguide", FILTERS)
def test_each_argument_batched_on_its_own_matches_runs_per_signal(waveguide, batched, T, half_rate):
    # B = P = 3, the number of steps state_space runs too, so that a shared tensor read
    # as batched, or a shared state-space matrix read as one per signal, gives a wrong
    # result or an error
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

    # one argument with a batch of one, or x alone, makes the result batched
    first = {name: t[0] if name == batched else t for name, t in args.items()}
    for x_1, batch_of_one in ((x[0], {**first, batched: args[batched][:1]}), (x[:1], first)):
        y, zf = waveguide(x=x_1, half_rate=half_rate, **batch_of_one, **indices)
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


@pytest.mark.parametrize(
    ("waveguide", "half_rate"),
    [(lti.waveguide, False), (lpv.waveguide, False), (lpv.waveguide, True)],
    ids=["lti", "lpv", "lpv-half_rate"],
)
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


@pytest.mark.parametrize("half_rate", [False, True])
def test_wg2ss_of_each_step_runs_the_chain(half_rate):
    torch.manual_seed(0)
    T, S = 12, 5
    indices = _every_junction(S)
    M, repeats = (S, 2) if half_rate else (2 * S, 1)
    k, gain = _reflection(T, S + 1), _gain(T, S)
    x, zi = torch.randn(1, T, 2 * S, dtype=F64), torch.randn(1, M, dtype=F64)
    A, B, C, D = lti.wg2ss(k, gain=gain, half_rate=half_rate, **indices)
    y, zf = lpv.state_space(A, x, B, C, D, zi=zi)
    y_ref, zf_ref = _reference(
        k[None],
        x,
        gain.repeat_interleave(repeats, 0)[None],
        zi,
        **indices,
        half_rate=half_rate,
    )
    torch.testing.assert_close(y, y_ref, **TIGHT)
    torch.testing.assert_close(zf, zf_ref, **TIGHT)


@pytest.mark.parametrize(
    ("half_rate", "only_output"), [(False, "right_out_idx"), (True, "left_out_idx")]
)
def test_wg2ss_of_an_empty_batch_with_no_input_or_output(half_rate, only_output):
    # unsigned indices, which wg2ss casts before checking their range
    no_index = torch.tensor([], dtype=torch.uint16)
    indices = {"right_in_idx": no_index, "out_idx": None, only_output: no_index}
    M = 5 if half_rate else 10
    # an empty batch of k, or of gain alone
    for k, gain in ((_reflection(0, 6), None), (_reflection(6), _gain(0, 5))):
        A, B, C, D = lti.wg2ss(k, gain=gain, half_rate=half_rate, **indices)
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


def test_default_is_an_input_at_junction_0_and_output_at_junction_S():
    torch.manual_seed(0)
    B, T, S = 2, 12, 5
    k = _reflection(B, S + 1)
    x = torch.randn(B, T, 1, dtype=F64)
    y_ref, _ = _reference(k[:, None].expand(-1, T, -1), x, right_in_idx=[0], out_idx=[S])
    torch.testing.assert_close(lti.waveguide(k, x), y_ref, **TIGHT)


@pytest.mark.parametrize(("T", "half_rate"), [(1, False), (2, False), (1, True)])
def test_half_precision_waveguide_runs_the_model_of_wg2ss(T, half_rate):
    torch.manual_seed(0)
    S = 7
    M = S if half_rate else 2 * S
    k = _reflection(S + 1).half()
    # T steps without an input from each unit state give the columns of A. Two steps of the
    # chain are one of the half-rate model, for the first S entries of the state.
    A, *_ = lti.wg2ss(k, normalised=True, half_rate=half_rate or T == 2)
    x, zi = torch.zeros(M, T, 1).half(), torch.eye(M).half()
    _, zf = lti.waveguide(k, x, zi=zi, normalised=True, half_rate=half_rate)
    torch.testing.assert_close(zf.mT[: len(A), : len(A)], A, rtol=0, atol=0)


@pytest.mark.parametrize("n", [4, 5])
def test_an_invalid_coefficient_reaches_only_its_junction_at_its_step(n):
    torch.manual_seed(0)
    k = _reflection(8, 6)
    x = torch.randn(8, 1, dtype=F64)
    y_ref = lpv.waveguide(k, x, out_idx=None, normalised=True)
    # c_2[n] is NaN. At an even n, junction 2 scatters at the first of the two steps of its
    # half-rate model, and at an odd n at the second.
    k[n, 2] = 1.5
    y = lpv.waveguide(k, x, out_idx=None, normalised=True)
    assert y[n].isnan().nonzero().flatten().tolist() == [2]
    torch.testing.assert_close(y[:n], y_ref[:n], rtol=0, atol=0)
