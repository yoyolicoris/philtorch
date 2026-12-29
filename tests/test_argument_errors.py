"""Bad arguments to the public functions raise ValueErrors with clear messages,
and TypeErrors for an ``unroll_factor`` that is not an integer.

Each case makes one call with exactly one bad argument, every other argument
valid, so that the check under test is the one that fires.
"""

import pytest
import torch

from philtorch import lpv, lti
from philtorch.estimation import hmm_em_step, hmm_filter, kalman_em_step, kalman_filter
from philtorch.lpv.utils import diag_shift
from philtorch.mat import (
    companion,
    confluent_vandermonde,
    find_eigenvectors,
    matrices_cumdot,
    matrix_power_accumulate,
    vandermonde,
)
from philtorch.nl import newton_solve
from philtorch.poly import polydiv, polymul
from philtorch.utils import chain_functions

F64 = torch.float64
I64 = torch.int64


def _zeros(*shape):
    return torch.zeros(*shape, dtype=F64)


def _ones(*shape):
    return torch.ones(*shape, dtype=F64)


def _eye(n):
    return torch.eye(n, dtype=F64)


def _kalman_args(**overrides):
    """A valid model with 2 signals, 3 steps, 1 measurement and 2 states."""
    args = dict(
        y=_zeros(2, 3, 1),
        A=_eye(2),
        C=_ones(1, 2),
        Q=_eye(2),
        R=_eye(1),
        m0=_zeros(2),
        P0=_eye(2),
    )
    args.update(overrides)
    return args


_HMM_CASES = [
    # hmm_filter(log_emit, log_trans, log_init): one dtype, checked before CUDA
    pytest.param(
        lambda: hmm_filter(_zeros(1, 3, 2), _zeros(2, 2).float(), _zeros(2)),
        "log_trans, log_init and log_emit must share a dtype",
        id="dtype",
    ),
    pytest.param(
        lambda: hmm_em_step(
            *(torch.ones(*shape, dtype=I64) for shape in ((1, 3, 2), (2, 2), (2,)))
        ),
        "log_emit, log_trans and log_init must be floating point",
        id="em-integer",
    ),
]


_KALMAN_CASES = [
    pytest.param(
        lambda: kalman_filter(**_kalman_args(y=_zeros(2, 3))),
        "Measurements y must be 3D",
        id="y-not-3d",
    ),
    pytest.param(
        lambda: kalman_em_step(**_kalman_args(y=_zeros(2, 3))),
        r"Measurements y must be 3D \(batch, time, features\), with at least one signal",
        id="em-y-not-3d",
    ),
    pytest.param(
        lambda: kalman_filter(**_kalman_args(A=_zeros(2, 3))),
        "A must be square",
        id="A-not-square",
    ),
    pytest.param(
        lambda: kalman_filter(**_kalman_args(A=_zeros(2))),
        "A must be square",
        id="A-1d",
    ),
    pytest.param(
        lambda: kalman_filter(**_kalman_args(A=_eye(2).float())),
        "A, C, Q, R, m0, P0 and y must share a dtype and a device",
        id="dtype",
    ),
    pytest.param(
        lambda: kalman_filter(**{k: v.long() for k, v in _kalman_args().items()}),
        "A must be floating-point or complex, got torch.int64",
        id="integer",
    ),
]


_LPV_FILTERING_CASES = [
    # fir: b (B, T, M + 1) or (T, M + 1), x (B, T) or (T), zi (B, M) or (M). The shapes are
    # checked by utils._check_batching, which serves the filters, lti and lpv, so its
    # dimensions, batch sizes and steps have one case each, here.
    pytest.param(
        lambda: lpv.fir(_ones(4), _ones(1, 4)),
        "b must be 2D or 3D",
        id="fir-b-1d",
    ),
    pytest.param(
        lambda: lpv.fir(_ones(1, 5, 2), _ones(1, 4)),
        "b and x must have the same number of steps",
        id="fir-b-time-mismatch",
    ),
    pytest.param(
        lambda: lpv.fir(_ones(1, 4, 2), _ones(1, 4), zi=_zeros(1, 2)),
        "zi must have 1 states, got 2",
        id="fir-zi-order-mismatch",
    ),
    pytest.param(
        lambda: lpv.fir(_ones(1, 4, 2), _ones(3, 4)),
        "Batch size of b must match batch size of x",
        id="fir-b-batch-of-one",
    ),
    # One tap: no state, and the path that used to promote b's dtype.
    pytest.param(
        lambda: lpv.fir(_ones(1, 4, 1).float(), _ones(1, 4)),
        "b and x must share a dtype and a device",
        id="fir-b-dtype",
    ),
    pytest.param(
        lambda: lpv.fir(torch.ones(1, 4, 2, dtype=I64), torch.ones(1, 4, dtype=I64)),
        "b must be floating-point or complex, got torch.int64",
        id="fir-integer",
    ),
    pytest.param(
        lambda: lpv.fir(_ones(4, 0), _ones(4)),
        "b must have at least one coefficient",
        id="fir-b-empty",
    ),
    # allpole: a (B, T, M) or (T, M), x (B, T) or (T), zi (B, M) or (M).
    pytest.param(
        lambda: lpv.allpole(torch.zeros(1, 4, 1, dtype=I64), torch.ones(1, 4, dtype=I64)),
        "a must be floating-point or complex, got torch.int64",
        id="allpole-integer",
    ),
    pytest.param(
        lambda: lpv.allpole(_zeros(1, 4, 1), _ones(1, 4), zi=_zeros(1, 2)),
        "zi must have 1 states, got 2",
        id="allpole-zi-order-mismatch",
    ),
    pytest.param(
        lambda: lpv.allpole(_zeros(1, 4, 1), _ones(1, 4), zi=_zeros(1, 1).float()),
        "a, zi and x must share a dtype and a device",
        id="allpole-zi-dtype",
    ),
    # lfilter: zi's number of states, checked once for every backend, after the shapes
    pytest.param(
        lambda: lpv.lfilter(_ones(4, 2), _zeros(4, 1), _ones(4), zi=_zeros(2), backend="torchlpc"),
        "zi must have 1 states, got 2",
        id="lfilter-zi-states",
    ),
    pytest.param(
        lambda: lpv.lfilter(_ones(4, 2).float(), _zeros(4, 1), _ones(4)),
        "b, a and x must share a dtype and a device",
        id="lfilter-b-dtype",
    ),
    pytest.param(  # only the "ssm" backend with "tdf2" or a pure gain takes integers
        lambda: lpv.lfilter(
            torch.ones(1, 4, 1, dtype=I64),
            torch.zeros(1, 4, 1, dtype=I64),
            torch.ones(1, 4, dtype=I64),
            form="df2",
        ),
        "x must be floating-point or complex, got torch.int64",
        id="lfilter-integer",
    ),
    pytest.param(
        lambda: lpv.lfilter(  # integers, which only the backend and form could allow
            torch.ones(4, 2, dtype=I64),
            torch.zeros(4, 1, dtype=I64),
            torch.ones(4, dtype=I64),
            form="df2",
            backend="unknown",
        ),
        "Unknown backend",
        id="lpv-lfilter-backend",
    ),
    *(
        pytest.param(
            lambda backend=backend: lpv.lfilter(
                _ones(4, 2), _zeros(4, 1), _ones(4), form="unknown", backend=backend
            ),
            "Unknown filter form",
            id=f"lpv-lfilter-{backend}-form",
        )
        for backend in ("ssm", "torchlpc")
    ),
    # waveguide(k, x, right_in_idx, ..., gain, half_rate, zi): x, gain and zi of k's dtype and
    # device, k 2D or 3D, x 2D or 3D, zi 1D or 2D, one number of steps, but two per step of x
    # for gain with half_rate=True, a batched k of the batch size of x, k of at least 2
    # junctions, checked before gain with S sections and zi with 2S states, S with
    # half_rate=True, and one column of x per input index; lti.waveguide runs the same checks,
    # and the checks of k's dtype, of the indices and of state_space are made by the other
    # functions' cases
    pytest.param(
        lambda: lpv.waveguide(_zeros(6, 5), _ones(6, 1).float()),
        "k and x must share a dtype and a device",
        id="waveguide-x-dtype",
    ),
    pytest.param(
        lambda: lpv.waveguide(_zeros(6, 5), _ones(6, 1), gain=_ones(6, 4).float()),
        "k, x and gain must share a dtype and a device",
        id="waveguide-gain-dtype",
    ),
    pytest.param(
        lambda: lpv.waveguide(_zeros(6, 5), _ones(6, 1), zi=_zeros(4).float()),
        "k, x and zi must share a dtype and a device",
        id="waveguide-zi-dtype",
    ),
    pytest.param(
        lambda: lpv.waveguide(_zeros(6, 5), _ones(6)),
        "x must be 2D or 3D",
        id="waveguide-x-1d",
    ),
    pytest.param(
        lambda: lpv.waveguide(_zeros(6, 5), _ones(6, 1), zi=_zeros(1, 1, 4)),
        "zi must be 1D or 2D",
        id="waveguide-zi-3d",
    ),
    pytest.param(
        lambda: lpv.waveguide(_zeros(1, 2, 6, 5), _ones(6, 1)),
        "k must be 2D or 3D",
        id="waveguide-k-4d",
    ),
    pytest.param(
        lambda: lpv.waveguide(_zeros(1, 6, 5), _ones(3, 6, 1)),
        "Batch size of k must match batch size of x, got k: 1, x: 3",
        id="waveguide-k-batch",
    ),
    pytest.param(
        lambda: lpv.waveguide(_zeros(7, 5), _ones(6, 1)),
        "k and x must have the same number of steps, got k: 7, x: 6",
        id="waveguide-steps",
    ),
    pytest.param(
        lambda: lpv.waveguide(_zeros(6, 5), _ones(6, 2)),
        "x must have one column per input index, 1, got 2",
        id="waveguide-x-columns",
    ),
    pytest.param(
        lambda: lpv.waveguide(_zeros(6, 5), _ones(6, 1), zi=_zeros(3)),
        "zi must have 8 states, got 3",
        id="waveguide-zi-states",
    ),
    pytest.param(
        lambda: lpv.waveguide(_zeros(6, 5), _ones(6, 1), half_rate=True, zi=_zeros(8)),
        "zi must have 4 states, got 8",
        id="waveguide-half-rate-zi-states",
    ),
    pytest.param(
        lambda: lpv.waveguide(_zeros(6, 5), _ones(6, 1), gain=_ones(6, 4), half_rate=True),
        "gain must have two steps per step of x with half_rate=True, 12, got 6",
        id="waveguide-half-rate-gain-steps",
    ),
    pytest.param(
        lambda: lpv.waveguide(_zeros(6, 0), _ones(6, 0), zi=_zeros(3)),
        "k must have at least 2 junctions",
        id="waveguide-k-junctions",
    ),
    pytest.param(
        lambda: lpv.waveguide(_zeros(2, 6, 5), _ones(2, 6, 1), gain=_ones(2, 6, 3)),
        "gain must have 4 sections, got 3",
        id="waveguide-gain-sections",
    ),
]


_LPV_RECUR_CASES = [
    pytest.param(
        lambda: lpv.linear_recurrence(_zeros(4), _zeros(()), _ones(1, 1, 4), unroll_factor=2),
        "Input x must be 2D",
        id="x-not-2d",
    ),
    pytest.param(
        lambda: lpv.linear_recurrence(_zeros(1, 1, 4), _zeros(()), _ones(1, 4), unroll_factor=2),
        "State matrix a must be 1D or 2D",
        id="a-3d",
    ),
    pytest.param(
        lambda: lpv.linear_recurrence(_zeros(4), _zeros(1, 1), _ones(1, 4)),
        "Initial state init must be 1D or 0D",
        id="init-2d",
    ),
    pytest.param(
        lambda: lpv.linear_recurrence(_zeros(1, 4), _zeros(()), _ones(3, 4)),
        "Batch size of a must match batch size of x",
        id="a-batch-of-one",
    ),
    # a's shapes hold for unroll_factor=None too, which once broadcast a to x
    pytest.param(
        lambda: lpv.linear_recurrence(_zeros(()), _zeros(()), _ones(1, 4)),
        "State matrix a must be 1D or 2D",
        id="a-0d",
    ),
    pytest.param(
        lambda: lpv.linear_recurrence(_zeros(3), _zeros(()), _ones(1, 4)),
        "State matrix a must be 1D with the same length as x",
        id="a-1d-length",
    ),
    pytest.param(
        lambda: lpv.linear_recurrence(_zeros(1, 1), _zeros(()), _ones(1, 4)),
        "State matrix a must be 2D with the same length as x",
        id="a-2d-length",
    ),
    # The sequential loop used to promote a's dtype.
    pytest.param(
        lambda: lpv.linear_recurrence(_zeros(4).float(), _zeros(()), _ones(1, 4), unroll_factor=1),
        "a, init and x must share a dtype and a device",
        id="a-dtype",
    ),
]


# lpv.state_space with 3 signals of 4 steps. For a 3-D x, B=None needs F = M,
# so x is (3, 4, 2) and A is (4, 2, 2): the shape checks on D then run after
# the recursion.
_LPV_A = _zeros(4, 2, 2)
_LPV_X2 = _ones(3, 4)
_LPV_X3 = _ones(3, 4, 2)


_LPV_SSM_CASES = [
    pytest.param(
        lambda: lpv.state_space(_LPV_A, _ones(4)),
        "Input signal must be 2D or 3D",
        id="x-1d",
    ),
    pytest.param(
        lambda: lpv.state_space(_zeros(2, 2), _LPV_X2),
        "State matrix A must be 3D or 4D",
        id="A-2d",
    ),
    pytest.param(
        lambda: lpv.state_space(_zeros(4, 2, 3), _LPV_X2),
        "State matrix A must be square",
        id="A-not-square",
    ),
    pytest.param(
        lambda: lpv.state_space(_zeros(5, 2, 2), _LPV_X2),
        "same time dimension as x",
        id="A-time-mismatch",
    ),
    pytest.param(
        lambda: lpv.state_space(_LPV_A, _LPV_X2, C=_ones(2), out_idx=0),
        "C and out_idx cannot be used together",
        id="C-and-out_idx",
    ),
    pytest.param(
        lambda: lpv.state_space(_LPV_A, _LPV_X2, D=torch.zeros((), dtype=torch.float32)),
        "A, D and x must share a dtype and a device",
        id="D-dtype",
    ),
    pytest.param(
        lambda: lpv.state_space_recursion(
            _LPV_A.float(), _zeros(3, 2), _ones(3, 4, 2), unroll_factor=1
        ),
        "A, zi and x must share a dtype and a device",
        id="recursion-A-dtype",
    ),
    # B of a shape that only takes a 2-D x, given a 3-D x (F = 5): the message
    # lists the shapes a 3-D x takes.
    pytest.param(
        lambda: lpv.state_space(_LPV_A, _ones(3, 4, 5), B=_ones(2)),
        r"B must be of base shape \(2, 5\), optionally prefixed .* for 3D input x, "
        r"got \(2,\)",
        id="B-M-with-3d-x",
    ),
    pytest.param(
        lambda: lpv.state_space(_LPV_A, _ones(3, 4, 5), B=_ones(4, 2)),
        r"B must be of base shape \(2, 5\), optionally prefixed .* for 3D input x, "
        r"got \(4, 2\)",
        id="B-NM-with-3d-x",
    ),
    pytest.param(
        lambda: lpv.state_space(_LPV_A, _ones(3, 4, 5), B=_ones(3, 2)),
        r"B must be of base shape \(2, 5\), optionally prefixed .* for 3D input x, "
        r"got \(3, 2\)",
        id="B-batch-M-with-3d-x",
    ),
    pytest.param(
        lambda: lpv.state_space(_LPV_A, _ones(3, 4, 5), B=_ones(3, 4, 2)),
        r"B must be of base shape \(2, 5\), optionally prefixed .* for 3D input x, "
        r"got \(3, 4, 2\)",
        id="B-batch-NM-with-3d-x",
    ),
    # D of a shape that only takes a 2-D x, given a 3-D x (F = 2): likewise.
    pytest.param(
        lambda: lpv.state_space(_LPV_A, _LPV_X3, D=_ones(4)),
        r"D must be of shape \(\) or \(1,\), or base shape \(2,\) or \(P, 2\), "
        r"optionally prefixed .* for 3D input x, got \(4,\)",
        id="D-N-with-3d-x",
    ),
    pytest.param(
        lambda: lpv.state_space(_LPV_A, _LPV_X3, D=_ones(3)),
        r"D must be of shape \(\) or \(1,\), or base shape \(2,\) or \(P, 2\), "
        r"optionally prefixed .* for 3D input x, got \(3,\)",
        id="D-batch-with-3d-x",
    ),
    pytest.param(
        lambda: lpv.state_space(_LPV_A, _LPV_X3, D=_ones(7)),
        r"D must be of shape \(\) or \(1,\), or base shape \(2,\) or \(P, 2\), "
        r"optionally prefixed .* for 3D input x, got \(7,\)",
        id="D-P-with-3d-x",
    ),
    pytest.param(
        lambda: lpv.state_space(_LPV_A, _LPV_X3, D=_ones(4, 7)),
        r"D must be of shape \(\) or \(1,\), or base shape \(2,\) or \(P, 2\), "
        r"optionally prefixed .* for 3D input x, got \(4, 7\)",
        id="D-NP-with-3d-x",
    ),
    pytest.param(
        lambda: lpv.state_space(_LPV_A, _LPV_X3, D=_ones(3, 4)),
        r"D must be of shape \(\) or \(1,\), or base shape \(2,\) or \(P, 2\), "
        r"optionally prefixed .* for 3D input x, got \(3, 4\)",
        id="D-batch-N-with-3d-x",
    ),
    pytest.param(
        lambda: lpv.state_space(_LPV_A, _LPV_X3, D=_ones(3, 7)),
        r"D must be of shape \(\) or \(1,\), or base shape \(2,\) or \(P, 2\), "
        r"optionally prefixed .* for 3D input x, got \(3, 7\)",
        id="D-batch-P-with-3d-x",
    ),
    pytest.param(
        lambda: lpv.state_space(_LPV_A, _LPV_X3, D=_ones(3, 4, 7)),
        r"D must be of shape \(\) or \(1,\), or base shape \(2,\) or \(P, 2\), "
        r"optionally prefixed .* for 3D input x, got \(3, 4, 7\)",
        id="D-batch-NP-with-3d-x",
    ),
    pytest.param(
        lambda: lpv.state_space(_LPV_A, _LPV_X2, B=_ones(5)),
        r"B must be of base shape \(2,\), optionally prefixed with \(4,\), \(3,\) "
        r"or \(3, 4\) for 2D input x, got \(5,\)",
        id="B-unsupported",
    ),
    pytest.param(
        lambda: lpv.state_space(_LPV_A, _LPV_X2, C=_ones(5)),
        r"C must be of base shape \(2,\) or \(P, 2\), optionally prefixed",
        id="C-unsupported",
    ),
    pytest.param(
        lambda: lpv.state_space(_LPV_A, _LPV_X2, D=_ones(5, 5, 5, 5)),
        r"D must be of base shape \(\) or \(P,\), optionally prefixed .* for 2D input x",
        id="D-unsupported-with-2d-x",
    ),
    pytest.param(
        lambda: lpv.state_space(_LPV_A, _ones(3, 4, 5), B=_ones(6)),
        r"B must be of base shape \(2, 5\), optionally prefixed .* for 3D input x",
        id="B-unsupported-with-3d-x",
    ),
    pytest.param(
        lambda: lpv.state_space(_LPV_A, _ones(3, 4, 5), B=_ones(2, 5), D=_ones(6, 6, 6)),
        r"D must be of shape \(\) or \(1,\), or base shape \(5,\) or \(P, 5\), "
        r"optionally prefixed .* for 3D input x",
        id="D-unsupported-with-3d-x",
    ),
]


_LPV_UTILS_CASES = [
    pytest.param(
        lambda: diag_shift(_ones(4)),
        "at least 2 dimensions",
        id="coef-1d",
    ),
]


def _cascade_args(*lead, **overrides):
    """Two valid stages with a scalar input, 3 signals between them and a scalar output."""
    args = dict(
        A=(_ones(*lead, 2, 2), _ones(*lead, 1, 1)),
        B=(_ones(*lead, 2), _ones(*lead, 1, 3)),
        C=(_ones(*lead, 3, 2), _ones(*lead, 1)),
        D=(_ones(*lead, 3), _ones(*lead, 3)),
    )
    args.update(overrides)
    return args


def _cascade_with(name, index, kind):
    """Call cascade_ss with stage `index` of argument `name` in float32 or on the meta device."""
    args = _cascade_args()
    convert = (lambda t: t.float()) if kind == "dtype" else (lambda t: t.to("meta"))
    args[name] = tuple(convert(t) if i == index else t for i, t in enumerate(args[name]))
    return lti.cascade_ss(**args)


_LTI_FILTERING_CASES = [
    # comb_filter(a, delay, x, zi): a is () or (B); utils._check_batching checks the batch
    # shapes, and comb_filter itself a's dimensions and zi's number of states.
    pytest.param(
        lambda: lti.comb_filter(_zeros(1, 1), 2, _ones(1, 4)),
        "a must be 0D or 1D",
        id="comb-a-2d",
    ),
    pytest.param(
        lambda: lti.comb_filter(_zeros(()), 2, _ones(1, 4), zi=_zeros(3)),
        "zi must have 2 states, got 3",
        id="comb-zi-order-mismatch",
    ),
    pytest.param(
        lambda: lti.comb_filter(_zeros(()).float(), 2, _ones(1, 4)),
        "a and x must share a dtype and a device",
        id="comb-a-dtype",
    ),
    # lfiltic(b, a, y, x): one dtype and device; the shapes are checked by _as_batch, as in
    # residuez
    pytest.param(
        lambda: lti.lfiltic(_ones(2), _zeros(1), _zeros(1).float()),
        "b, a and y must share a dtype and a device",
        id="lfiltic-y-dtype",
    ),
    pytest.param(
        lambda: lti.lfiltic(_ones(0), _zeros(1), _zeros(1)),
        "b must have at least one coefficient",
        id="lfiltic-b-empty",
    ),
    # lfilter_zi(a, b): b for transpose=True, one dtype and device, floating-point or complex a;
    # the shapes are checked by _as_batch
    pytest.param(
        lambda: lti.lfilter_zi(_zeros(1)),
        "b must be provided for transpose=True",
        id="lfilter_zi-b-missing",
    ),
    pytest.param(
        lambda: lti.lfilter_zi(_zeros(1), _ones(2).float()),
        "b and a must share a dtype and a device",
        id="lfilter_zi-b-dtype",
    ),
    pytest.param(
        lambda: lti.lfilter_zi(torch.zeros(1, dtype=torch.int64), torch.ones(2, dtype=torch.int64)),
        "b must be floating-point or complex",
        id="lfilter_zi-integer",
    ),
    # fir(b, x, zi): b (B, M + 1) or (M + 1), x (B, T) or (T), zi (B, M) or (M);
    # utils._check_batching checks the shapes, and fir itself zi's number of states.
    pytest.param(
        lambda: lti.fir(_ones(0), _ones(1, 4)),
        "b must have at least one coefficient",
        id="fir-b-empty",
    ),
    pytest.param(
        lambda: lti.fir(_ones(1, 2), _ones(1, 4), zi=_zeros(1, 2)),
        "zi must have 1 states, got 2",
        id="fir-zi-order-mismatch",
    ),
    pytest.param(
        lambda: lti.fir(_ones(1, 2), _ones(1, 4), zi=_zeros(1, 1).float()),
        "b, zi and x must share a dtype and a device",
        id="fir-zi-dtype",
    ),
    # lfilter(b, a, x): the shapes are checked by utils._check_batching
    pytest.param(
        lambda: lti.lfilter(_ones(2).to(torch.complex128), _zeros(1), _ones(4)),
        "b, a and x must share a dtype and a device",
        id="lfilter-b-complex",
    ),
    pytest.param(
        lambda: lti.lfilter(_ones(2), _zeros(1), _ones(4), backend="unknown"),
        "Unknown backend",
        id="lfilter-backend",
    ),
    pytest.param(
        lambda: lti.lfilter(_ones(2), _zeros(1), _ones(4), form="unknown"),
        "Unknown filter form",
        id="lfilter-form",
    ),
    pytest.param(
        # checked before the backend is picked, for every backend
        lambda: lti.lfilter(_ones(3), _zeros(2), _ones(8), zi=_zeros(3), backend="diag_ssm"),
        "zi must have 2 states, got 3",
        id="lfilter-zi-states",
    ),
    pytest.param(
        lambda: lti.lfilter(
            *(torch.ones(n, dtype=torch.long) for n in (2, 1, 4)), backend="diag_ssm"
        ),
        "backend='diag_ssm' takes floating-point or complex",
        id="lfilter-diag_ssm-integer",
    ),
    pytest.param(
        lambda: lti.lfilter(
            *(t.bfloat16() for t in (_ones(2), _zeros(1), _ones(4))), backend="diag_ssm"
        ),
        "backend='diag_ssm' can't take bfloat16 inputs without the poles L",
        id="lfilter-diag_ssm-bfloat16",
    ),
    # sosfilt(sos, x, zi, batch_index): sos (K, 5), or (S, 5) with batch_index (S,);
    # x (B, N) or (N); zi (B, K, 2) for a 2-D x, (K, 2) for a 1-D one, (S, 2) with batch_index.
    pytest.param(
        lambda: lti.sosfilt(_ones(2, 1, 5), _ones(2, 4)),
        "sos must be 2D",
        id="sosfilt-sos-3d",
    ),
    pytest.param(
        lambda: lti.sosfilt(_ones(1, 6), _ones(4)),
        "last dimension of sos must be 5",
        id="sosfilt-sos-last-dim",
    ),
    pytest.param(
        lambda: lti.sosfilt(_ones(0, 5), _ones(4)),
        "at least one section",
        id="sosfilt-sos-no-sections",
    ),
    pytest.param(
        lambda: lti.sosfilt(_ones(1, 5), _ones(1, 1, 4)),
        "x must be 1D or 2D",
        id="sosfilt-x-3d",
    ),
    pytest.param(
        lambda: lti.sosfilt(_ones(2, 5), _ones(4), zi=_zeros(1, 2)),
        r"zi must have shape \(2, 2\)",
        id="sosfilt-zi-sections-mismatch",
    ),
    pytest.param(
        lambda: lti.sosfilt(_ones(2, 5), _ones(3, 4), zi=_zeros(2, 2)),
        r"zi must have shape \(3, 2, 2\)",
        id="sosfilt-zi-shared-for-2d-x",
    ),
    pytest.param(
        lambda: lti.sosfilt(_ones(2, 5), _ones(3, 4), batch_index=torch.tensor([0, 1, 2])),
        r"batch_index must be of shape \(2,\)",
        id="sosfilt-batch_index-length",
    ),
    pytest.param(
        lambda: lti.sosfilt(_ones(2, 5), _ones(3, 4), batch_index=_zeros(2)),
        "batch_index must be int32 or int64",
        id="sosfilt-batch_index-dtype",
    ),
    pytest.param(
        lambda: lti.sosfilt(
            _ones(2, 5), _ones(3, 4), batch_index=torch.zeros(2, dtype=torch.long, device="meta")
        ),
        "batch_index must be on sos's device",
        id="sosfilt-batch_index-device",
    ),
    pytest.param(
        lambda: lti.sosfilt(_ones(2, 5), _ones(3, 4), batch_index=torch.tensor([0, 3])),
        r"batch_index must be from 0 to B - 1 = 2",
        id="sosfilt-batch_index-range",
    ),
    pytest.param(
        lambda: lti.sos2tf(_ones(2, 5), batch_index=torch.tensor([-1, 0])),
        "batch_index must not be negative",
        id="sos2tf-batch_index-negative",
    ),
    pytest.param(
        lambda: lti.sosfilt(_ones(1, 5).float(), _ones(4)),
        "sos and x must share a dtype",
        id="sosfilt-sos-dtype",
    ),
    # sosfiltfilt(sos, x, padmode, padlen, batch_index), with sosfilt's checks of sos, x and
    # batch_index; x must be longer than padlen, 3 * (2 * K + 1) by default
    pytest.param(
        lambda: lti.sosfiltfilt(_ones(1, 5).float(), _ones(100)),
        "sos and x must share a dtype",
        id="sosfiltfilt-sos-dtype",
    ),
    pytest.param(
        lambda: lti.sosfiltfilt(_ones(1, 5), _ones(1, 1, 100)),
        "x must be 1D or 2D",
        id="sosfiltfilt-x-3d",
    ),
    pytest.param(
        lambda: lti.sosfiltfilt(_ones(2, 5), _ones(3, 100), batch_index=torch.tensor([0, 3])),
        r"batch_index must be from 0 to B - 1 = 2",
        id="sosfiltfilt-batch_index-range",
    ),
    pytest.param(
        lambda: lti.sosfiltfilt(_ones(1, 5), _ones(9)),
        "must be greater than pad length 9",
        id="sosfiltfilt-x-too-short",
    ),
    pytest.param(
        lambda: lti.sosfiltfilt(
            torch.ones(1, 5, dtype=torch.int64), torch.ones(100, dtype=torch.int64)
        ),
        "sos must be floating-point or complex",
        id="sosfiltfilt-x-integer",
    ),
    # sosfilt_zi(sos, batch_index), with sosfilt's checks of sos and batch_index
    pytest.param(
        lambda: lti.sosfilt_zi(_ones(5)),
        "sos must be 2D",
        id="sosfilt_zi-sos-1d",
    ),
    pytest.param(
        lambda: lti.sosfilt_zi(torch.ones(1, 5, dtype=torch.int64)),
        "sos must be floating-point or complex",
        id="sosfilt_zi-sos-integer",
    ),
    # sos2tf(sos, batch_index), with sosfilt's checks of sos and batch_index
    pytest.param(
        lambda: lti.sos2tf(_ones(5)),
        "sos must be 2D",
        id="sos2tf-sos-1d",
    ),
    pytest.param(
        lambda: lti.sos2tf(_ones(1, 6)),
        "last dimension of sos must be 5",
        id="sos2tf-sos-last-dim",
    ),
    pytest.param(
        lambda: lti.sos2tf(_ones(0, 5)),
        "at least one section",
        id="sos2tf-sos-no-sections",
    ),
    # sos2ss(sos, batch_index): sos and batch_index are checked as sos2tf's are
    pytest.param(
        lambda: lti.sos2ss(_ones(5)),
        "sos must be 2D",
        id="sos2ss-sos-1d",
    ),
    pytest.param(
        lambda: lti.sos2ss(_ones(2, 5), batch_index=torch.tensor([-1, 0])),
        "batch_index must not be negative",
        id="sos2ss-batch_index-negative",
    ),
    # cascade_ss(A, B, C, D): tuples of tensors of one length, batched as A[0] is
    pytest.param(
        lambda: lti.cascade_ss(**_cascade_args(A=_eye(2))),
        "A must be a tuple or list of tensors",
        id="cascade_ss-not-a-sequence",
    ),
    pytest.param(
        lambda: lti.cascade_ss(**_cascade_args(B=(_ones(2),))),
        "same length, at least 1, got A: 2, B: 1, C: 2, D: 2",
        id="cascade_ss-lengths",
    ),
    pytest.param(
        lambda: lti.cascade_ss((), (), (), ()),
        "same length, at least 1, got A: 0",
        id="cascade_ss-empty",
    ),
    pytest.param(
        lambda: lti.cascade_ss(**_cascade_args(A=(_ones(2), _ones(1, 1)))),
        r"A\[0\] must be 2D or 3D",
        id="cascade_ss-A-1d",
    ),
    pytest.param(
        lambda: lti.cascade_ss(**_cascade_args(A=(_ones(2, 2), _ones(1, 2)))),
        r"A\[1\] must be of shape \(2, 2\), got \(1, 2\)",
        id="cascade_ss-A-not-square",
    ),
    pytest.param(
        lambda: lti.cascade_ss(**_cascade_args(4, A=(_ones(4, 2, 2), _ones(1, 1)))),
        r"A\[1\] must be of shape \(4, 1, 1\)",
        id="cascade_ss-A-not-batched",
    ),
    pytest.param(
        lambda: lti.cascade_ss(**_cascade_args(4, B=(_ones(4, 2), _ones(5, 1, 3)))),
        r"B\[1\] must be of shape \(4, 1\) or \(4, 1, 'F'\)",
        id="cascade_ss-B-batch-mismatch",
    ),
    pytest.param(
        lambda: lti.cascade_ss(**_cascade_args(B=(_ones(3), _ones(1, 3)))),
        r"B\[0\] must be of shape \(2,\) or \(2, 'F'\), got \(3,\)",
        id="cascade_ss-B-states",
    ),
    pytest.param(
        lambda: lti.cascade_ss(**_cascade_args(C=(_ones(3, 3), _ones(1)))),
        r"C\[0\] must be of shape \(2,\) or \('P', 2\), got \(3, 3\)",
        id="cascade_ss-C-states",
    ),
    pytest.param(
        lambda: lti.cascade_ss(**_cascade_args(D=(_ones(2), _ones(3)))),
        r"D\[0\] must be of shape \(3,\), got \(2,\)",
        id="cascade_ss-D-shape",
    ),
    pytest.param(
        lambda: lti.cascade_ss(**_cascade_args(C=(_ones(2, 2), _ones(1)), D=(_ones(2), _ones(3)))),
        r"outputs of model 0 \(2\) must equal the number of inputs of model 1 \(3\)",
        id="cascade_ss-stage-sizes",
    ),
    *(
        pytest.param(
            lambda name=name, index=index, kind=kind: _cascade_with(name, index, kind),
            r"and D\[1\] must share a dtype and a device",
            id=f"cascade_ss-{name}-{kind}",
        )
        for name, index, kind in (
            ("A", 1, "dtype"),
            ("B", 0, "device"),
            ("C", 1, "dtype"),
            ("D", 0, "device"),
        )
    ),
    # sos2pfe(sos, tol, rtype, batch_index): sos and batch_index are checked as sos2tf's are,
    # rtype as residuez's
    pytest.param(
        lambda: lti.sos2pfe(_ones(1, 5), rtype="median"),
        "rtype must be one of",
        id="sos2pfe-rtype",
    ),
    pytest.param(
        lambda: lti.sos2pfe(torch.ones(1, 5, dtype=I64)),
        "sos must be floating-point or complex",
        id="sos2pfe-integer",
    ),
    # pfefilt(r, p, g, x, zi, batch_index, multiplicity): flat arguments of one precision; a real g
    # takes a real x and real residues for real poles
    pytest.param(
        lambda: lti.pfefilt(_ones(2), _ones(2), _ones(()), _ones(1, 2, 4)),
        "x must be 1D or 2D",
        id="pfefilt-x-3d",
    ),
    pytest.param(
        lambda: lti.pfefilt(_ones(2), _ones(2), _ones(1, 2), _ones(2, 4)),
        "g must be 0D or 1D",
        id="pfefilt-g-2d",
    ),
    pytest.param(
        lambda: lti.pfefilt(_ones(2), _ones(1, 2), _ones(()), _ones(4)),
        "p must be 1D",
        id="pfefilt-p-2d",
    ),
    pytest.param(
        lambda: lti.pfefilt(_ones(2), _ones(2), _ones(()), _ones(4).float()),
        "share a precision",
        id="pfefilt-precision",
    ),
    pytest.param(
        lambda: lti.pfefilt(_ones(2), _ones(3), _ones(()), _ones(4)),
        "must be 1D of length",
        id="pfefilt-length",
    ),
    pytest.param(
        lambda: lti.pfefilt(_ones(2), _ones(2), _ones(3), _ones(2, 4)),
        "A 1D g needs a 2D x of its batch size",
        id="pfefilt-batch",
    ),
    pytest.param(
        lambda: lti.pfefilt(_ones(2), _ones(2), _ones(()), _ones(2, 4), zi=_ones(2)),
        "zi must have shape",
        id="pfefilt-zi-shape",
    ),
    pytest.param(
        lambda: lti.pfefilt(_ones(1), _ones(1), _ones(()), _ones(4).to(torch.complex128)),
        "takes a real x",
        id="pfefilt-real-g-complex-x",
    ),
    pytest.param(
        lambda: lti.pfefilt(
            _ones(1), _ones(1), _ones(2), _ones(2, 4), batch_index=torch.tensor([2])
        ),
        "batch_index must be from 0",
        id="pfefilt-batch-index-range",
    ),
    pytest.param(
        lambda: lti.pfefilt(*(t.bfloat16() for t in (_ones(1), _ones(1), _ones(()), _ones(4)))),
        "bfloat16",
        id="pfefilt-bfloat16",
    ),
    pytest.param(
        lambda: lti.pfefilt(
            *(torch.ones(1, dtype=torch.long) for _ in range(2)),
            torch.tensor(1),
            torch.ones(4, dtype=torch.long),
        ),
        "floating-point or complex",
        id="pfefilt-integer",
    ),
    pytest.param(
        lambda: lti.pfefilt(_ones(1), _ones(1), _ones(1), _ones(1, 4), batch_index=torch.zeros(1)),
        "batch_index must be int32 or int64",
        id="pfefilt-batch-index-float",
    ),
    pytest.param(
        lambda: lti.pfefilt(
            _ones(1), _ones(1), _ones(()), _ones(4), multiplicity=torch.tensor([True])
        ),
        "multiplicity must be int32 or int64",
        id="pfefilt-multiplicity-bool",
    ),
    pytest.param(
        lambda: lti.pfefilt(
            _ones(1), _ones(2), _ones(()), _ones(4), multiplicity=torch.tensor([1])
        ),
        "multiplicity must be 1D of length 2",
        id="pfefilt-multiplicity-shape",
    ),
    pytest.param(
        lambda: lti.pfefilt(
            _ones(1), _ones(1), _ones(()), _ones(4), multiplicity=torch.tensor([0])
        ),
        "multiplicity must be at least 1",
        id="pfefilt-multiplicity-below-1",
    ),
    pytest.param(
        lambda: lti.pfefilt(
            _ones(1), _ones(1), _ones(()), _ones(4), multiplicity=torch.tensor([2])
        ),
        "r must be 1D of length 2, one per term",
        id="pfefilt-multiplicity-sum",
    ),
    pytest.param(
        lambda: lti.pfefilt(
            _ones(1),
            _ones(1),
            _ones(1),
            _ones(1, 4),
            batch_index=torch.zeros(1, dtype=torch.long, device="meta"),
        ),
        "batch_index must be on x's device",
        id="pfefilt-batch_index-device",
    ),
    pytest.param(
        lambda: lti.pfefilt(
            _ones(1),
            _ones(1),
            _ones(()),
            _ones(4),
            multiplicity=torch.ones(1, dtype=torch.long, device="meta"),
        ),
        "multiplicity must be on x's device",
        id="pfefilt-multiplicity-device",
    ),
    pytest.param(
        lambda: lti.pfefilt(
            _ones(1), _ones(1), _ones(1), _ones(1, 4), batch_index=torch.zeros(1, dtype=torch.int8)
        ),
        "batch_index must be int32 or int64",
        id="pfefilt-batch-index-int8",
    ),
    pytest.param(
        lambda: lti.pfefilt(_ones(1), _ones(1), _ones(1), _ones(4)),
        "A 1D g needs a 2D x",
        id="pfefilt-1d-g-1d-x",
    ),
    pytest.param(
        lambda: lti.pfefilt(
            _ones(1), _ones(1), _ones(()), _ones(4), zi=torch.tensor([1j], dtype=torch.complex128)
        ),
        "real poles need real residues and initial states",
        id="pfefilt-complex-state-of-real-pole",
    ),
    pytest.param(
        lambda: lti.pfefilt(
            torch.tensor([1j], dtype=torch.complex128), _ones(1), _ones(()), _ones(4)
        ),
        "real poles need real residues",
        id="pfefilt-complex-residue-of-real-pole",
    ),
    pytest.param(  # no samples run no recursion
        lambda: lti.pfefilt(_ones(1), _zeros(1), _ones(()), _ones(2, 0), unroll_factor=0),
        "unroll_factor must be None or at least 1",
        id="pfefilt-unroll_factor-no-samples",
    ),
    # residuez(b, a, tol, rtype, delayed_form): b and a 1D or 2D, of one precision
    pytest.param(
        lambda: lti.residuez(_ones(3), _ones(2).float()),
        "b and a must share a precision",
        id="residuez-dtype",
    ),
    pytest.param(
        lambda: lti.invresz(_ones(2).to(torch.complex64), _ones(2), _ones(0)),
        "r, p and k must share a precision",
        id="invresz-precision",
    ),
    pytest.param(
        lambda: lti.residuez(_ones(4), torch.tensor([-0.5, 0.0], dtype=F64)),
        "pass delayed_form=True",
        id="residuez-zero-pole-undelayed",
    ),
    pytest.param(
        lambda: lti.residuez(_ones(1, 1, 3), _ones(2)),
        "b must be 1D or 2D",
        id="residuez-b-3d",
    ),
    pytest.param(
        lambda: lti.residuez(_ones(3), _ones(())),
        "a must be 1D or 2D",
        id="residuez-a-0d",
    ),
    pytest.param(
        lambda: lti.residuez(_ones(2, 3), _ones(3, 2)),
        "must share a batch size",
        id="residuez-batch-mismatch",
    ),
    pytest.param(
        lambda: lti.residuez(_ones(3), _ones(2), rtype="median"),
        "rtype must be one of",
        id="residuez-rtype",
    ),
    pytest.param(
        lambda: lti.residuez(torch.ones(3, dtype=I64), torch.ones(2, dtype=I64)),
        "b must be floating-point or complex",
        id="residuez-integer",
    ),
    # invresz(r, p, k, tol, rtype, delayed_form): r, p and k 1D or 2D, of one precision
    pytest.param(
        lambda: lti.invresz(_ones(1, 1, 2), _ones(2), _ones(1)),
        "r must be 1D or 2D",
        id="invresz-r-3d",
    ),
    pytest.param(
        lambda: lti.invresz(_ones(2), _ones(2), _ones(())),
        "k must be 1D or 2D",
        id="invresz-k-0d",
    ),
    pytest.param(
        lambda: lti.invresz(_ones(2, 2), _ones(2, 2), _ones(3, 1)),
        "must share a batch size",
        id="invresz-batch-mismatch",
    ),
    pytest.param(
        lambda: lti.invresz(_ones(2), _ones(3), _ones(1)),
        "r and p must have the same length",
        id="invresz-r-p-length",
    ),
    pytest.param(
        lambda: lti.invresz(_ones(2), _ones(2), _ones(1), rtype="median"),
        "rtype must be one of",
        id="invresz-rtype",
    ),
    pytest.param(
        lambda: lti.invresz(*(torch.ones(2, dtype=I64) for _ in range(3))),
        "r must be floating-point or complex",
        id="invresz-integer",
    ),
    # poly2rc(a): a floating-point or complex, a check the lattice conversions without integers
    # share
    pytest.param(
        lambda: lti.poly2rc(torch.tensor([1, 2])),
        "a must be floating-point or complex",
        id="poly2rc-a-integer",
    ),
    # rc2lar(k) and lar2rc(lar): real floating-point only
    pytest.param(
        lambda: lti.rc2lar(torch.tensor([0.5 + 0.1j])),
        "k must be real floating-point",
        id="rc2lar-k-complex",
    ),
    pytest.param(
        lambda: lti.lar2rc(torch.tensor([1, 2])),
        "lar must be real floating-point",
        id="lar2rc-lar-integer",
    ),
    # latc2tf(k, v): k and v of one dtype and device, v with a coefficient
    pytest.param(
        lambda: lti.latc2tf(_ones(3), _ones(4).float()),
        "k and v must share a dtype and a device",
        id="latc2tf-v-dtype",
    ),
    pytest.param(
        lambda: lti.latc2tf(_ones(2, 3), _ones(3, 4)),
        "must share a batch size",
        id="latc2tf-batch-mismatch",
    ),
    pytest.param(
        lambda: lti.latc2tf(_ones(3), _ones(0)),
        "v must have at least one coefficient",
        id="latc2tf-v-empty",
    ),
    # levinson(r): r with r[0]
    pytest.param(
        lambda: lti.levinson(_ones(2, 0)),
        r"r must have r\[0\]",
        id="levinson-r-empty",
    ),
    # tf2latc(b, a): b and a of one dtype and device, b with a coefficient
    pytest.param(
        lambda: lti.tf2latc(_ones(4), _ones(3).float()),
        "b and a must share a dtype and a device",
        id="tf2latc-a-dtype",
    ),
    pytest.param(
        lambda: lti.tf2latc(_ones(0), _ones(3)),
        "b must have at least one coefficient",
        id="tf2latc-b-empty",
    ),
    # latc2ss(k, v, normalised): latc2tf's checks
    pytest.param(
        lambda: lti.latc2ss(_ones(3), _ones(4).float()),
        "k and v must share a dtype and a device",
        id="latc2ss-v-dtype",
    ),
    pytest.param(
        lambda: lti.latc2ss(_ones(2, 3), _ones(3, 4)),
        "must share a batch size",
        id="latc2ss-batch-mismatch",
    ),
    pytest.param(
        lambda: lti.latc2ss(_ones(3), _ones(0)),
        "v must have at least one coefficient",
        id="latc2ss-v-empty",
    ),
    pytest.param(
        lambda: lti.latc2ss(torch.ones(2, dtype=I64), torch.ones(3, dtype=I64), normalised=True),
        "k must be floating-point or complex, got torch.int64",
        id="latc2ss-normalised-integer",
    ),
    # tf2zpk(b, a), tf2ss(b, a): b with a coefficient
    pytest.param(
        lambda: lti.tf2zpk(_ones(0), _ones(2)),
        "b must have at least one coefficient",
        id="tf2zpk-b-empty",
    ),
    # zpk2tf(z, p, k), and zpk2ss and zpk2sos as it: k 0D or 1D, z, p and k floating-point or
    # complex of one precision
    pytest.param(
        lambda: lti.zpk2tf(_ones(2), _ones(2), _ones(1, 1)),
        "k must be 0D or 1D",
        id="zpk2tf-k-2d",
    ),
    pytest.param(
        lambda: lti.zpk2tf(_ones(2), _ones(2).float(), _ones(())),
        "z, p and k must share a precision and a device",
        id="zpk2tf-precision",
    ),
    pytest.param(
        lambda: lti.zpk2tf(torch.ones(2, dtype=torch.int64), _ones(2), _ones(())),
        "z, p and k must share a precision and a device",
        id="zpk2tf-integer-with-float",
    ),
    pytest.param(
        lambda: lti.zpk2sos(*(torch.ones(2, dtype=torch.int64) for _ in range(3))),
        "z must be floating-point or complex",
        id="zpk2sos-integer",
    ),
    # sos2zpk(sos, batch_index): sos2tf's checks of sos and batch_index, and sos floating-point
    # or complex
    pytest.param(
        lambda: lti.sos2zpk(torch.ones(1, 5, dtype=torch.int64)),
        "sos must be floating-point or complex",
        id="sos2zpk-sos-integer",
    ),
    # ss2tf(A, B, C, D), and ss2zpk as it: A of (M, M) or (batch, M, M), B and C of length M,
    # D of () or (batch)
    pytest.param(
        lambda: lti.ss2tf(_ones(3), _ones(3), _ones(3), _ones(())),
        "A must be 2D or 3D",
        id="ss2tf-A-1d",
    ),
    pytest.param(
        lambda: lti.ss2tf(_ones(3, 2), _ones(3), _ones(3), _ones(())),
        "A must be square",
        id="ss2tf-A-not-square",
    ),
    pytest.param(
        lambda: lti.ss2tf(_eye(3), _ones(3), _ones(3), _ones(2, 2)),
        "D must be 0D or 1D",
        id="ss2tf-D-2d",
    ),
    pytest.param(
        lambda: lti.ss2tf(_eye(3), _ones(2), _ones(3), _ones(())),
        "B must have length M = 3",
        id="ss2tf-B-length",
    ),
    pytest.param(
        lambda: lti.ss2tf(_eye(3), _ones(3), _ones(3, 3), _ones(2)),
        "must share a batch size",
        id="ss2tf-D-batch-mismatch",
    ),
    # zpk2sos(z, p, k, pairing): a batched k as z and p, k real, complex roots in pairs
    pytest.param(
        lambda: lti.zpk2sos(_zeros(2, 2), _zeros(2), _ones(3)),
        "must share a batch size",
        id="zpk2sos-k-batch-mismatch",
    ),
    pytest.param(
        lambda: lti.zpk2sos(_zeros(2), _zeros(2), _ones(()).to(torch.complex128)),
        "k must be real",
        id="zpk2sos-k-complex",
    ),
    pytest.param(
        lambda: lti.zpk2sos(_zeros(2), _zeros(2), _ones(()), pairing="minimal"),
        "pairing must be one of",
        id="zpk2sos-pairing",
    ),
    pytest.param(
        lambda: lti.zpk2sos(
            _zeros(2), torch.tensor([0.5 + 0.2j, 0.3], dtype=torch.complex128), _ones(())
        ),
        "p has a complex root without its conjugate",
        id="zpk2sos-p-without-conjugate",
    ),
    pytest.param(
        lambda: lti.zpk2sos(
            torch.tensor([0.5 + 0.2j, 0.3], dtype=torch.complex128), _zeros(2), _ones(())
        ),
        "z has a complex root without its conjugate",
        id="zpk2sos-z-without-conjugate",
    ),
    # tf2sos(b, a, pairing): b and a real
    pytest.param(
        lambda: lti.tf2sos(_ones(2).to(torch.complex128), _zeros(2)),
        "b and a must be real",
        id="tf2sos-b-complex",
    ),
    # latcfilt(k, v, x, zi), latcfir(k, x, zi): floating-point or complex tensors of one
    # dtype and device
    pytest.param(
        lambda: lti.latcfir(torch.tensor([1, 2]), _ones(5)),
        "k must be floating-point or complex",
        id="latcfir-k-integer",
    ),
    pytest.param(
        lambda: lti.latcfir(_ones(3).float(), _ones(5)),
        "k and x must share a dtype and a device",
        id="latcfir-k-dtype",
    ),
    pytest.param(
        lambda: lti.latcfilt(_ones(3), _ones(4).float(), _ones(5)),
        "k, v and x must share a dtype and a device",
        id="latcfilt-v-dtype",
    ),
    pytest.param(
        lambda: lti.latcfir(_ones(3), _ones(5), zi=_ones(3).float()),
        "k, x and zi must share a dtype and a device",
        id="latcfir-zi-dtype",
    ),
    # latcfilt(k, v, x, zi), latcfir(k, x, zi): v with a coefficient, zi with the lattice's
    # states; the shapes are checked by utils._check_batching
    pytest.param(
        lambda: lti.latcfilt(_ones(3), _ones(0), _ones(5)),
        "v must have at least one coefficient",
        id="latcfilt-v-empty",
    ),
    pytest.param(
        lambda: lti.latcfilt(_ones(3), _ones(2), _ones(5), zi=_ones(2)),
        "zi must have 3 states, got 2",
        id="latcfilt-zi-states",
    ),
    # wg2ss(k, right_in_idx, left_in_idx, out_idx, right_out_idx, left_out_idx, gain): k 1D or 2D
    # of real values with S + 1 > 1 junctions, gain of S sections and k's dtype, device and
    # batch size, 1-D integer indices on k's device within their ranges; lti.waveguide and
    # lpv.waveguide share the checks of k's dtype and of the indices
    pytest.param(
        lambda: lti.wg2ss(torch.zeros(5, dtype=torch.complex128)),
        "k must be float16, bfloat16, float32 or float64",
        id="wg2ss-k-complex",
    ),
    pytest.param(
        lambda: lti.wg2ss(_zeros(1, 2, 5)),
        "k must be 1D or 2D",
        id="wg2ss-k-3d",
    ),
    pytest.param(
        lambda: lti.wg2ss(_zeros(1)),
        "k must have at least 2 junctions",
        id="wg2ss-k-no-section",
    ),
    pytest.param(
        lambda: lti.wg2ss(_zeros(5), gain=_ones(4).float()),
        "k and gain must share a dtype and a device",
        id="wg2ss-gain-dtype",
    ),
    pytest.param(
        lambda: lti.wg2ss(_zeros(5), gain=_ones(3)),
        r"gain must be of shape \(batch, 4\) or \(4\), got \(3,\)",
        id="wg2ss-gain-sections",
    ),
    pytest.param(
        lambda: lti.wg2ss(_zeros(5), gain=_ones(1, 2, 4)),
        "gain must be of shape",
        id="wg2ss-gain-3d",
    ),
    pytest.param(
        lambda: lti.wg2ss(_zeros(2, 5), gain=_ones(3, 4)),
        "k and gain must have the same batch size, got k: 2, gain: 3",
        id="wg2ss-gain-batch",
    ),
    pytest.param(
        lambda: lti.wg2ss(_zeros(5), right_in_idx=torch.zeros(1, 1, dtype=torch.long)),
        "right_in_idx must be 1D",
        id="wg2ss-index-2d",
    ),
    pytest.param(
        lambda: lti.wg2ss(_zeros(5), right_in_idx=_zeros(1)),
        "right_in_idx must be an integer tensor",
        id="wg2ss-index-float",
    ),
    pytest.param(
        lambda: lti.wg2ss(_zeros(5), left_out_idx=torch.zeros(1, dtype=torch.bool)),
        "left_out_idx must be an integer tensor",
        id="wg2ss-index-bool",
    ),
    pytest.param(
        lambda: lti.wg2ss(_zeros(5), out_idx=torch.zeros(1, dtype=torch.long, device="meta")),
        "out_idx must be on k's device",
        id="wg2ss-index-device",
    ),
    # each index just outside one end of its range, with S = 4
    *[
        pytest.param(
            lambda name=name, bad=bad: lti.wg2ss(_zeros(5), **{name: torch.tensor([bad])}),
            f"{name} must be from {low} to {high}",
            id=f"wg2ss-{name}-{bad}",
        )
        for name, low, high, bad in (
            ("right_in_idx", 0, 3, 4),
            ("left_in_idx", 1, 4, 0),
            ("out_idx", 0, 4, 5),
            ("out_idx", 0, 4, -6),
            ("right_out_idx", 1, 4, 0),
            ("left_out_idx", 0, 3, 4),
        )
    ],
    pytest.param(
        lambda: lti.wg2ss(_zeros(5), right_in_idx=1.0),
        "right_in_idx must be an integer or a 1-D integer tensor",
        id="wg2ss-index-float-scalar",
    ),
    # unique_roots(p, tol, rtype): p 1D or 2D
    pytest.param(
        lambda: lti.unique_roots(_ones(1, 2, 3)),
        "p must be 1D or 2D",
        id="unique_roots-p-3d",
    ),
    pytest.param(
        lambda: lti.unique_roots(_ones(())),
        "p must be 1D or 2D",
        id="unique_roots-p-0d",
    ),
    pytest.param(
        lambda: lti.unique_roots(_ones(3), rtype="median"),
        "rtype must be one of",
        id="unique_roots-rtype",
    ),
    pytest.param(
        lambda: lti.unique_roots(torch.tensor([1, 1, 3])),
        "floating-point or complex",
        id="unique_roots-integer",
    ),
    # filtfilt(b, a, x)
    pytest.param(
        lambda: lti.filtfilt(_ones(2), _zeros(1), _ones(16), method="odd"),
        "Method must be either 'pad' or 'gust'",
        id="filtfilt-unknown-method",
    ),
    pytest.param(
        lambda: lti.filtfilt(_ones(2), _zeros(1), _ones(6)),
        "must be greater than pad length 6",
        id="filtfilt-x-too-short",
    ),
    pytest.param(
        lambda: lti.filtfilt(_ones(2).float(), _zeros(1), _ones(16)),
        "b, a and x must share a dtype and a device",
        id="filtfilt-b-dtype",
    ),
    pytest.param(
        lambda: lti.filtfilt(
            torch.ones(2, dtype=torch.int64),
            torch.zeros(1, dtype=torch.int64),
            torch.ones(16, dtype=torch.int64),
        ),
        "b must be floating-point or complex",
        id="filtfilt-x-integer",
    ),
    # sosfiltfilt shares these two checks, made by the helper both call
    pytest.param(
        lambda: lti.filtfilt(_ones(2), _zeros(1), _ones(16), padmode="odd"),
        "padmode must be None, 'constant', 'reflect', 'replicate' or 'circular'",
        id="filtfilt-padmode",
    ),
    pytest.param(
        lambda: lti.filtfilt(_ones(2), _zeros(1), _ones(16), padlen=-1),
        "padlen must not be negative",
        id="filtfilt-padlen-negative",
    ),
    pytest.param(  # no signals still run lfilter, which checks the keywords
        lambda: lti.filtfilt(_ones(2), _zeros(1), _ones(0, 16), unroll_factor=0),
        "unroll_factor must be None or at least 1",
        id="filtfilt-unroll_factor-no-signals",
    ),
]


_LTI_INTERP_CASES = [
    pytest.param(
        lambda: lti.cubic_spline(_ones(1, 4), 0),
        "m must be a positive integer, got 0",
        id="m-zero",
    ),
    pytest.param(
        lambda: lti.cubic_spline(_ones(1, 4), 1.5),
        "m must be a positive integer, got 1.5",
        id="m-not-integer",
    ),
    pytest.param(  # m = 1 returns x
        lambda: lti.cubic_spline(torch.ones(1, 4, dtype=I64), 1),
        "x must be floating-point or complex",
        id="cubic_spline-integer-m-1",
    ),
    pytest.param(
        lambda: lti.interp.cspline(torch.ones(1, 4, dtype=I64)),
        "x must be floating-point or complex",
        id="cspline-integer",
    ),
    pytest.param(
        lambda: lti.cubic_spline(_ones(1, 2), 2),
        "at least 3 samples",
        id="x-too-short",
    ),
    pytest.param(  # m = 1 returns x
        lambda: lti.cubic_spline(_ones(1, 4), 1, unroll_factor=0),
        "unroll_factor must be None or at least 1",
        id="cubic_spline-unroll_factor-m-1",
    ),
    pytest.param(  # one sample runs no recursion
        lambda: lti.interp.cspline(_ones(1, 1), unroll_factor=0),
        "unroll_factor must be None or at least 1",
        id="cspline-unroll_factor-one-sample",
    ),
]


def test_cubic_spline_rejects_unknown_keywords():
    with pytest.raises(TypeError, match="parralel_form"):
        lti.cubic_spline(_ones(1, 4), 2, parralel_form=False)


def test_cubic_spline_of_factor_one_is_the_input():
    x = _ones(2, 5)
    assert lti.cubic_spline(x, 1) is x


@pytest.mark.parametrize(
    "call",
    [
        pytest.param(
            lambda: lpv.lfilter(
                _ones(4, 2), _zeros(4, 1), _ones(4), form="tdf2", backend="torchlpc"
            ),
            id="torchlpc-tdf2",
        ),
        pytest.param(
            lambda: lti.filtfilt(_ones(2), _zeros(1), _ones(40), method="gust"), id="gust"
        ),
    ],
)
def test_rejects_unimplemented_options(call):
    with pytest.raises(NotImplementedError, match="not implemented yet"):
        call()


@pytest.mark.parametrize("m", [1, 2])
def test_cubic_spline_rejects_smoothing(m):
    with pytest.raises(NotImplementedError, match="Regularisation"):
        lti.cubic_spline(_ones(1, 4), m, lamb=1.0)


def test_cascade_ss_rejects_non_tensors():
    with pytest.raises(TypeError, match=r"D\[1\] must be a Tensor, got list"):
        lti.cascade_ss(**_cascade_args(D=(_ones(3), [1.0, 1.0, 1.0])))


_LTI_RECUR_CASES = [
    pytest.param(
        lambda: lti.linear_recurrence(_zeros(()), _zeros(()), _ones(1, 1, 4), unroll_factor=2),
        "Input x must be 2D",
        id="x-not-2d",
    ),
    pytest.param(
        lambda: lti.linear_recurrence(_zeros(1, 1), _zeros(()), _ones(1, 4)),
        "State matrix a must be 1D or 0D",
        id="a-2d",
    ),
    pytest.param(
        lambda: lti.linear_recurrence(_zeros(()), _zeros(1, 1), _ones(1, 4)),
        "Initial state init must be 1D or 0D",
        id="init-2d",
    ),
    pytest.param(
        lambda: lti.linear_recurrence(_zeros(0), _zeros(3), _ones(3, 5)),
        "State matrix a must be 1D with the same batch size as x",
        id="a-empty-with-signals",
    ),
    # The sequential loop used to promote a's dtype.
    pytest.param(
        lambda: lti.linear_recurrence(_zeros(()).float(), _zeros(()), _ones(1, 4), unroll_factor=1),
        "a, init and x must share a dtype and a device",
        id="a-dtype",
    ),
]


_LTI_SSM_CASES = [
    # state_space(A, x)
    pytest.param(
        lambda: lti.state_space(_eye(2), _ones(4)),
        "Input signal must be 2D or 3D",
        id="ss-x-1d",
    ),
    pytest.param(
        lambda: lti.state_space(_zeros(2), _ones(1, 4)),
        "State matrix A must be 2D or 3D",
        id="ss-A-1d",
    ),
    pytest.param(
        lambda: lti.state_space(_zeros(2, 3), _ones(1, 4)),
        "State matrix A must be square",
        id="ss-A-not-square",
    ),
    pytest.param(
        lambda: lti.state_space(_zeros(2, 2, 2), _ones(1, 4)),
        "Batch size of A must match batch size of x",
        id="ss-A-batch-mismatch",
    ),
    pytest.param(
        lambda: lti.state_space(_eye(2), _ones(1, 4), C=_ones(2), out_idx=0),
        "C and out_idx cannot be used together",
        id="ss-C-and-out_idx",
    ),
    # A 0-D D used to be cast down silently.
    pytest.param(
        lambda: lti.state_space(_eye(2), _ones(1, 4), D=torch.zeros((), dtype=torch.float32)),
        "A, D and x must share a dtype and a device",
        id="ss-D-dtype",
    ),
    pytest.param(
        lambda: lti.state_space_recursion(
            _eye(2).float(), _zeros(1, 2), _ones(1, 4), unroll_factor=1
        ),
        "A, zi and x must share a dtype and a device",
        id="recursion-A-dtype",
    ),
    # diag_state_space(x, L, V, Vinv, A), with A given alone.
    pytest.param(
        lambda: lti.diag_state_space(_ones(4), A=_eye(2)),
        "Input signal must be 2D or 3D",
        id="diag-x-1d",
    ),
    pytest.param(
        lambda: lti.diag_state_space(_ones(1, 4), A=_eye(2), C=_ones(2), out_idx=0),
        "C and out_idx cannot be used together",
        id="diag-C-and-out_idx",
    ),
    pytest.param(
        lambda: lti.diag_state_space(_ones(1, 4).bfloat16(), A=_eye(2).bfloat16()),
        "A can't be bfloat16: PyTorch has no complex dtype of its precision",
        id="diag-A-bfloat16",
    ),
    pytest.param(
        lambda: lti.diag_state_space(_ones(1, 4)),
        "Either L or A must be provided",
        id="diag-no-L-or-A",
    ),
    pytest.param(
        lambda: lti.diag_state_space(_ones(1, 4), L=_zeros(1, 1, 2)),
        "L must be a vector or a batch of vectors",
        id="diag-L-3d",
    ),
    # The model has x's dtype, and so has the decomposition, except that a real
    # A's may be complex.
    pytest.param(
        lambda: lti.diag_state_space(_ones(1, 4), L=_zeros(2), C=_ones(2) + 0j),
        "C and x must share a dtype and a device",
        id="diag-C-complex",
    ),
    pytest.param(
        lambda: lti.diag_state_space(
            torch.ones(1, 4, dtype=I64), L=torch.zeros(2, dtype=I64), V=torch.eye(2, dtype=I64)
        ),
        "x must be floating-point or complex with A, V or Vinv, got torch.int64",
        id="diag-integer-V",
    ),
    pytest.param(
        lambda: lti.diag_state_space(_ones(1, 4), A=_eye(2), V=_eye(2)),
        "V and Vinv need L",
        id="diag-V-without-L",
    ),
    pytest.param(
        lambda: lti.diag_state_space(_ones(1, 4), L=_zeros(2), V=_eye(2) + 0j),
        "L and V must share a dtype and a device",
        id="diag-V-dtype",
    ),
    pytest.param(
        lambda: lti.diag_state_space(_ones(1, 4), L=_zeros(2).float()),
        "L and x must share a dtype and a device",
        id="diag-L-dtype",
    ),
    pytest.param(
        lambda: lti.diag_state_space(
            _ones(1, 4), L=_zeros(2).to(torch.complex64), V=_eye(2).to(torch.complex64)
        ),
        "L and x must share a precision and a device",
        id="diag-L-precision",
    ),
    pytest.param(
        lambda: lti.diag_state_space(_ones(1, 4), A=_zeros(2)),
        "State matrix A must be 2D or 3D",
        id="diag-A-1d",
    ),
    pytest.param(
        lambda: lti.diag_state_space(_ones(1, 4), A=_zeros(2, 3)),
        "State matrix A must be square",
        id="diag-A-not-square",
    ),
    pytest.param(
        lambda: lti.diag_state_space(_ones(1, 4), A=_zeros(2, 2, 2)),
        "Batch size of A must match batch size of x",
        id="diag-A-batch-mismatch",
    ),
    # L a vector of M = 2 eigenvalues.
    pytest.param(
        lambda: lti.diag_state_space(_ones(1, 4), L=_zeros(2), V=_zeros(1, 2, 2)),
        "V must be 2D",
        id="diag-L-vector-V-3d",
    ),
    pytest.param(
        lambda: lti.diag_state_space(_ones(1, 4), L=_zeros(2), V=_eye(3)),
        "V must be square with size 2",
        id="diag-L-vector-V-wrong-size",
    ),
    pytest.param(
        lambda: lti.diag_state_space(_ones(1, 4), L=_zeros(2), Vinv=_zeros(1, 2, 2)),
        "Vinv must be 2D",
        id="diag-L-vector-Vinv-3d",
    ),
    pytest.param(
        lambda: lti.diag_state_space(_ones(1, 4), L=_zeros(2), Vinv=_eye(3)),
        "Vinv must be square with size 2",
        id="diag-L-vector-Vinv-wrong-size",
    ),
    pytest.param(
        lambda: lti.diag_state_space(_ones(1, 4, 2), L=_zeros(3)),
        "Last dimension of A must match last dimension of x",
        id="diag-3d-x-no-B-wrong-features",
    ),
    # zi is (M) or (B, M), here (2) or (1, 2)
    pytest.param(
        lambda: lti.diag_state_space(_ones(1, 4), L=_zeros(2), zi=_zeros(1, 2, 2)),
        "zi must be of shape",
        id="diag-zi-3d",
    ),
    # L a batch of 2 vectors of M = 3 eigenvalues.
    pytest.param(
        lambda: lti.diag_state_space(_ones(2, 4), L=_zeros(2, 3), V=_eye(3)),
        "V must be 3D",
        id="diag-L-batch-V-2d",
    ),
    pytest.param(
        lambda: lti.diag_state_space(_ones(2, 4), L=_zeros(2, 3), V=_zeros(2, 2, 2)),
        "V must be a batch of square matrices with size 3",
        id="diag-L-batch-V-wrong-size",
    ),
    pytest.param(
        lambda: lti.diag_state_space(_ones(2, 4), L=_zeros(2, 3), Vinv=_eye(3)),
        "Vinv must be 3D",
        id="diag-L-batch-Vinv-2d",
    ),
    pytest.param(
        lambda: lti.diag_state_space(_ones(2, 4), L=_zeros(2, 3), Vinv=_zeros(2, 2, 2)),
        "Vinv must be a batch of square matrices with size 3",
        id="diag-L-batch-Vinv-wrong-size",
    ),
    pytest.param(
        lambda: lti.diag_state_space(_ones(1, 4), L=_zeros(2), B=_ones(3), C=_ones(2)),
        "Input matrix B must be of shape",
        id="diag-route-B-wrong-shape",
    ),
    pytest.param(
        lambda: lti.diag_state_space(_ones(1, 4), L=_zeros(2), A=_eye(2)),
        "A takes no L",
        id="diag-L-with-A",
    ),
]


_MAT_CASES = [
    pytest.param(
        lambda: find_eigenvectors(_zeros(2), _zeros(2)),
        "Matrix A must be at least 2D",
        id="eigvecs-A-1d",
    ),
    pytest.param(
        lambda: find_eigenvectors(_eye(2), _zeros(())),
        "Eigenvalues must be at least 1D",
        id="eigvecs-eigenvalues-0d",
    ),
    pytest.param(
        lambda: find_eigenvectors(_zeros(2, 3), _zeros(3)),
        "Matrix A must be square",
        id="eigvecs-A-not-square",
    ),
    pytest.param(
        lambda: find_eigenvectors(_eye(2), _zeros(3)),
        "Eigenvalues must match the size of A",
        id="eigvecs-size-mismatch",
    ),
    pytest.param(
        lambda: companion(_zeros(())),
        "at least 1D",
        id="companion-a-0d",
    ),
    pytest.param(
        lambda: find_eigenvectors(_eye(2).float(), _zeros(2)),
        "A and eigenvalues must share a precision and a device",
        id="eigvecs-precision",
    ),
    pytest.param(
        lambda: matrix_power_accumulate(_zeros(2), 2),
        "at least 2 dimensions",
        id="power-A-1d",
    ),
    pytest.param(
        lambda: matrix_power_accumulate(_zeros(2, 3), 2),
        "must be square",
        id="power-A-not-square",
    ),
    pytest.param(
        lambda: matrices_cumdot(_eye(2)),
        "at least 3 dimensions",
        id="cumdot-A-2d",
    ),
    pytest.param(
        lambda: matrices_cumdot(_zeros(4, 2, 3)),
        "must have square matrices",
        id="cumdot-A-not-square",
    ),
    # vandermonde(poles): poles (*, M)
    pytest.param(
        lambda: vandermonde(_zeros(())),
        "poles must be at least 1-D",
        id="vandermonde-poles-0d",
    ),
    # confluent_vandermonde(poles, multiplicity): poles (*, U); multiplicity int32 or
    # int64 >= 1 of shape (U)
    pytest.param(
        lambda: confluent_vandermonde(_zeros(()), torch.ones((), dtype=torch.long)),
        "poles must be at least 1-D",
        id="confluent-poles-0d",
    ),
    pytest.param(
        lambda: confluent_vandermonde(torch.tensor([True, False]), torch.ones(2, dtype=torch.long)),
        "poles must be integer, floating-point or complex",
        id="confluent-poles-bool",
    ),
    pytest.param(
        lambda: confluent_vandermonde(_zeros(2), torch.ones(2, dtype=torch.uint8)),
        "multiplicity must be int32 or int64",
        id="confluent-multiplicity-dtype",
    ),
    pytest.param(
        lambda: confluent_vandermonde(_zeros(2), torch.ones(2, dtype=torch.long, device="meta")),
        "multiplicity must be on poles's device",
        id="confluent-multiplicity-device",
    ),
    pytest.param(
        lambda: confluent_vandermonde(_zeros(3, 2), torch.ones(3, 2, dtype=torch.long)),
        r"multiplicity must be of shape \(2,\)",
        id="confluent-multiplicity-shape",
    ),
    pytest.param(
        lambda: confluent_vandermonde(_zeros(2), torch.tensor([1, 0])),
        "multiplicity must be at least 1",
        id="confluent-multiplicity-below-1",
    ),
]


_NL_CASES = [
    pytest.param(
        lambda: newton_solve(
            lambda y, x: torch.tanh(0.5 * y + x), _ones(1, 3), _zeros(1), y0=_zeros(1, 3).float()
        ),
        "y0 and init must share a dtype and a device",
        id="newton_solve-y0-dtype",
    ),
    pytest.param(
        lambda: newton_solve(
            lambda y, x: torch.tanh(0.5 * y + x), _ones(1, 3), torch.zeros(1, dtype=torch.long)
        ),
        "init must be a real floating-point tensor",
        id="newton_solve-init-integer",
    ),
    pytest.param(
        lambda: newton_solve(lambda y, x: torch.tanh(0.5 * y + x), (), _zeros(1)),
        "x must be a Tensor or a non-empty tuple of Tensors, got",
        id="newton_solve-x-empty-tuple",
    ),
    pytest.param(
        lambda: newton_solve(lambda y, x: torch.tanh(0.5 * y + x), [_ones(1, 3)], _zeros(1)),
        "x must be a Tensor or a non-empty tuple of Tensors, got",
        id="newton_solve-x-list",
    ),
    pytest.param(
        lambda: newton_solve(lambda y, x: torch.tanh(0.5 * y + x), _ones(1, 3), _zeros(1).float()),
        "func must not return a dtype that promotes init's",
        id="newton_solve-x-above-init-precision",
    ),
]


_POLY_CASES = [
    pytest.param(
        lambda: polydiv(_ones(()), _ones(2)),
        "u and v must be at least 1D",
        id="u-0d",
    ),
    pytest.param(
        lambda: polydiv(_ones(2), _ones(3)),
        "must not exceed",
        id="v-degree-above-u",
    ),
    pytest.param(
        lambda: polydiv(_ones(3), _ones(())),
        "u and v must be at least 1D",
        id="v-0d",
    ),
    pytest.param(
        lambda: polydiv(_ones(3), _ones(0)),
        "v must have at least one coefficient",
        id="v-empty",
    ),
    pytest.param(
        lambda: polymul(_ones(()), _ones(2)),
        "a and b must be at least 1D",
        id="polymul-a-0d",
    ),
    pytest.param(
        lambda: polymul(_ones(0), _ones(2)),
        "a and b must have at least one coefficient",
        id="polymul-a-empty",
    ),
    pytest.param(
        lambda: polymul(_ones(3), _ones(())),
        "a and b must be at least 1D",
        id="polymul-b-0d",
    ),
    pytest.param(
        lambda: polydiv(_ones(3), _ones(2).float()),
        "u and v must share a dtype and a device",
        id="polydiv-dtype",
    ),
    pytest.param(
        lambda: polydiv(torch.tensor([1, 2, 3]), torch.tensor([1, 2])),
        "u must be floating-point or complex",
        id="polydiv-integer",
    ),
    pytest.param(
        lambda: polymul(_ones(2), _ones(2).float()),
        "a and b must share a dtype and a device",
        id="polymul-dtype",
    ),
]


_UTILS_CASES = [
    pytest.param(
        lambda: chain_functions(),
        "chain_functions needs at least one callable",
        id="chain_functions-empty",
    ),
]


def _group(name, cases):
    """The cases of one function, their ids prefixed with its group name."""
    return [pytest.param(*case.values, id=f"{name}-{case.id}", marks=case.marks) for case in cases]


@pytest.mark.parametrize(
    "call, match",
    [
        *_group("hmm", _HMM_CASES),
        *_group("kalman", _KALMAN_CASES),
        *_group("lpv-filtering", _LPV_FILTERING_CASES),
        *_group("lpv-recur", _LPV_RECUR_CASES),
        *_group("lpv-ssm", _LPV_SSM_CASES),
        *_group("lpv-utils", _LPV_UTILS_CASES),
        *_group("lti-filtering", _LTI_FILTERING_CASES),
        *_group("lti-interp", _LTI_INTERP_CASES),
        *_group("lti-recur", _LTI_RECUR_CASES),
        *_group("lti-ssm", _LTI_SSM_CASES),
        *_group("mat", _MAT_CASES),
        *_group("nl", _NL_CASES),
        *_group("poly", _POLY_CASES),
        *_group("utils", _UTILS_CASES),
    ],
)
def test_rejects_bad_arguments(call, match):
    with pytest.raises(ValueError, match=match):
        call()


# out_idx of lti.state_space, with 2 states and 4 steps: the other state-space functions
# call the same check. Its range check runs before the recursion, and a negative index
# counts from the end.
_A = torch.tensor([[0.5, 0.1], [0.0, 0.25]], dtype=F64)
_X = torch.arange(1.0, 9.0, dtype=F64).reshape(1, 4, 2)


@pytest.mark.parametrize(
    "out_idx",
    [5, torch.tensor(1)],
    ids=["out-of-range", "tensor"],
)
def test_rejects_bad_out_idx(out_idx):
    with pytest.raises(ValueError, match=r"out_idx must be None or an integer in \[-2, 2\)"):
        lti.state_space(_A, _X, out_idx=out_idx)


def test_negative_out_idx_counts_from_the_end():
    torch.testing.assert_close(
        lti.state_space(_A, _X, out_idx=-1), lti.state_space(_A, _X, out_idx=1)
    )


# The check where it runs besides lti.lfilter's shortcuts and delay_state_space,
# whose own tests cover it: the engine's matrix and scalar recursions, and
# lpv.lfilter's gain shortcut. 1.0 once ran as 1, and 1.5 on one step, which
# never uses it; 0.5 is a TypeError, as the type is checked first (#249).
_B = torch.tensor([1.0, 0.5], dtype=F64)


@pytest.mark.parametrize(
    ("unroll_factor", "steps"), [(1.0, 5), (1.5, 1), (0.5, 5)], ids=["1.0", "1.5", "0.5"]
)
@pytest.mark.parametrize(
    "call",
    [
        lambda u, T: lti.state_space(_eye(2) / 2, _ones(2, T, 2), unroll_factor=u),
        lambda u, T: lti.linear_recurrence(_zeros(()), _zeros(()), _ones(2, T), unroll_factor=u),
        lambda u, T: lpv.lfilter(
            _B[:1].expand(T, 1), _B[:0].expand(T, 0), _ones(2, T), unroll_factor=u
        ),
    ],
    ids=["recursion", "scalar-recursion", "lpv-lfilter-gain"],
)
def test_rejects_non_integer_unroll_factor(call, unroll_factor, steps):
    with pytest.raises(TypeError, match="unroll_factor must be None or an integer"):
        call(unroll_factor, steps)
