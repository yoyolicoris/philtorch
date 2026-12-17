import itertools
import math
from functools import reduce

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from scipy import signal
from scipy.optimize import linear_sum_assignment

from philtorch.lti import (
    cascade_ss,
    invresz,
    latc2ss,
    latc2tf,
    latcfilt,
    lfilter,
    pfefilt,
    poly2rc,
    rc2poly,
    residuez,
    sos2pfe,
    sos2ss,
    sos2tf,
    sos2zpk,
    sosfilt,
    ss2tf,
    ss2zpk,
    state_space,
    tf2latc,
    tf2sos,
    tf2ss,
    tf2zpk,
    unique_roots,
    zpk2sos,
    zpk2ss,
    zpk2tf,
)
from philtorch.lti.conversions import _assignment, _combinations

from .test_lti_sosfilt import _flat, _random_sos

F64 = torch.float64


def _ragged_rows() -> list[np.ndarray]:
    """Rows of 3, 1, 0 and 2 sections, with a real section and a section without poles."""
    np.random.seed(0)
    rows = [_random_sos(K=3), _random_sos(K=1), np.zeros((0, 5)), _random_sos(K=2)]
    rows[0][1, 3:] = [-0.8, 0.15]
    rows[3][0, 3:] = 0.0
    return rows


def _a(*poles: complex) -> np.ndarray:
    """The denominator coefficients without the leading 1 of a polynomial with these roots."""
    a = np.poly(poles)[1:]
    return a.real if np.allclose(a.imag, 0) else a


def _canonical(r: np.ndarray, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Order poles that SciPy's sort by magnitude leaves tied, such as a conjugate pair.

    Equal poles keep their order, which is that of their powers.
    """
    order = np.lexsort((np.round(p.imag, 4), np.round(p.real, 4)))
    return r[order], p[order]


def _delayed_residuez(b: np.ndarray, a: np.ndarray, **kwargs):
    """SciPy's residuez in the delayed form, with a = [1, a1, ...].

    The direct term is the first D samples of the impulse response, and the
    residues are SciPy's of the rest, H - k, advanced by D, which has no
    direct term.
    """
    D = max(len(b) - len(a) + 1, 0)
    if D == 0:
        return signal.residuez(b, a, **kwargs)
    k = signal.lfilter(b, a, np.eye(1, D)[0])
    rest = (b - np.convolve(k, a)[: len(b)])[D:]
    r, p, _ = signal.residuez(rest, a, **kwargs)
    return r, p, k


def _delayed_invresz(r: np.ndarray, p: np.ndarray, k: np.ndarray, **kwargs):
    """SciPy's invresz of the delayed form: k a, plus SciPy's numerator delayed by D."""
    b_rest, a = signal.invresz(r, p, [], **kwargs)
    D = len(k)
    b = np.zeros(len(r) + D, dtype=complex)
    if D:
        b += np.convolve(k, a)
    b[D : D + len(b_rest)] += b_rest
    return b, a


def _check_residuez(b: np.ndarray, a: np.ndarray, delayed_form: bool = False, **kwargs):
    """Compare residuez with SciPy, row by row when batched."""
    r, p, k = residuez(*map(torch.from_numpy, (b, a)), delayed_form=delayed_form, **kwargs)
    reference = _delayed_residuez if delayed_form else signal.residuez
    assert r.is_complex() and p.is_complex()
    b, a, r, p, k = (np.atleast_2d(t) for t in (b, a, r.numpy(), p.numpy(), k.numpy()))
    for i in range(len(r)):
        # an unbatched b or a is shared by the rows
        row_b, row_a = b[i if len(b) > 1 else 0], a[i if len(a) > 1 else 0]
        expected_r, expected_p, expected_k = reference(
            row_b, np.concatenate([[1.0], row_a]), **kwargs
        )
        got_r, got_p = _canonical(r[i], p[i])
        expected_r, expected_p = _canonical(expected_r, expected_p)
        np.testing.assert_allclose(got_p, expected_p, atol=1e-8)
        np.testing.assert_allclose(got_r, expected_r, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(k[i], expected_k, rtol=1e-6, atol=1e-8)


def _check_unique_roots(p: np.ndarray, tol: float, rtype: str):
    expected_u, expected_m = signal.unique_roots(p, tol=tol, rtype=rtype)
    u, m = unique_roots(torch.from_numpy(p), tol=tol, rtype=rtype)
    assert m.dtype == torch.int64
    np.testing.assert_allclose(u.numpy(), expected_u)
    np.testing.assert_array_equal(m.numpy(), expected_m)


@pytest.mark.parametrize("rtype", ["max", "min", "avg"])
def test_unique_roots_matches_scipy(rtype):
    # SciPy's docstring example
    _check_unique_roots(np.array([0, 1.3, 1.31, 2.8, 1.25, 2.2, 10.3]), 2e-2, rtype)
    # a chain a ~ b ~ c, with a and c farther apart than tol, is one group in
    # either order, which SciPy's greedy grouping splits
    for chain in ([0.0, 0.0015, 0.003, 1.0], [0.003, 0.0015, 0.0, 1.0]):
        _, m = unique_roots(torch.tensor(chain, dtype=F64), tol=2e-3, rtype=rtype)
        assert m.tolist() == [3, 1]
    # complex roots, compared by real part, then imaginary part
    z = np.array([0.5 + 0.3j, 0.5 - 0.3j, 0.5 + 0.3001j, 0.2j, 0.2 - 0.0004j, 0.5 - 0.2999j])
    _check_unique_roots(z, 1e-2, rtype)
    rng = np.random.default_rng(0)
    base = rng.standard_normal(5) + 1j * rng.standard_normal(5)
    z = np.concatenate([base, base + 1e-4, base - 1e-4j])[rng.permutation(15)]
    _check_unique_roots(z, 1e-3, rtype)
    _check_unique_roots(z.real.copy(), 1e-3, rtype)


def test_unique_roots_without_roots():
    u, m = unique_roots(torch.zeros(0, dtype=F64))
    assert u.shape == m.shape == (0,)


@pytest.mark.parametrize("rtype", ["min", "max", "avg"])
@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
def test_unique_roots_batched(rtype, dtype):
    rng = np.random.default_rng(1)
    base = rng.standard_normal((4, 6)).astype(dtype)
    if dtype is np.complex128:
        base = base + 1j * rng.standard_normal((4, 6))
    # each row repeats a different number of its roots, in a shuffled order
    shift = np.where(np.arange(4)[None] <= np.arange(4)[:, None], 1e-4, 1.0)
    p = np.stack([np.concatenate([base[b], base[b, :4] + shift[b]]) for b in range(4)])
    p = np.stack([row[rng.permutation(10)] for row in p])
    u, m, index = unique_roots(torch.from_numpy(p), rtype=rtype)
    assert u.dtype == torch.from_numpy(p).dtype
    assert m.dtype == index.dtype == torch.int64
    expected = [signal.unique_roots(row, rtype=rtype) for row in p]
    np.testing.assert_array_equal(index.numpy(), np.repeat(range(4), [len(e[0]) for e in expected]))
    np.testing.assert_allclose(u.numpy(), np.concatenate([e[0] for e in expected]))
    np.testing.assert_array_equal(m.numpy(), np.concatenate([e[1] for e in expected]))


@pytest.mark.parametrize("K", [1, 2, 3, 5])
@pytest.mark.parametrize("batched", [False, True])
def test_sos2tf_matches_scipy(K, batched):
    np.random.seed(K)
    sos = _random_sos(3, K=K) if batched else _random_sos(K=K)
    batch_index = torch.arange(3).repeat_interleave(K) if batched else None
    b, a = sos2tf(torch.from_numpy(sos.reshape(-1, 5)), batch_index)
    assert b.shape == (*sos.shape[:-2], 2 * K + 1)
    assert a.shape == (*sos.shape[:-2], 2 * K)
    rows = zip(
        sos.reshape(-1, K, 5), b.reshape(-1, 2 * K + 1).numpy(), a.reshape(-1, 2 * K).numpy()
    )
    for row, got_b, got_a in rows:
        expected_b, expected_a = signal.sos2tf(np.insert(row, 3, 1.0, axis=-1))
        np.testing.assert_allclose(got_b, expected_b, atol=1e-12)
        np.testing.assert_allclose(got_a, expected_a[1:], atol=1e-12)


@pytest.mark.parametrize("K", [1, 5])
def test_sos2ss_matches_sosfilt(K):
    np.random.seed(K)
    sos = torch.from_numpy(_random_sos(K=K))
    x, zi = torch.randn(4, 16, dtype=F64), torch.randn(4, K, 2, dtype=F64)
    A, B, C, D = sos2ss(sos)
    y, zf = state_space(A, x, B, C, D, zi=zi.flatten(1))
    expected, expected_zf = sosfilt(sos, x, zi=zi)
    torch.testing.assert_close(y, expected)
    torch.testing.assert_close(zf, expected_zf.flatten(1))


def test_sos2ss_ragged_rows_equal_sosfilt_with_batch_index():
    sos, batch_index = _flat(_ragged_rows(), interleave=True)
    x = torch.randn(4, 16, dtype=F64)
    A, B, C, D = sos2ss(sos, batch_index)
    assert A.shape == (4, 6, 6)
    expected = sosfilt(sos, x, batch_index=batch_index)
    torch.testing.assert_close(state_space(A, x, B, C, D), expected)


def test_sos2tf_ragged_rows_equal_each_row_alone_padded_with_zeros():
    rows = _ragged_rows()
    b, a = sos2tf(*_flat(rows, interleave=True))
    assert b.shape == (4, 7) and a.shape == (4, 6)
    for i, row in enumerate(rows):
        expected_b, expected_a = (
            sos2tf(torch.from_numpy(row))
            if len(row)
            else (torch.ones(1, dtype=F64), torch.zeros(0, dtype=F64))
        )
        torch.testing.assert_close(
            b[i], torch.nn.functional.pad(expected_b, (0, 7 - expected_b.numel()))
        )
        torch.testing.assert_close(
            a[i], torch.nn.functional.pad(expected_a, (0, 6 - expected_a.numel()))
        )


@pytest.mark.parametrize(
    "b_length, a",
    [
        (3, _a(0.5, -0.3, 0.2)),  # simple real poles
        (3, _a(0.6 + 0.2j, 0.6 - 0.2j, 0.1)),  # conjugate pair
        (3, _a(0.5 + 0.2j, 0.3 - 0.1j, -0.4j)),  # complex coefficients
        (5, _a(0.5, 0.5, 0.3)),  # repeated real poles
        (5, _a(0.3 + 0.4j, 0.3 - 0.4j, 0.3 + 0.4j, 0.3 - 0.4j, 0.7)),  # repeated complex poles
        (5, _a(0.5, 0.5, 0.3 + 0.4j, 0.3 - 0.4j, 0.3 + 0.4j, 0.3 - 0.4j)),  # both
        (3, _a(0.5, 0.2, 0.3 + 0.4j, 0.3 - 0.4j)),  # numerator shorter than the denominator
        (4, _a(0.5, 0.2, 0.3 + 0.4j, 0.3 - 0.4j)),  # as long as the denominator
        (5, _a(0.5, 0.2, 0.3 + 0.4j, 0.3 - 0.4j)),  # one longer: a constant k
        (9, _a(0.5, 0.5, 0.3 + 0.4j, 0.3 - 0.4j, 0.3 + 0.4j, 0.3 - 0.4j)),  # longer
    ],
)
@pytest.mark.parametrize("delayed_form", [False, True])
def test_residuez_matches_scipy(b_length, a, delayed_form):
    # rtype stays "avg": rounding splits a double pole by about 1e-8,
    # into two real roots or a conjugate pair, depending on the LAPACK build, and
    # "min" would choose among that noise
    rng = np.random.default_rng(b_length)
    b = rng.standard_normal(b_length)
    if np.iscomplexobj(a):
        b = b + 1j * rng.standard_normal(b_length)
    _check_residuez(b, a, delayed_form=delayed_form)


def test_residuez_triple_pole():
    # the roots of a triple pole are only known to about 1e-5, so "min" would
    # choose among noise; the average is stable
    b = np.random.default_rng(0).standard_normal(6)
    _check_residuez(b, _a(0.5, 0.5, 0.5, -0.2))


def test_residuez_batched_multiplicities():
    # one filter per row, each with a different multiplicity of the same order
    rows = [
        _a(0.5, 0.5, 0.3),
        _a(0.5, 0.4, 0.3),
        _a(0.5, 0.5, 0.5),
        _a(0.6, 0.3 + 0.4j, 0.3 - 0.4j),
    ]
    a = np.stack(rows)
    b = np.random.default_rng(0).standard_normal((4, 5))
    _check_residuez(b, a)
    # an unbatched b is shared by the rows, and so is an unbatched a
    _check_residuez(b[0], a)
    _check_residuez(b, a[0])
    r, p, k = residuez(torch.from_numpy(b), torch.from_numpy(a[0]))
    assert r.shape == p.shape == (4, 3)
    assert k.shape == (4, 2)


def test_residuez_orders_a_conjugate_pair_by_angle():
    # the solver returns real input's conjugates exactly, so their magnitudes tie
    a = torch.from_numpy(_a(0.3 + 0.4j, 0.3 - 0.4j))
    _, p, _ = residuez(torch.ones(1, dtype=F64), a)
    torch.testing.assert_close(p, torch.tensor([0.3 - 0.4j, 0.3 + 0.4j], dtype=torch.complex128))


@pytest.mark.parametrize("b_length", [2, 4])
def test_residuez_delayed_form_takes_a_pole_at_zero(b_length):
    # a first-order filter padded to second order: poles 0.5 and 0
    b = torch.arange(1.0, b_length + 1, dtype=F64)
    a = torch.tensor([-0.5, 0.0], dtype=F64)
    r, p, k = residuez(b, a, delayed_form=True)
    # the expansion's impulse response is the filter's
    # (NumPy's 0j ** 0 is 1, torch's is nan)
    h = (r.numpy()[:, None] * p.numpy()[:, None] ** np.arange(20)).sum(0).real
    h = np.concatenate([k.numpy(), h])[:20]
    x = np.eye(1, 20)[0]
    np.testing.assert_allclose(h, signal.lfilter(b.numpy(), [1.0, -0.5, 0.0], x), atol=1e-12)
    b_back, a_back = invresz(r, p, k, delayed_form=True)
    torch.testing.assert_close(b_back.real, b)
    torch.testing.assert_close(a_back.real, a)


def test_residuez_without_poles():
    b = torch.arange(3.0, dtype=F64)
    r, p, k = residuez(b, torch.zeros(0, dtype=F64))
    assert r.shape == p.shape == (0,)
    torch.testing.assert_close(k, b)


def _check_invresz(r, p, k, delayed_form: bool = False, **kwargs):
    r, p, k = (np.ascontiguousarray(x) for x in (r, p, k))  # SciPy's k has a negative stride
    b, a = invresz(*map(torch.from_numpy, (r, p, k)), delayed_form=delayed_form, **kwargs)
    reference = _delayed_invresz if delayed_form else signal.invresz
    expected_b, expected_a = reference(r, p, k, **kwargs)
    assert b.is_complex() and a.is_complex()
    assert b.shape[-1] == len(r) + len(k)
    # SciPy's numerator can be longer than ours by zeros, never shorter
    expected_b = np.pad(expected_b, (0, b.size(-1) - len(expected_b)))
    np.testing.assert_allclose(b.numpy(), expected_b, atol=1e-10)
    np.testing.assert_allclose(a.numpy(), expected_a[1:], atol=1e-10)


@pytest.mark.parametrize("b_length", [3, 6, 9])
@pytest.mark.parametrize(
    "a",
    [
        _a(0.5, -0.3, 0.2, 0.1),
        _a(0.5, 0.5, 0.3, -0.2),
        _a(0.5, 0.5, 0.3 + 0.4j, 0.3 - 0.4j, 0.3 + 0.4j, 0.3 - 0.4j),
    ],
)
@pytest.mark.parametrize("delayed_form", [False, True])
def test_invresz_matches_scipy_and_round_trips(b_length, a, delayed_form):
    rng = np.random.default_rng(b_length)
    b = rng.standard_normal(b_length)
    reference = _delayed_residuez if delayed_form else signal.residuez
    r, p, k = reference(b, np.concatenate([[1.0], a]))
    _check_invresz(r, p, k, delayed_form)

    # invresz(residuez(b, a)) is (b, a), a numerator shorter than a padded
    expansion = residuez(torch.from_numpy(b), torch.from_numpy(a), delayed_form=delayed_form)
    got_b, got_a = invresz(*expansion, delayed_form=delayed_form)
    np.testing.assert_allclose(got_a.numpy(), a, atol=1e-10)
    np.testing.assert_allclose(got_b.numpy(), np.pad(b, (0, got_b.size(-1) - b_length)), atol=1e-9)


@pytest.mark.parametrize("delayed_form", [False, True])
def test_invresz_keeps_a_long_direct_term_beside_a_growing_pole(delayed_form):
    # the fraction's response grows as 2^n, which would round the ones of k away
    _check_invresz(np.array([1.0]), np.array([2.0]), np.ones(60), delayed_form)


def test_invresz_batched():
    rows = [_a(0.5, 0.5, 0.3), _a(0.5, 0.4, 0.3), _a(0.5, 0.5, 0.5)]
    parts = [
        signal.residuez(np.random.default_rng(i).standard_normal(5), [1.0, *a])
        for i, a in enumerate(rows)
    ]
    r, p, k = (torch.from_numpy(np.stack([part[i] for part in parts])) for i in range(3))
    b, a = invresz(r, p, k)
    assert b.shape == (3, 5) and a.shape == (3, 3)
    for i, part in enumerate(parts):
        expected_b, expected_a = signal.invresz(*part)
        np.testing.assert_allclose(
            b[i].numpy(), np.pad(expected_b, (0, 5 - len(expected_b))), atol=1e-10
        )
        np.testing.assert_allclose(a[i].numpy(), expected_a[1:], atol=1e-10)
    # a shared k
    torch.testing.assert_close(invresz(r, p, k[0]), invresz(r, p, k[0].expand(3, -1)))


def test_invresz_groups_poles_by_the_previous_pole():
    # Each pole of the first three is within tol of the one before, but the
    # first and the third are not: one run of three, then a simple pole. The
    # run's value is the average of its members, 0.0015.
    p = np.array([0.0, 0.0015, 0.003, 1.0])
    r = np.array([1.0, 2.0, 3.0, 4.0])
    b, a = invresz(torch.from_numpy(r), torch.from_numpy(p), torch.zeros(0, dtype=F64), tol=2e-3)

    def poly(*roots):  # coefficients of the product of (1 - x w), ascending
        return reduce(np.convolve, [[1.0, -x] for x in roots])

    q = 0.0015
    denominator = poly(q, q, q, 1.0)
    # r1 / (1 - q w) + r2 / (1 - q w)^2 + r3 / (1 - q w)^3 + r4 / (1 - w)
    terms = [poly(q, q, 1.0), poly(q, 1.0), poly(1.0), poly(q, q, q)]
    numerator = sum(c * np.pad(t, (0, 4 - len(t))) for c, t in zip(r, terms))
    np.testing.assert_allclose(a.numpy(), denominator[1:], atol=1e-12)
    np.testing.assert_allclose(b.numpy(), numerator, atol=1e-12)


def test_invresz_without_poles():
    k = torch.arange(3.0, dtype=F64)
    b, a = invresz(torch.zeros(0, dtype=F64), torch.zeros(0, dtype=F64), k)
    assert a.shape == (0,)
    torch.testing.assert_close(b.real, k)


def _check_sos2pfe(sos: np.ndarray, atol: float):
    """Compare sos2pfe with SciPy's residue of the sections' product, row by row."""
    flat = torch.from_numpy(sos.reshape(-1, 5))
    r, p, g, batch_index, multiplicity = sos2pfe(
        flat,
        batch_index=torch.arange(sos.shape[0]).repeat_interleave(sos.shape[1])
        if sos.ndim == 3
        else None,
    )
    U = p.numel()
    assert p.shape == multiplicity.shape == (U,)
    assert r.shape == (int(multiplicity.sum()),)
    assert (batch_index is None) == (sos.ndim == 2)
    assert batch_index is None or batch_index.shape == (U,)
    assert g.shape == sos.shape[:-2]
    index = torch.zeros(U, dtype=torch.long) if batch_index is None else batch_index
    for b, (row, got_g) in enumerate(zip(sos.reshape(-1, sos.shape[-2], 5), g.numpy().ravel())):
        mine = index == b
        # each pole's residues, one entry per power: the pole is listed as often
        got_r = r[mine.repeat_interleave(multiplicity)].numpy()
        got_p = p[mine].repeat_interleave(multiplicity[mine]).numpy()
        if sos.dtype.kind != "c":
            # the half form lists one pole of each conjugate pair
            pair = got_p.imag != 0
            got_r = np.concatenate([got_r, got_r[pair].conj()])
            got_p = np.concatenate([got_p, got_p[pair].conj()])
        expected_r, expected_p, expected_k = signal.residue(
            *signal.sos2tf(np.insert(row, 3, 1.0, axis=-1))
        )
        got_r, got_p = _canonical(got_r, got_p)
        expected_r, expected_p = _canonical(expected_r, expected_p)
        np.testing.assert_allclose(got_p, expected_p, atol=atol)
        np.testing.assert_allclose(got_r, expected_r, rtol=atol, atol=atol)
        np.testing.assert_allclose(got_g, expected_k[0], rtol=1e-12)


def test_sos2pfe_matches_scipy_for_simple_poles():
    np.random.seed(0)
    sos = _random_sos(K=4)
    # a section with real poles, and an odd-order design, whose last section has a pole at 0
    sos[1, 3:] = [-0.8, 0.15]
    _check_sos2pfe(sos, 1e-8)
    _check_sos2pfe(np.delete(signal.butter(5, 0.2, output="sos"), 3, 1), 1e-8)
    _check_sos2pfe(_random_sos(K=3) + 0.2j * _random_sos(K=3), 1e-10)
    # a complex sos with a real pole, whose residue is complex
    _check_sos2pfe(np.array([[1.0, 1j, 0.0, -0.5, 0.0]]), 1e-12)


@pytest.mark.parametrize("rounding", [0.0, 1e-9])
def test_sos2pfe_lists_one_pole_of_a_conjugate_pair(monkeypatch, rounding):
    # CUDA's complex sqrt of a negative real has a real part that isn't 0 (2e-8 in complex64)
    sqrt = torch.sqrt
    monkeypatch.setattr(torch, "sqrt", lambda z: sqrt(z) + rounding)
    sos = torch.tensor([[1.0, 0.5, 0.2, -0.6, 0.45]], dtype=F64)
    r, p, g, _, multiplicity = sos2pfe(sos)
    assert p.shape == (1,) and p[0].imag > 0
    x = torch.randn(8, dtype=F64)
    torch.testing.assert_close(pfefilt(r, p, g, x, multiplicity=multiplicity), sosfilt(sos, x))


@pytest.mark.parametrize("dtype", [torch.float32, F64])
def test_sos2pfe_default_tol_merges_a_double_root_split_by_rounding(dtype):
    # (z - 0.7)^2, whose roots rounding splits by about sqrt(eps)
    _, p, _, _, multiplicity = sos2pfe(torch.tensor([[1.0, 0.3, 0.2, -1.4, 0.49]], dtype=dtype))
    assert p.shape == (1,)
    assert multiplicity.tolist() == [2]


def test_sos2pfe_matches_scipy_for_repeated_poles():
    double_real = [1.0, 0.5, -0.3, -1.0, 0.25]
    complex_pair = np.delete(signal.butter(2, 0.3, output="sos"), 3, 1)[0]
    _check_sos2pfe(np.stack([complex_pair, complex_pair, complex_pair, double_real]), 1e-10)


def test_sos2pfe_fir_section():
    # 1 + 2 / z + 3 / z^2: a double pole at 0 with residues 2 and 3
    r, p, g, batch_index, multiplicity = sos2pfe(
        torch.tensor([[1.0, 2.0, 3.0, 0.0, 0.0]], dtype=F64)
    )
    torch.testing.assert_close(r, torch.tensor([2.0, 3.0], dtype=torch.complex128))
    torch.testing.assert_close(p, torch.zeros(1, dtype=torch.complex128))
    torch.testing.assert_close(g, torch.tensor(1.0, dtype=F64))
    assert multiplicity.tolist() == [2] and batch_index is None


def test_sos2pfe_ragged_rows_equal_each_row_alone():
    rows = _ragged_rows()
    sos, batch_index = _flat(rows, interleave=True)
    r, p, g, index, multiplicity = sos2pfe(sos, batch_index=batch_index)
    assert g.shape == (4,)
    # the row without a section: no term and a gain of 1
    assert g[2] == 1 and (index != 2).all()
    for i, row in enumerate(rows):
        if not len(row):
            continue
        expected_r, expected_p, expected_g, _, expected_multiplicity = sos2pfe(
            torch.from_numpy(row)
        )
        torch.testing.assert_close(r[(index == i).repeat_interleave(multiplicity)], expected_r)
        torch.testing.assert_close(p[index == i], expected_p)
        torch.testing.assert_close(g[i], expected_g)
        assert (multiplicity[index == i] == expected_multiplicity).all()
    # in the order of the rows
    assert (index.diff() >= 0).all()


def test_sos2pfe_gives_no_term_for_the_padding_of_a_shorter_row():
    # one section among rows of 3: padded with identity sections, whose double
    # pole at 0 must not join a pole at 0 of a live section, which here is
    # a section without poles
    np.random.seed(0)
    live = np.array([[1.0, 2.0, 3.0, 0.0, 0.0]])
    rows = [_random_sos(K=3), live, _random_sos(K=3)]
    sos, batch_index = _flat(rows, interleave=True)
    r, p, g, index, multiplicity = sos2pfe(sos, batch_index=batch_index)
    expected_r, expected_p, _, _, expected_multiplicity = sos2pfe(torch.from_numpy(live))
    torch.testing.assert_close(r[(index == 1).repeat_interleave(multiplicity)], expected_r)
    torch.testing.assert_close(p[index == 1], expected_p)
    assert (multiplicity[index == 1] == expected_multiplicity).all()
    assert (index == 1).sum() == 1


def test_sos2pfe_batched_multiplicities():
    # one cascade per row, each with a different multiplicity of the same order
    double = [1.0, 0.5, -0.3, -1.0, 0.25]
    pair = np.delete(signal.butter(2, 0.3, output="sos"), 3, 1)[0]
    other = [0.7, 0.1, 0.2, -0.3, 0.02]
    sos = np.stack([[double, double], [double, other], [pair, pair], [pair, other]])
    _check_sos2pfe(sos, 1e-10)


@pytest.mark.parametrize(
    "design, atol",
    [
        (lambda: signal.butter(24, 0.2, output="sos"), 5e-10),
        (lambda: signal.cheby1(24, 1, 0.2, output="sos"), 1e-11),
        # poles 1.2e-4 apart, which SciPy's tol of 1e-3 would merge
        (lambda: signal.ellip(24, 0.1, 100, 0.05, output="sos"), 1e-12),
    ],
)
def test_sos2pfe_impulse_response_matches_sosfilt(design, atol):
    sos = torch.from_numpy(np.delete(design(), 3, 1))
    r, p, g, batch_index, multiplicity = sos2pfe(sos)
    x = torch.eye(1, 200, dtype=F64)[0]
    h = pfefilt(r, p, g, x, batch_index=batch_index, multiplicity=multiplicity)
    expected = sosfilt(sos, torch.eye(1, 200, dtype=F64)[0])
    assert ((h - expected).abs().max() / expected.abs().max()).item() < atol


def test_sos2pfe_groups_a_cluster_of_conjugate_pairs_symmetrically():
    # pairs 0.5 +- 0.0004j and 0.5006 +- 0.0008j: each pole of the second is
    # within tol of the first's on its side, which are within tol of each
    # other, so the four are one group, its own conjugate, with a real pole
    poles = [0.5 + 0.0004j, 0.5006 + 0.0008j]
    sos = torch.tensor([[1.0, 0.3, 0.2, -2 * q.real, abs(q) ** 2] for q in poles], dtype=F64)
    r, p, g, _, multiplicity = sos2pfe(sos, tol=1e-3)
    assert p.shape == (1,) and p[0].imag == 0
    assert multiplicity.tolist() == [4]


# Input and output sizes between the stages of a cascade, 0 for a scalar signal; the sizes of
# the stages' states follow.
_CASCADES = {
    1: ([0, 0], [3]),
    2: ([2, 0, 3], [2, 3]),
    5: ([0, 2, 0, 3, 1, 0], [2, 3, 1, 4, 2]),
}


def _random_stage(M: int, F: int, P: int, lead: tuple[int, ...]):
    """A stable stage with A (M, M), B (M, F), C (P, M) and D (P, F), a size of 0 dropping its
    dimension, and `lead` batch dimensions."""
    A = torch.randn((*lead, M, M), dtype=F64)
    A = A * (0.8 / torch.linalg.eigvals(A).abs().amax(-1))[..., None, None]
    B = torch.randn((*lead, M, *([F] if F else [])), dtype=F64)
    C = torch.randn((*lead, *([P] if P else []), M), dtype=F64)
    D = torch.randn((*lead, *([P] if P else []), *([F] if F else [])), dtype=F64)
    return A, B, C, D


@pytest.mark.parametrize(("K", "batched"), [(1, False), (2, False), (5, True)])
def test_cascade_ss_matches_the_stages_in_series(K, batched):
    torch.manual_seed(K)
    sizes, orders = _CASCADES[K]
    # more signals than any size, so that no shape of a stage reads as another
    batch, steps = 5, 12
    lead = (batch,) if batched else ()
    stages = [
        _random_stage(M, F, P, lead) for M, F, P in zip(orders, sizes[:-1], sizes[1:], strict=True)
    ]
    zi = torch.randn(batch, sum(orders), dtype=F64)
    x = torch.randn(batch, steps, *([sizes[0]] if sizes[0] else []), dtype=F64)

    A, B, C, D = cascade_ss(*zip(*stages))
    y, zf = state_space(A, x, B, C, D, zi=zi)

    expected, finals = x, []
    for stage, z in zip(stages, zi.split(orders, 1), strict=True):
        expected, final = state_space(stage[0], expected, *stage[1:], zi=z)
        finals.append(final)
    torch.testing.assert_close(y, expected)
    torch.testing.assert_close(zf, torch.cat(finals, 1))


def _random_k(*lead: int, M: int, dtype: torch.dtype) -> torch.Tensor:
    """Reflection coefficients of shape (*lead, M) with |k| < 0.9."""
    if dtype.is_complex:
        k = 0.9 * torch.rand(*lead, M, dtype=F64) * torch.exp(2j * torch.pi * torch.rand(*lead, M))
    else:
        k = 0.9 * (2 * torch.rand(*lead, M, dtype=F64) - 1)
    return k.to(dtype)


@pytest.mark.parametrize(("dtype", "batched"), [(torch.complex128, False), (F64, True)])
def test_rc2poly_and_poly2rc_are_inverse(dtype, batched):
    torch.manual_seed(0)
    k = _random_k(*([3] if batched else []), M=5, dtype=dtype)
    torch.testing.assert_close(poly2rc(rc2poly(k)), k)


# a one-tap all-pole v, a short v, a full v and a long v, for M = 4
@pytest.mark.parametrize("L", [1, 3, 5, 7])
def test_latc2tf_matches_latcfilt(L):
    torch.manual_seed(0)
    M, N = 4, 30
    k = _random_k(M=M, dtype=torch.complex128)
    v = torch.randn(L, dtype=torch.complex128)
    b, a = latc2tf(k, v)
    assert (b.shape, a.shape) == ((L,), (M,))
    x = torch.randn(N, dtype=torch.complex128)
    y = signal.lfilter(b.numpy(), np.r_[1.0, a.numpy()], x.numpy())
    np.testing.assert_allclose(y, latcfilt(k, v, x).numpy(), atol=1e-10)


# a short v, a full v and a long v, for M = 4
@pytest.mark.parametrize("L", [3, 5, 7])
def test_tf2latc_recovers_the_lattice_and_the_ladder(L):
    torch.manual_seed(0)
    M = 4
    k = _random_k(M=M, dtype=torch.complex128)
    v = torch.randn(L, dtype=torch.complex128)
    k2, v2 = tf2latc(*latc2tf(k, v))
    torch.testing.assert_close(k2, torch.cat([k, k.new_zeros(max(L - 1 - M, 0))]))
    torch.testing.assert_close(v2, v)


def test_tf2latc_recovers_a_batched_ladder_of_a_shared_lattice():
    torch.manual_seed(0)
    M = 4
    k = _random_k(M=M, dtype=F64)
    v = torch.randn(3, M + 1, dtype=F64)
    k2, v2 = tf2latc(*latc2tf(k, v))
    torch.testing.assert_close(k2, k.expand(3, M))
    torch.testing.assert_close(v2, v)


@pytest.mark.parametrize(("M_b", "M_k"), [(2, 5), (7, 5)], ids=["short-b", "long-b"])
def test_tf2latc_returns_a_tap_per_numerator_coefficient_and_pads_k_with_zeros(M_b, M_k):
    torch.manual_seed(0)
    a = rc2poly(_random_k(M=M_k, dtype=F64))
    b = torch.randn(M_b + 1, dtype=F64)
    k, v = tf2latc(b, a)
    assert (k.shape, v.shape) == ((max(M_k, M_b),), (M_b + 1,))
    assert not k[M_k:].any()
    b2, a2 = latc2tf(k, v)
    torch.testing.assert_close(b2, b)
    torch.testing.assert_close(a2, torch.cat([a, a.new_zeros(max(M_b - M_k, 0))]))


def _state_space_response(A, B, C, D, z):
    """C (zI - A)^-1 B + D at the points z, for an unbatched model."""
    eye = torch.eye(A.size(-1), dtype=A.dtype)
    h = torch.linalg.solve(z[:, None, None] * eye - A, B.expand(z.numel(), -1))
    return (h * C).sum(-1) + D


def _tf_response(b, a, z):
    """B(z) / A(z) at the points z, for b and a as lfilter takes them."""
    a = F.pad(a, (1, 0), value=1)

    def poly(c):
        return (c * z[:, None] ** -torch.arange(c.size(-1))).sum(-1)

    return poly(b) / poly(a)


# a one-tap all-pole v, a short v, a full v and a long v, for M = 4
@pytest.mark.parametrize("L", [1, 3, 5, 7])
def test_latc2ss_has_the_transfer_function_of_latc2tf(L):
    torch.manual_seed(0)
    k = _random_k(M=4, dtype=torch.complex128)
    v = torch.randn(L, dtype=torch.complex128)
    z = torch.exp(2j * torch.pi * torch.rand(16, dtype=F64))
    torch.testing.assert_close(
        _state_space_response(*latc2ss(k, v), z), _tf_response(*latc2tf(k, v), z)
    )


def test_normalised_latc2ss_is_the_plain_lattice_with_a_rescaled_ladder():
    # v_m times the product of c_i for i = m + 1, ..., M', with M = 4 and M' = M_b = 5
    torch.manual_seed(0)
    k = _random_k(M=4, dtype=torch.complex128)
    v = torch.randn(6, dtype=torch.complex128)
    c = F.pad((1 - k.abs() ** 2).sqrt(), (0, 1), value=1)
    scale = F.pad(c.flip(-1).cumprod(-1).flip(-1), (0, 1), value=1)
    z = torch.exp(2j * torch.pi * torch.rand(16, dtype=F64))
    torch.testing.assert_close(
        _state_space_response(*latc2ss(k, v, normalised=True), z),
        _state_space_response(*latc2ss(k, v * scale), z),
    )


@pytest.mark.filterwarnings("ignore:ComplexHalf support is experimental")
@pytest.mark.parametrize("dtype", [torch.float16, torch.complex32])
def test_lattice_conversions_in_half_precision_are_single_precision_results_cast_back(dtype):
    torch.manual_seed(0)
    M = 4
    full = torch.complex64 if dtype == torch.complex32 else torch.float32
    k = _random_k(M=M, dtype=dtype)
    v = torch.randn(M + 1, dtype=full).to(dtype)
    b, a = latc2tf(k, v)
    kf, vf, bf, af = k.to(full), v.to(full), b.to(full), a.to(full)
    cases = [
        ((rc2poly(k),), (rc2poly(kf),)),
        ((poly2rc(a),), (poly2rc(af),)),
        ((b, a), latc2tf(kf, vf)),
        (tf2latc(b, a), tf2latc(bf, af)),
        (latc2ss(k, v), latc2ss(kf, vf)),
        (latc2ss(k, v, True), latc2ss(kf, vf, True)),
    ]
    for half, single in cases:
        _assert_single_precision_cast_back(half, single, dtype)


@pytest.mark.filterwarnings("ignore:ComplexHalf support is experimental")
@pytest.mark.filterwarnings("ignore:BComplex32 support is experimental")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.complex32])
def test_partial_fraction_conversions_in_half_precision_are_single_precision_results_cast_back(
    dtype,
):
    torch.manual_seed(0)
    full = torch.complex64 if dtype == torch.complex32 else torch.float32
    out = dtype.to_complex()

    def rand(*shape):
        return torch.randn(shape, dtype=full).to(dtype)

    b, a = rand(7), 0.3 * rand(4)
    _assert_single_precision_cast_back(
        residuez(b, a), residuez(b.to(full), a.to(full)), [out, out, dtype]
    )

    r, p, k = rand(4), 0.5 * rand(4), rand(3)
    _assert_single_precision_cast_back(
        invresz(r, p, k), invresz(r.to(full), p.to(full), k.to(full)), [out, out]
    )

    sos = rand(3, 5)
    sos[:, 3:] *= 0.5
    _assert_single_precision_cast_back(
        sos2pfe(sos)[:3], sos2pfe(sos.to(full))[:3], [out, out, dtype]
    )


@pytest.mark.filterwarnings("ignore:BComplex32 support is experimental")
@pytest.mark.skipif(
    torch.bfloat16.to_complex() == torch.complex64,
    reason="bfloat16's complex dtype is complex64 in this PyTorch",
)
def test_bfloat16_residues_and_poles_convert_back():
    # bcomplex32 residues and poles take a bfloat16 direct term
    b, a = torch.tensor([1.0, 0.5, 0.25]).bfloat16(), torch.tensor([-0.5, 0.06]).bfloat16()
    b2, a2 = invresz(*residuez(b, a))
    assert (b2.dtype, a2.dtype) == (torch.bcomplex32, torch.bcomplex32)


def _half_and_single(shape):
    """A random float16 tensor and the float32 tensor equal to it."""
    half = torch.randn(shape).half()
    return half, half.float()


def _assert_single_precision_cast_back(half, single, dtypes):
    """Assert that the results ``half`` have the dtypes ``dtypes`` (one dtype for all, or a
    list) and are the single-precision results ``single`` rounded once."""
    if not isinstance(dtypes, list):
        dtypes = [dtypes] * len(single)
    assert [t.dtype for t in half] == dtypes
    for h, s in zip(half, single):
        torch.testing.assert_close(h, s.to(h.dtype), atol=0, rtol=0)


@pytest.mark.parametrize("convert", [sos2tf, sos2ss])
def test_sos_conversions_in_half_precision_are_single_precision_results_cast_back(convert):
    torch.manual_seed(0)
    sos, sos_single = _half_and_single((7, 5))
    _assert_single_precision_cast_back(convert(sos), convert(sos_single), torch.float16)


def test_cascade_ss_in_half_precision_is_the_single_precision_result_cast_back():
    torch.manual_seed(0)
    K, M = 6, 3
    shapes = ((M, M), (M,), (M,), ())
    models = [[_half_and_single(shape) for shape in shapes] for _ in range(K)]
    half = cascade_ss(*([m[i][0] for m in models] for i in range(4)))
    single = cascade_ss(*([m[i][1] for m in models] for i in range(4)))
    _assert_single_precision_cast_back(half, single, torch.float16)


def test_unique_roots_in_half_precision_is_the_single_precision_result_cast_back():
    torch.manual_seed(0)
    p = torch.randn(3, 64).half()
    _assert_single_precision_cast_back(
        unique_roots(p, tol=0.3, rtype="avg"),
        unique_roots(p.float(), tol=0.3, rtype="avg"),
        [torch.float16, torch.int64, torch.int64],
    )


def test_lattice_conversions_of_an_empty_batch_are_outside_the_autograd_graph():
    k = torch.zeros(3, dtype=F64, requires_grad=True)
    v = torch.zeros(0, 4, dtype=F64, requires_grad=True)
    outputs = latc2tf(k, v)
    assert [out.shape for out in outputs] == [(0, 4), (0, 3)]
    assert not any(out.requires_grad for out in outputs)


def test_latc2ss_and_latcfilt_keep_an_empty_batch_in_the_autograd_graph():
    k = torch.zeros(3, dtype=F64, requires_grad=True)
    v = torch.zeros(0, 4, dtype=F64, requires_grad=True)
    model = latc2ss(k, v)
    assert [t.shape for t in model] == [(0, 3, 3), (0, 3), (0, 3), (0,)]
    assert all(t.requires_grad for t in model)
    assert latcfilt(k, v, torch.zeros(0, 5, dtype=F64)).requires_grad


def test_lattice_conversions_with_no_stages():
    k = torch.zeros(0, dtype=F64)
    assert rc2poly(k).shape == (0,)
    assert poly2rc(k).shape == (0,)
    b, a = latc2tf(k, torch.tensor([2.0], dtype=F64))
    assert (b.tolist(), a.shape) == ([2.0], (0,))
    b, a = latc2tf(k, torch.tensor([2.0, 3.0], dtype=F64))
    assert (b.tolist(), a.shape) == ([2.0, 3.0], (0,))
    k2, v = tf2latc(torch.tensor([2.0], dtype=F64), k)
    assert (k2.shape, v.tolist()) == ((0,), [2.0])
    k2, v = tf2latc(torch.tensor([2.0, 3.0], dtype=F64), k)
    assert (k2.tolist(), v.tolist()) == ([0.0], [2.0, 3.0])
    A, B, C, D = latc2ss(k, torch.tensor([2.0], dtype=F64))
    assert (A.shape, B.shape, C.shape, D.tolist()) == ((0, 0), (0,), (0,), 2.0)


def _assert_roots_close(actual, expected, atol=1e-8):
    """Assert that two lists of roots agree up to their order; ``inf`` matches ``inf``."""
    actual, expected = np.asarray(actual, np.complex128), np.asarray(expected, np.complex128)
    assert actual.shape == expected.shape
    if actual.size == 0:
        return
    sentinel = 1e9
    actual = np.where(np.isinf(actual), sentinel, actual)
    expected = np.where(np.isinf(expected), sentinel, expected)
    cost = np.abs(actual[:, None] - expected[None, :])
    rows, cols = linear_sum_assignment(cost)
    assert cost[rows, cols].max() <= atol, cost[rows, cols].max()


def _finite(z: torch.Tensor) -> np.ndarray:
    return z[~z.isinf()].numpy()


def _conjugate_roots(rng, n_real: int, n_complex: int, *lead: int, scale: float = 1.0):
    """Roots of a real filter of shape (*lead, n_real + 2 * n_complex), in a shuffled order:
    n_real real roots and n_complex conjugate pairs, all inside the circle of radius ``scale``.

    Real when there is no pair, so that real tensors reach the function too.
    """
    real = rng.uniform(-1, 1, (*lead, n_real)) * scale
    if n_complex == 0:
        return rng.permuted(real, axis=-1)
    modulus = rng.uniform(0.1, 1, (*lead, n_complex)) * scale
    pairs = modulus * np.exp(1j * rng.uniform(0.1, 3.0, (*lead, n_complex)))
    return rng.permuted(np.concatenate([real, pairs, pairs.conj()], axis=-1), axis=-1)


def _random_filter(rng, M_b: int, M: int, *lead: int):
    """A random real filter as float64 tensors (b, a): a numerator of shape (*lead, M_b + 1)
    and the denominator of shape (*lead, M) without its leading 1, whose poles are inside the
    circle of radius 0.9, conjugate pairs and, for an odd M, a real one.

    ``rng`` is a NumPy generator or a seed.
    """
    rng = np.random.default_rng(rng)
    poles = _conjugate_roots(rng, M % 2, M // 2, *lead, scale=0.9)
    a = [np.atleast_1d(np.poly(row)).real[1:] for row in poles.reshape(int(np.prod(lead)), M)]
    return (
        torch.from_numpy(rng.standard_normal((*lead, M_b + 1))),
        torch.from_numpy(np.stack(a).reshape(*lead, M)),
    )


def _scipy_tf2zpk(b: torch.Tensor, a: torch.Tensor):
    """SciPy's zeros, poles and gain of one filter."""
    with np.errstate(all="ignore"):
        return signal.tf2zpk(b.numpy(), np.r_[1.0, a.numpy()])


@pytest.mark.parametrize(("M_b", "M"), [(0, 3), (1, 1), (3, 3), (5, 2), (2, 6), (4, 0)])
def test_tf2zpk_matches_scipy(M_b, M):
    b, a = _random_filter(M_b * 10 + M, M_b, M)
    z, p, k = tf2zpk(b, a)
    assert (z.shape, p.shape, k.shape) == ((M_b,), (M,), ())
    assert (z.dtype, p.dtype, k.dtype) == (torch.complex128, torch.complex128, F64)
    expected_z, expected_p, expected_k = _scipy_tf2zpk(b, a)
    _assert_roots_close(z.numpy(), expected_z)
    _assert_roots_close(p.numpy(), expected_p)
    assert k.item() == pytest.approx(expected_k)


def test_tf2zpk_batched_rows_equal_each_row_alone():
    b, a = _random_filter(0, 3, 5, 4)
    z, p, k = tf2zpk(b, a)
    assert (z.shape, p.shape, k.shape) == ((4, 3), (4, 5), (4,))
    for i in range(4):
        row = tf2zpk(b[i], a[i])
        torch.testing.assert_close(z[i], row[0])
        torch.testing.assert_close(p[i], row[1])
        torch.testing.assert_close(k[i], row[2])


@pytest.mark.parametrize("batched", ["b", "a"])
def test_tf2zpk_shares_an_unbatched_argument_with_the_batch(batched):
    b, a = _random_filter(0, 3, 4, 3)
    b0, a0 = _random_filter(1, 3, 4)
    b, a = (b, a0) if batched == "b" else (b0, a)
    z, p, k = tf2zpk(b, a)
    assert (z.shape, p.shape, k.shape) == ((3, 3), (3, 4), (3,))
    for i in range(3):
        row = tf2zpk(b[i] if b.dim() == 2 else b, a[i] if a.dim() == 2 else a)
        torch.testing.assert_close(z[i], row[0])
        torch.testing.assert_close(p[i], row[1])
        torch.testing.assert_close(k[i], row[2])


def test_tf2zpk_complex_coefficients_match_scipy():
    rng = np.random.default_rng(0)
    b = torch.from_numpy(rng.standard_normal(4) + 1j * rng.standard_normal(4))
    a = torch.from_numpy(0.3 * (rng.standard_normal(3) + 1j * rng.standard_normal(3)))
    z, p, k = tf2zpk(b, a)
    assert (z.dtype, p.dtype, k.dtype) == (torch.complex128,) * 3
    expected_z, expected_p, expected_k = _scipy_tf2zpk(b, a)
    _assert_roots_close(z.numpy(), expected_z)
    _assert_roots_close(p.numpy(), expected_p)
    assert k.item() == pytest.approx(expected_k)


def test_tf2zpk_single_precision_roots_are_complex64():
    b, a = _random_filter(0, 3, 2)
    z, p, k = tf2zpk(b.float(), a.float())
    assert (z.dtype, p.dtype, k.dtype) == (torch.complex64, torch.complex64, torch.float32)


@pytest.mark.filterwarnings("ignore:Badly conditioned filter coefficients")
@pytest.mark.parametrize("leading", [1, 2, 3])
def test_tf2zpk_leading_zeros_of_b_are_zeros_at_infinity(leading):
    b, a = _random_filter(leading, 5, 3)
    b[:leading] = 0.0
    z, p, k = tf2zpk(b, a)
    assert z.shape == (5,)
    assert z.isinf().sum() == leading
    assert z[5 - leading :].isinf().all()  # listed last
    # SciPy trims them: it keeps the finite zeros and the first nonzero coefficient
    expected_z, expected_p, expected_k = _scipy_tf2zpk(b, a)
    _assert_roots_close(_finite(z), expected_z)
    _assert_roots_close(p.numpy(), expected_p)
    assert k.item() == pytest.approx(expected_k)
    assert k.item() == b[leading].item()


def test_tf2zpk_zeros_at_infinity_are_complex_inf_with_zero_imaginary_part():
    z, _, _ = tf2zpk(torch.tensor([0.0, 0.0, 1.0, 2.0], dtype=F64), torch.zeros(1, dtype=F64))
    assert torch.isposinf(z.real[1:]).all()
    assert (z.imag[1:] == 0).all()
    assert torch.isfinite(z[0])


def test_tf2zpk_rows_with_different_numbers_of_leading_zeros_equal_each_row_alone():
    b, a = _random_filter(0, 5, 3, 6)
    for row, leading in enumerate([0, 1, 2, 3, 4, 5]):
        b[row, :leading] = 0.0
    z, p, k = tf2zpk(b, a)
    assert z.isinf().sum(-1).tolist() == [0, 1, 2, 3, 4, 5]
    for row in range(6):
        alone = tf2zpk(b[row], a[row])
        torch.testing.assert_close(z[row], alone[0], equal_nan=True)
        torch.testing.assert_close(k[row], alone[2])


def test_tf2zpk_zeros_at_infinity_beside_finite_zeros_at_the_origin():
    # b = z^-2 (1 + 2 z^-1 + 0 z^-2 + 0 z^-3): the finite zeros are -2, 0, 0
    b = torch.tensor([0.0, 0.0, 1.0, 2.0, 0.0, 0.0], dtype=F64)
    z, _, k = tf2zpk(b, torch.tensor([0.25], dtype=F64))
    assert k.item() == 1.0
    assert z.isinf().sum() == 2
    _assert_roots_close(_finite(z), [-2.0, 0.0, 0.0], atol=1e-12)


def test_tf2zpk_an_all_zero_numerator_has_a_zero_gain_and_zeros_at_infinity():
    z, p, k = tf2zpk(torch.zeros(2, 4, dtype=F64), torch.full((2, 2), 0.1, dtype=F64))
    assert z.isinf().all()
    assert (k == 0).all()
    assert torch.isfinite(p).all()


def test_tf2zpk_without_a_numerator_order_or_a_denominator_order():
    z, p, k = tf2zpk(torch.tensor([2.0], dtype=F64), torch.tensor([0.5], dtype=F64))
    assert z.shape == (0,) and k.item() == 2.0
    _assert_roots_close(p.numpy(), [-0.5])
    z, p, k = tf2zpk(torch.tensor([1.0, 0.0, -0.25], dtype=F64), torch.zeros(0, dtype=F64))
    assert p.shape == (0,)
    _assert_roots_close(z.numpy(), [0.5, -0.5])


@pytest.mark.parametrize(
    ("b_shape", "a_shape"), [((0, 4), (0, 3)), ((0, 4), (3,)), ((4,), (0, 3)), ((2, 1), (2, 0))]
)
def test_tf2zpk_of_empty_batches_and_empty_polynomials_has_empty_results(b_shape, a_shape):
    b, a = torch.ones(b_shape, dtype=F64), torch.ones(a_shape, dtype=F64)
    z, p, k = tf2zpk(b, a)
    B = max(s[0] for s in (b_shape, a_shape) if len(s) == 2)
    assert (z.shape, p.shape, k.shape) == ((B, b_shape[-1] - 1), (B, a_shape[-1]), (B,))


def test_tf2zpk_gradients_are_finite_at_zeros_at_infinity_and_an_all_zero_row():
    b = torch.tensor(
        [[0.0, 0.0, 1.0, 2.0, 3.0], [1.0, 2.0, 3.0, 4.0, 5.0], [0.0, 0.0, 0.0, 0.0, 0.0]],
        dtype=F64,
        requires_grad=True,
    )
    a = torch.tensor([[0.2, 0.1, 0.05]] * 3, dtype=F64, requires_grad=True)
    z, p, k = tf2zpk(b, a)
    loss = z[~z.isinf()].abs().sum() + p.abs().sum() + k.sum()
    loss.backward()
    assert torch.isfinite(b.grad).all() and torch.isfinite(a.grad).all()


@pytest.mark.parametrize(("M_b", "M"), [(0, 3), (1, 1), (3, 3), (5, 2), (2, 6), (4, 0), (0, 0)])
def test_zpk2tf_matches_scipy(M_b, M):
    rng = np.random.default_rng(M_b * 10 + M)
    z = rng.standard_normal(M_b) + 1j * rng.standard_normal(M_b)
    p = 0.8 * rng.random(M) * np.exp(2j * np.pi * rng.random(M))
    k = 1.5
    b, a = zpk2tf(torch.from_numpy(z), torch.from_numpy(p), torch.tensor(k, dtype=F64))
    assert (b.shape, a.shape) == ((M_b + 1,), (M,))
    assert (b.dtype, a.dtype) == (torch.complex128, torch.complex128)
    expected_b, expected_a = signal.zpk2tf(z, p, k)
    # SciPy keeps the leading coefficients of a longer numerator and trims a zero imaginary part
    np.testing.assert_allclose(
        b.numpy(), np.pad(expected_b, (M_b + 1 - len(expected_b), 0)), atol=1e-12
    )
    np.testing.assert_allclose(
        a.numpy(), np.pad(expected_a, (M + 1 - len(expected_a), 0))[1:], atol=1e-12
    )


def test_zpk2tf_of_conjugate_roots_equals_scipy_with_real_coefficients():
    z = np.array([0.5 + 0.3j, 0.5 - 0.3j, -0.2])
    p = np.array([0.7, 0.4j, -0.4j, -0.1])
    b, a = zpk2tf(
        torch.from_numpy(z).to(torch.complex128), torch.from_numpy(p), torch.tensor(2.0, dtype=F64)
    )
    expected_b, expected_a = signal.zpk2tf(z, p, 2.0)
    np.testing.assert_allclose(b.real.numpy(), expected_b, atol=1e-12)
    np.testing.assert_allclose(a.real.numpy(), expected_a[1:], atol=1e-12)
    assert b.imag.abs().max() < 1e-12 and a.imag.abs().max() < 1e-12


def test_zpk2tf_batched_rows_equal_each_row_alone():
    torch.manual_seed(0)
    z, p, k = (
        torch.randn(4, 3, dtype=F64),
        0.5 * torch.randn(4, 5, dtype=F64),
        torch.randn(4, dtype=F64),
    )
    b, a = zpk2tf(z, p, k)
    assert (b.shape, a.shape) == ((4, 4), (4, 5))
    for i in range(4):
        row = zpk2tf(z[i], p[i], k[i])
        torch.testing.assert_close(b[i], row[0])
        torch.testing.assert_close(a[i], row[1])


@pytest.mark.parametrize("shared", ["z", "p", "k", "zp", "zk", "pk"])
def test_zpk2tf_shares_unbatched_arguments_with_the_batch(shared):
    torch.manual_seed(1)
    full = [
        torch.randn(3, 2, dtype=F64),
        0.5 * torch.randn(3, 4, dtype=F64),
        torch.randn(3, dtype=F64),
    ]
    args = [t[0] if name in shared else t for name, t in zip("zpk", full)]
    b, a = zpk2tf(*args)
    assert (b.shape, a.shape) == ((3, 3), (3, 4))
    for i in range(3):
        row = zpk2tf(*(t[0] if name in shared else t[i] for name, t in zip("zpk", full)))
        torch.testing.assert_close(b[i], row[0])
        torch.testing.assert_close(a[i], row[1])


def test_zpk2tf_unbatched_inputs_give_unbatched_coefficients():
    b, a = zpk2tf(
        torch.zeros(2, dtype=F64), torch.zeros(3, dtype=F64), torch.tensor(1.0, dtype=F64)
    )
    assert (b.shape, a.shape) == ((3,), (3,))


@pytest.mark.parametrize(
    ("complex_argument", "dtype"),
    [(None, F64), ("z", torch.complex128), ("p", torch.complex128), ("k", torch.complex128)],
)
def test_zpk2tf_is_real_when_zeros_poles_and_gain_are_real_and_complex_when_any_is_not(
    complex_argument, dtype
):
    args = {
        "z": torch.tensor([0.5, -0.25], dtype=F64),
        "p": torch.tensor([0.3, 0.1], dtype=F64),
        "k": torch.tensor(2.0, dtype=F64),
    }
    if complex_argument:
        args[complex_argument] = args[complex_argument].to(torch.complex128)
    b, a = zpk2tf(**args)
    assert (b.dtype, a.dtype) == (dtype, dtype)


def test_zpk2tf_complex_conjugate_poles_with_real_inputs_given_as_complex_stay_complex():
    # no value check: complex inputs give complex coefficients, however small the imaginary parts
    p = torch.tensor([0.5j, -0.5j], dtype=torch.complex128)
    _, a = zpk2tf(torch.zeros(0, dtype=F64), p, torch.tensor(1.0, dtype=F64))
    assert a.dtype == torch.complex128
    torch.testing.assert_close(a, torch.tensor([0.0, 0.25], dtype=torch.complex128))


def test_zpk2tf_a_zero_at_infinity_is_a_delay():
    b, a = zpk2tf(
        torch.tensor([0.5, torch.inf], dtype=F64),
        torch.tensor([0.5], dtype=F64),
        torch.tensor(2.0, dtype=F64),
    )
    torch.testing.assert_close(b, torch.tensor([0.0, 2.0, -1.0], dtype=F64))
    torch.testing.assert_close(a, torch.tensor([-0.5], dtype=F64))
    # complex infinity, and the real part alone infinite
    b, _ = zpk2tf(
        torch.tensor([complex(-torch.inf, 0.0), 0.5], dtype=torch.complex128),
        torch.tensor([0.5], dtype=F64),
        torch.tensor(2.0, dtype=F64),
    )
    torch.testing.assert_close(b, torch.tensor([0.0, 2.0, -1.0], dtype=torch.complex128))


def test_zpk2tf_only_infinite_zeros_give_a_pure_delay():
    b, a = zpk2tf(
        torch.full((3,), torch.inf, dtype=F64),
        torch.zeros(0, dtype=F64),
        torch.tensor(3.0, dtype=F64),
    )
    torch.testing.assert_close(b, torch.tensor([0.0, 0.0, 0.0, 3.0], dtype=F64))
    assert a.shape == (0,)


@pytest.mark.parametrize("batched", [False, True])
def test_zpk2tf_inverts_tf2zpk_up_to_a_zero_imaginary_part_with_leading_zeros_of_b(batched):
    b, a = _random_filter(0, 5, 4, *((4,) if batched else ()))
    leading = torch.arange(4) % 4 if batched else None
    if batched:
        for row, n in enumerate(leading.tolist()):
            b[row, :n] = 0.0
    else:
        b[:2] = 0.0
    b2, a2 = zpk2tf(*tf2zpk(b, a))
    assert b2.dtype == torch.complex128
    torch.testing.assert_close(b2.real, b)
    torch.testing.assert_close(a2.real, a)
    assert b2.imag.abs().max() < 1e-10 and a2.imag.abs().max() < 1e-10


def test_zpk2tf_an_all_zero_numerator_round_trips():
    b, a = torch.zeros(4, dtype=F64), torch.tensor([0.1, 0.2], dtype=F64)
    b2, a2 = zpk2tf(*tf2zpk(b, a))
    torch.testing.assert_close(b2.real, b)
    torch.testing.assert_close(a2.real, a)


@pytest.mark.parametrize(
    ("z_shape", "p_shape", "k_shape"),
    [((0, 3), (0, 2), (0,)), ((2, 0), (2, 0), (2,)), ((0, 3), (2,), ()), ((3,), (0, 2), ())],
)
def test_zpk2tf_of_empty_batches_has_empty_results(z_shape, p_shape, k_shape):
    z, p, k = (torch.zeros(s, dtype=F64) for s in (z_shape, p_shape, k_shape))
    b, a = zpk2tf(z, p, k)
    B = max(s[0] for s in (z_shape, p_shape, k_shape) if len(s) == (1 if s is k_shape else 2))
    assert (b.shape, a.shape) == ((B, z_shape[-1] + 1), (B, p_shape[-1]))


def test_zpk2tf_keeps_empty_results_in_the_autograd_graph():
    z = torch.zeros(2, 0, dtype=F64, requires_grad=True)
    p = torch.zeros(2, 0, dtype=F64, requires_grad=True)
    k = torch.ones(2, dtype=F64, requires_grad=True)
    b, a = zpk2tf(z, p, k)
    assert b.requires_grad and a.requires_grad


def test_zpk2tf_gradients_are_finite_with_zeros_at_infinity():
    z = torch.tensor(
        [[0.5, torch.inf, -0.2], [torch.inf, torch.inf, 0.3]], dtype=F64, requires_grad=True
    )
    p = torch.tensor([[0.1, 0.2], [0.3, 0.4]], dtype=F64, requires_grad=True)
    k = torch.tensor([1.0, 2.0], dtype=F64, requires_grad=True)
    b, a = zpk2tf(z, p, k)
    (b.sum() + a.sum()).backward()
    assert torch.isfinite(z.grad).all() and torch.isfinite(p.grad).all()
    assert (z.grad[z.isinf()] == 0).all()


def _zpk_of_sos_by_tf(sos: torch.Tensor):
    """Zeros, poles and gain of the cascade ``sos`` by way of its transfer function."""
    return tf2zpk(*sos2tf(sos))


@pytest.mark.parametrize("K", [1, 2, 3, 5])
def test_sos2zpk_matches_scipy(K):
    np.random.seed(K)
    sos = _random_sos(K=K)
    z, p, k = sos2zpk(torch.from_numpy(sos))
    assert (z.shape, p.shape, k.shape) == ((2 * K,), (2 * K,), ())
    assert (z.dtype, p.dtype, k.dtype) == (torch.complex128, torch.complex128, F64)
    expected_z, expected_p, expected_k = signal.sos2zpk(np.insert(sos, 3, 1.0, axis=-1))
    _assert_roots_close(z.numpy(), expected_z, atol=1e-10)
    _assert_roots_close(p.numpy(), expected_p, atol=1e-10)
    assert k.item() == pytest.approx(expected_k)


def test_sos2zpk_lists_two_zeros_and_two_poles_of_each_section_in_section_order():
    np.random.seed(0)
    sos = _random_sos(K=3)
    z, p, _ = sos2zpk(torch.from_numpy(sos))
    for s in range(3):
        expected_z, expected_p, _ = signal.tf2zpk(sos[s, :3], np.r_[1.0, sos[s, 3:]])
        _assert_roots_close(z[2 * s : 2 * s + 2].numpy(), expected_z, atol=1e-10)
        _assert_roots_close(p[2 * s : 2 * s + 2].numpy(), expected_p, atol=1e-10)


@pytest.mark.parametrize("K", [1, 3])
def test_sos2zpk_equals_tf2zpk_of_sos2tf_up_to_order(K):
    np.random.seed(K)
    sos = torch.from_numpy(_random_sos(K=K))
    z, p, k = sos2zpk(sos)
    expected_z, expected_p, expected_k = _zpk_of_sos_by_tf(sos)
    _assert_roots_close(z.numpy(), expected_z.numpy(), atol=1e-7)
    _assert_roots_close(p.numpy(), expected_p.numpy(), atol=1e-7)
    torch.testing.assert_close(k, expected_k)


def test_sos2zpk_with_a_batch_index_and_rows_of_different_numbers_of_sections():
    np.random.seed(0)
    rows = [_random_sos(K=3), _random_sos(K=1), np.zeros((0, 5)), _random_sos(K=2)]
    rows[0][1, 3:] = [-0.8, 0.15]  # real poles
    rows[3][0, 3:] = 0.0  # no poles
    sos, batch_index = _flat(rows, interleave=True)
    z, p, k = sos2zpk(sos, batch_index)
    assert (z.shape, p.shape, k.shape) == ((4, 6), (4, 6), (4,))
    for i, row in enumerate(rows):
        if len(row):
            alone = sos2zpk(torch.from_numpy(row))
            expected = tuple(np.pad(t.numpy(), [(0, 6 - t.numel())]) for t in alone[:2])
            torch.testing.assert_close(k[i], alone[2])
        else:
            expected = (np.zeros(6), np.zeros(6))
            assert k[i].item() == 1.0
        # the padding sections are identity sections: roots at the origin
        np.testing.assert_allclose(z[i].numpy(), expected[0], atol=1e-14)
        np.testing.assert_allclose(p[i].numpy(), expected[1], atol=1e-14)


def test_sos2zpk_with_a_batch_index_equals_tf2zpk_of_sos2tf_up_to_order():
    np.random.seed(1)
    rows = [_random_sos(K=3), _random_sos(K=2), _random_sos(K=1)]
    sos, batch_index = _flat(rows, interleave=True)
    z, p, k = sos2zpk(sos, batch_index)
    ez, ep, ek = tf2zpk(*sos2tf(sos, batch_index))
    for i in range(3):
        _assert_roots_close(z[i].numpy(), ez[i].numpy(), atol=1e-6)
        _assert_roots_close(p[i].numpy(), ep[i].numpy(), atol=1e-6)
    torch.testing.assert_close(k, ek)


@pytest.mark.filterwarnings("ignore:Badly conditioned filter coefficients")
def test_sos2zpk_a_numerator_starting_with_zeros_has_zeros_at_infinity():
    sos = torch.tensor(
        [
            [0.0, 2.0, 1.0, -0.5, 0.06],  # 2 z^-1 (1 + 0.5 z^-1)
            [0.0, 0.0, 3.0, 0.2, 0.0],  # 3 z^-2
            [1.5, -1.0, 0.25, 0.1, 0.0],
        ],
        dtype=F64,
    )
    z, p, k = sos2zpk(sos)
    assert k.item() == 2.0 * 3.0 * 1.5
    assert z.isinf().tolist() == [True, False, True, True, False, False]
    assert (z.imag[z.isinf()] == 0).all()
    _assert_roots_close(z[1].numpy().reshape(1), [-0.5])
    _assert_roots_close(
        z[4:].numpy(), [(1 + 0.5**0.5 * 1j) / 3, (1 - 0.5**0.5 * 1j) / 3], atol=1e-12
    )
    # the same filter as its transfer function, whose zeros SciPy trims, and as sections
    expected_z, expected_p, expected_k = _zpk_of_sos_by_tf(sos)
    _assert_roots_close(_finite(z), _finite(expected_z), atol=1e-7)
    assert z.isinf().sum() == expected_z.isinf().sum()
    _assert_roots_close(p.numpy(), expected_p.numpy(), atol=1e-7)
    torch.testing.assert_close(k, expected_k)
    # SciPy lists a zero at 0 where this lists one at infinity
    scipy_z, _, scipy_k = signal.sos2zpk(np.insert(sos.numpy(), 3, 1.0, axis=-1))
    assert scipy_k == pytest.approx(k.item())
    assert (scipy_z[[1, 2, 3]] == 0).all()


def test_sos2zpk_a_double_root_at_the_origin_is_0_not_nan():
    sos = torch.tensor([[1.0, 0.0, 0.0, 0.0, 0.0], [2.0, 0.0, 0.0, 0.5, 0.0]], dtype=F64)
    z, p, k = sos2zpk(sos)
    assert (z == 0).all()
    torch.testing.assert_close(p, torch.tensor([0, 0, -0.5, 0], dtype=torch.complex128))
    assert k.item() == 2.0


def test_sos2zpk_real_roots_of_a_section_with_one_root_at_the_origin():
    # b2 = 0 and a2 = 0: the roots are 0 and -b1 / b0, 0 and -a1
    z, p, _ = sos2zpk(torch.tensor([[2.0, -1.0, 0.0, -0.5, 0.0]], dtype=F64))
    _assert_roots_close(z.numpy(), [0.0, 0.5], atol=1e-14)
    _assert_roots_close(p.numpy(), [0.0, 0.5], atol=1e-14)


def test_sos2zpk_roots_are_stable_where_the_quadratic_formula_cancels():
    # roots 1e8 and 1e-8: the small root of a naive formula is lost to cancellation
    big, small = 1e8, 1e-8
    sos = torch.tensor([[1.0, -(big + small), big * small, -(big + small), big * small]], dtype=F64)
    z, p, _ = sos2zpk(sos)
    for roots in (z, p):
        _assert_roots_close(roots.numpy(), [big, small], atol=1e-14 * big)
        assert min(roots.abs().tolist()) == pytest.approx(small, rel=1e-12)


def test_sos2zpk_complex_sections_match_tf2zpk_of_sos2tf():
    np.random.seed(3)
    sos = _random_sos(K=2) + 1j * 0.3 * np.random.randn(2, 5)
    sos = torch.from_numpy(sos)
    z, p, k = sos2zpk(sos)
    assert (z.dtype, k.dtype) == (torch.complex128, torch.complex128)
    expected_z, expected_p, expected_k = _zpk_of_sos_by_tf(sos)
    _assert_roots_close(z.numpy(), expected_z.numpy(), atol=1e-7)
    _assert_roots_close(p.numpy(), expected_p.numpy(), atol=1e-7)
    torch.testing.assert_close(k, expected_k)


def test_sos2zpk_single_precision_roots_are_complex64():
    sos = torch.from_numpy(_random_sos(K=2)).float()
    z, p, k = sos2zpk(sos)
    assert (z.dtype, p.dtype, k.dtype) == (torch.complex64, torch.complex64, torch.float32)


def test_sos2zpk_round_trips_through_zpk2tf_to_sos2tf():
    np.random.seed(5)
    sos = torch.from_numpy(_random_sos(K=3))
    b, a = zpk2tf(*sos2zpk(sos))
    expected_b, expected_a = sos2tf(sos)
    torch.testing.assert_close(b.real, expected_b)
    torch.testing.assert_close(a.real, expected_a)


def test_sos2zpk_with_a_batch_index_round_trips_through_zpk2tf_to_sos2tf():
    np.random.seed(6)
    sos, batch_index = _flat([_random_sos(K=3), _random_sos(K=1)], interleave=True)
    b, a = zpk2tf(*sos2zpk(sos, batch_index))
    expected_b, expected_a = sos2tf(sos, batch_index)
    torch.testing.assert_close(b.real, expected_b)
    torch.testing.assert_close(a.real, expected_a)


def test_sos2zpk_with_a_numerator_starting_with_zeros_round_trips_through_zpk2tf():
    sos = torch.tensor([[0.0, 2.0, 1.0, -0.5, 0.06], [0.0, 0.0, 3.0, 0.2, 0.0]], dtype=F64)
    b, a = zpk2tf(*sos2zpk(sos))
    expected_b, expected_a = sos2tf(sos)
    torch.testing.assert_close(b.real, expected_b)
    torch.testing.assert_close(a.real, expected_a)


def test_sos2zpk_gradients_are_finite_with_a_zero_leading_coefficient():
    sos = torch.tensor(
        [[0.0, 2.0, 1.0, -0.5, 0.06], [0.0, 0.0, 3.0, 0.2, 0.1], [1.5, 0.0, 0.0, 0.1, 0.02]],
        dtype=F64,
        requires_grad=True,
    )
    z, p, k = sos2zpk(sos)
    (z[~z.isinf()].abs().sum() + p.abs().sum() + k).backward()
    # a section's roots at the origin are a double root, whose derivative is not finite
    assert torch.isfinite(sos.grad[:2]).all()


@pytest.mark.filterwarnings("ignore:ComplexHalf support is experimental")
@pytest.mark.filterwarnings("ignore:BComplex32 support is experimental")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.complex32])
def test_zeros_poles_and_gain_conversions_in_half_precision_are_single_precision_results_cast_back(
    dtype,
):
    torch.manual_seed(0)
    full = torch.complex64 if dtype == torch.complex32 else torch.float32
    out = dtype.to_complex()

    def rand(*shape):
        return torch.randn(shape, dtype=full).to(dtype)

    b, a = rand(5), 0.3 * rand(3)
    b[:2] = 0
    _assert_single_precision_cast_back(
        tf2zpk(b, a), tf2zpk(b.to(full), a.to(full)), [out, out, dtype]
    )

    z, p, k = rand(3), 0.5 * rand(4), rand()
    z[0] = torch.inf
    _assert_single_precision_cast_back(
        zpk2tf(z, p, k),
        zpk2tf(z.to(full), p.to(full), k.to(full)),
        [out if dtype.is_complex else dtype] * 2,
    )

    sos = rand(3, 5)
    sos[:, 3:] *= 0.5
    sos[0, 0] = 0
    _assert_single_precision_cast_back(sos2zpk(sos), sos2zpk(sos.to(full)), [out, out, dtype])


@pytest.mark.filterwarnings("ignore:ComplexHalf support is experimental")
@pytest.mark.filterwarnings("ignore:BComplex32 support is experimental")
def test_zpk2tf_of_real_and_complex_half_precision_arguments_is_complex_cast_back():
    z, p, k = torch.randn(3).half(), torch.randn(2).to(torch.complex32), torch.randn(()).half()
    b, a = zpk2tf(z, p, k)
    assert (b.dtype, a.dtype) == (torch.complex32, torch.complex32)
    expected = zpk2tf(z.float(), p.to(torch.complex64), k.float())
    torch.testing.assert_close(b, expected[0].to(torch.complex32), atol=0, rtol=0)


def _random_model(*lead: int, M: int, dtype=F64):
    """A random single-input single-output model of shape (*lead, M, M) with distinct
    eigenvalues."""

    def rand(*shape: int) -> torch.Tensor:
        return torch.randn((*lead, *shape), dtype=dtype)

    return 0.5 * rand(M, M) / max(M, 1) ** 0.5, rand(M), rand(M), rand()


def _unit_circle(n: int = 16) -> torch.Tensor:
    return torch.exp(2j * torch.pi * torch.rand(n, dtype=F64))


# (M_b, M): a numerator shorter than, equal to and longer than the denominator; SciPy gives a
# constant filter one state of zeros, where there are none here
@pytest.mark.parametrize(("M_b", "M"), [(2, 4), (4, 4), (6, 4), (0, 3), (3, 0)])
def test_tf2ss_matches_scipy_padded_to_a_common_order(M_b, M):
    b, a = _random_filter(0, M_b, M)
    A, B, C, D = tf2ss(b, a)
    n = max(M_b, M)
    # SciPy reads b and a as polynomials in z, so they need one length, and it raises for
    # M_b > M: both get the zeros of a pole or a zero at the origin
    scipy_a = np.concatenate([[1.0], a.numpy(), np.zeros(n - M)])
    scipy_b = np.concatenate([b.numpy(), np.zeros(n - M_b)])
    expected = signal.tf2ss(scipy_b, scipy_a)
    for got, want in zip((A, B, C, D), expected):
        np.testing.assert_allclose(got.numpy(), np.asarray(want).reshape(got.shape), atol=1e-12)
    assert [t.shape for t in (A, B, C, D)] == [(n, n), (n,), (n,), ()]


@pytest.mark.parametrize(("M_b", "M"), [(2, 4), (5, 3)])
def test_tf2ss_of_batched_filters_matches_each_filter_alone(M_b, M):
    b, a = _random_filter(0, M_b, M, 3)
    batched = tf2ss(b, a)
    for i in range(3):
        for got, want in zip(batched, tf2ss(b[i], a[i])):
            torch.testing.assert_close(got[i], want)
    assert [t.size(0) for t in batched] == [3] * 4


@pytest.mark.parametrize("shared", ["a", "b"])
def test_tf2ss_shares_an_unbatched_argument(shared):
    b, a = _random_filter(0, 3, 3, 3)
    b, a = (b[0], a) if shared == "b" else (b, a[0])
    got = tf2ss(b, a)
    for i in range(3):
        row = tf2ss(b if b.dim() == 1 else b[i], a if a.dim() == 1 else a[i])
        for g, w in zip(got, row):
            torch.testing.assert_close(g[i], w)


# M_b < M, M_b = M, M_b > M, and a constant
@pytest.mark.parametrize(("M_b", "M"), [(1, 3), (3, 3), (5, 2), (0, 2), (2, 0), (0, 0)])
@pytest.mark.parametrize("batched", [False, True])
def test_tf2ss_filters_as_lfilter_does_through_state_space(M_b, M, batched):
    torch.manual_seed(0)
    lead = (4,) if batched else ()
    b, a = _random_filter(0, M_b, M, *lead)
    x = torch.randn(4 if batched else 1, 12, dtype=F64)
    torch.testing.assert_close(state_space(*tf2ss(b, a)[:1], x, *tf2ss(b, a)[1:]), lfilter(b, a, x))


def test_tf2ss_of_a_gain_has_no_states():
    A, B, C, D = tf2ss(torch.tensor([2.0], dtype=F64), torch.zeros(0, dtype=F64))
    assert [t.shape for t in (A, B, C, D)] == [(0, 0), (0,), (0,), ()]
    assert D == 2.0


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.complex64, torch.complex128])
def test_tf2ss_returns_the_dtype_of_its_arguments(dtype):
    b, a = torch.ones(3, dtype=dtype), 0.1 * torch.ones(2, dtype=dtype)
    assert [t.dtype for t in tf2ss(b, a)] == [dtype] * 4


def test_tf2ss_of_a_complex_filter_has_its_transfer_function():
    torch.manual_seed(0)
    b = torch.randn(4, dtype=torch.complex128)
    a = 0.3 * torch.randn(3, dtype=torch.complex128)
    z = _unit_circle()
    torch.testing.assert_close(_state_space_response(*tf2ss(b, a), z), _tf_response(b, a, z))


def test_tf2ss_of_an_empty_batch():
    A, B, C, D = tf2ss(torch.zeros(0, 3, dtype=F64), torch.zeros(0, 2, dtype=F64))
    assert [t.shape for t in (A, B, C, D)] == [(0, 2, 2), (0, 2), (0, 2), (0,)]
    A, B, C, D = tf2ss(torch.zeros(3, dtype=F64), torch.zeros(0, 2, dtype=F64))
    assert [t.shape for t in (A, B, C, D)] == [(0, 2, 2), (0, 2), (0, 2), (0,)]


@pytest.mark.parametrize("M", [1, 2, 3, 5])
@pytest.mark.parametrize("batched", [False, True])
def test_ss2tf_matches_scipy(M, batched):
    torch.manual_seed(0)
    lead = (3,) if batched else ()
    A, B, C, D = _random_model(*lead, M=M)
    b, a = ss2tf(A, B, C, D)
    assert b.dtype == a.dtype == F64
    assert (b.shape, a.shape) == ((*lead, M + 1), (*lead, M))
    for i in range(3 if batched else 1):
        row = [t[i] if batched else t for t in (A, B, C, D)]
        num, den = signal.ss2tf(
            row[0].numpy(),
            row[1].numpy()[:, None],
            row[2].numpy()[None],
            row[3].numpy()[None, None],
        )
        np.testing.assert_allclose((b[i] if batched else b).numpy(), num[0], atol=1e-10)
        np.testing.assert_allclose((a[i] if batched else a).numpy(), den[1:], atol=1e-10)


@pytest.mark.parametrize("shared", ["A", "B", "C", "D"])
def test_ss2tf_shares_an_unbatched_argument(shared):
    torch.manual_seed(0)
    model = _random_model(3, M=3)
    given = [t[0] if name == shared else t for name, t in zip("ABCD", model)]
    got = ss2tf(*given)
    for i in range(3):
        row = ss2tf(*(t if name == shared else t[i] for name, t in zip("ABCD", given)))
        for g, w in zip(got, row):
            torch.testing.assert_close(g[i], w)


def test_ss2tf_is_unbatched_only_when_every_argument_is():
    A, B, C, D = _random_model(M=3)
    assert [t.shape for t in ss2tf(A, B, C, D)] == [(4,), (3,)]
    assert [t.shape for t in ss2tf(A, B, C, D.expand(2))] == [(2, 4), (2, 3)]
    assert [t.shape for t in ss2tf(A, B, C.expand(2, 3), D)] == [(2, 4), (2, 3)]
    assert [t.shape for t in ss2tf(A.expand(2, 3, 3), B, C, D)] == [(2, 4), (2, 3)]


# M_b < M, M_b = M and M_b > M: tf2ss pads to the larger order
@pytest.mark.parametrize(("M_b", "M"), [(1, 3), (3, 3), (4, 2), (0, 2), (2, 0)])
def test_ss2tf_of_tf2ss_is_the_padded_transfer_function(M_b, M):
    b, a = _random_filter(0, M_b, M)
    n = max(M_b, M)
    got_b, got_a = ss2tf(*tf2ss(b, a))
    torch.testing.assert_close(got_b, F.pad(b, (0, n - M_b)))
    torch.testing.assert_close(got_a, F.pad(a, (0, n - M)))


def test_ss2tf_of_tf2ss_round_trips_a_batch():
    b, a = _random_filter(0, 3, 3, 3)
    got_b, got_a = ss2tf(*tf2ss(b, a))
    torch.testing.assert_close(got_b, b)
    torch.testing.assert_close(got_a, a)


@pytest.mark.parametrize("dtype", [torch.float32, torch.complex64, torch.complex128])
def test_ss2tf_returns_real_for_real_arguments_and_complex_for_complex_ones(dtype):
    A, B, C, D = _random_model(M=3, dtype=dtype)
    assert [t.dtype for t in ss2tf(A, B, C, D)] == [dtype] * 2


def test_ss2tf_of_a_complex_model_has_its_transfer_function():
    torch.manual_seed(0)
    model = _random_model(M=4, dtype=torch.complex128)
    z = _unit_circle()
    torch.testing.assert_close(_tf_response(*ss2tf(*model), z), _state_space_response(*model, z))


def test_ss2tf_of_a_complex_model_with_complex_zero_gain_is_complex():
    A = torch.diag(torch.tensor([0.5, -0.25j], dtype=torch.complex128))
    B = C = torch.ones(2, dtype=torch.complex128)
    b, a = ss2tf(A, B, C, torch.zeros((), dtype=torch.complex128))
    assert b.is_complex() and a.is_complex()
    torch.testing.assert_close(a, torch.tensor([-0.5 + 0.25j, -0.125j], dtype=torch.complex128))


@pytest.mark.parametrize("K", [1, 3])
def test_ss2tf_of_sos2ss_is_sos2tf(K):
    torch.manual_seed(0)
    sos = torch.randn(K, 5, dtype=F64)
    sos[:, 3:] = _random_filter(0, 0, 2, K)[1]
    b, a = sos2tf(sos)
    torch.testing.assert_close(ss2tf(*sos2ss(sos)), (b, a))


@pytest.mark.parametrize(("M", "M_b"), [(3, 3), (2, 4), (4, 1), (0, 2)])
def test_ss2tf_of_latc2ss_is_latc2tf_padded(M, M_b):
    torch.manual_seed(0)
    k = 0.8 * (2 * torch.rand(M, dtype=F64) - 1)
    v = torch.randn(M_b + 1, dtype=F64)
    b, a = latc2tf(k, v)
    n = max(M, M_b)
    got_b, got_a = ss2tf(*latc2ss(k, v))
    torch.testing.assert_close(got_b, F.pad(b, (0, n - b.size(-1) + 1)))
    torch.testing.assert_close(got_a, F.pad(a, (0, n - a.size(-1))))


def test_ss2tf_of_a_model_without_states_is_the_gain():
    b, a = ss2tf(
        torch.zeros(0, 0, dtype=F64),
        torch.zeros(0, dtype=F64),
        torch.zeros(0, dtype=F64),
        torch.tensor(2.0, dtype=F64),
    )
    assert (b.shape, a.shape) == ((1,), (0,))
    assert b.item() == 2.0
    b, a = ss2tf(
        torch.zeros(3, 0, 0, dtype=F64),
        torch.zeros(0, dtype=F64),
        torch.zeros(0, dtype=F64),
        torch.tensor([1.0, 2.0, 3.0], dtype=F64),
    )
    assert (b.shape, a.shape) == ((3, 1), (3, 0))
    torch.testing.assert_close(b[:, 0], torch.tensor([1.0, 2.0, 3.0], dtype=F64))


def test_ss2tf_of_an_empty_batch():
    A, B, C, D = _random_model(0, M=3)
    b, a = ss2tf(A, B, C, D)
    assert (b.shape, a.shape) == ((0, 4), (0, 3))
    b, a = ss2tf(torch.zeros(0, 0, 0, dtype=F64), B[:, :0], C[:, :0], D)
    assert (b.shape, a.shape) == ((0, 1), (0, 0))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_tf2ss_and_ss2tf_in_half_precision_are_single_precision_results_cast_back(dtype):
    torch.manual_seed(0)
    b, a = torch.randn(4).to(dtype), 0.3 * torch.randn(3).to(dtype)
    single_b, single_a = b.float(), a.float()
    _assert_single_precision_cast_back(tf2ss(b, a), tf2ss(single_b, single_a), dtype)

    A, B, C, D = (0.4 * torch.randn(s).to(dtype) for s in [(3, 3), (3,), (3,), ()])
    single = [t.float() for t in (A, B, C, D)]
    _assert_single_precision_cast_back(ss2tf(A, B, C, D), ss2tf(*single), dtype)


# a filter with as many zeros as poles, where SciPy's conventions agree with ours
@pytest.mark.parametrize("M", [1, 2, 3, 4])
def test_zpk2ss_matches_scipy(M):
    rng = np.random.default_rng(0)
    z, p = (torch.from_numpy(_conjugate_roots(rng, M % 2, M // 2) + 0j) for _ in range(2))
    k = torch.tensor(1.7, dtype=F64)
    got = zpk2ss(z, p, k.to(torch.complex128))
    expected = signal.zpk2ss(z.numpy(), p.numpy(), 1.7)
    assert all(t.is_complex() for t in got)
    for g, w in zip(got, expected):
        np.testing.assert_allclose(g.numpy(), np.asarray(w).reshape(g.shape), atol=1e-10)


def test_zpk2ss_is_tf2ss_of_zpk2tf_and_filters_like_it():
    z = torch.tensor([0.5, 0.3, -0.2], dtype=F64)
    p = torch.tensor([0.6, 0.2, -0.4], dtype=F64)
    k = torch.tensor(2.0, dtype=F64)
    model = zpk2ss(z, p, k)
    assert all(not t.is_complex() for t in model)
    torch.manual_seed(0)
    x = torch.randn(1, 10, dtype=F64)
    torch.testing.assert_close(state_space(model[0], x, *model[1:]), lfilter(*zpk2tf(z, p, k), x))
    for got, want in zip(model, tf2ss(*zpk2tf(z, p, k))):
        torch.testing.assert_close(got, want)


@pytest.mark.parametrize(("M_b", "M"), [(1, 3), (3, 3), (4, 2)])
def test_zpk2ss_of_batched_roots_matches_each_filter_alone(M_b, M):
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    z = torch.from_numpy(_conjugate_roots(rng, M_b % 2, M_b // 2, 3) + 0j)
    p = torch.from_numpy(_conjugate_roots(rng, M % 2, M // 2, 3) + 0j)
    k = torch.randn(3, dtype=F64)
    batched = zpk2ss(z, p, k.to(torch.complex128))
    for i in range(3):
        for got, want in zip(batched, zpk2ss(z[i], p[i], k[i].to(torch.complex128))):
            torch.testing.assert_close(got[i], want)


def test_zpk2ss_reads_a_zero_at_infinity_as_a_delay():
    z, p, k = torch.tensor([0.5, torch.inf], dtype=F64), torch.tensor([0.3], dtype=F64), 2.0
    model = zpk2ss(z, p, torch.tensor(k, dtype=F64))
    x = torch.randn(1, 8, dtype=F64)
    torch.testing.assert_close(
        state_space(model[0], x, *model[1:]), lfilter(*zpk2tf(z, p, torch.tensor(k, dtype=F64)), x)
    )
    assert model[0].shape == (2, 2)


def test_zpk2ss_of_an_empty_batch():
    A, B, C, D = zpk2ss(
        torch.zeros(0, 2, dtype=F64), torch.zeros(0, 3, dtype=F64), torch.zeros(0, dtype=F64)
    )
    assert [t.shape for t in (A, B, C, D)] == [(0, 3, 3), (0, 3), (0, 3), (0,)]


def test_zpk2ss_without_roots_is_a_gain():
    A, B, C, D = zpk2ss(
        torch.zeros(0, dtype=F64), torch.zeros(0, dtype=F64), torch.tensor(3.0, dtype=F64)
    )
    assert [t.shape for t in (A, B, C, D)] == [(0, 0), (0,), (0,), ()]
    assert D == 3.0


@pytest.mark.parametrize("M", [1, 2, 3, 5])
def test_ss2zpk_matches_scipy(M):
    torch.manual_seed(0)
    A = torch.randn(M, M, dtype=F64) / M**0.5
    B, C, D = torch.randn(M, dtype=F64), torch.randn(M, dtype=F64), torch.tensor(0.7, dtype=F64)
    z, p, k = ss2zpk(A, B, C, D)
    assert z.is_complex() and p.is_complex() and not k.is_complex()
    expected_z, expected_p, expected_k = signal.ss2zpk(
        A.numpy(), B.numpy()[:, None], C.numpy()[None], D.numpy()[None, None]
    )
    _assert_roots_close(z.numpy(), expected_z, atol=1e-6)
    _assert_roots_close(p.numpy(), expected_p, atol=1e-6)
    np.testing.assert_allclose(k.item(), expected_k, rtol=1e-6)


@pytest.mark.filterwarnings("ignore:Badly conditioned filter coefficients")
@pytest.mark.parametrize("M", [2, 3])
def test_ss2zpk_without_feedthrough_has_a_zero_at_infinity_where_scipy_trims_it(M):
    torch.manual_seed(0)
    A = torch.randn(M, M, dtype=F64) / M**0.5
    B, C = torch.randn(M, dtype=F64), torch.randn(M, dtype=F64)
    z, p, k = ss2zpk(A, B, C, torch.zeros((), dtype=F64))
    assert z.shape == (M,)
    expected_z, _, expected_k = signal.ss2zpk(
        A.numpy(), B.numpy()[:, None], C.numpy()[None], np.zeros((1, 1))
    )
    assert len(expected_z) == M - 1
    assert torch.isinf(z).sum() == 1
    _assert_roots_close(_finite(z), expected_z, atol=1e-6)
    np.testing.assert_allclose(k.item(), expected_k, rtol=1e-6)


def test_ss2zpk_takes_its_poles_from_the_eigenvalues_of_a():
    torch.manual_seed(0)
    A = torch.randn(4, 4, dtype=F64)
    _, p, _ = ss2zpk(
        A, torch.randn(4, dtype=F64), torch.randn(4, dtype=F64), torch.ones((), dtype=F64)
    )
    torch.testing.assert_close(p, torch.linalg.eigvals(A), atol=0, rtol=0)


def test_ss2zpk_of_batched_models_matches_each_model_alone():
    torch.manual_seed(0)
    A = torch.randn(3, 3, 3, dtype=F64) / 2
    B, C, D = torch.randn(3, 3, dtype=F64), torch.randn(3, 3, dtype=F64), torch.randn(3, dtype=F64)
    batched = ss2zpk(A, B, C, D)
    assert [t.shape for t in batched] == [(3, 3), (3, 3), (3,)]
    for i in range(3):
        for got, want in zip(batched, ss2zpk(A[i], B[i], C[i], D[i])):
            torch.testing.assert_close(got[i], want)


@pytest.mark.parametrize("shared", ["A", "B", "C", "D"])
def test_ss2zpk_shares_an_unbatched_argument(shared):
    torch.manual_seed(0)
    A = torch.randn(3, 3, 3, dtype=F64) / 2
    B, C, D = torch.randn(3, 3, dtype=F64), torch.randn(3, 3, dtype=F64), torch.randn(3, dtype=F64)
    given = [t[0] if name == shared else t for name, t in zip("ABCD", (A, B, C, D))]
    got = ss2zpk(*given)
    assert [t.shape for t in got] == [(3, 3), (3, 3), (3,)]
    for i in range(3):
        row = ss2zpk(*(t if name == shared else t[i] for name, t in zip("ABCD", given)))
        for g, w in zip(got, row):
            torch.testing.assert_close(g[i], w)


@pytest.mark.parametrize("dtype", [torch.float32, torch.complex64])
def test_ss2zpk_returns_real_gains_for_real_models_and_complex_ones_for_complex_models(dtype):
    torch.manual_seed(0)
    model = (
        torch.randn(3, 3, dtype=dtype),
        torch.randn(3, dtype=dtype),
        torch.randn(3, dtype=dtype),
        torch.randn((), dtype=dtype),
    )
    z, p, k = ss2zpk(*model)
    assert (z.dtype, p.dtype) == (torch.complex64, torch.complex64)
    assert k.dtype == dtype


@pytest.mark.parametrize(("M_b", "M"), [(2, 2), (1, 3), (4, 2)])
def test_ss2zpk_of_zpk2ss_round_trips_up_to_the_order_of_the_roots(M_b, M):
    rng = np.random.default_rng(0)
    z = torch.from_numpy(_conjugate_roots(rng, M_b % 2, M_b // 2) + 0j)
    p = torch.from_numpy(_conjugate_roots(rng, M % 2, M // 2) + 0j)
    k = torch.tensor(1.3, dtype=torch.complex128)
    got_z, got_p, got_k = ss2zpk(*zpk2ss(z, p, k))
    n = max(M_b, M)
    # tf2ss pads the numerator and denominator to one order: zeros and poles at the origin
    # for the shorter one, in the numerator's z^-1 powers, which are zeros at 0
    _assert_roots_close(got_p.numpy(), np.concatenate([p.numpy(), np.zeros(n - M)]), atol=1e-7)
    _assert_roots_close(got_z.numpy(), np.concatenate([z.numpy(), np.zeros(n - M_b)]), atol=1e-7)
    np.testing.assert_allclose(got_k.item(), k.item(), rtol=1e-8)


def test_ss2zpk_of_ss2tf_roots_is_tf2zpk_of_ss2tf():
    torch.manual_seed(0)
    A = torch.randn(3, 3, dtype=F64) / 2
    B, C, D = torch.randn(3, dtype=F64), torch.randn(3, dtype=F64), torch.randn((), dtype=F64)
    z, p, k = ss2zpk(A, B, C, D)
    expected_z, expected_p, expected_k = tf2zpk(*ss2tf(A, B, C, D))
    _assert_roots_close(z.numpy(), expected_z.numpy(), atol=1e-7)
    _assert_roots_close(p.numpy(), expected_p.numpy(), atol=1e-7)
    torch.testing.assert_close(k, expected_k)


def test_ss2zpk_of_an_empty_batch_and_no_states():
    z, p, k = ss2zpk(
        torch.zeros(0, 2, 2, dtype=F64),
        torch.zeros(0, 2, dtype=F64),
        torch.zeros(0, 2, dtype=F64),
        torch.zeros(0, dtype=F64),
    )
    assert [t.shape for t in (z, p, k)] == [(0, 2), (0, 2), (0,)]
    z, p, k = ss2zpk(
        torch.zeros(0, 0, dtype=F64),
        torch.zeros(0, dtype=F64),
        torch.zeros(0, dtype=F64),
        torch.tensor(2.0, dtype=F64),
    )
    assert [t.shape for t in (z, p, k)] == [(0,), (0,), ()]
    assert k == 2.0


@pytest.mark.filterwarnings("ignore:ComplexHalf support is experimental")
@pytest.mark.filterwarnings("ignore:BComplex32 support is experimental")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_zpk2ss_and_ss2zpk_in_half_precision_are_single_precision_results_cast_back(dtype):
    torch.manual_seed(0)
    z, p = 0.5 * torch.randn(3).to(dtype), 0.5 * torch.randn(2).to(dtype)
    k = torch.randn(()).to(dtype)
    A, B, C, D = (0.4 * torch.randn(s).to(dtype) for s in [(3, 3), (3,), (3,), ()])
    single = lambda ts: [t.float() for t in ts]  # noqa: E731

    # real roots stay real: a real gain and real zeros and poles of one half precision
    for half, full, dtypes in (
        (zpk2ss(z, p, k), zpk2ss(*single((z, p, k))), [dtype] * 4),
        (
            ss2zpk(A, B, C, D),
            ss2zpk(*single((A, B, C, D))),
            [dtype.to_complex(), dtype.to_complex(), dtype],
        ),
    ):
        assert [t.dtype for t in half] == dtypes
        for h, s in zip(half, full):
            torch.testing.assert_close(h, s.to(h.dtype), atol=0, rtol=0, equal_nan=True)


def _scipy_sections(z, p, k, pairing):
    """SciPy's sections without their column of a_0 = 1, or ``None`` where it fails.

    SciPy's "keep_odd" pairing raises an IndexError when a real zero is left
    without a partner.
    """
    try:
        return np.delete(signal.zpk2sos(z, p, k, pairing=pairing), 3, axis=1)
    except IndexError:
        return None


def _assert_sections_of(sos, z, p, k):
    """Assert that the sections ``sos`` multiply out to k prod (1 - z_i z^-1) /
    prod (1 - p_j z^-1), the zeros and poles padded with roots at the origin."""
    b, a = sos2tf(sos)
    n = sos.shape[0] * 2
    np.testing.assert_allclose(
        b.numpy(), np.pad(k * np.atleast_1d(np.poly(z)).real, (0, n - len(z))), atol=1e-10
    )
    np.testing.assert_allclose(
        a.numpy(), np.pad(np.atleast_1d(np.poly(p)).real[1:], (0, n - len(p))), atol=1e-10
    )


def _call(z, p, k, **kwargs):
    return zpk2sos(
        torch.from_numpy(np.asarray(z)),
        torch.from_numpy(np.asarray(p)),
        torch.tensor(k, dtype=F64),
        **kwargs,
    )


# numbers of real and complex-pair zeros and poles: (z_real, z_complex, p_real, p_complex)
_ROOT_COUNTS = [
    (2, 1, 2, 1),  # even, mixed, as many zeros as poles
    (1, 1, 1, 1),  # even
    (3, 0, 3, 0),  # odd, all real
    (4, 0, 4, 0),  # even, all real
    (1, 2, 1, 2),  # odd count of real roots, several pairs
    (0, 2, 4, 0),  # complex zeros, real poles
    (4, 0, 0, 2),  # real zeros, complex poles
    (1, 2, 3, 1),  # more poles than zeros, odd
    (2, 0, 0, 3),  # fewer zeros than poles, even
    (0, 0, 3, 0),  # no zeros
    (2, 2, 0, 0),  # no poles
    (5, 0, 2, 1),  # more zeros than poles
    (1, 1, 2, 2),  # odd zeros, even poles
    (3, 1, 1, 1),  # more zeros than poles, odd
    (1, 0, 1, 1),  # first order zero, one pair
]


def _section_roots(row):
    """The zeros and poles of one section, as two arrays of two: a zero lost to a vanishing
    b_0 is at infinity."""
    zeros = np.roots(row[:3])  # drops the leading zeros of the polynomial
    return np.r_[zeros, np.full(2 - len(zeros), np.inf)], np.roots(np.r_[1.0, row[3:]])


def _cost(zero, pole):
    return 0.0 if np.isinf(zero) else abs(zero - pole)


def _section_distance(z, p):
    """The distance between two zeros and two poles that share a section: the smaller sum of
    two distances over the two ways to match them, a zero at infinity being at no distance."""
    return min(_cost(z[0], p[0]) + _cost(z[1], p[1]), _cost(z[0], p[1]) + _cost(z[1], p[0]))


def _sos_distance(sos):
    """The total distance of the zeros of each section from its poles."""
    return sum(_section_distance(*_section_roots(row)) for row in sos.numpy())


def _least_distance_by_enumeration(z, p):
    """The least total distance over every placement of the zeros in the pole groups of the
    greedy pairing: each complex pole pair is a group and the real poles go two by two in
    order of closeness to the unit circle. A section takes two real zeros (infinite ones
    too) or one conjugate pair. The roots are padded to an even number of the same length
    with roots at the origin."""
    n = max(len(z), len(p))
    n += n % 2
    z, p = (np.pad(np.asarray(r, np.complex128), (0, n - len(r))) for r in (z, p))
    real_poles = sorted(p[p.imag == 0], key=lambda q: abs(1 - abs(q)))
    groups = [(q, q.conjugate()) for q in p[p.imag > 0]] + list(
        zip(real_poles[::2], real_poles[1::2])
    )

    def placements():
        for order in itertools.permutations(z):
            pairs = list(zip(order[::2], order[1::2]))
            if all((w1.imag == 0 and w2.imag == 0) or w1 == w2.conjugate() for w1, w2 in pairs):
                yield pairs

    return min(
        sum(_section_distance(pair, group) for pair, group in zip(pairs, groups))
        for pairs in placements()
    )


@pytest.mark.parametrize("pairing", ["nearest", "keep_odd"])
@pytest.mark.parametrize("z_real, z_complex, p_real, p_complex", _ROOT_COUNTS)
def test_zpk2sos_matches_scipy_sections_exactly_or_pairs_validly_where_scipy_fails(
    pairing, z_real, z_complex, p_real, p_complex
):
    rng = np.random.default_rng(100 * z_real + 10 * p_real + z_complex + p_complex)
    for _ in range(5):
        z, p, k = (
            _conjugate_roots(rng, z_real, z_complex, scale=1.2),
            _conjugate_roots(rng, p_real, p_complex),
            rng.normal(),
        )
        expected = _scipy_sections(z, p, k, pairing)
        sos = _call(z, p, k, pairing=pairing)
        assert sos.dtype == F64
        if expected is None:
            _assert_sections_of(sos, z, p, k)
        else:
            np.testing.assert_allclose(sos.numpy(), expected, atol=1e-10)


@pytest.mark.parametrize("pairing", ["nearest", "keep_odd"])
@pytest.mark.parametrize(
    "design",
    [
        lambda: signal.cheby1(5, 1, 0.3, output="zpk"),
        lambda: signal.ellip(6, 0.087, 90, 0.25, output="zpk"),
        lambda: signal.butter(7, 0.4, output="zpk"),
        lambda: signal.cheby2(4, 40, 0.5, output="zpk"),
    ],
    ids=["cheby1-5", "ellip-6", "butter-7", "cheby2-4"],
)
def test_zpk2sos_matches_scipy_on_designed_filters(pairing, design):
    z, p, k = design()
    # the zeros of a Butterworth filter are all at -1: equal roots, which tie, but are alike
    np.testing.assert_allclose(
        _call(z, p, k, pairing=pairing).numpy(), _scipy_sections(z, p, k, pairing), atol=1e-10
    )


@pytest.mark.parametrize("dtype", [F64, torch.float32])
def test_the_batched_assignment_has_the_least_cost_of_linear_sum_assignment(dtype):
    rng = np.random.default_rng(0)
    for n in range(9):
        # random costs, and small integers, whose ties the masks must keep apart
        costs = np.concatenate([rng.random((20, n, n)), rng.integers(0, 3, (20, n, n))])
        cost = torch.tensor(costs, dtype=dtype)
        col = _assignment(cost, torch.arange(40), torch.arange(n).expand(40, n))
        assert (col.sort(-1).values == torch.arange(n)).all()
        got = cost.gather(2, col[..., None]).sum((1, 2)).double().numpy()
        want = [c[linear_sum_assignment(c)].sum() for c in costs]
        np.testing.assert_allclose(got, want, rtol=1e-6)
    empty = torch.zeros(0, 3, 3, dtype=dtype)
    assert _assignment(
        empty, torch.zeros(0, dtype=torch.long), torch.zeros(0, 3, dtype=torch.long)
    ).shape == (0, 3)


def test_the_combinations_of_the_optimal_pairing_are_those_of_itertools():
    for n in range(9):
        for r in range(n + 1):
            want = torch.tensor(list(itertools.combinations(range(n), r)), dtype=torch.long)
            got = _combinations(n, r, torch.device("cpu"))
            torch.testing.assert_close(got, want.view(math.comb(n, r), r))


def test_zpk2sos_optimal_groups_the_poles_as_nearest_does():
    rng = np.random.default_rng(4)
    for z_real, z_complex, p_real, p_complex in _ROOT_COUNTS:
        z = _conjugate_roots(rng, z_real, z_complex, scale=1.2)
        p = _conjugate_roots(rng, p_real, p_complex)
        optimal, nearest = (_call(z, p, 1.0, pairing=pairing) for pairing in ("optimal", "nearest"))
        torch.testing.assert_close(optimal[:, 3:], nearest[:, 3:])


@pytest.mark.parametrize("with_infinite_zero", [False, True])
@pytest.mark.parametrize("z_real, z_complex, p_real, p_complex", _ROOT_COUNTS)
def test_zpk2sos_optimal_has_the_least_total_distance_of_all_placements_of_the_zeros(
    z_real, z_complex, p_real, p_complex, with_infinite_zero
):
    rng = np.random.default_rng([z_real, z_complex, p_real, p_complex, int(with_infinite_zero)])
    for _ in range(5):
        z, p, k = (
            _conjugate_roots(rng, z_real, z_complex, scale=1.2),
            _conjugate_roots(rng, p_real, p_complex),
            rng.normal(),
        )
        if with_infinite_zero and z_real:
            z[np.flatnonzero(z.imag == 0)[0]] = np.inf
        sos = _call(z, p, k, pairing="optimal")
        assert _sos_distance(sos) == pytest.approx(_least_distance_by_enumeration(z, p), abs=1e-8)


@pytest.mark.parametrize(
    "z_real, z_complex, p_real, p_complex",
    [*_ROOT_COUNTS, (3, 2, 2, 3), (4, 2, 1, 3), (2, 3, 7, 0)],
)
def test_zpk2sos_optimal_sections_have_the_transfer_function_of_the_roots(
    z_real, z_complex, p_real, p_complex
):
    rng = np.random.default_rng(z_real + 7 * z_complex + 11 * p_real + 13 * p_complex)
    for _ in range(3):
        z, p, k = (
            _conjugate_roots(rng, z_real, z_complex, scale=1.2),
            _conjugate_roots(rng, p_real, p_complex),
            rng.normal(),
        )
        sos = _call(z, p, k, pairing="optimal")
        assert sos.dtype == F64 and sos.shape == (-(-max(len(z), len(p)) // 2), 5)
        _assert_sections_of(sos, z, p, k)


def test_zpk2sos_optimal_orders_the_sections_with_the_nearest_pole_to_the_circle_last():
    rng = np.random.default_rng(15)
    for _ in range(5):
        # five poles, one of them at the origin as padding, and four zeros
        z, p = _conjugate_roots(rng, 2, 2, scale=1.2), _conjugate_roots(rng, 3, 1)
        sos = _call(z, p, 1.0, pairing="optimal")
        nearness = [min(abs(1 - abs(_section_roots(row)[1]))) for row in sos.numpy()]
        assert nearness == sorted(nearness, reverse=True)


@pytest.mark.parametrize(
    "design",
    [
        lambda: signal.ellip(4, 1, 40, 0.3, output="zpk"),
        lambda: signal.cheby2(6, 60, 0.4, output="zpk"),
        lambda: signal.ellip(8, 0.5, 70, 0.6, output="zpk"),
    ],
    ids=["ellip-4", "cheby2-6", "ellip-8"],
)
def test_zpk2sos_optimal_of_complex_zeros_and_poles_is_no_farther_than_nearest(design):
    z, p, k = design()
    assert (np.imag(z) != 0).all() and (np.imag(p) != 0).all()
    optimal = _call(z, p, k, pairing="optimal")
    _assert_sections_of(optimal, z, p, k)
    assert _sos_distance(optimal) <= _sos_distance(_call(z, p, k, pairing="nearest")) + 1e-10


@pytest.mark.parametrize(
    "z, p",
    [
        (np.array([0.5, -0.5, 0.2]), np.array([0.9, -0.3, 0.1])),
        (
            np.array([0.5, -0.4, 0.8, 0.2]),
            np.array([0.6 + 0.3j, 0.6 - 0.3j, 0.5 + 0.7j, 0.5 - 0.7j]),
        ),
    ],
    ids=["real-roots", "real-zeros-and-complex-poles"],
)
def test_zpk2sos_optimal_takes_real_tensors_and_mixes_real_and_complex_tensors(z, p):
    sos = _call(z, p, 1.5, pairing="optimal")
    assert sos.dtype == F64
    _assert_sections_of(sos, z, p, 1.5)


def test_zpk2sos_of_real_roots_takes_real_tensors():
    z, p = np.array([0.5, -0.5, 0.2]), np.array([0.9, -0.3, 0.1])
    sos = _call(z, p, 2.0)
    assert not z.dtype.kind == "c" and sos.dtype == F64
    np.testing.assert_allclose(sos.numpy(), _scipy_sections(z, p, 2.0, "nearest"), atol=1e-12)


def test_zpk2sos_of_real_zeros_and_complex_poles_mixes_real_and_complex_tensors():
    rng = np.random.default_rng(3)
    z, p = _conjugate_roots(rng, 4, 0), _conjugate_roots(rng, 0, 2)
    assert z.dtype.kind == "f" and p.dtype.kind == "c"
    np.testing.assert_allclose(
        _call(z, p, 1.5).numpy(), _scipy_sections(z, p, 1.5, "nearest"), atol=1e-12
    )


def test_zpk2sos_keep_odd_gives_two_real_poles_the_complex_zeros_where_scipy_fails():
    # one real zero beside a pair, with real poles: SciPy pairs 0.85 with 0.9 and 0.8, then
    # finds no second real zero and raises an IndexError
    z = np.array([0.85, 0.5 + 0.5j, 0.5 - 0.5j])
    p = np.array([0.9, 0.8, 0.7])
    assert _scipy_sections(z, p, 1.0, "keep_odd") is None
    # the complex zeros go with 0.9 and 0.8, and 0.85 with 0.7 in the first-order section
    expected = [[1.0, -0.85, 0.0, -0.7, 0.0], [1.0, -1.0, 0.5, -1.7, 0.72]]
    np.testing.assert_allclose(_call(z, p, 1.0, pairing="keep_odd").numpy(), expected, atol=1e-12)
    # "nearest" pairs the same roots
    np.testing.assert_allclose(
        _call(z, p, 1.0).numpy(), _scipy_sections(z, p, 1.0, "nearest"), atol=1e-12
    )


def test_zpk2sos_sections_have_the_transfer_function_of_the_roots():
    rng = np.random.default_rng(5)
    z, p, k = _conjugate_roots(rng, 1, 2, scale=1.2), _conjugate_roots(rng, 3, 1), 0.7
    b, a = sos2tf(_call(z, p, k))
    expected_b, expected_a = signal.zpk2tf(z, p, k)
    # five zeros and five poles, with a sixth of each at the origin
    np.testing.assert_allclose(b.numpy()[:-1], expected_b.real, atol=1e-12)
    assert b[-1] == 0
    np.testing.assert_allclose(a.numpy()[:-1], expected_a.real[1:], atol=1e-12)
    assert a[-1] == 0


def test_zpk2sos_batched_rows_with_different_numbers_of_real_roots_equal_each_row_alone():
    rng = np.random.default_rng(7)
    # six zeros and six poles in each row, with 6, 2, 0 and 4 real zeros, 2, 0, 6 and 4 real poles
    counts = [(6, 0, 2, 2), (2, 2, 0, 3), (0, 3, 6, 0), (4, 1, 4, 1)]
    z = np.stack([_conjugate_roots(rng, zr, zc, scale=1.2) + 0j for zr, zc, _, _ in counts])
    p = np.stack([_conjugate_roots(rng, pr, pc) + 0j for _, _, pr, pc in counts])
    k = rng.normal(size=4)
    for pairing in ["nearest", "keep_odd", "optimal"]:
        sos, batch_index = zpk2sos(
            torch.from_numpy(z), torch.from_numpy(p), torch.from_numpy(k), pairing=pairing
        )
        assert sos.shape == (12, 5) and batch_index.shape == (12,)
        assert batch_index.dtype == torch.int64
        assert batch_index.tolist() == [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3]
        for i in range(4):
            alone = zpk2sos(
                torch.from_numpy(z[i]),
                torch.from_numpy(p[i]),
                torch.tensor(k[i]),
                pairing=pairing,
            )
            torch.testing.assert_close(sos[3 * i : 3 * i + 3], alone, atol=0, rtol=0)


def test_zpk2sos_batched_sections_filter_each_signal_as_its_own_cascade():
    rng = np.random.default_rng(8)
    counts = [(2, 1, 2, 1), (0, 2, 4, 0), (4, 0, 0, 2), (2, 1, 4, 0)]
    z = np.stack([_conjugate_roots(rng, zr, zc, scale=1.2) + 0j for zr, zc, _, _ in counts])
    p = np.stack([_conjugate_roots(rng, pr, pc) + 0j for _, _, pr, pc in counts])
    k = torch.from_numpy(rng.normal(size=4))
    zt, pt = torch.from_numpy(z), torch.from_numpy(p)
    sos, batch_index = zpk2sos(zt, pt, k)
    x = torch.randn(4, 24, dtype=F64)
    y = sosfilt(sos, x, batch_index=batch_index)
    for i in range(4):
        torch.testing.assert_close(y[i], sosfilt(zpk2sos(zt[i], pt[i], k[i]), x[i]))
    # the model of sos2ss has the same output
    A, B, C, D = sos2ss(sos, batch_index)
    assert A.shape == (4, 4, 4)


def test_zpk2sos_shares_an_unbatched_argument_with_the_batch():
    rng = np.random.default_rng(9)
    z = torch.from_numpy(_conjugate_roots(rng, 2, 1, scale=1.2) + 0j)
    p = torch.from_numpy(np.stack([_conjugate_roots(rng, 2, 1) + 0j for _ in range(3)]))
    sos, batch_index = zpk2sos(z, p, torch.tensor(1.5, dtype=F64))
    assert sos.shape == (6, 5) and batch_index.tolist() == [0, 0, 1, 1, 2, 2]
    torch.testing.assert_close(sos[2:4], zpk2sos(z, p[1], torch.tensor(1.5, dtype=F64)))
    # a gain per row alone batches the outputs too
    sos, batch_index = zpk2sos(z, p[0], torch.tensor([1.0, 2.0], dtype=F64))
    assert sos.shape == (4, 5)
    torch.testing.assert_close(sos[2, :3], 2 * sos[0, :3])


@pytest.mark.parametrize("pairing", ["nearest", "keep_odd", "optimal"])
@pytest.mark.parametrize(
    "z, p",
    [
        ([np.inf, 0.5], [0.9, -0.2]),  # one section, one inf zero
        ([np.inf, np.inf], [0.5 + 0.5j, 0.5 - 0.5j]),  # two, one section
        ([np.inf, 0.5, -0.3, 0.2], [0.9, -0.2, 0.6 + 0.3j, 0.6 - 0.3j]),  # one of four zeros
        ([np.inf, np.inf, 0.4 + 0.2j, 0.4 - 0.2j], [0.9, 0.7, 0.5, -0.2]),  # two of four
        ([np.inf, 0.5, -0.3], [0.9, -0.2, 0.6]),  # odd
        ([np.inf], [0.5 + 0.5j, 0.5 - 0.5j]),  # fewer zeros than poles
    ],
)
def test_zpk2sos_reads_an_infinite_zero_as_a_delay(pairing, z, p):
    z, p = np.array(z), np.array(p)
    k = 1.7
    sos = _call(z, p, k, pairing=pairing)
    assert torch.isfinite(sos).all()
    b, a = sos2tf(sos)
    # H = k z^-D prod (1 - z_i z^-1) / prod (1 - p_j z^-1), the zeros padded to the poles
    finite = z[np.isfinite(z)]
    delay = np.isinf(z).sum()
    expected_b = k * np.convolve(np.poly(finite).real, np.eye(1, delay + 1, delay)[0])
    expected_a = np.poly(p).real
    n = max(len(expected_b), len(expected_a), len(b))
    expected_b = np.pad(expected_b, (0, n - len(expected_b)))
    np.testing.assert_allclose(np.pad(b.numpy(), (0, n - len(b))), expected_b, atol=1e-12)
    np.testing.assert_allclose(
        np.pad(np.r_[1.0, a.numpy()], (0, n - len(a) - 1)),
        np.pad(expected_a, (0, n - len(expected_a))),
        atol=1e-12,
    )


def test_zpk2sos_puts_an_infinite_zero_in_the_numerator_as_a_delay():
    sos = _call(np.array([np.inf, 0.5]), np.array([0.9, -0.2]), 2.0)
    torch.testing.assert_close(sos, torch.tensor([[0.0, 2.0, -1.0, -0.7, -0.18]], dtype=F64))
    sos = _call(np.array([np.inf, np.inf]), np.array([0.9, -0.2]), 2.0)
    torch.testing.assert_close(sos, torch.tensor([[0.0, 0.0, 2.0, -0.7, -0.18]], dtype=F64))


def test_zpk2sos_rejects_a_complex_root_without_its_conjugate():
    p = np.array([0.5, 0.5 + 0.2j, 0.3])
    with pytest.raises(ValueError, match="p has a complex root without its conjugate"):
        _call(np.array([0.1, 0.2]), p, 1.0)
    z = np.array([0.5 + 0.2j, 0.5 + 0.2j])  # two of the same half
    with pytest.raises(ValueError, match="z has a complex root without its conjugate"):
        _call(z, np.array([0.1, 0.2]), 1.0)
    # one row of a batch is enough
    bad = np.stack([np.array([0.5 + 0.2j, 0.5 - 0.2j]), np.array([0.5 + 0.2j, 0.5 + 0.2j])])
    with pytest.raises(ValueError, match="without its conjugate"):
        zpk2sos(torch.from_numpy(bad), torch.from_numpy(bad), torch.ones(2, dtype=F64))


def test_zpk2sos_takes_a_conjugate_pair_that_rounding_made_unequal():
    p = np.array([0.5 + 0.2j, 0.5 * (1 + 1e-14) - 0.2j * (1 - 1e-14), 0.3])
    z = np.array([0.1, -0.2, 0.3])
    np.testing.assert_allclose(
        _call(z, p, 1.0).numpy(), _scipy_sections(z, p, 1.0, "nearest"), atol=1e-10
    )
    # and a root within the tolerance of the real axis is real
    p = np.array([0.5 + 1e-15j, 0.3, 0.2])
    np.testing.assert_allclose(
        _call(z, p, 1.0).numpy(), _scipy_sections(z, p, 1.0, "nearest"), atol=1e-10
    )


def test_zpk2sos_without_roots_is_one_section_of_the_gain():
    empty = np.zeros(0)
    torch.testing.assert_close(
        _call(empty, empty, 3.0), torch.tensor([[3.0, 0, 0, 0, 0]], dtype=F64)
    )
    sos, batch_index = zpk2sos(
        torch.zeros(2, 0, dtype=F64),
        torch.zeros(2, 0, dtype=F64),
        torch.tensor([1.0, 2.0], dtype=F64),
    )
    assert sos[:, 0].tolist() == [1.0, 2.0] and batch_index.tolist() == [0, 1]


@pytest.mark.parametrize("pairing", ["nearest", "keep_odd", "optimal"])
def test_zpk2sos_of_an_empty_batch_gives_empty_sections(pairing):
    sos, batch_index = zpk2sos(
        torch.zeros(0, 3, dtype=torch.complex128),
        torch.zeros(0, 2, dtype=torch.complex128),
        torch.zeros(0, dtype=F64),
        pairing=pairing,
    )
    assert sos.shape == (0, 5) and sos.dtype == F64
    assert batch_index.shape == (0,) and batch_index.dtype == torch.int64


def test_zpk2sos_is_real_in_the_precision_of_the_roots():
    z, p = torch.tensor([0.5, -0.5]), torch.tensor([0.5 + 0.2j, 0.5 - 0.2j])
    assert zpk2sos(z, p, torch.tensor(1.0)).dtype == torch.float32
    sos = zpk2sos(z.double(), p.to(torch.complex128), torch.tensor(1.0, dtype=F64))
    assert sos.dtype == F64


@pytest.mark.parametrize("pairing", ["nearest", "keep_odd", "optimal"])
def test_zpk2sos_gradients_are_finite_with_infinite_zeros_and_origin_roots(pairing):
    z = torch.tensor([np.inf, 0.0, 0.4, np.inf], dtype=F64, requires_grad=True)
    p = torch.tensor([0.5 + 0.2j, 0.5 - 0.2j, 0.9, 0.0], dtype=torch.complex128, requires_grad=True)
    k = torch.tensor(1.2, dtype=F64, requires_grad=True)
    sos = zpk2sos(z, p, k, pairing=pairing)
    (sos**2).sum().backward()
    for t in (z.grad, p.grad, k.grad):
        assert torch.isfinite(t).all()
    assert z.grad[0] == z.grad[3] == 0


@pytest.mark.filterwarnings("ignore:ComplexHalf support is experimental")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_zpk2sos_in_half_precision_is_the_single_precision_result_cast_back(dtype):
    rng = np.random.default_rng(13)
    z = torch.from_numpy(_conjugate_roots(rng, 3, 0)).to(dtype)
    p = torch.from_numpy(_conjugate_roots(rng, 1, 1, scale=0.9) + 0j).to(torch.complex64)
    p_real = torch.from_numpy(_conjugate_roots(rng, 4, 0)).to(dtype)
    k = torch.tensor(1.5, dtype=dtype)
    half = zpk2sos(z, p_real, k)
    single = zpk2sos(z.float(), p_real.float(), k.float())
    assert half.dtype == dtype
    torch.testing.assert_close(half, single.to(dtype), atol=0, rtol=0)
    # batched: the batch index is no result of the precision
    half, index = zpk2sos(z.expand(2, 3), p_real.expand(2, 4), k)
    assert half.dtype == dtype and index.dtype == torch.int64
    del p


@pytest.mark.filterwarnings("ignore:ComplexHalf support is experimental")
def test_zpk2sos_of_complex_half_roots_is_the_single_precision_result_cast_back():
    rng = np.random.default_rng(14)
    z = (
        torch.from_numpy(_conjugate_roots(rng, 2, 1, scale=0.9))
        .to(torch.complex64)
        .to(torch.complex32)
    )
    p = (
        torch.from_numpy(_conjugate_roots(rng, 2, 1, scale=0.9))
        .to(torch.complex64)
        .to(torch.complex32)
    )
    k = torch.tensor(1.5, dtype=torch.float16)
    half = zpk2sos(z, p, k)
    single = zpk2sos(z.to(torch.complex64), p.to(torch.complex64), k.float())
    assert half.dtype == torch.float16
    torch.testing.assert_close(half, single.to(torch.float16), atol=0, rtol=0)


def _scipy_tf2sos_sections(b, a, pairing):
    return np.delete(signal.tf2sos(b, np.r_[1.0, a], pairing=pairing), 3, axis=1)


@pytest.mark.parametrize("pairing", ["nearest", "keep_odd"])
@pytest.mark.parametrize("M_b, M", [(2, 2), (4, 4), (3, 5), (5, 3), (6, 4), (1, 6), (7, 7), (2, 1)])
def test_tf2sos_matches_scipy_sections_exactly(pairing, M_b, M):
    rng = np.random.default_rng(10 * M_b + M)
    for _ in range(3):
        b, a = _random_filter(rng, M_b, M)
        sos = tf2sos(b, a, pairing=pairing)
        assert sos.dtype == F64
        b, a = b.numpy(), a.numpy()
        try:
            expected = _scipy_tf2sos_sections(b, a, pairing)
        except IndexError:
            # SciPy fails to pair a real zero; the sections still multiply out to b / a
            got_b, got_a = sos2tf(sos)
            np.testing.assert_allclose(got_b.numpy()[: len(b)], b, atol=1e-8)
            np.testing.assert_allclose(got_a.numpy()[: len(a)], a, atol=1e-8)
            continue
        np.testing.assert_allclose(sos.numpy(), expected, atol=1e-8)


def test_tf2sos_sections_have_the_transfer_function_of_b_and_a():
    b, a = _random_filter(1, 5, 6)
    got_b, got_a = sos2tf(tf2sos(b, a))
    np.testing.assert_allclose(got_b.numpy(), np.pad(b.numpy(), (0, 1)), atol=1e-10)
    np.testing.assert_allclose(got_a.numpy(), a.numpy(), atol=1e-10)


def test_tf2sos_batched_rows_equal_each_row_alone_and_filter_each_signal():
    b, a = _random_filter(2, 4, 4, 3)
    sos, batch_index = tf2sos(b, a)
    assert sos.shape == (6, 5) and batch_index.tolist() == [0, 0, 1, 1, 2, 2]
    for i in range(3):
        torch.testing.assert_close(sos[2 * i : 2 * i + 2], tf2sos(b[i], a[i]))
    # a shared a gives one filter per b
    sos, batch_index = tf2sos(b, a[0])
    assert sos.shape == (6, 5)
    x = torch.randn(3, 20, dtype=F64)
    y = sosfilt(sos, x, batch_index=batch_index)
    for i in range(3):
        torch.testing.assert_close(y[i], sosfilt(tf2sos(b[i], a[0]), x[i]))


def test_tf2sos_keeps_the_leading_zeros_of_b_as_a_delay():
    b = torch.tensor([0.0, 0.0, 1.0, 0.5], dtype=F64)
    a = torch.tensor([-0.5, 0.06], dtype=F64)
    got_b, got_a = sos2tf(tf2sos(b, a))
    torch.testing.assert_close(got_b[:4], b)
    torch.testing.assert_close(got_a[:2], a)
    assert torch.isfinite(got_b).all()


def test_tf2sos_without_poles_and_with_a_constant_numerator():
    sos = tf2sos(torch.tensor([2.0, 1.0, 0.5], dtype=F64), torch.zeros(0, dtype=F64))
    got_b, got_a = sos2tf(sos)
    np.testing.assert_allclose(got_b.numpy()[:3], [2.0, 1.0, 0.5], atol=1e-12)
    torch.testing.assert_close(
        tf2sos(torch.tensor([3.0], dtype=F64), torch.zeros(0, dtype=F64)),
        torch.tensor([[3.0, 0, 0, 0, 0]], dtype=F64),
    )


def test_tf2sos_of_an_empty_batch_gives_empty_sections():
    sos, batch_index = tf2sos(torch.zeros(0, 3, dtype=F64), torch.zeros(0, 2, dtype=F64))
    assert sos.shape == (0, 5) and batch_index.shape == (0,)


def test_tf2sos_rejects_complex_coefficients_and_an_unknown_pairing():
    b = torch.tensor([1.0, 0.5], dtype=F64)
    a = torch.tensor([-0.5], dtype=F64)
    with pytest.raises(ValueError, match="b and a must be real"):
        tf2sos(b.to(torch.complex128), a)
    with pytest.raises(ValueError, match="b and a must be real"):
        tf2sos(b, a.to(torch.complex128))
    with pytest.raises(ValueError, match="pairing"):
        tf2sos(b, a, pairing="minimal")


@pytest.mark.filterwarnings("ignore:ComplexHalf support is experimental")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_tf2sos_in_half_precision_is_the_single_precision_result_cast_back(dtype):
    b, a = (t.to(dtype) for t in _random_filter(3, 3, 4))
    half = tf2sos(b, a)
    single = tf2sos(b.float(), a.float())
    assert half.dtype == dtype
    torch.testing.assert_close(half, single.to(dtype), atol=0, rtol=0)
