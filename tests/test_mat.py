from itertools import accumulate
from math import comb

import numpy as np
import pytest
import torch

from philtorch.mat import (
    companion,
    confluent_vandermonde,
    find_eigenvectors,
    matrices_cumdot,
    matrix_power_accumulate,
    vandermonde,
)


# Primes, products of two primes, and products of three or more primes, which
# matrices_cumdot splits into nested groups.
@pytest.mark.parametrize("M", [1, 2, 3, 4, 6, 7, 8, 9, 12, 16, 18, 30, 64])
def test_matrices_cumdot(M: int):
    torch.manual_seed(0)
    A = torch.randn(2, 3, M, 2, 2, dtype=torch.float64) / 1.5

    expected = torch.stack(list(accumulate(A.unbind(-3), torch.matmul)), dim=-3)

    assert torch.allclose(matrices_cumdot(A), expected)


def test_matrices_cumdot_of_no_matrices_is_empty():
    A = torch.empty(2, 0, 3, 3, dtype=torch.float64)
    torch.testing.assert_close(matrices_cumdot(A), A)


# n = 0 and n = 1 have paths of their own, and a negative n inverts A first.
@pytest.mark.parametrize("n", [0, 1, -3, 5])
def test_matrix_power_accumulate(n: int):
    torch.manual_seed(0)
    A = torch.randn(2, 3, 3, dtype=torch.float64) + 3 * torch.eye(3, dtype=torch.float64)
    powers = [k if n > 0 else -k for k in range(1, abs(n) + 1)] if n else [0]
    expected = torch.stack([torch.linalg.matrix_power(A, k) for k in powers], dim=-3)
    torch.testing.assert_close(matrix_power_accumulate(A, n), expected)


@pytest.mark.parametrize("name", ["eigenvectors", "power", "cumdot"])
def test_half_precision(name: str):
    torch.manual_seed(0)
    M = torch.randn(4, 3, 3)
    A = (M + M.mT).half()  # symmetric, so real eigenvalues
    eigenvalues = torch.linalg.eigvalsh(A.float()).half()
    fn, args = {
        "eigenvectors": (find_eigenvectors, (A, eigenvalues)),
        "power": (lambda A: matrix_power_accumulate(A, 6), (A,)),
        "cumdot": (matrices_cumdot, (A,)),
    }[name]
    out = fn(*args)
    assert out.dtype == torch.float16
    expected = fn(*(t.float() for t in args)).half()
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


# One pole, whose matrix is [[1]], and several; complex32 runs in complex64.
@pytest.mark.parametrize(
    "M, dtype", [(1, torch.complex128), (3, torch.complex128), (3, torch.complex32)]
)
def test_vandermonde_batched(M: int, dtype: torch.dtype):
    poles = torch.randn(2, 4, M, dtype=torch.complex128).to(dtype)
    powers = torch.arange(M - 1, -1, -1, dtype=torch.float64)
    expected = poles.to(torch.complex128).unsqueeze(-2) ** powers.unsqueeze(-1)
    V = vandermonde(poles)
    assert V.dtype == dtype
    tolerance = {} if dtype == torch.complex128 else {"rtol": 2e-3, "atol": 2e-3}
    torch.testing.assert_close(V.to(torch.complex128), expected, **tolerance)


# bfloat16 and complex32 run in float32 and complex64
@pytest.mark.parametrize(
    "dtype", [torch.float64, torch.complex128, torch.bfloat16, torch.complex32]
)
def test_confluent_vandermonde(dtype):
    poles = torch.tensor([0.9, -0.3, 0.0], dtype=torch.float64)
    poles = poles * (1 + 0.5j) if dtype.is_complex else poles
    poles = poles.to(dtype).to(poles.dtype)  # the reference takes them as rounded
    multiplicity = torch.tensor([3, 1, 2])
    V = confluent_vandermonde(poles.to(dtype), multiplicity)
    p = poles.repeat_interleave(multiplicity)
    order = torch.cat([torch.arange(m) for m in multiplicity.tolist()])
    M = p.numel()
    expected = torch.zeros(M, M, dtype=p.dtype)
    for c, (pc, ec) in enumerate(zip(p.tolist(), order.tolist())):
        for i in range(M):
            n = M - 1 - i
            if n >= ec:
                expected[i, c] = comb(n, ec) * pc ** (n - ec)
    assert V.dtype == dtype
    low = dtype in (torch.bfloat16, torch.complex32)
    tol = dict(rtol=1e-2, atol=1e-2) if low else {}
    torch.testing.assert_close(V.to(p.dtype), expected, **tol)


def test_confluent_vandermonde_batched():
    poles = torch.tensor([[0.5, -0.3], [0.2, 0.9]], dtype=torch.float64)
    multiplicity = torch.tensor([2, 1])
    V = confluent_vandermonde(poles, multiplicity)
    expected = torch.stack([confluent_vandermonde(p, multiplicity) for p in poles])
    torch.testing.assert_close(V, expected)


def test_confluent_vandermonde_companion():
    poles = torch.tensor([0.5, -0.3], dtype=torch.float64)
    multiplicity = torch.tensor([2, 1])
    a = np.poly(poles.repeat_interleave(multiplicity).numpy())[1:]
    V = confluent_vandermonde(poles, multiplicity)
    J = torch.block_diag(
        *[
            p * torch.eye(m, dtype=torch.float64) + torch.diag(torch.ones(m - 1), 1)
            for p, m in zip(poles.tolist(), multiplicity.tolist())
        ]
    )
    C = companion(torch.from_numpy(a))
    torch.testing.assert_close(C @ V, V @ J)


def test_find_eigenvectors_raises_without_a_first_component():
    # the eigenvector of 0.3 has a zero first component
    eigenvalues = torch.tensor([0.5, 0.3], dtype=torch.float64)
    with pytest.raises(torch.linalg.LinAlgError, match="first component"):
        find_eigenvectors(torch.diag(eigenvalues), eigenvalues)


# real or complex eigenvalues of A's precision, whichever A is
@pytest.mark.parametrize(
    "dtype, complex_eigenvalues",
    [(torch.float64, True), (torch.complex128, False), (torch.complex128, True)],
)
def test_find_eigenvectors_dtype(dtype: torch.dtype, complex_eigenvalues: bool):
    A = torch.tensor([[2.0, 1.0], [0.0, 1.0]], dtype=dtype)
    eigenvalues = torch.tensor([2.0, 1.0], dtype=torch.float64)
    eigenvalues = eigenvalues.to(torch.complex128) if complex_eigenvalues else eigenvalues
    V = find_eigenvectors(A, eigenvalues)
    assert V.is_complex() == (dtype.is_complex or complex_eigenvalues)
    torch.testing.assert_close(A.to(V.dtype) @ V, V * eigenvalues.to(V.dtype))


def test_find_eigenvectors_of_empty_matrices_are_empty():
    V = find_eigenvectors(torch.zeros(2, 0, 0), torch.zeros(0, dtype=torch.complex64))
    assert V.shape == (2, 0, 0)
    assert V.dtype == torch.complex64


def test_vandermondes_of_no_poles_are_empty():
    poles = torch.empty(0)
    assert vandermonde(poles).shape == (0, 0)
    assert confluent_vandermonde(poles, torch.empty(0, dtype=torch.int64)).shape == (0, 0)
