"""Batched matrix helpers for building and evaluating state-space filters."""

from itertools import accumulate

import torch
import torch.nn.functional as F
from sympy.ntheory import factorint
from torch import Tensor

from .utils import _as_int, _check_inexact, _in_accumulation_dtype, _is_inexact


@_in_accumulation_dtype
def find_eigenvectors(A: Tensor, eigenvalues: Tensor) -> Tensor:
    r"""Compute unit-norm eigenvectors of square matrices from eigenvalues.

    For each eigenvalue :math:`\lambda`, this returns the solution
    :math:`\mathbf{v}` of :math:`(A - \lambda I) \mathbf{v} = \mathbf{0}`
    that has unit 2-norm and a real, positive first component.

    Args:
        A (Tensor): square matrices of shape :math:`(*, M, M)`, where :math:`*`
            is zero or more batch dimensions.
        eigenvalues (Tensor): eigenvalues of :attr:`A`, of shape
            :math:`(*, M)`. Their batch dimensions must broadcast to those of
            :attr:`A`.

    Returns:
        the eigenvectors, of shape :math:`(*, M, M)`. Column :math:`k` is the
        eigenvector for ``eigenvalues[..., k]``. They are complex when
        :attr:`A` or :attr:`eigenvalues` is, and real otherwise.

    Raises:
        ValueError: if :attr:`A` is less than 2-D or not square,
            :attr:`eigenvalues` is 0-D, the number of eigenvalues does not
            match the size of :attr:`A`, or :attr:`A` and :attr:`eigenvalues`
            differ in precision or device (real and complex inputs of one
            precision mix).
        torch.linalg.LinAlgError: if an eigenvector's first component is zero,
            or an eigenvalue has more than one independent eigenvector.

    See Also:
        - :func:`vandermonde`: the eigenvectors of companion matrices, in closed
          form.

    Example::

        >>> from philtorch.mat import find_eigenvectors
        >>> # the eigenvalues 2 and 1 of [[2, 1], [0, 1]]
        >>> A = torch.tensor([[2.0, 1.0], [0.0, 1.0]])
        >>> find_eigenvectors(A, torch.tensor([2.0, 1.0]))
        tensor([[ 1.0000,  0.7071],
                [ 0.0000, -0.7071]])
    """
    if A.dim() < 2:
        raise ValueError("Matrix A must be at least 2D.")
    if eigenvalues.dim() < 1:
        raise ValueError("Eigenvalues must be at least 1D.")
    if A.size(-2) != A.size(-1):
        raise ValueError("Matrix A must be square.")
    if A.size(-1) != eigenvalues.size(-1):
        raise ValueError("Eigenvalues must match the size of A.")
    _check_inexact(precision=True, A=A, eigenvalues=eigenvalues)

    n = A.size(-1)
    eye = torch.eye(n, device=A.device, dtype=A.dtype)
    W = A.unsqueeze(-3) - eigenvalues[..., None, None] * eye
    if n == 0:  # no column to split off: the empty (*, 0, 0) result
        return W.flatten(-3, -2)
    B, W = torch.split(W, [1, n - 1], dim=-1)

    # Least squares without the normal equations, whose condition number is
    # the square of W's. CPU drivers report the rank, which a CUDA driver
    # checks itself.
    X, _, rank, _ = torch.linalg.lstsq(W, -B)
    if rank.numel() and (rank < n - 1).any():
        raise torch.linalg.LinAlgError(
            "An eigenvector has a zero first component, or an eigenvalue has more "
            "than one independent eigenvector."
        )
    X = X.reshape(A.shape[:-2] + (n, n - 1))
    X = torch.cat([X.new_ones(X.shape[:-1] + (1,)), X], dim=-1)
    X = X / torch.linalg.vector_norm(X, dim=-1, keepdim=True)
    return X.mT


def companion(a: Tensor) -> Tensor:
    r"""Return the companion matrices of monic polynomials.

    For coefficients :math:`a_1, \dots, a_M`, this returns

    .. math::
        C = \begin{bmatrix}
            -a_1 & -a_2 & \cdots & -a_{M-1} & -a_M \\
            1 & 0 & \cdots & 0 & 0 \\
            0 & 1 & \cdots & 0 & 0 \\
            \vdots & \vdots & \ddots & \vdots & \vdots \\
            0 & 0 & \cdots & 1 & 0
        \end{bmatrix}.

    Its eigenvalues are the roots of :math:`z^M + a_1 z^{M-1} + \cdots + a_M`,
    which are the poles of the all-pole filter
    :math:`1 / (1 + a_1 z^{-1} + \cdots + a_M z^{-M})`, so :math:`C` is the
    state matrix of that filter in state-space form.

    Args:
        a (Tensor): polynomial coefficients without the leading 1, of shape
            :math:`(*, M)`. This is the ``a`` that
            :func:`philtorch.lti.lfilter` takes, which omits SciPy's leading
            ``a[0] = 1``.

    Returns:
        the companion matrices, of shape :math:`(*, M, M)`, with the dtype and
        device of :attr:`a`.

    Raises:
        ValueError: if :attr:`a` is 0-D.

    See Also:
        - :func:`vandermonde`: the eigenvectors of these matrices, from their
          eigenvalues.
        - :func:`confluent_vandermonde`: the generalised eigenvectors, for
          repeated eigenvalues.

    Example::

        >>> from philtorch.mat import companion
        >>> # 1 - 0.25 z^-1 - 0.125 z^-2
        >>> companion(torch.tensor([-0.25, -0.125]))
        tensor([[0.2500, 0.1250],
                [1.0000, 0.0000]])
    """
    if a.dim() < 1:
        raise ValueError("All-pole coefficients must be at least 1D.")
    M = a.size(-1)
    c = torch.cat([-a, a.new_zeros(a.shape[:-1] + (M * (M - 1),))], dim=-1).unflatten(-1, (M, M))
    c[..., 1:, :-1].diagonal(dim1=-2, dim2=-1).fill_(1)
    return c


@_in_accumulation_dtype
def vandermonde(poles: Tensor) -> Tensor:
    r"""Return the Vandermonde matrices of descending powers of poles.

    For poles :math:`p_0, \dots, p_{M-1}`, this returns

    .. math::
        V = \begin{bmatrix}
            p_0^{M-1} & p_1^{M-1} & \cdots & p_{M-1}^{M-1} \\
            \vdots & \vdots & & \vdots \\
            p_0 & p_1 & \cdots & p_{M-1} \\
            1 & 1 & \cdots & 1
        \end{bmatrix},

    the transpose of :func:`torch.linalg.vander`'s matrix, with the powers in
    descending order. Its columns are the eigenvectors of the :func:`companion`
    matrix :math:`C` whose eigenvalues are the poles, so
    :math:`C V = V \operatorname{diag}(p_0, \dots, p_{M-1})`.

    Integer poles give an exact integer matrix.

    Args:
        poles (Tensor): the poles, of shape :math:`(*, M)`, where :math:`*` is
            zero or more batch dimensions.

    Returns:
        the Vandermonde matrices, of shape :math:`(*, M, M)`, with the dtype
        and device of :attr:`poles`.

    Raises:
        ValueError: if :attr:`poles` is 0-D or bool.

    See Also:
        - :func:`companion`
        - :func:`confluent_vandermonde`: the matrix for repeated poles.

    Example::

        >>> from philtorch.mat import companion, vandermonde
        >>> # the poles 0.5 and -0.25
        >>> poles = torch.tensor([0.5, -0.25])
        >>> V = vandermonde(poles)
        >>> V
        tensor([[ 0.5000, -0.2500],
                [ 1.0000,  1.0000]])
        >>> # 1 - 0.25 z^-1 - 0.125 z^-2 has these poles
        >>> C = companion(torch.tensor([-0.25, -0.125]))
        >>> torch.allclose(C @ V, V @ torch.diag(poles))
        True
    """
    if poles.dim() == 0:
        raise ValueError("poles must be at least 1-D.")
    _check_inexact(integers=True, poles=poles)
    # torch.linalg.vander takes two poles or more
    if poles.size(-1) < 2:
        return poles.unsqueeze(-1).expand(*poles.shape, poles.size(-1)).pow(0)
    # linalg.vander gives int64 for a narrower integer
    return torch.linalg.vander(poles).flip(-1).mT.to(poles.dtype)


@_in_accumulation_dtype
def confluent_vandermonde(poles: Tensor, multiplicity: Tensor) -> Tensor:
    r"""Return the confluent Vandermonde matrix of descending powers of poles.

    For poles :math:`p_0, \dots, p_{U-1}` of multiplicities
    :math:`m_0, \dots, m_{U-1}`, this returns the :math:`M \times M` matrix,
    :math:`M = m_0 + \cdots + m_{U-1}`,

    .. math::
        V = \begin{bmatrix} V_0 & V_1 & \cdots & V_{U-1} \end{bmatrix},
        \quad
        V_i = \begin{bmatrix}
            p_i^{M-1} & (M-1) p_i^{M-2} & \cdots
                & \binom{M-1}{m_i-1} p_i^{M-m_i} \\
            \vdots & \vdots & & \vdots \\
            p_i & 1 & \cdots & 0 \\
            1 & 0 & \cdots & 0
        \end{bmatrix}.

    Column :math:`k` of :math:`V_i`, :math:`k = 0, \dots, m_i - 1`, is the
    derivative of order :math:`k` in :math:`p_i` of :func:`vandermonde`'s
    column, divided by :math:`k!`, so with every multiplicity 1, :math:`V` is
    :func:`vandermonde`'s matrix. When the :math:`p_i` differ from each other,
    the columns are the generalised eigenvectors of the :func:`companion`
    matrix :math:`C` whose eigenvalues are the poles, of those multiplicities:
    :math:`C V = V J`, with :math:`J` the Jordan form of :math:`C`, its block
    of :math:`p_i`, of size :math:`m_i`, in the place of :math:`V_i`.

    Integer poles give an exact integer matrix.

    Args:
        poles (Tensor): the poles, of shape :math:`(*, U)`.
        multiplicity (Tensor): the multiplicities :math:`m_i \ge 1`, an
            ``torch.int32`` or ``torch.int64`` tensor of shape :math:`(U)`,
            shared by the batch.

    Returns:
        the matrices, of shape :math:`(*, M, M)`, with the dtype and device of
        :attr:`poles`.

    Raises:
        ValueError: if :attr:`poles` is 0-D or bool.
        ValueError: if :attr:`multiplicity` is not ``torch.int32`` or
            ``torch.int64``, is not on the device of :attr:`poles`, is not of
            shape :math:`(U)`, or has an entry below 1.

    See Also:
        - :func:`vandermonde`
        - :func:`companion`

    Example::

        >>> from philtorch.mat import companion, confluent_vandermonde
        >>> # a double pole at 0.5: a = [-1, 0.25], as
        >>> # 1 - z^-1 + 0.25 z^-2 = (1 - 0.5 z^-1)^2
        >>> V = confluent_vandermonde(torch.tensor([0.5]), torch.tensor([2]))
        >>> V
        tensor([[0.5000, 1.0000],
                [1.0000, 0.0000]])
        >>> C = companion(torch.tensor([-1.0, 0.25]))
        >>> J = torch.tensor([[0.5, 1.0], [0.0, 0.5]])
        >>> torch.allclose(C @ V, V @ J)
        True
    """
    if poles.dim() == 0:
        raise ValueError("poles must be at least 1-D.")
    _check_inexact(integers=True, poles=poles)
    if multiplicity.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"multiplicity must be int32 or int64, got {multiplicity.dtype}.")
    if multiplicity.device != poles.device:
        raise ValueError(f"multiplicity must be on poles's device, got {multiplicity.device}.")
    if multiplicity.shape != poles.shape[-1:]:
        raise ValueError(
            f"multiplicity must be of shape {tuple(poles.shape[-1:])}, "
            f"got {tuple(multiplicity.shape)}."
        )
    if bool((multiplicity < 1).any()):
        raise ValueError("multiplicity must be at least 1.")
    M = int(multiplicity.sum())
    if M == 0:
        return poles.unsqueeze(-1).expand(*poles.shape, 0)
    # the order of each column's derivative: its offset in its pole's block
    first = multiplicity.cumsum(0) - multiplicity
    e = torch.arange(M, device=poles.device) - first.repeat_interleave(multiplicity, output_size=M)
    p = poles.repeat_interleave(multiplicity, dim=-1, output_size=M)
    # row i of column k is row n - e_k of the matrix read from row e,
    # n = M - 1 - i, and zero where n < e_k
    row = torch.arange(M - 1, -1, -1, device=p.device).unsqueeze(-1) - e.unsqueeze(-2)
    H = _confluent_vandermonde(p, e, M)
    return H.gather(-2, row.clamp(min=0).expand_as(H)) * (row >= 0)


def _confluent_vandermonde(p: Tensor, e: Tensor, rows: int) -> Tensor:
    r"""The confluent Vandermonde matrix of ascending powers from row
    :math:`e`, of shape (*, rows, M).

    Entry [i, k] is :math:`\binom{i + e_k}{e_k} p_k^i`, the impulse response
    of :math:`1 / (1 - p_k z^{-1})^{e_k + 1}`, which ``residuez`` and
    ``invresz`` use. A cumulative product builds it from the ratios
    :math:`p_k (i + e_k) / i` of consecutive rows, which keeps the binomials
    exact up to rounding, with no gamma functions. Integer ``p`` gives exact
    integers: the binomials of each :math:`e` are the running sums of those of
    :math:`e - 1`.
    """
    if not _is_inexact(p):
        column = p.new_ones(rows)
        table = [column]
        for _ in range(int(e.max())):
            column = column.cumsum(0, dtype=p.dtype)
            table.append(column)
        powers = p.unsqueeze(-2) ** torch.arange(rows, dtype=p.dtype, device=p.device)[:, None]
        return torch.stack(table)[e].mT * powers
    n = torch.arange(1, rows, dtype=p.dtype.to_real(), device=p.device).unsqueeze(-1)
    ratios = p.unsqueeze(-2) * ((n + e.unsqueeze(-2)) / n)
    return torch.cumprod(F.pad(ratios, (0, 0, 1, 0), value=1), dim=-2)


@_in_accumulation_dtype
def matrix_power_accumulate(A: Tensor, n: int) -> Tensor:
    r"""Return the powers of square matrices up to :math:`A^n`.

    For :math:`n > 0`, this returns :math:`A, A^2, \dots, A^n` stacked along a
    new dimension.

    Args:
        A (Tensor): square matrices of shape :math:`(*, M, M)`, where :math:`*`
            is zero or more batch dimensions.
        n (int): the highest power. A negative :attr:`n` returns the powers of
            the inverse, :math:`A^{-1}, \dots, A^{n}`, and :math:`n = 0` returns
            the identity.

    Returns:
        the powers, of shape :math:`(*, |n|, M, M)`, or :math:`(*, 1, M, M)`
        when :math:`n = 0`. Entry ``[..., k, :, :]`` is :math:`A^{k+1}`, or
        :math:`A^{-(k+1)}` for a negative :attr:`n`. The dtype and device are
        those of :attr:`A`.

    Raises:
        ValueError: if :attr:`A` is not a batch of square matrices, or
            :attr:`n` is not an integer.
        torch.linalg.LinAlgError: if :attr:`n` is negative and a matrix in
            :attr:`A` is singular.

    See Also:
        - :func:`matrices_cumdot`: the running products of different matrices.

    Example::

        >>> from philtorch.mat import matrix_power_accumulate
        >>> # the entry (0, 1) of A, A^2, A^3, where A^k = [[1, k], [0, 1]]
        >>> A = torch.tensor([[1.0, 1.0], [0.0, 1.0]])
        >>> matrix_power_accumulate(A, 3)[:, 0, 1]
        tensor([1., 2., 3.])
    """
    if A.dim() < 2:
        raise ValueError("Input matrix A must have at least 2 dimensions.")
    if A.size(-2) != A.size(-1):
        raise ValueError("Input matrix A must be square.")
    n = _as_int(n, f"n must be an integer, got {n!r}.")

    if n == 0:
        return (
            torch.eye(A.size(-1), device=A.device, dtype=A.dtype)
            .broadcast_to(A.shape)
            .unsqueeze(-3)
        )
    elif n < 0:
        Ainv = torch.linalg.inv(A)
        return matrix_power_accumulate(Ainv, -n)
    elif n == 1:
        return A.unsqueeze(-3)

    factors = factorint(n, multiple=True)
    return _mat_pwr_accum_runner(A, factors)


def _mat_pwr_accum_runner(A: Tensor, factors: list[int]) -> Tensor:
    fac, *factors = factors
    accums = torch.stack(list(accumulate([A] * fac, torch.matmul)), dim=-3)
    if len(factors) == 0:
        return accums
    higher_powers = _mat_pwr_accum_runner(accums[..., -1, :, :], factors)
    tmp = accums[..., None, :-1, :, :] @ higher_powers[..., :-1, None, :, :]
    return torch.cat(
        [
            accums,
            torch.cat([tmp, higher_powers[..., 1:, None, :, :]], dim=-3).flatten(-4, -3),
        ],
        dim=-3,
    )


@_in_accumulation_dtype
def matrices_cumdot(A: Tensor) -> Tensor:
    r"""Return the running products of a sequence of matrices.

    For matrices :math:`A_1, \dots, A_N` along dimension ``-3``, this computes

    .. math::
        P_k = A_1 A_2 \cdots A_k, \quad k = 1, \dots, N.

    Args:
        A (Tensor): sequences of square matrices of shape :math:`(*, N, M, M)`,
            where :math:`*` is zero or more batch dimensions.

    Returns:
        the running products :math:`P_1, \dots, P_N`, of shape
        :math:`(*, N, M, M)`, with the dtype and device of :attr:`A`.

    Raises:
        ValueError: if :attr:`A` is not a batch of square-matrix sequences.

    See Also:
        - :func:`matrix_power_accumulate`: the running products of one matrix,
          its powers.

    Example::

        >>> from philtorch.mat import matrices_cumdot
        >>> # P_4 = A_1 A_2 A_3 A_4, which is P[3]
        >>> A = torch.randn(6, 2, 2, dtype=torch.float64)
        >>> P = matrices_cumdot(A)
        >>> torch.allclose(P[3], A[0] @ A[1] @ A[2] @ A[3])
        True
    """
    if A.dim() < 3:
        raise ValueError("Input tensor A must have at least 3 dimensions.")
    if A.size(-2) != A.size(-1):
        raise ValueError("Input tensor A must have square matrices.")

    N = A.size(-3)
    if N <= 1:
        return A
    return _mat_cumdot_runner(A, factorint(N, multiple=True))


def _mat_cumdot_runner(A: Tensor, factors: list[int]) -> Tensor:
    group, *factors = factors
    if not factors:
        return torch.stack(list(accumulate(A.unbind(-3), torch.matmul)), dim=-3)

    # Split the N matrices into consecutive groups of `group`, take products
    # within each group, then prefix the products of all earlier groups. The
    # earlier groups multiply from the left, as the matrices don't commute.
    A = A.unflatten(-3, (-1, group))
    accums = torch.stack(list(accumulate(A.unbind(-3), torch.matmul)), dim=-3)
    totals = _mat_cumdot_runner(accums[..., -1, :, :], factors)
    tmp = totals[..., :-1, None, :, :] @ accums[..., 1:, :-1, :, :]
    return torch.cat(
        [
            accums[..., :1, :, :, :],
            torch.cat([tmp, totals[..., 1:, None, :, :]], dim=-3),
        ],
        dim=-4,
    ).flatten(-4, -3)
