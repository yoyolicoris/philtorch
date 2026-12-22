"""State-space models with time-varying coefficients."""

from functools import partial

import torch
from torch import Tensor

from .. import _recur, _ssm
from ..utils import _check_out_idx, _check_shared


def state_space_recursion(
    A: Tensor,
    zi: Tensor,
    x: Tensor,
    *,
    unroll_factor: int | None = None,
    out_idx: int | None = None,
) -> Tensor:
    r"""Compute the states of a linear time-varying recurrence.

    This computes

    .. math::
        \mathbf{h}[n + 1] = A[n] \mathbf{h}[n] + \mathbf{x}[n],
        \quad n = 0, \dots, N - 1,

    starting from :math:`\mathbf{h}[0] = \mathbf{z}_i`, and returns
    :math:`\mathbf{h}[1], \dots, \mathbf{h}[N]`. A 2-D input feeds the
    first state only: :math:`\mathbf{x}[n] = x[n] \mathbf{e}_1`.

    Args:
        A (Tensor): state matrices :math:`A[n]`, of shape :math:`(N, M, M)` to
            share them or :math:`(\text{batch}, N, M, M)`.
        zi (Tensor): the initial state :math:`\mathbf{z}_i`, of shape
            :math:`(\text{batch}, M)`.
        x (Tensor): inputs, of shape :math:`(\text{batch}, N, M)` or
            :math:`(\text{batch}, N)`.
        unroll_factor (int, optional): as in
            :func:`philtorch.lti.state_space_recursion`. Default: ``None``.
        out_idx (int, optional): return only this state. Default: ``None``.

    Returns:
        the states :math:`\mathbf{h}[1], \dots, \mathbf{h}[N]`, of shape
        :math:`(\text{batch}, N, M)`, or :math:`(\text{batch}, N)` with
        :attr:`out_idx`.

    Raises:
        ValueError: if :attr:`x` is not 2-D or 3-D, if :attr:`A`, :attr:`zi`
            and :attr:`x` don't share a dtype and a device, if the shapes do
            not match, if :attr:`out_idx` is not an integer in
            :math:`[-M, M)`, or if :attr:`unroll_factor` is below 1.
        TypeError: if :attr:`unroll_factor` is not an integer.
        NotImplementedError: with ``unroll_factor=None``, if no native kernel
            takes the input, such as :math:`M > 128` (64 complex) on CUDA and
            MPS.

    See Also:
        - :func:`state_space`: a model with input, output and feedthrough
          matrices.
        - :func:`~philtorch.lpv.linear_recurrence`: the scalar case.
        - :func:`philtorch.nl.newton_solve`: non-linear recurrences.

    Example::

        >>> from philtorch.lpv import state_space_recursion
        >>> # Fibonacci numbers: the first state of A[n] = [[1, 1], [1, 0]]
        >>> # for an impulse x[n] and h[0] = 0.
        >>> A = torch.tensor([[1.0, 1.0], [1.0, 0.0]]).expand(5, 2, 2)
        >>> x = torch.tensor([[1.0, 0.0, 0.0, 0.0, 0.0]])
        >>> state_space_recursion(A, torch.zeros(1, 2), x, out_idx=0)
        tensor([[1., 1., 2., 3., 5.]])
    """
    if x.dim() not in (2, 3):
        raise ValueError(f"Input signal must be 2D or 3D (batch, time, [features]), got {x.shape}")
    _check_shared(A=A, zi=zi, x=x)
    _check_A(A, x)
    if x.dim() == 3 and A.size(-1) != x.size(-1):
        raise ValueError(
            f"Last dimension of A must match last dimension of x, "
            f"got A: {A.size(-1)}, x: {x.size(-1)}"
        )

    batch_size = x.size(0)
    M = A.size(-1)
    out_idx = _check_out_idx(out_idx, M)

    if zi.dim() != 2:
        raise ValueError(f"Initial conditions zi must be 2D, got {zi.shape}")
    if zi.size(0) != batch_size:
        raise ValueError(
            f"Batch size of zi must match batch size of x, got zi: {zi.size(0)}, x: {batch_size}"
        )
    if zi.size(1) != M:
        raise ValueError(
            f"Last dimension of zi must match last dimension of A, got zi: {zi.size(1)}, A: {M}"
        )

    return _ssm.recursion(_recur.from_lpv(A), zi, x, unroll_factor=unroll_factor, out_idx=out_idx)


def _prefixes(batch_size: int, N: int) -> str:
    # The prefixes every base shape of state_space's B, C and D takes: time-varying,
    # per signal, or both. Built only for an error: formatting the sizes on every
    # call would make torch.compile specialize on them.
    return f", optionally prefixed with ({N},), ({batch_size},) or ({batch_size}, {N})"


def _check_A(A: Tensor, x: Tensor) -> None:
    """The checks of A, (N, M, M) or (B, N, M, M), against x."""
    if A.dim() not in (3, 4):
        raise ValueError(f"State matrix A must be 3D or 4D, got {A.shape}")
    if A.size(-2) != A.size(-1):
        raise ValueError(f"State matrix A must be square, got {A.shape}")
    if A.size(-3) != x.size(1):
        raise ValueError(
            f"State matrix A must have the same time dimension as x, "
            f"got A: {A.size(-3)}, x: {x.size(1)}"
        )
    if A.dim() == 4 and x.size(0) != A.size(0):
        raise ValueError(
            f"Batch size of A must match batch size of x, got A: {A.size(0)}, x: {x.size(0)}"
        )


def state_space(
    A: Tensor,
    x: Tensor,
    B: Tensor | None = None,
    C: Tensor | None = None,
    D: Tensor | None = None,
    zi: Tensor | None = None,
    unroll_factor: int | None = None,
    out_idx: int | None = None,
) -> Tensor | tuple[Tensor, Tensor]:
    r"""Compute the outputs of a linear time-varying state-space model.

    This computes

    .. math::
        \mathbf{h}[n + 1] &= A[n] \mathbf{h}[n] + B[n] \mathbf{x}[n], \\
        \mathbf{y}[n] &= C[n] \mathbf{h}[n] + D[n] \mathbf{x}[n],

    starting from :math:`\mathbf{h}[0] = \mathbf{z}_i`.

    Each of :attr:`B`, :attr:`C` and :attr:`D` may be constant or time-varying,
    and shared or one per signal: its base shape below can be prefixed with
    :math:`N` for time-varying values, :math:`\text{batch}` for one per
    signal, or :math:`(\text{batch}, N)` for both, except a scalar :attr:`D`
    with a 3-D :attr:`x`. :math:`D` gives as many outputs as :attr:`C`, or as
    the states without :attr:`C`. When several readings of a shape still fit,
    such as with :math:`N = \text{batch}`, each dimension, from the first, is
    :math:`N` if it can be, else :math:`\text{batch}`, else :math:`P`.

    Args:
        A (Tensor): state matrices :math:`A[n]`, of shape :math:`(N, M, M)` or
            :math:`(\text{batch}, N, M, M)`.
        x (Tensor): inputs, of shape :math:`(\text{batch}, N, F)`, or
            :math:`(\text{batch}, N)` for a scalar input.
        B (Tensor, optional): the input matrices, of base shape :math:`(M)`
            for a 2-D :attr:`x` or :math:`(M, F)` for a 3-D one.
            Default: ``None``: a 2-D :attr:`x` feeds the first state, and a 3-D
            one needs :math:`F = M`.
        C (Tensor, optional): the output matrices, of base shape :math:`(M)`
            for a scalar output or :math:`(P, M)` for :math:`P` outputs.
            Default: ``None``, which outputs the states.
        D (Tensor, optional): the feedthrough matrices, of base shape
            :math:`()` or :math:`(P)` for a 2-D :attr:`x`, where :math:`(1)`
            is also accepted for a shared scalar, and :math:`(F)` or
            :math:`(P, F)` for a 3-D one. For a 3-D :attr:`x`, a scalar
            :math:`()` or :math:`(1)` is only accepted constant and shared,
            as :math:`D` times the identity, so the output size must equal
            :math:`F`. Default: ``None``, no feedthrough.
        zi (Tensor, optional): the initial state :math:`\mathbf{z}_i`, of shape
            :math:`(\text{batch}, M)` or :math:`(M)`. Default: ``None``, all
            zero.
        unroll_factor (int, optional): as in
            :func:`philtorch.lti.state_space_recursion`. Default: ``None``.
        out_idx (int, optional): output only this state, instead of using
            :attr:`C`. Default: ``None``.

    Returns:
        the outputs, of shape :math:`(\text{batch}, N)` for a scalar output or
        with :attr:`out_idx`, :math:`(\text{batch}, N, P)` for :math:`P`
        outputs, or :math:`(\text{batch}, N, M)` for the states. With
        :attr:`zi`, a tuple of the outputs and the final state
        :math:`\mathbf{h}[N]`, of shape :math:`(\text{batch}, M)`.

    Raises:
        ValueError: if :attr:`x` is not 2-D or 3-D, if both :attr:`C` and
            :attr:`out_idx` are given, if :attr:`A`, :attr:`B`, :attr:`C`,
            :attr:`D`, :attr:`zi` and :attr:`x` don't share a dtype and a
            device, if :attr:`B`, :attr:`C` or :attr:`D` has an unsupported
            shape, if :attr:`D` gives a different number of outputs from
            :attr:`C`, :attr:`out_idx` or the states, if :attr:`out_idx` is
            not an integer in :math:`[-M, M)`, if the other shapes do not
            match, or if :attr:`unroll_factor` is below 1.
        TypeError: if :attr:`unroll_factor` is not an integer.
        NotImplementedError: with ``unroll_factor=None``, if no native kernel
            takes the input, such as :math:`M > 128` (64 complex) on CUDA and
            MPS.

    See Also:
        - :func:`state_space_recursion`: the recursion alone, which returns
          :math:`\mathbf{h}[1], \dots, \mathbf{h}[N]`.

    Example::

        >>> from philtorch.lpv import state_space
        >>> # An accumulator with a growing input gain, y[n] = h[n]:
        >>> # h[n + 1] = h[n] + (n + 1) x[n], so B of shape (N, M) holds n + 1
        >>> A = torch.ones(4, 1, 1)
        >>> B = torch.tensor([[1.0], [2.0], [3.0], [4.0]])
        >>> state_space(A, torch.ones(1, 4), B=B, C=torch.tensor([1.0]))
        tensor([[0., 1., 3., 6.]])
    """
    _ssm.check_arguments(x, C, out_idx)
    _check_shared(A=A, B=B, C=C, D=D, zi=zi, x=x)
    # A first, so that a fault in A isn't reported as one in B, sized by A.
    _check_A(A, x)

    batch_size, N = x.size(0), x.size(1)
    M = A.size(-1)
    out_idx = _check_out_idx(out_idx, M)
    zi, return_zf = _ssm.initial_state(x, zi, M)

    if B is None:
        Bx = x
    else:
        # Matching on x.dim() first, as lti's _ssm_B does, leaves only the readings
        # for the x at hand, tried in order. Sizes are formatted only for an error:
        # doing it on every call would make torch.compile specialize on them.
        features = x.size(-1)
        match x.dim(), tuple(B.shape):
            case 2, (m,) if m == M:
                Bx = x.unsqueeze(-1) * B
            case 3, (m, f) if (m, f) == (M, features):
                Bx = x @ B.T
            case 2, (n, m) if (n, m) == (N, M):
                Bx = x.unsqueeze(-1) * B
            case 2, (b, m) if (b, m) == (batch_size, M):
                Bx = x.unsqueeze(-1) * B.unsqueeze(1)
            case 3, (n, m, f) if (n, m, f) == (N, M, features):
                Bx = torch.linalg.vecdot(B.conj(), x.unsqueeze(-2))
            case 2, (b, n, m) if (b, n, m) == (batch_size, N, M):
                Bx = x.unsqueeze(-1) * B
            case 3, (b, m, f) if (b, m, f) == (batch_size, M, features):
                Bx = torch.linalg.vecdot(B.unsqueeze(1).conj(), x.unsqueeze(-2))
            case 3, (b, n, m, f) if (b, n, m, f) == (batch_size, N, M, features):
                Bx = torch.linalg.vecdot(B.conj(), x.unsqueeze(-2))
            case _:
                base = f"({M},)" if x.dim() == 2 else f"({M}, {features})"
                raise ValueError(
                    f"Input matrix B must be of base shape {base}{_prefixes(batch_size, N)} "
                    f"for {x.dim()}D input x, got {tuple(B.shape)}"
                )

    h, zf = _ssm.states(
        partial(state_space_recursion, A, zi, Bx, unroll_factor=unroll_factor),
        zi,
        out_idx=out_idx,
        final_state=return_zf,
    )

    if C is not None:
        match C.shape:
            case (CM,) if CM == M:
                Ch = h @ C
            case (CN, CM) if CN == N and CM == M:
                Ch = torch.linalg.vecdot(C.conj(), h)
            case (C_batch, CM) if C_batch == batch_size and CM == M:
                Ch = torch.linalg.vecdot(C.unsqueeze(1).conj(), h)
            case (_, CM) if CM == M:
                Ch = h @ C.T
            case (CN, _, CM) if CN == N and CM == M:
                Ch = torch.linalg.vecdot(C.conj(), h.unsqueeze(-2))
            case (C_batch, CN, CM) if C_batch == batch_size and CM == M and CN == N:
                Ch = torch.linalg.vecdot(C.conj(), h)
            case (C_batch, _, CM) if C_batch == batch_size and CM == M:
                Ch = h @ C.mT
            case (C_batch, CN, _, CM) if C_batch == batch_size and CM == M and CN == N:
                Ch = torch.linalg.vecdot(C.conj(), h.unsqueeze(-2))
            case _:
                raise ValueError(
                    f"Output matrix C must be of base shape ({M},) or (P, {M})"
                    f"{_prefixes(batch_size, N)}, "
                    f"got {tuple(C.shape)}"
                )
    else:
        Ch = h

    if D is None:
        Dx = None
    else:
        # a reading of D gives the outputs C h gives
        scalar_output = Ch.dim() == 2
        features = x.size(-1)
        match x.dim(), tuple(D.shape):
            case 3, (f,) if f == features and scalar_output:
                Dx = x @ D
            case 2, (n,) if n == N and scalar_output:
                Dx = D * x
            case 2, (b,) if b == batch_size and scalar_output:
                Dx = D.unsqueeze(1) * x
            case 2, ():
                Dx = x * D
            case 2, (1,) if scalar_output:
                Dx = x * D
            case 3, (1,) | ():
                Dx = x * D
            case 2, (_,):
                Dx = x.unsqueeze(-1) * D
            case 3, (n, f) if (n, f) == (N, features) and scalar_output:
                Dx = torch.linalg.vecdot(D.conj(), x)
            case 3, (b, f) if (b, f) == (batch_size, features) and scalar_output:
                Dx = torch.linalg.vecdot(D.conj().unsqueeze(1), x)
            case 2, (b, n) if (b, n) == (batch_size, N) and scalar_output:
                Dx = D * x
            case 2, (n, _) if n == N:
                Dx = D * x.unsqueeze(-1)
            case 2, (b, _) if b == batch_size:
                Dx = D.unsqueeze(1) * x.unsqueeze(-1)
            case 3, (_, f) if f == features:
                Dx = x @ D.T
            case 3, (b, n, f) if (b, n, f) == (batch_size, N, features) and scalar_output:
                Dx = torch.linalg.vecdot(D.conj(), x)
            case 2, (b, n, _) if (b, n) == (batch_size, N):
                Dx = D * x.unsqueeze(-1)
            case 3, (n, _, f) if (n, f) == (N, features):
                Dx = torch.linalg.vecdot(D.conj(), x.unsqueeze(-2))
            case 3, (b, _, f) if (b, f) == (batch_size, features):
                Dx = x @ D.mT
            case 3, (b, n, _, f) if (b, n, f) == (batch_size, N, features):
                Dx = torch.linalg.vecdot(D.conj(), x.unsqueeze(-2))
            case _:
                shapes = (
                    f"base shape () or (P,){_prefixes(batch_size, N)}"
                    if x.dim() == 2
                    else f"shape () or (1,), or base shape ({features},) or "
                    f"(P, {features}){_prefixes(batch_size, N)}"
                )
                raise ValueError(
                    f"Input matrix D must be of {shapes} for {x.dim()}D input x, "
                    f"got {tuple(D.shape)}"
                )

    y = _ssm.outputs(Ch, Dx)

    if return_zf:
        return y, zf
    return y
