"""State-space models with time-invariant coefficients."""

from functools import partial

import torch
from torch import Tensor

from .. import _recur, _ssm
from ..utils import (
    _COMPLEX,
    _accumulation_dtype,
    _check_out_idx,
    _check_shared,
    _is_inexact,
)
from .recur import linear_recurrence


def state_space_recursion(
    A: Tensor,
    zi: Tensor,
    x: Tensor,
    *,
    unroll_factor: int | None = None,
    out_idx: int | None = None,
) -> Tensor:
    r"""Compute the states of a linear time-invariant recurrence.

    This computes

    .. math::
        \mathbf{h}[n + 1] = A \mathbf{h}[n] + \mathbf{x}[n],
        \quad n = 0, \dots, N - 1,

    starting from :math:`\mathbf{h}[0] = \mathbf{z}_i`, and returns
    :math:`\mathbf{h}[1], \dots, \mathbf{h}[N]`. A 2-D input feeds the
    first state only: :math:`\mathbf{x}[n] = x[n] \mathbf{e}_1`.

    Args:
        A (Tensor): state matrices, of shape :math:`(M, M)` or
            :math:`(\text{batch}, M, M)`.
        zi (Tensor): the initial state :math:`\mathbf{z}_i`, of shape
            :math:`(\text{batch}, M)`.
        x (Tensor): inputs, of shape :math:`(\text{batch}, N, M)` or
            :math:`(\text{batch}, N)`.
        unroll_factor (int, optional): ``None`` runs a native kernel, which
            doesn't take every input (see Raises). An integer runs PyTorch ops
            on any device, in the dtypes their matrix products take there:
            integers on CPU, but not on CUDA. ``1`` runs the sequential loop,
            as does :math:`N` or more, and a value from 2 to :math:`N - 1` is
            the block length of a block-unrolled recursion. Default: ``None``.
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
        - :func:`~philtorch.lti.linear_recurrence`: the scalar case.

    Example::

        >>> from philtorch.lti import state_space_recursion
        >>> # Fibonacci numbers: the first state of A = [[1, 1], [1, 0]] for
        >>> # an impulse x[n] and h[0] = 0.
        >>> A = torch.tensor([[1.0, 1.0], [1.0, 0.0]])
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

    return _ssm.recursion(_recur.from_lti(A), zi, x, unroll_factor=unroll_factor, out_idx=out_idx)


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
    r"""Compute the outputs of a linear time-invariant state-space model.

    This computes

    .. math::
        \mathbf{h}[n + 1] &= A \mathbf{h}[n] + B \mathbf{x}[n], \\
        \mathbf{y}[n] &= C \mathbf{h}[n] + D \mathbf{x}[n],

    starting from :math:`\mathbf{h}[0] = \mathbf{z}_i`.

    Args:
        A (Tensor): state matrices, of shape :math:`(M, M)` or
            :math:`(\text{batch}, M, M)`.
        x (Tensor): inputs, of shape :math:`(\text{batch}, N, F)`, or
            :math:`(\text{batch}, N)` for a scalar input.
        B (Tensor, optional): the input matrix, of shape :math:`(M)` or
            :math:`(\text{batch}, M)` for a 2-D :attr:`x`, and :math:`(M, F)`
            or :math:`(\text{batch}, M, F)` for a 3-D one. Default: ``None``:
            a 2-D :attr:`x` feeds the first state, and a 3-D one needs
            :math:`F = M`.
        C (Tensor, optional): the output matrix, of shape :math:`(M)` or
            :math:`(\text{batch}, M)` for a scalar output, or :math:`(P, M)`
            or :math:`(\text{batch}, P, M)` for :math:`P` outputs. With
            :math:`P = \text{batch}`, a 2-D one is read as
            :math:`(\text{batch}, M)`. Default: ``None``, which outputs the
            states.
        D (Tensor, optional): the feedthrough matrix. For a 2-D :attr:`x`, of
            shape :math:`()`, :math:`(1)`, :math:`(\text{batch})`,
            :math:`(P)` or :math:`(\text{batch}, P)`; for a 3-D one,
            :math:`()`, :math:`(1)`, :math:`(F)`, :math:`(\text{batch}, F)`,
            :math:`(P, F)` or :math:`(\text{batch}, P, F)`.
            :math:`D` gives as many outputs as :attr:`C`, or as the states
            without :attr:`C`; when two readings still fit, such as
            :math:`P = \text{batch}`, the batched one wins.
            Default: ``None``, no feedthrough.
        zi (Tensor, optional): the initial state :math:`\mathbf{z}_i`, of shape
            :math:`(\text{batch}, M)` or :math:`(M)`. Default: ``None``, all
            zero.
        unroll_factor (int, optional): as in :func:`state_space_recursion`.
            Default: ``None``.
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
        - :func:`diag_state_space`: the same outputs, for a diagonalisable
          :attr:`A`, through its eigendecomposition.
        - :func:`~philtorch.lti.delay_state_space`: a model with a delay line
          for each state, such as a feedback delay network.
        - :func:`~philtorch.lti.cascade_ss`: combine models in cascade into one.

    Example::

        >>> from philtorch.lti import state_space
        >>> # Fibonacci numbers: y[n] = C h[n] with A = [[1, 1], [1, 0]],
        >>> # C = [1, 0] and an impulse x[n].
        >>> A = torch.tensor([[1.0, 1.0], [1.0, 0.0]])
        >>> x = torch.tensor([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
        >>> state_space(A, x, C=torch.tensor([1.0, 0.0]))
        tensor([[0., 1., 1., 2., 3., 5., 8.]])
    """
    _ssm.check_arguments(x, C, out_idx)
    _check_shared(A=A, B=B, C=C, D=D, zi=zi, x=x)
    # A first, so that a fault in A isn't reported as one in B, sized by A.
    _check_A(A, x)

    batch_size = x.size(0)
    M = A.size(-1)
    out_idx = _check_out_idx(out_idx, M)
    zi, return_zf = _ssm.initial_state(x, zi, M)

    Bx = _ssm_B(B, x, batch_size, M)

    h, zf = _ssm.states(
        partial(state_space_recursion, A, zi, Bx, unroll_factor=unroll_factor),
        zi,
        out_idx=out_idx,
        final_state=return_zf,
    )

    y = _ssm_C_D(h, x, C, D, batch_size, M)

    if return_zf:
        return y, zf
    return y


def _check_A(A: Tensor, x: Tensor) -> None:
    """The checks of A, (M, M) or (B, M, M), against x."""
    if A.dim() not in (2, 3):
        raise ValueError(f"State matrix A must be 2D or 3D, got {A.shape}")
    if A.size(-2) != A.size(-1):
        raise ValueError(f"State matrix A must be square, got {A.shape}")
    if A.dim() == 3 and x.size(0) != A.size(0):
        raise ValueError(
            f"Batch size of A must match batch size of x, got A: {A.size(0)}, x: {x.size(0)}"
        )


def _ssm_B(B, x, batch_size, M):
    r"""Return :math:`B \mathbf{x}[n]` for every step.

    This takes the shapes :func:`state_space` accepts, and returns :attr:`x`
    itself without :attr:`B`.
    """
    if B is None:
        return x

    # Matching on x.dim() first makes every case unambiguous, e.g. an (M, F)
    # matrix is never mistaken for a batched (B, M) vector when B == M.
    features = x.size(-1)
    match x.dim(), tuple(B.shape):
        case 2, (m,) if m == M:
            return x.unsqueeze(-1) * B
        case 2, (b, m) if (b, m) == (batch_size, M):
            return x.unsqueeze(-1) * B.unsqueeze(1)
        case 3, (m, f) if (m, f) == (M, features):
            return x @ B.T
        case 3, (b, m, f) if (b, m, f) == (batch_size, M, features):
            return x @ B.mT
    raise _ssm_B_shape_error(B, x, batch_size, M)


def _ssm_B_shape_error(B, x, batch_size, M):
    if x.dim() == 2:
        allowed = f"({M},) or ({batch_size}, {M})"
    else:
        features = x.size(-1)
        allowed = f"({M}, {features}) or ({batch_size}, {M}, {features})"
    return ValueError(
        f"Input matrix B must be of shape {allowed} for {x.dim()}D input x, got {tuple(B.shape)}"
    )


def _ssm_D(D, x, batch_size, scalar_output):
    r"""Return :math:`D \mathbf{x}[n]` for every step.

    This takes the shapes :func:`state_space` accepts, read as giving one
    output if :attr:`scalar_output`, and :math:`P` otherwise.
    """
    features = x.size(-1)
    match x.dim(), tuple(D.shape):
        case 2, (b,) if b == batch_size and scalar_output:
            return D.unsqueeze(1) * x
        case 2, ():
            return x * D
        case 2, (1,) if scalar_output:
            return x * D
        case 2, (_,):
            return x.unsqueeze(-1) * D
        case 2, (b, _) if b == batch_size:
            return x.unsqueeze(-1) * D.unsqueeze(1)
        case 3, (f,) if f == features and scalar_output:
            return x @ D
        case 3, () | (1,):
            return x * D
        case 3, (b, f) if (b, f) == (batch_size, features) and scalar_output:
            return (x @ D.unsqueeze(-1)).squeeze(-1)
        case 3, (_, f) if f == features:
            return x @ D.T
        case 3, (b, _, f) if (b, f) == (batch_size, features):
            return x @ D.mT
        case 2, _:
            allowed = f"(), (1,), ({batch_size},), (P,), or ({batch_size}, P)"
        case _:
            allowed = (
                f"(), (1,), ({features},), ({batch_size}, {features}), "
                f"(P, {features}), or ({batch_size}, P, {features})"
            )
    raise ValueError(
        f"Input matrix D must be of shape {allowed} for {x.dim()}D input x, got {tuple(D.shape)}"
    )


def _ssm_C_D(h, x, C, D, batch_size, M):
    r"""Return :math:`C \mathbf{h}[n] + D \mathbf{x}[n]` for every step.

    This takes the shapes :func:`state_space` accepts. Where a batched and an
    unbatched shape coincide, such as :math:`P = B`, the batched reading
    wins.
    """
    if C is not None:
        match tuple(C.shape):
            case (m,) if m == M:
                Ch = h @ C
            case (b, m) if (b, m) == (batch_size, M):
                Ch = (h @ C.unsqueeze(-1)).squeeze(-1)
            case (_, m) if m == M:
                Ch = h @ C.T
            case (b, _, m) if (b, m) == (batch_size, M):
                Ch = h @ C.mT
            case _:
                raise ValueError(
                    f"Output matrix C must be of shape ({M},), ({batch_size}, {M}), "
                    f"(P, {M}), or ({batch_size}, P, {M}), got {tuple(C.shape)}"
                )
    else:
        Ch = h

    return _ssm.outputs(Ch, None if D is None else _ssm_D(D, x, batch_size, Ch.dim() == 2))


def _pfefilt(
    r: Tensor,
    p: Tensor,
    g: Tensor,
    x: Tensor,
    zi: Tensor | None,
    batch_index: Tensor | None,
    multiplicity: Tensor | None,
    unroll_factor: int | None,
) -> Tensor | tuple[Tensor, Tensor]:
    """Run :func:`~philtorch.lti.pfefilt` on arguments that are already checked.

    ``x`` is 2-D, ``(B, N)``. The final states, with ``zi``, are flat: one
    per term, of every row without ``batch_index``.
    """
    B, N = x.shape
    U = p.size(0)
    shared = batch_index is None
    real = not g.is_complex()
    return_zf = zi is not None
    cdtype = x.dtype.to_complex()
    r, p = r.to(cdtype), p.to(cdtype)
    if shared:
        # every row runs every term
        batch_index = torch.arange(B, device=x.device).repeat_interleave(U)
        r, p = r.repeat(B), p.repeat(B)
        if multiplicity is not None:
            multiplicity = multiplicity.repeat(B)
    zi = r.new_zeros(r.shape) if zi is None else zi.to(cdtype).flatten()
    if multiplicity is None:
        # every pole is a chain of one term
        first, goes_on = torch.ones(r.numel(), dtype=torch.bool, device=x.device), None
    else:
        # the first term of each pole, and whether the next entry continues the chain
        pole = torch.arange(p.numel(), device=x.device)
        pole = pole.repeat_interleave(multiplicity, output_size=r.numel())
        p, batch_index = p[pole], batch_index[pole]
        first = torch.ones_like(pole, dtype=torch.bool)
        first[1:] = pole[1:] != pole[:-1]
        goes_on = torch.zeros_like(first)
        goes_on[:-1] = pole[1:] == pole[:-1]
    if real:
        real_pole = p.imag == 0

    # Each round runs one power of the chains of one kind, from power 1, adds
    # their terms to the output, and passes on the chains that go on. A real
    # filter runs its real poles in the real dtype and each listed non-real
    # pole for its conjugate pair; a complex one runs every term in complex.
    y = g.unsqueeze(-1) * x
    zf = zi.clone() if return_zf else None
    for in_real in (True, False) if real else (False,):
        (i,) = (first & (real_pole == in_real) if real else first).nonzero(as_tuple=True)
        b = batch_index[i]
        u = (x if in_real else x.to(cdtype))[b]
        while N and i.numel():
            a, init, c = p[i], zi[i], r[i]
            if in_real:
                a, init, c = a.real, init.real, c.real
            elif real:
                c = 2 * c  # the pole and its conjugate: 2 Re(c s)
            h = linear_recurrence(a, init, u, unroll_factor=unroll_factor)
            # the output and the next power take the states before each input
            before = h[:, :-1]
            term, term0 = c.unsqueeze(-1) * before, c * init
            if real:
                term, term0 = term.real, term0.real
            y[:, 0].index_add_(0, b, term0)
            y[:, 1:].index_add_(0, b, term)
            if return_zf:
                zf[i] = h[:, -1].to(cdtype)
            if goes_on is None:
                break
            (k,) = goes_on[i].nonzero(as_tuple=True)
            u = torch.cat((init[k].unsqueeze(-1), before[k]), -1)
            i, b = i[k] + 1, b[k]
    return (y, zf) if return_zf else y


def diag_state_space(
    x: Tensor,
    L: Tensor | None = None,
    V: Tensor | None = None,
    Vinv: Tensor | None = None,
    A: Tensor | None = None,
    B: Tensor | None = None,
    C: Tensor | None = None,
    D: Tensor | None = None,
    zi: Tensor | None = None,
    out_idx: int | None = None,
    unroll_factor: int | None = None,
) -> Tensor | tuple[Tensor, Tensor]:
    r"""Compute a state-space model's outputs through its eigendecomposition.

    With :math:`A = V \Lambda V^{-1}` and
    :math:`\Lambda = \operatorname{diag}(\boldsymbol{\lambda})`, the model of
    :func:`state_space` in the eigenvectors' coordinates,
    :math:`\hat{\mathbf{h}} = V^{-1} \mathbf{h}`, is

    .. math::
        \hat{\mathbf{h}}[n + 1] &= \Lambda \hat{\mathbf{h}}[n]
            + \hat{B} \mathbf{x}[n], \\
        \mathbf{y}[n] &= \hat{C} \hat{\mathbf{h}}[n] + D \mathbf{x}[n],

    with :math:`\hat{B} = V^{-1} B` and :math:`\hat{C} = C V`. As
    :math:`\Lambda` is diagonal, the states are :math:`M` independent
    first-order recurrences. The outputs are those of :func:`state_space` for a
    diagonalisable :math:`A`.

    Give the decomposition in one of these ways:

    - :attr:`A` alone: the eigenvalues and eigenvectors come from
      :func:`torch.linalg.eig`.
    - :attr:`L` with :attr:`V` or :attr:`Vinv`: the missing one is the inverse
      of the given one.
    - :attr:`L` with both :attr:`V` and :attr:`Vinv`: used as given.
    - :attr:`L` alone: :math:`A` is diagonal and :math:`V = I`.

    Args:
        x (Tensor): inputs, of shape :math:`(\text{batch}, N, F)` or
            :math:`(\text{batch}, N)`.
        L (Tensor, optional): the eigenvalues :math:`\boldsymbol{\lambda}`,
            of shape :math:`(M)` or :math:`(\text{batch}, M)`.
            Default: ``None``.
        V (Tensor, optional): the eigenvectors as columns, of shape
            :math:`(M, M)` or :math:`(\text{batch}, M, M)`. Default: ``None``.
        Vinv (Tensor, optional): the inverse of :attr:`V`, of the same shape.
            Default: ``None``.
        A (Tensor, optional): the state matrix, of shape :math:`(M, M)` or
            :math:`(\text{batch}, M, M)`. Default: ``None``.
        B (Tensor, optional): see :func:`state_space`, except that with
            :attr:`L` alone a 2-D :attr:`x` without :attr:`B` drives every
            state. Default: ``None``.
        C (Tensor, optional): see :func:`state_space`. Default: ``None``.
        D (Tensor, optional): see :func:`state_space`. Default: ``None``.
        zi (Tensor, optional): see :func:`state_space`. Default: ``None``.
        out_idx (int, optional): see :func:`state_space`. Default: ``None``.
        unroll_factor (int, optional): as in :func:`state_space_recursion`.
            Default: ``None``.

    Returns:
        the outputs, and with :attr:`zi` the tuple of the outputs and the final
        state, of the shapes of :func:`state_space`, in the dtype of
        :attr:`x`: real for a real :attr:`x`, even with complex eigenvalues.

    Raises:
        ValueError: if :attr:`x` is not 2-D or 3-D, if neither :attr:`L` nor
            :attr:`A` is given, if :attr:`V` or :attr:`Vinv` is given without
            :attr:`L`, if :attr:`A` is given with :attr:`L`, if :attr:`A` is
            ``torch.bfloat16`` (PyTorch has no complex dtype of its precision to
            compute the eigenvalues in), if :attr:`A`, :attr:`V` or :attr:`Vinv`
            is given and :attr:`x` is not floating point or complex, if both
            :attr:`C` and :attr:`out_idx` are given, if :attr:`A`, :attr:`B`,
            :attr:`C`, :attr:`D`, :attr:`zi` and :attr:`x` don't share a dtype
            and a device, if :attr:`L`, :attr:`V` and :attr:`Vinv` don't share
            a dtype and a device, or have neither the dtype of :attr:`x` nor,
            with :attr:`V` or :attr:`Vinv`, its complex dtype, if :attr:`D`
            gives a different number of outputs from :attr:`C`,
            :attr:`out_idx` or the states, if :attr:`out_idx` is not an integer
            in :math:`[-M, M)`, if the shapes do not match, or if
            :attr:`unroll_factor` is below 1.
        TypeError: if :attr:`unroll_factor` is not an integer.
        NotImplementedError: with ``unroll_factor=None``, if no native kernel
            takes the dtype and device of :attr:`x`.

    See Also:
        - :func:`state_space`

    Note:
        With :attr:`zi`, one input (a 2-D :attr:`x`) and one output
        (:attr:`C` of shape :math:`(M)` or :math:`(\text{batch}, M)`, or
        :attr:`out_idx`), the rounding error of the gradients grows with
        :math:`|\hat{h}_i[0] / \hat{B}_i|`, where
        :math:`\hat{\mathbf{h}}[0] = V^{-1} \mathbf{z}_i`: large for a state
        that the input barely drives (a small :math:`\hat{B}_i`) but
        :attr:`zi` starts away from zero. The outputs and the final state keep
        their precision.

    Example::

        >>> from philtorch.lti import diag_state_space, state_space
        >>> # The impulse response of A = [[0.5, 0.2], [0, -0.3]] and
        >>> # C = [1, 1], through the eigendecomposition of A and directly.
        >>> A = torch.tensor([[0.5, 0.2], [0.0, -0.3]])
        >>> C = torch.tensor([1.0, 1.0])
        >>> x = torch.tensor([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
        >>> diag_state_space(x, A=A, C=C)
        tensor([[0.0000, 1.0000, 0.5000, 0.2500, 0.1250, 0.0625]])
        >>> state_space(A, x, C=C)
        tensor([[0.0000, 1.0000, 0.5000, 0.2500, 0.1250, 0.0625]])
    """
    _ssm.check_arguments(x, C, out_idx)
    _check_shared(A=A, B=B, C=C, D=D, zi=zi, x=x)
    _check_shared(L=L, V=V, Vinv=Vinv)
    # The eigenvalues and the eigenvectors' solves need a floating-point or complex x.
    if any(t is not None for t in (A, V, Vinv)) and not _is_inexact(x):
        raise ValueError(f"x must be floating-point or complex with A, V or Vinv, got {x.dtype}")
    if L is not None:
        # L alone is the model; with V or Vinv, a real model's may be complex.
        _check_shared(precision=V is not None or Vinv is not None, L=L, x=x)
    # A real model has real outputs, even through complex eigenvalues.
    real = not x.is_complex()

    batch_size = x.size(0)

    if L is None:
        if A is None:
            raise ValueError("Either L or A must be provided")
        if V is not None or Vinv is not None:
            raise ValueError("V and Vinv need L")
        _check_A(A, x)
        if A.dtype == torch.bfloat16:
            raise ValueError(
                "A can't be bfloat16: PyTorch has no complex dtype of its precision "
                "to compute the eigenvalues in."
            )
        M = A.size(-1)
        # _COMPLEX maps the real dtypes only: a complex A keeps its dtype.
        dtype = _COMPLEX.get(A.dtype, A.dtype)
    elif A is not None:
        raise ValueError("A takes no L: its eigendecomposition gives the eigenvalues.")
    else:
        dtype = L.dtype
        match L.shape:
            case (_,):
                M = L.size(0)
                if V is not None:
                    if V.dim() != 2:
                        raise ValueError(f"V must be 2D, got {V.shape}")
                    if not (V.size(0) == V.size(1) == M):
                        raise ValueError(f"V must be square with size {M}, got {V.shape}")
                if Vinv is not None:
                    if Vinv.dim() != 2:
                        raise ValueError(f"Vinv must be 2D, got {Vinv.shape}")
                    if not (Vinv.size(0) == Vinv.size(1) == M):
                        raise ValueError(f"Vinv must be square with size {M}, got {Vinv.shape}")

            case (L_batch, _) if L_batch == batch_size:
                M = L.size(1)
                if V is not None:
                    if V.dim() != 3:
                        raise ValueError(f"V must be 3D, got {V.shape}")
                    if not (V.size(0) == batch_size and V.size(1) == V.size(2) == M):
                        raise ValueError(
                            f"V must be a batch of square matrices with size {M}, got {V.shape}"
                        )
                if Vinv is not None:
                    if Vinv.dim() != 3:
                        raise ValueError(f"Vinv must be 3D, got {Vinv.shape}")
                    if not (Vinv.size(0) == batch_size and Vinv.size(1) == Vinv.size(2) == M):
                        raise ValueError(
                            f"Vinv must be a batch of square matrices with size {M}, "
                            f"got {Vinv.shape}"
                        )

            case _:
                raise ValueError(f"L must be a vector or a batch of vectors, got {L.shape}")

    out_idx = _check_out_idx(out_idx, M)
    if zi is not None and tuple(zi.shape) not in ((M,), (batch_size, M)):
        raise ValueError(
            f"zi must be of shape ({M},) or ({batch_size}, {M}), got {tuple(zi.shape)}"
        )

    if B is None and x.dim() == 3 and x.size(-1) != M:
        raise ValueError(
            f"Last dimension of A must match last dimension of x, got A: {M}, x: {x.size(-1)}"
        )

    if L is None:
        # torch.linalg.eig on CUDA overwrites a transposed input, such as A.mT, in place
        # (pytorch/pytorch#202629, seen in torch 2.13 to 2.15); .contiguous() copies a view.
        L, V = torch.linalg.eig(A.contiguous().to(_accumulation_dtype(A.dtype)))

    # With neither V nor Vinv, A = diag(L) and V = I.
    identity = V is None and Vinv is None

    # The coefficients' arithmetic runs in the accumulation dtype acc, on the
    # decomposition as given or as eig computed it in acc; the results are
    # rounded once to dtype, which the decomposition is rounded to as well.
    acc = _accumulation_dtype(L.dtype)
    V_acc, Vinv_acc = (t if t is None else t.to(acc) for t in (V, Vinv))
    L, V, Vinv = (t if t is None else t.to(dtype) for t in (L, V, Vinv))

    # V^{-1} t and V t for stacks of columns t with three dimensions, and c V
    # for the rows of C. The missing one of V and Vinv is never inverted: solve
    # applies it. to_modal casts a coefficient to acc, times_V takes one in acc,
    # and both give acc.
    def to_modal(t):
        t = t.to(acc)
        return Vinv_acc @ t if Vinv is not None else torch.linalg.solve(V_acc, t)

    def from_modal(t):
        return V @ t if V is not None else torch.linalg.solve(Vinv, t)

    def times_V(c):
        # c, in acc, is of shape (M,), (B, M), (P, M) or (B, P, M); a (B, M) c with a
        # batched V is a row per signal, as _ssm_C_D reads it.
        batched = (Vinv if V is None else V).dim() == 3
        one_row = c.dim() == 1 or (batched and c.dim() == 2 and c.size(0) == batch_size)
        # Rows stay 3-D for a batched V, so that solve(left=False) broadcasts
        # them: it would read a (1, M) row as a column of a (1, M, M) Vinv.
        rows = (c.reshape(-1, 1, M) if batched else c.unsqueeze(-2)) if one_row else c
        rows = rows @ V_acc if V is not None else torch.linalg.solve(Vinv_acc, rows, left=False)
        return rows.squeeze(-2) if one_row else rows

    def unit(i):
        e = L.new_zeros(M, dtype=acc)
        e[i].fill_(1)  # e[i] = 1 would copy from the host and synchronize
        return e

    route = (
        unroll_factor is None
        and x.dim() == 2
        # pfefilt takes floating-point and complex dtypes other than bfloat16
        and (x.is_floating_point() or x.is_complex())
        and x.dtype != torch.bfloat16
        and (D is None or tuple(D.shape) in ((), (1,), (batch_size,)))
        and (out_idx is not None if C is None else tuple(C.shape) in ((M,), (batch_size, M)))
    )
    if route:
        # One input and one output: a partial fraction expansion with p = L and
        # r = (C V) * (V^{-1} B), which pfefilt runs.
        if B is not None and tuple(B.shape) not in ((M,), (batch_size, M)):
            raise _ssm_B_shape_error(B, x, batch_size, M)

        # A diagonal model without B drives every state, otherwise the first.
        B_hat = B.to(acc) if B is not None else L.new_ones(M, dtype=acc) if identity else unit(0)
        if not identity:
            B_hat = to_modal(B_hat.reshape(-1, M, 1)).squeeze(-1)
        if zi is not None:
            # The sections s = q / Bh of the modes q, from q[0] = V^{-1} zi. A
            # mode that B can't reach, or barely (a subnormal Bh, or one that
            # rounds to 0 in dtype), has no section to carry its initial state:
            # s0 isn't finite, or Bh is 0.
            Bh = B_hat.broadcast_to(batch_size, M).flatten()
            q0 = _ssm.initial_state(x, zi, M)[0].to(acc)
            q0 = q0 if identity else to_modal(q0.unsqueeze(-1)).squeeze(-1)
            s0, Bh = (q0.flatten() / Bh).to(dtype), Bh.to(dtype)
        if zi is None or bool((torch.isfinite(s0) & (Bh != 0)).all()):
            C_hat = unit(out_idx) if C is None else C.to(acc)
            if not identity:
                C_hat = times_V(C_hat)
            r, p = (C_hat * B_hat).to(dtype), L
            # A given zi is per signal: flatten with it.
            batched = (
                zi is not None
                or L.dim() == 2
                or any(t is not None and t.dim() == 2 for t in (B, C))
                or (D is not None and D.shape == (batch_size,))
            )
            g = x.new_zeros(()) if D is None else D
            if batched:
                r = r.broadcast_to(batch_size, M).flatten()
                p = L.broadcast_to(batch_size, M).flatten()
                batch_index = torch.arange(batch_size, device=x.device).repeat_interleave(M)
                g = g.expand(batch_size)
            else:
                r, batch_index, g = r.reshape(M), None, g.reshape(())
            # A real filter lists one pole of each conjugate pair, which eig
            # gives exactly; a complex L of the user's may not pair up: list all.
            half = real and (A is not None or not L.is_complex())
            keep, weight = slice(None), 1
            if half and L.is_complex():
                (keep,) = (p.imag >= 0).nonzero(as_tuple=True)  # one sync for every selection
                r, p = r[keep], p[keep]
                weight = 1 + (p.imag != 0)  # a listed pole stands for its pair
                if batched:
                    batch_index = batch_index[keep]
                r = torch.where(p.imag == 0, r.real.to(r.dtype), r)  # real poles: real residues
                if zi is not None:
                    Bh, s0 = Bh[keep], s0[keep]
                    s0 = torch.where(p.imag == 0, s0.real.to(s0.dtype), s0)
            y = _pfefilt(
                r,
                p,
                g if half else g.to(L.dtype),
                x,
                None if zi is None else s0,
                batch_index,
                None,
                None,  # this route runs only with the default unroll_factor
            )
            if zi is None:
                return y if half or not real else y.real
            y, s = y
            # q[N] = Bh s[N] and zf = V q[N]. The listed poles of a half form stand
            # for their pairs: V q[N] is the real part of V times q[N] of the listed
            # ones, counted twice for a non-real pole.
            q = L.new_zeros(batch_size * M)
            q[keep] = weight * Bh * s if L.is_complex() else (Bh * s).real
            zf = q.reshape(batch_size, M)
            zf = zf if identity else from_modal(zf.unsqueeze(-1)).squeeze(-1)
            return (y if half or not real else y.real), (zf.real if real else zf)

    zi, return_zf = _ssm.initial_state(x, zi, M)

    # A real model with complex eigenvalues runs in the eigenvalues' dtype.
    x_orig, zi_orig = x, zi
    x, zi, B = (t if t is None else t.to(L.dtype) for t in (x, zi, B))

    Vinvzi = zi if identity else to_modal(zi.unsqueeze(-1)).squeeze(-1).to(dtype)

    if identity:
        if B is None and x.dim() == 2:  # every state is driven by x
            VinvBx = x.unsqueeze(-1).expand(-1, -1, M)
        else:
            VinvBx = _ssm_B(B, x, batch_size, M)
    elif B is None and x.dim() == 3:  # x drives the states
        VinvBx = (Vinv @ x.mT if Vinv is not None else torch.linalg.solve(V, x.mT)).mT
    else:
        if B is None:  # a 2-D x drives the first state
            B = unit(0)

        # Same dispatch as _ssm_B, but V^{-1} is folded into B before touching x.
        def folded(B):
            return to_modal(B).to(dtype).mT

        features = x.size(-1)
        match x.dim(), tuple(B.shape):
            case 2, (m,) if m == M:
                VinvBx = x.unsqueeze(-1) * folded(B.reshape(1, M, 1))
            case 2, (b, m) if (b, m) == (batch_size, M):
                VinvBx = x.unsqueeze(-1) * folded(B.unsqueeze(-1))
            case 3, (m, f) if (m, f) == (M, features):
                VinvBx = x @ folded(B.unsqueeze(0))
            case 3, (b, m, f) if (b, m, f) == (batch_size, M, features):
                VinvBx = x @ folded(B)
            case _:
                raise _ssm_B_shape_error(B, x, batch_size, M)

    recur_runner = partial(linear_recurrence, unroll_factor=unroll_factor)

    Vinvh = recur_runner(
        L.broadcast_to((batch_size, M)).flatten(0, 1),
        Vinvzi.flatten(),
        VinvBx.mT.flatten(0, 1),
    ).unflatten(0, (batch_size, M))

    def run(out_idx, h_hat=Vinvh):
        if identity:
            h = h_hat.mT if out_idx is None else h_hat[:, out_idx]
        elif out_idx is None:
            h = from_modal(h_hat).mT
        else:
            row = times_V(unit(out_idx)).to(dtype)
            h = (row.unsqueeze(-2) @ h_hat).squeeze(-2)
        # A real system's states are real: their imaginary part is rounding.
        return h.real if real else h

    x, zi = x_orig, zi_orig
    if C is None:
        h, zf = _ssm.states(run, zi, out_idx=out_idx, final_state=return_zf)
        y = _ssm_C_D(h, x, None, D, batch_size, M)
    else:
        # y[n] = C h[n] = C_hat h_hat[n], with C_hat = C V: the states stay in
        # the eigenbasis, and the shift moves C h, of P values per step,
        # rather than the M states. h[0] = zi is in the original basis.
        N = Vinvh.size(-1)
        zf = (run(None, Vinvh[..., -1:])[:, 0] if N else zi) if return_zf else None
        Czi = _ssm_C_D(zi.unsqueeze(1), x, C, None, batch_size, M)
        C_hat = C.to(acc)
        if not identity:
            C_hat = times_V(C_hat)
        C_hat = C_hat.to(dtype)
        Ch = _ssm_C_D(Vinvh.mT[:, :-1], x, C_hat, None, batch_size, M)
        Ch = torch.cat([Czi, Ch.real if real else Ch], dim=1)[:, :N]
        y = _ssm.outputs(Ch, None if D is None else _ssm_D(D, x, batch_size, Ch.dim() == 2))
    return (y, zf) if return_zf else y
