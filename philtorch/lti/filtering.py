"""IIR and FIR filtering with time-invariant coefficients."""

import operator
from collections.abc import Callable
from functools import partial

import torch
import torch.nn.functional as F
from torch import Tensor

from .. import _ssm
from ..mat import companion, vandermonde
from ..poly import polydiv
from ..utils import (
    _abs_squared,
    _check_shared,
    _in_accumulation_dtype,
    _squeeze_first_result,
    chain_functions,
)
from .conversions import _check_lattice_types, _check_sos, _sections_by_row, wg2ss
from .recur import linear_recurrence
from .ssm import diag_state_space, state_space, state_space_recursion


def comb_filter(a: Tensor, delay: int, x: Tensor, zi: Tensor | None = None, **kwargs) -> Tensor:
    r"""Filter signals with an all-pole comb filter.

    This computes

    .. math::
        y[n] = x[n] - a\, y[n - D],

    the filter :math:`1 / (1 + a z^{-D})` with delay :math:`D`.

    Args:
        a (Tensor): the feedback coefficient, of shape :math:`()` to share it
            or :math:`(B)` for one per signal.
        delay (int): the delay :math:`D`, at least 1.
        x (Tensor): input signals, of shape :math:`(B, N)`.
        zi (Tensor, optional): the :math:`D` outputs before the signal, newest
            first: :math:`y[-1], \dots, y[-D]`, of shape :math:`(D)` or
            :math:`(B, D)`. Default: ``None``, all zero.
        **kwargs: passed to :func:`linear_recurrence`, e.g. ``unroll_factor``.

    Returns:
        Tensor or tuple of Tensor: the filtered signals, of shape
        :math:`(B, N)`, and with :attr:`zi`, the final state: the last
        :math:`D` outputs newest first, of shape :math:`(B, D)`.

    Raises:
        ValueError: if :attr:`delay` is less than 1, :attr:`a` has the
            wrong shape, :attr:`x` is not 2-D, or :attr:`a` or :attr:`zi`
            doesn't share a dtype and a device with :attr:`x`.

    Example::

        >>> from philtorch.lti import comb_filter
        >>> # y[n] = x[n] + 0.5 y[n - 2]
        >>> x = torch.tensor([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
        >>> comb_filter(torch.tensor(-0.5), 2, x)
        tensor([[1.0000, 0.0000, 0.5000, 0.0000, 0.2500, 0.0000]])
    """
    if a.dim() > 1:
        raise ValueError("Denominator coefficients a must be at most 1D.")
    if x.dim() != 2:
        raise ValueError("Input signal x must be 2D.")
    if delay < 1:
        raise ValueError("Delay must be at least 1.")
    if a.dim() == 1:
        if a.size(0) != x.size(0):
            raise ValueError("The first dimension of a must match the batch size of x.")
    _check_shared(a=a, zi=zi, x=x)

    remainder = x.size(1) % delay
    if remainder != 0:
        x = F.pad(x, (0, delay - remainder))

    folded_x = x.unflatten(1, (-1, delay)).mT
    if a.dim() == 1:
        a = a.repeat_interleave(delay)
    if zi is not None:
        return_zf = True
        # The outputs before the signal, newest first, for the final state.
        history = zi.expand(x.size(0), -1)
        if zi.dim() == 1:
            zi = zi.flip(0).repeat(x.size(0))
        else:
            zi = zi.flip(1).flatten()
    else:
        return_zf = False
        zi = torch.zeros_like(a)

    y = (
        linear_recurrence(-a, zi, folded_x.flatten(0, 1), **kwargs)
        .unflatten(0, (-1, delay))
        .mT.flatten(1, 2)
    )
    if remainder != 0:
        y = y[:, : -(delay - remainder)]
    if return_zf:
        # The last D outputs, which reach back into zi when N < D. Only the
        # last D of y can be part of it, so copy just those.
        return y, torch.cat([history.flip(1), y[:, -delay:]], dim=1)[:, -delay:].flip(1)
    return y


@_in_accumulation_dtype
def lfiltic(b: Tensor, a: Tensor, y: Tensor, x: Tensor | None = None) -> Tensor:
    r"""Construct the initial state of :func:`lfilter` from a signal's past.

    This returns the state, for ``form="tdf2"``, that continues a signal whose
    most recent outputs and inputs were :attr:`y` and :attr:`x`, as
    :func:`scipy.signal.lfiltic` does.

    Args:
        b (Tensor): numerator coefficients :math:`b_0, \dots, b_{M_b}`, of
            shape :math:`(*, M_b + 1)`, where :math:`*` is zero or more batch
            dimensions.
        a (Tensor): denominator coefficients :math:`a_1, \dots, a_{M_a}`,
            without the leading 1, of shape :math:`(*, M_a)`.
        y (Tensor): past outputs, newest first:
            :math:`y[-1], \dots, y[-M_a]`, of shape :math:`(*, M_a)`. As in
            SciPy, fewer values are padded with zeros, and only the first
            :math:`M_a` are used.
        x (Tensor, optional): past inputs, newest first:
            :math:`x[-1], \dots, x[-M_b]`, of shape :math:`(*, M_b)`, padded
            or truncated like :attr:`y`. Default: ``None``, all zero.

    Returns:
        Tensor: the initial state, of shape :math:`(*, \max(M_a, M_b))`.

    Raises:
        ValueError: if :attr:`b` or :attr:`a` is 0-D, or :attr:`b`,
            :attr:`a` and :attr:`y` (and :attr:`x`) don't share a dtype and a
            device.

    Example::

        >>> from philtorch.lti import lfilter, lfiltic
        >>> # y[n] = 0.5 x[n] + 0.5 x[n - 1] + 0.5 y[n - 1]
        >>> b, a = torch.tensor([0.5, 0.5]), torch.tensor([-0.5])
        >>> x = torch.tensor([1.0, 2.0, 3.0, 4.0])
        >>> y = lfilter(b, a, x)
        >>> y[2:]
        tensor([3.3750, 5.1875])
        >>> # Continue from the second sample. With longer histories, pass
        >>> # the past values newest first, e.g. y[:k].flip(-1).
        >>> zi = lfiltic(b, a, y[1:2], x[1:2])
        >>> y_rest, _ = lfilter(b, a, x[2:], zi=zi)
        >>> y_rest
        tensor([3.3750, 5.1875])
    """
    if b.dim() < 1:
        raise ValueError("Numerator coefficients b must be at least 1D.")
    if a.dim() < 1:
        raise ValueError("Denominator coefficients a must be at least 1D.")
    _check_shared(b=b, a=a, y=y, x=x)

    n = a.size(-1)
    m = b.size(-1) - 1
    k = max(n, m)

    # As in SciPy, a shorter history is padded with zeros and a longer one is
    # truncated to the values the filter uses.
    y = F.pad(y, (0, n - y.size(-1)))
    x = b.new_zeros(m) if x is None else F.pad(x, (0, m - x.size(-1)))

    zi = y.new_zeros(y.shape[:-1] + (k,))
    if m > 0:
        b_mat = F.pad(b[..., 1:], (0, m - 1), value=0.0).unfold(-1, m, 1)
        zi = zi + F.pad((b_mat @ x.unsqueeze(-1)).squeeze(-1), (0, k - m))
    if n > 0:
        a_mat = F.pad(a, (0, n - 1), value=0.0).unfold(-1, n, 1)
        zi = zi - F.pad((a_mat @ y.unsqueeze(-1)).squeeze(-1), (0, k - n))
    return zi


@_in_accumulation_dtype
def lfilter_zi(a: Tensor, b: Tensor | None = None, transpose: bool = True) -> Tensor:
    r"""Return the initial state of :func:`lfilter` for a steady step response.

    With this state, filtering a constant input of 1 starts in steady state.
    Scale it by the first input sample for other signals, as
    :func:`filtfilt` does.

    With ``transpose=True``, this is the state for ``form="tdf2"``, the same
    as :func:`scipy.signal.lfilter_zi`. With ``transpose=False``, it is the
    state for ``form="df2"``, whose entries depend on :attr:`a` alone: the solution
    of :math:`(I - A) \mathbf{z} = \mathbf{e}_1` for the
    :func:`~philtorch.mat.companion` matrix :math:`A`. Its entries are all
    :math:`1 / A(1)`, in number :math:`M_a`, or :math:`\max(M_a, M_b)` with
    :attr:`b`, which fits a numerator longer than the denominator.

    Args:
        a (Tensor): denominator coefficients :math:`a_1, \dots, a_{M_a}`,
            without the leading 1, of shape :math:`(*, M_a)`, where :math:`*`
            is zero or more batch dimensions. :attr:`a` and :attr:`b` have the
            same :math:`*`, or one of them has no batch dimensions and is
            shared by every filter of the other.
        b (Tensor, optional): numerator coefficients, of shape
            :math:`(*, M_b + 1)`. Required with ``transpose=True``; with
            ``transpose=False`` it sets the number of states. Default:
            ``None``.
        transpose (bool, optional): return the state for ``form="tdf2"`` if
            ``True``, or for ``form="df2"`` if ``False``. Default: ``True``.

    Returns:
        Tensor: the initial state, of shape :math:`(*, M)`, with the batch
        dimensions of :attr:`a` or :attr:`b`, where
        :math:`M = \max(M_a, M_b)`, or :math:`M_a` with ``transpose=False``
        and no :attr:`b`. It is empty when :math:`M = 0`.

    Raises:
        ValueError: if :attr:`a` is 0-D or not floating point or complex, if
            :attr:`b` is ``None`` with ``transpose=True``, or, when :attr:`b`
            is given, if it is 0-D, if :attr:`a` and :attr:`b` both have batch
            dimensions and they differ, or if :attr:`b` doesn't share a dtype
            and a device with :attr:`a`.

    Note:
        Unlike :func:`scipy.signal.lfilter_zi`, the arguments are
        ``(a, b)``, and a filter with a pole at :math:`z = 1`, where
        :math:`1 + \sum_{j=1}^{M_a} a_j = 0`, gets infinite or NaN states
        rather than a ``ValueError``: it has no steady state.

    Example::

        >>> from philtorch.lti import lfilter, lfilter_zi
        >>> # 0.5 / (1 - 0.5 z^-1)
        >>> b, a = torch.tensor([0.5]), torch.tensor([-0.5])
        >>> y, _ = lfilter(b, a, torch.ones(4), zi=lfilter_zi(a, b))
        >>> y
        tensor([1., 1., 1., 1.])
    """
    if a.dim() < 1:
        raise ValueError("Denominator coefficients a must be at least 1D.")
    _check_shared(b=b, a=a)
    if not (a.is_floating_point() or a.is_complex()):
        raise ValueError(f"a must be floating-point or complex, got {a.dtype}.")
    if transpose and b is None:
        raise ValueError("Numerator coefficients b must be provided for transpose=True.")
    if b is not None and b.dim() < 1:
        raise ValueError("Numerator coefficients b must be at least 1D.")
    if b is not None and a.dim() > 1 and b.dim() > 1 and a.shape[:-1] != b.shape[:-1]:
        raise ValueError(
            "a and b must have the same batch dimensions, or one of them none, "
            f"got a: {tuple(a.shape)}, b: {tuple(b.shape)}."
        )
    dc = 1 + a.sum(-1, keepdim=True)  # A(1), the denominator at z = 1
    if not transpose:
        # every state of the steady response to a constant input is the same,
        # one per coefficient of the longer of a and b without its first
        shape = a.shape
        if b is not None:
            M = max(a.size(-1), b.size(-1) - 1)
            shape = torch.broadcast_shapes(a.shape[:-1], b.shape[:-1]) + (M,)
        zi = dc.reciprocal().expand(shape)
    else:
        b, a = _ssm.pad_coefficients(b, a)
        gain = b.sum(-1, keepdim=True) / dc
        zi = (b[..., 1:] - gain * a).flip(-1).cumsum(-1).flip(-1)
    # a state with no entries is a fresh tensor, outside the autograd graph
    return a.new_empty(zi.shape) if zi.numel() == 0 else zi if transpose else zi.clone()


def fir(
    b: Tensor,
    x: Tensor,
    zi: Tensor | None = None,
    transpose: bool = True,
) -> Tensor | tuple[Tensor, Tensor]:
    r"""Filter signals with batched FIR filters.

    This computes

    .. math::
        y[n] = \sum_{i=0}^{M} b_i\, x[n - i].

    Args:
        b (Tensor): filter coefficients :math:`b_0, \dots, b_M`, of shape
            :math:`(B, M + 1)`.
        x (Tensor): input signals, of shape :math:`(B, N)`.
        zi (Tensor, optional): initial state, of shape :math:`(B, M)`. With
            ``transpose=True``, it is the transposed direct-form state, the
            same as SciPy's ``zi`` and :func:`lfiltic`; with
            ``transpose=False``, the past inputs newest first,
            :math:`x[-1], \dots, x[-M]`. Default: ``None``, all zero.
        transpose (bool, optional): use the transposed direct form if
            ``True``, or the direct form if ``False``. Default: ``True``.

    Returns:
        Tensor or tuple of Tensor: the filtered signals, of shape
        :math:`(B, N)`, and with :attr:`zi`, the final state in the same
        convention, of shape :math:`(B, M)`, empty when :math:`M = 0`.

    Raises:
        ValueError: if :attr:`b`, :attr:`x` or :attr:`zi` is not 2-D,
            their shapes do not match, or :attr:`b` or :attr:`zi` doesn't
            share a dtype and a device with :attr:`x`.

    Example::

        >>> from philtorch.lti import fir
        >>> # y[n] = x[n] + x[n - 1]
        >>> fir(torch.tensor([[1.0, 1.0]]), torch.tensor([[1.0, 2.0, 3.0]]))
        tensor([[1., 3., 5.]])
    """
    if b.dim() != 2:
        raise ValueError("Numerator coefficients b must be 2D.")
    if x.dim() != 2:
        raise ValueError("Input signal x must be 2D.")
    B, N = x.shape
    if b.shape[0] != B:
        raise ValueError("The first dimension of b must match the batch size of x.")
    M = b.size(1) - 1

    if zi is not None:
        if zi.dim() != 2:
            raise ValueError("Initial conditions zi must be 2D.")
        if zi.size(0) != B:
            raise ValueError("The first dimension of zi must match the batch size.")
        if zi.size(1) != M:
            raise ValueError("The second dimension of zi must match the filter order.")
    _check_shared(b=b, zi=zi, x=x)

    if N == 0:
        # The convolutions reject empty signals.
        y = x.new_empty(x.shape)
        return y if zi is None else (y, zi.clone())

    if transpose:
        y = F.conv_transpose1d(
            x.unsqueeze(0),
            b.unsqueeze(1),
            stride=1,
            groups=B,
        ).squeeze(0)
        # y holds N + M samples; slice by N, as -M is empty when M = 0.
        if zi is not None:
            # zi adds to the first M samples, which reach into the final state
            # when N < M.
            y = y + F.pad(zi, (0, N))
            return y[:, :N], y[:, N:]
        return y[:, :N]

    if zi is None:
        zf = None
        padded_x = F.pad(x, (M, 0))
    else:
        padded_x = torch.cat([zi.flip(1), x], dim=1)
        zf = padded_x[:, N:].flip(1)

    y = F.conv1d(
        padded_x.unsqueeze(0),
        b.flip(1).unsqueeze(1),
        groups=B,
    ).squeeze(0)
    if zf is not None:
        return y, zf
    return y


def lfilter(
    b: Tensor,
    a: Tensor,
    x: Tensor,
    zi: Tensor | None = None,
    form: str = "tdf2",
    backend: str = "ssm",
    **kwargs,
) -> Tensor | tuple[Tensor, Tensor]:
    r"""Filter signals with batched IIR filters.

    Each filter computes the difference equation

    .. math::
        y[n] = \sum_{i=0}^{M_b} b_i\, x[n - i]
             - \sum_{j=1}^{M_a} a_j\, y[n - j],

    whose transfer function is

    .. math::
        H(z) = \frac{B(z)}{A(z)}
             = \frac{b_0 + b_1 z^{-1} + \cdots + b_{M_b} z^{-M_b}}
                    {1 + a_1 z^{-1} + \cdots + a_{M_a} z^{-M_a}}.

    Args:
        b (Tensor): numerator coefficients :math:`b_0, \dots, b_{M_b}`, of
            shape :math:`(B, M_b + 1)` or :math:`(M_b + 1)`.
        a (Tensor): denominator coefficients :math:`a_1, \dots, a_{M_a}`,
            without the leading 1, of shape :math:`(B, M_a)` or :math:`(M_a)`.
            :math:`M_a` may be 0, for an FIR filter.
        x (Tensor): input signals, of shape :math:`(B, N)` or :math:`(N)`.
        zi (Tensor, optional): initial state, of shape :math:`(B, M)` or
            :math:`(M)` and the dtype of :attr:`x`, where
            :math:`M = \max(M_a, M_b)`, or :math:`M_a` with
            ``backend="diag_ssm"``. For ``form="tdf2"`` it is SciPy's ``zi``
            (see :func:`lfiltic` and :func:`lfilter_zi`); for ``form="df2"``,
            the direct form II state. ``"df1"`` and ``"tdf1"`` do not take
            it, nor does ``"diag_ssm"`` when :math:`M_b > M_a`.
            Default: ``None``, all zero.
        form (str, optional): the filter structure: ``"df2"`` or ``"tdf2"``,
            direct form II or its transpose, or ``"df1"`` or ``"tdf1"``,
            direct form I or its transpose. Default: ``"tdf2"``.
        backend (str, optional): ``"ssm"`` runs the filter as a state-space
            model of the :func:`~philtorch.mat.companion` matrix (see
            :func:`state_space`). ``"diag_ssm"`` diagonalises it and runs one
            first-order recurrence per pole (see :func:`diag_state_space`);
            it supports ``"df2"`` and ``"tdf2"`` only. Default: ``"ssm"``.
        **kwargs: passed to the backend: ``unroll_factor`` (see
            :func:`state_space`) and, for ``"diag_ssm"``, the poles ``L``,
            the eigenvalues of the state matrix, with its eigenvectors ``V``
            or ``Vinv`` (see :func:`diag_state_space`), computed from ``L``
            when neither is given, and ``delayed_form``. When
            :math:`M_b > M_a`, ``"diag_ssm"`` splits off an FIR part;
            ``delayed_form=True`` delays the recursive part by
            :math:`M_b - M_a + 1` samples instead. Both give the same output.

    Returns:
        Tensor or tuple of Tensor: the filtered signals, of shape
        :math:`(B, N)`, and with :attr:`zi`, the final state, of shape
        :math:`(B, M)`, or :math:`(N)` and :math:`(M)` when :attr:`b`,
        :attr:`a`, :attr:`x` and :attr:`zi` are all unbatched; a shared
        :attr:`zi` with batched signals still gives one final state per
        signal, empty for a pure gain. A real filter gives real outputs with
        either backend.

    Raises:
        ValueError: if :attr:`form` or :attr:`backend` is unknown,
            :attr:`b` or :attr:`a` is not 1-D or 2-D, :attr:`x` has more
            than 2 dimensions, :attr:`zi` is not 1-D or 2-D or is given to a
            form or backend that does not take it, ``unroll_factor`` is below
            1, a batched :attr:`b`, :attr:`a` or :attr:`zi` has a batch size
            other than that of :attr:`x`, :attr:`b`, a non-empty :attr:`a` or
            :attr:`zi` has a dtype or device other than that of :attr:`x`,
            ``backend`` is ``"diag_ssm"`` and :attr:`x` is neither
            floating-point nor complex, or, with a non-empty :attr:`a`, is
            bfloat16 without the poles ``L`` (PyTorch has no complex dtype of
            its precision to compute them in), or :attr:`zi` has states for a
            pure gain (one coefficient in :attr:`b` and an empty :attr:`a`).
        TypeError: if a keyword argument is not one the backend takes, or
            ``unroll_factor`` is not an integer.

    Example::

        >>> from philtorch.lti import lfilter
        >>> # y[n] = 0.5 x[n] + 0.5 y[n - 1]
        >>> b, a = torch.tensor([0.5]), torch.tensor([-0.5])
        >>> lfilter(b, a, torch.tensor([1.0, 0.0, 0.0, 0.0]))
        tensor([0.5000, 0.2500, 0.1250, 0.0625])
    """

    squeeze_first = (
        (x.dim() == 1) & (b.dim() == 1) & (a.dim() == 1) & ((zi is None) or (zi.dim() == 1))
    )
    if x.dim() == 1:
        x = x.unsqueeze(0)
    elif x.dim() != 2:
        raise ValueError("Input signal x must be 1D or 2D.")

    if b.dim() not in (1, 2):
        raise ValueError("Numerator coefficients b must be 1D or 2D.")
    if a.dim() not in (1, 2):
        raise ValueError("Denominator coefficients a must be 1D or 2D.")
    for name, t in (("b", b), ("a", a), ("zi", zi)):
        if t is not None and t.dim() == 2 and t.size(0) != x.size(0):
            raise ValueError(
                f"Batch size of {name} must match batch size of x, "
                f"got {name}: {t.size(0)}, x: {x.size(0)}"
            )
    # An empty a holds no values, so it may have any dtype, as a bare
    # ``torch.tensor([])`` does.
    _check_shared(b=b, a=a if a.size(-1) else None, zi=zi, x=x)
    if a.size(-1) == 0:
        a = x.new_zeros(a.shape)

    match backend:
        case "ssm":
            y = _ssm_lfilter(b, a, x, zi, form=form, **kwargs)
        case "diag_ssm":
            y = _diag_ssm_lfilter(b, a, x, zi, form=form, **kwargs)
        case _:
            raise ValueError(f"Unknown backend: {backend}")

    return _squeeze_first_result(y, squeeze_first)


def _check_lattice_args(
    time_varying: bool,
    k: Tensor,
    x: Tensor,
    v: Tensor | None = None,
    zi: Tensor | None = None,
) -> Tensor:
    """Check the arguments of a lattice filter and return ``k`` padded with zeros to the
    M' = max(M, M_b) stages of the lattice, M' = M without the ladder ``v``.

    The time-invariant filters take 1-D or 2-D tensors, the time-varying ones 3-D ``k`` and
    ``v`` and 2-D ``x`` and ``zi``.
    """
    given = {"k": k, "v": v, "x": x, "zi": zi}
    given = {name: t for name, t in given.items() if t is not None}
    _check_lattice_types(**given)
    # the number of dimensions of each tensor with its batch dimension
    batched_dim = {name: 3 if time_varying and name in ("k", "v") else 2 for name in given}
    for name, t in given.items():
        dims = range(batched_dim[name] if time_varying else 1, batched_dim[name] + 1)
        if t.dim() not in dims:
            shape = tuple(t.shape)
            raise ValueError(f"{name} must be {' or '.join(f'{d}D' for d in dims)}, got {shape}.")
    batch = x.size(0) if x.dim() == 2 else 1
    for name, t in given.items():
        if t.dim() == batched_dim[name] and t.size(0) != batch:
            raise ValueError(
                f"Batch size of {name} must match batch size of x, "
                f"got {name}: {t.size(0)}, x: {batch}"
            )
    if time_varying:
        steps = {name: t.size(1) for name, t in given.items() if name != "zi"}
        if len(set(steps.values())) > 1:
            names = list(steps)
            raise ValueError(
                f"{', '.join(names[:-1])} and {names[-1]} must have the same number of steps, "
                f"got {', '.join(f'{name}: {n}' for name, n in steps.items())}"
            )
    if v is not None and v.size(-1) == 0:
        raise ValueError("v must have at least one coefficient.")
    M = k.size(-1) if v is None else max(k.size(-1), v.size(-1) - 1)
    if zi is not None and zi.size(-1) != M:
        raise ValueError(f"zi must have {M} states, got {zi.size(-1)}.")
    return F.pad(k, (0, M - k.size(-1)))


@_in_accumulation_dtype
def _lattice_model(
    k: Tensor, v: Tensor, normalised: bool = False
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """The state-space model (A, B, C, D) of a lattice-ladder filter.

    ``k`` is of shape (..., M) and ``v`` of shape (..., L) with L <= M + 1. The
    state is the backward signals of the stages 0, ..., M - 1 at the previous
    step. The rows of ``Aext`` and the entries of ``Bext`` give the backward
    signals of the stages 0, ..., M at the current step.
    """
    M, L = k.size(-1), v.size(-1)
    r = F.pad(k.conj(), (1, 0), value=1)
    # -r_j k_l, negating k, which has fewer entries than the product
    kk = r[..., :, None] * k.neg()[..., None, :]
    if normalised:
        c = (1 - _abs_squared(k)).sqrt()
        # P[j, l] is the product of c_i for i = j + 1, ..., l
        upper = torch.ones(M + 1, M, dtype=torch.bool, device=k.device).triu()
        P = F.pad(c[..., None, :].where(upper, 1).cumprod(-1), (1, 0), value=1)
        # c in kk's dtype: scattering a real c into a complex kk fails in backward
        Aext = torch.triu(kk * P[..., :M]).diagonal_scatter(c.to(kk.dtype), -1, -2, -1)
        Bext = r * P[..., M]
    else:
        # -|k_j|^2 on the subdiagonal, raised to 1 - |k_j|^2
        Aext = torch.triu(kk, -1)
        Aext.diagonal(-1, -2, -1).add_(1)
        Bext = r
    C = (v[..., None, :] @ Aext[..., :L, :]).squeeze(-2)
    # vecdot conjugates its first argument, so conjugate v to cancel it
    D = torch.linalg.vecdot(v.conj(), Bext[..., :L])
    return Aext[..., :M, :], Bext[..., :M], C, D


def _fir_lattice(k: Tensor, x: Tensor, zi: Tensor | None) -> tuple[Tensor, Tensor]:
    """The output and final state of an FIR lattice.

    ``k`` is of shape (B, N, M), or (B, 1, M) for constant coefficients, ``x`` of
    shape (B, N) and ``zi`` of shape (B, M).
    """
    # without stages the output is a new tensor, as the stages' outputs are
    forward = backward = x if k.size(-1) else x.clone()
    final = [x.new_empty(x.size(0), 0)]
    for m in range(k.size(-1)):
        past = x.new_zeros(x.size(0), 1) if zi is None else zi[:, m : m + 1]
        stored = torch.cat([past, backward], 1)
        # a copy, so that the stage's buffer is freed after the stage
        final.append(stored[:, -1:].clone())
        delayed = stored[:, :-1]
        km = k[..., m]
        forward, backward = forward.addcmul(km, delayed), delayed.addcmul(km.conj(), forward)
    return forward, torch.cat(final, 1)


def latcfilt(
    k: Tensor,
    v: Tensor,
    x: Tensor,
    zi: Tensor | None = None,
    normalised: bool = False,
    unroll_factor: int | None = None,
) -> Tensor | tuple[Tensor, Tensor]:
    r"""Filter signals with lattice-ladder filters.

    The :math:`M` stages of the lattice, with the reflection coefficients
    :math:`k_1, \dots, k_M`, carry the forward signals :math:`e_m[n]`, from
    :math:`e_M[n] = x[n]` to :math:`e_0[n]`, and the backward signals
    :math:`\tilde{e}_m[n]`, and its ladder sums the backward signals with the
    coefficients :math:`v_0, \dots, v_{M_b}`, where
    :math:`\bar{k}_m` is the complex conjugate of :math:`k_m`:

    .. image:: /figures/lattice_ladder.svg
        :alt: The lattice-ladder filter: stages M to 1 carry x[n] to e_0[n],
            each with a branch -k_m into the forward signal and a branch
            conjugate k_m into the backward signal, and the taps v_m sum the
            backward signals into y[n].

    The figure shows :math:`M_b = M`. With :math:`M_b < M`, the ladder sums
    the first :math:`M_b + 1` backward signals only. With :math:`M_b > M`,
    :math:`k` gets :math:`M_b - M` more stages with zero reflection
    coefficients, each a delay of one sample, so the lattice has
    :math:`M' = \max(M, M_b)` stages. The structure is that of `Digital
    lattice and ladder filter synthesis`_ (Gray and Markel, 1973), and its
    transfer function is

    .. math::
        H(z) = \frac{\sum_{m=0}^{M_b} v_m \tilde{A}_m(z)}{A_M(z)},

    with the polynomials :math:`A_m(z)` and :math:`\tilde{A}_m(z)` of
    :func:`~philtorch.lti.rc2poly`; :func:`~philtorch.lti.latc2tf` gives its
    coefficients, to filter with :func:`lfilter`. With :math:`|k_m| < 1`, the
    zeros of :math:`A_M(z)` lie inside the unit circle and the filter is
    stable. The all-pole lattice with gain :math:`g` has :math:`M_b = 0` and
    :math:`v_0 = g`, and :math:`H(z) = g / A_M(z)`.

    The filter runs as the state-space model of :func:`state_space`, as in
    `State-space structures of ladder canonical forms`_ (Morf and Lee, 1980),
    with the backward signals
    :math:`\tilde{e}_0[n - 1], \dots, \tilde{e}_{M'-1}[n - 1]` as its state
    and

    .. math::
        A = \begin{bmatrix}
            -k_1 & -k_2 & -k_3 & \cdots & -k_{M'} \\
            1 - |k_1|^2 & -\bar{k}_1 k_2 & -\bar{k}_1 k_3 & \cdots &
                -\bar{k}_1 k_{M'} \\
            0 & 1 - |k_2|^2 & -\bar{k}_2 k_3 & \cdots & -\bar{k}_2 k_{M'} \\
            \vdots & \ddots & \ddots & \ddots & \vdots \\
            0 & \cdots & 0 & 1 - |k_{M'-1}|^2 & -\bar{k}_{M'-1} k_{M'}
        \end{bmatrix}, \quad B = \begin{bmatrix}
            1 \\ \bar{k}_1 \\ \bar{k}_2 \\ \vdots \\ \bar{k}_{M'-1}
        \end{bmatrix},

    .. math::
        C^\top = \begin{bmatrix}
            (1 - |k_1|^2) v_1 - k_1 v_0 \\
            (1 - |k_2|^2) v_2 - k_2 (v_0 + \bar{k}_1 v_1) \\
            \vdots \\
            (1 - |k_{M'}|^2) v_{M'}
                - k_{M'} \left(v_0 + \sum_{m=1}^{M'-1} \bar{k}_m v_m\right)
        \end{bmatrix},

    .. math::
        D = v_0 + \sum_{m=1}^{M'} \bar{k}_m v_m,

    with :math:`v_m = 0` for :math:`m > M_b`.

    With ``normalised=True``, the lattice is that of `A normalized digital
    filter structure`_ (Gray and Markel, 1975), with
    :math:`c_m = \sqrt{1 - |k_m|^2}`, which is NaN for :math:`|k_m| > 1`:

    .. image:: /figures/lattice_normalised.svg
        :alt: The normalised lattice-ladder filter: each stage m has the gain
            c_m on its forward signal and on its delayed backward signal, a
            branch conjugate k_m from its input e_m[n] into the backward
            signal, and a branch -k_m from the delayed backward signal into
            the forward signal; the taps v_m sum the backward signals.

    and the model is

    .. math::
        A = \begin{bmatrix}
            -k_1 & -c_1 k_2 & -c_1 c_2 k_3 & \cdots &
                -k_{M'} \prod_{i=1}^{M'-1} c_i \\[2pt]
            c_1 & -\bar{k}_1 k_2 & -\bar{k}_1 c_2 k_3 & \cdots &
                -\bar{k}_1 k_{M'} \prod_{i=2}^{M'-1} c_i \\[2pt]
            0 & c_2 & -\bar{k}_2 k_3 & \cdots &
                -\bar{k}_2 k_{M'} \prod_{i=3}^{M'-1} c_i \\
            \vdots & \ddots & \ddots & \ddots & \vdots \\
            0 & \cdots & 0 & c_{M'-1} & -\bar{k}_{M'-1} k_{M'}
        \end{bmatrix}, \quad B = \begin{bmatrix}
            \prod_{i=1}^{M'} c_i \\[2pt] \bar{k}_1 \prod_{i=2}^{M'} c_i \\[2pt]
            \bar{k}_2 \prod_{i=3}^{M'} c_i \\ \vdots \\ \bar{k}_{M'-1} c_{M'}
        \end{bmatrix},

    .. math::
        C^\top = \begin{bmatrix}
            c_1 v_1 - k_1 v_0 \\
            c_2 v_2 - k_2 (c_1 v_0 + \bar{k}_1 v_1) \\
            \vdots \\
            c_{M'} v_{M'} - k_{M'} \left(v_0 \prod_{i=1}^{M'-1} c_i +
                \sum_{m=1}^{M'-1} \bar{k}_m v_m \prod_{i=m+1}^{M'-1} c_i
            \right)
        \end{bmatrix},

    .. math::
        D = v_0 \prod_{i=1}^{M'} c_i
            + \sum_{m=1}^{M'} \bar{k}_m v_m \prod_{i=m+1}^{M'} c_i.

    Its transfer function is that of the plain lattice with the ladder
    coefficients :math:`v_m \prod_{i=m+1}^{M'} c_i`.

    Args:
        k (Tensor): reflection coefficients :math:`k_1, \dots, k_M`, of shape
            :math:`(\text{batch}, M)` or :math:`(M)`. :math:`M` may be 0.
        v (Tensor): ladder coefficients :math:`v_0, \dots, v_{M_b}`, of shape
            :math:`(\text{batch}, M_b + 1)` or :math:`(M_b + 1)`, with any
            :math:`M_b \ge 0`.
        x (Tensor): input signals, of shape :math:`(\text{batch}, N)` or
            :math:`(N)`.
        zi (Tensor, optional): initial state: the backward signals
            :math:`\tilde{e}_0[-1], \dots, \tilde{e}_{M'-1}[-1]` (of the
            normalised lattice with ``normalised=True``), of shape
            :math:`(\text{batch}, M')` or :math:`(M')`. Default: ``None``,
            all zero.
        normalised (bool, optional): run the normalised lattice.
            Default: ``False``.
        unroll_factor (int, optional): see :func:`state_space`.
            Default: ``None``.

    Returns:
        Tensor or tuple of Tensor: the filtered signals, of shape
        :math:`(\text{batch}, N)`, and with :attr:`zi`, the final state
        :math:`\tilde{e}_0[N-1], \dots, \tilde{e}_{M'-1}[N-1]`, of shape
        :math:`(\text{batch}, M')`, or :math:`(N)` and :math:`(M')` when
        :attr:`k`, :attr:`v`, :attr:`x` and :attr:`zi` are all unbatched; a
        shared :attr:`zi` with batched signals still gives one final state
        per signal. The final state is empty when :math:`M' = 0`, where the
        filter is a gain.

    Raises:
        ValueError: if :attr:`k`, :attr:`v`, :attr:`x` or :attr:`zi` is not
            floating-point or complex, or doesn't share a dtype and a device
            with the others, is not 1-D or 2-D, a batched :attr:`k`,
            :attr:`v` or :attr:`zi` has a batch size other than that of
            :attr:`x`, :attr:`v` has no coefficient, :attr:`zi` has a number
            of states other than :math:`M'`, or ``unroll_factor`` is below 1.
        TypeError: if ``unroll_factor`` is not an integer.

    Example::

        >>> from philtorch.lti import latcfilt
        >>> # the all-pole lattice 1 / (1 + 0.5 z^-1)
        >>> k, v = torch.tensor([0.5]), torch.tensor([1.0])
        >>> latcfilt(k, v, torch.tensor([1.0, 0.0, 0.0, 0.0]))
        tensor([ 1.0000, -0.5000,  0.2500, -0.1250])

    .. _Digital lattice and ladder filter synthesis:
        https://doi.org/10.1109/TAU.1973.1162522
    .. _A normalized digital filter structure:
        https://doi.org/10.1109/TASSP.1975.1162680
    .. _State-space structures of ladder canonical forms:
        https://doi.org/10.1109/CDC.1980.271997
    """
    squeeze_first = all(t is None or t.dim() == 1 for t in (k, v, x, zi))
    k = _check_lattice_args(False, k, x, v, zi)
    if x.dim() == 1:
        x = x.unsqueeze(0)
    A, B, C, D = _lattice_model(k, v, normalised)
    out = state_space(A, x, B, C, D, zi=zi, unroll_factor=unroll_factor)
    return _squeeze_first_result(out, squeeze_first)


def latcfir(k: Tensor, x: Tensor, zi: Tensor | None = None) -> Tensor | tuple[Tensor, Tensor]:
    r"""Filter signals with FIR lattice filters.

    The :math:`M` stages of the lattice, with the reflection coefficients
    :math:`k_1, \dots, k_M`, carry the forward signals :math:`e_m[n]` and the
    backward signals :math:`\tilde{e}_m[n]` from :math:`x[n]` to
    :math:`y[n] = e_M[n]`, where :math:`\bar{k}_m` is the complex conjugate of
    :math:`k_m`:

    .. image:: /figures/lattice_fir.svg
        :alt: The FIR lattice: x[n] feeds both the forward and the backward
            signal of stage 1, and each stage m adds k_m times the delayed
            backward signal to the forward signal, and conjugate k_m times
            the forward signal to the delayed backward signal.

    The transfer function is :math:`H(z) = A_M(z)`, the polynomial of
    :func:`~philtorch.lti.rc2poly`, whose coefficients are 1 followed by
    ``rc2poly(k)``; with :math:`|k_m| < 1`, its zeros lie inside the unit
    circle. The lattice takes no gain: for an FIR filter with coefficients
    ``b``, filter with ``k = poly2rc(b[1:] / b[0])``
    (:func:`~philtorch.lti.poly2rc`) and multiply the output by ``b[0]``. The
    structure is that of `Digital lattice and ladder filter synthesis`_
    (Gray and Markel, 1973).

    Args:
        k (Tensor): reflection coefficients :math:`k_1, \dots, k_M`, of shape
            :math:`(B, M)` or :math:`(M)`. :math:`M` may be 0.
        x (Tensor): input signals, of shape :math:`(B, N)` or :math:`(N)`.
        zi (Tensor, optional): initial state: the backward signals
            :math:`\tilde{e}_0[-1], \dots, \tilde{e}_{M-1}[-1]`, of shape
            :math:`(B, M)` or :math:`(M)`. Default: ``None``, all zero.

    Returns:
        Tensor or tuple of Tensor: the filtered signals, of shape
        :math:`(B, N)`, and with :attr:`zi`, the final state
        :math:`\tilde{e}_0[N-1], \dots, \tilde{e}_{M-1}[N-1]`, of shape
        :math:`(B, M)`, or :math:`(N)` and :math:`(M)` when :attr:`k`,
        :attr:`x` and :attr:`zi` are all unbatched; a shared :attr:`zi` with
        batched signals still gives one final state per signal. The final
        state is empty when :math:`M = 0`.

    Raises:
        ValueError: if :attr:`k`, :attr:`x` or :attr:`zi` is not
            floating-point or complex, or doesn't share a dtype and a device
            with the others, is not 1-D or 2-D, a batched :attr:`k` or
            :attr:`zi` has a batch size other than that of :attr:`x`, or
            :attr:`zi` has a number of states other than :math:`M`.

    Example::

        >>> from philtorch.lti import latcfir
        >>> # the FIR lattice 1 + 0.5 z^-1
        >>> x = torch.tensor([1.0, 0.0, 0.0, 0.0])
        >>> latcfir(torch.tensor([0.5]), x)
        tensor([1.0000, 0.5000, 0.0000, 0.0000])

    .. _Digital lattice and ladder filter synthesis:
        https://doi.org/10.1109/TAU.1973.1162522
    """
    squeeze_first = all(t is None or t.dim() == 1 for t in (k, x, zi))
    _check_lattice_args(False, k, x, zi=zi)
    if x.dim() == 1:
        x = x.unsqueeze(0)
    if zi is not None:
        zi = zi.expand(x.size(0), -1)
    out = _fir_lattice(torch.atleast_2d(k)[:, None], x, zi)
    return _squeeze_first_result(out if zi is not None else out[0], squeeze_first)


def _waveguide_model(
    time_varying: bool,
    k: Tensor,
    x: Tensor,
    right_in_idx: Tensor | None,
    left_in_idx: Tensor | None,
    out_idx: Tensor | None,
    right_out_idx: Tensor | None,
    left_out_idx: Tensor | None,
    gain: Tensor | None,
    normalised: bool,
    zi: Tensor | None,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, bool]:
    """Check the arguments of :func:`waveguide`, or with ``time_varying`` those of
    :func:`philtorch.lpv.waveguide`, and return the matrices A, B, C and D of its
    state-space model, ``x`` with a batch dimension, and whether the result is unbatched.

    ``k`` and ``gain`` of the time-varying filter have a step dimension before the last, and
    their steps go into :func:`wg2ss`'s batch dimension.
    """
    _check_shared(k=k, x=x, gain=gain, zi=zi)
    if x.dim() not in (2, 3):
        raise ValueError(f"x must be 2D or 3D, got {tuple(x.shape)}.")
    if zi is not None and zi.dim() not in (1, 2):
        raise ValueError(f"zi must be 1D or 2D, got {tuple(zi.shape)}.")
    coef_dim = 1 + time_varying  # the dimensions of an unbatched k or gain
    for name, t in (("k", k), ("gain", gain)):
        if t is None:
            continue
        if t.dim() not in (coef_dim, coef_dim + 1):
            dims = f"{coef_dim}D or {coef_dim + 1}D"
            raise ValueError(f"{name} must be {dims}, got {tuple(t.shape)}.")
        if time_varying and t.size(-2) != x.size(-2):
            raise ValueError(
                f"{name} and x must have the same number of steps, "
                f"got {name}: {t.size(-2)}, x: {x.size(-2)}"
            )
    batch = x.size(0) if x.dim() == 3 else 1
    for name, t, dim in (("k", k, coef_dim), ("gain", gain, coef_dim), ("zi", zi, 1)):
        if t is not None and t.dim() == dim + 1 and t.size(0) != batch:
            raise ValueError(
                f"Batch size of {name} must match batch size of x, "
                f"got {name}: {t.size(0)}, x: {batch}"
            )
    S = k.size(-1) - 1
    if gain is not None and gain.size(-1) != S:
        raise ValueError(f"gain must have {S} sections, got {gain.size(-1)}.")
    P = sum(0 if idx is None else idx.numel() for idx in (right_in_idx, left_in_idx))
    if x.size(-1) != P:
        raise ValueError(f"x must have one column per input index, {P}, got {x.size(-1)}.")
    if zi is not None and zi.size(-1) != S:
        raise ValueError(f"zi must have {S} states, got {zi.size(-1)}.")

    N = x.size(-2)
    batched = time_varying and any(t is not None and t.dim() == 3 for t in (k, gain))

    def per_step(t: Tensor | None) -> Tensor | None:
        return t if t is None or not batched else t.expand(batch, -1, -1).flatten(0, 1)

    A, B, C, D = wg2ss(
        per_step(k),
        right_in_idx,
        left_in_idx,
        out_idx,
        right_out_idx,
        left_out_idx,
        per_step(gain),
        normalised,
    )
    if batched:
        A, B, C, D = (t.unflatten(0, (batch, N)) for t in (A, B, C, D))
    unbatched_result = x.dim() == 2 and all(
        t is None or t.dim() == dim for t, dim in ((k, coef_dim), (gain, coef_dim), (zi, 1))
    )
    if x.dim() == 2:
        x = x.unsqueeze(0)
    if not time_varying:
        # state_space reads a shared C with as many outputs as signals as one output
        # per signal, so give it a batch dimension.
        C = C.expand(batch, *C.shape[-2:])
    return A, B, C, D, x, unbatched_result


def waveguide(
    k: Tensor,
    x: Tensor,
    right_in_idx: Tensor | None = None,
    left_in_idx: Tensor | None = None,
    out_idx: Tensor | None = None,
    right_out_idx: Tensor | None = None,
    left_out_idx: Tensor | None = None,
    gain: Tensor | None = None,
    normalised: bool = False,
    zi: Tensor | None = None,
    unroll_factor: int | None = None,
) -> Tensor | tuple[Tensor, Tensor]:
    r"""Filter signals with a digital waveguide.

    The waveguide is a chain of :math:`S` sections, joined at the junctions
    :math:`j = 0, \dots, S`. Section :math:`i` lies between junctions
    :math:`i - 1` and :math:`i`, so junctions 0 and :math:`S` are the chain's
    ends.
    Junction :math:`j` scatters the waves that arrive at it, :math:`R_j` from
    the left and :math:`L_{j+1}` from the right, into the waves that leave it,
    :math:`R'_j` and :math:`L'_j`. These cross the next sections in half a
    sample, scaled by their gains :math:`g_i`, and arrive at the next
    junctions as :math:`R_{j+1} = g_{j+1} R'_j` and :math:`L_j = g_j L'_j`:

    .. image:: /figures/waveguide.svg
        :alt: The waveguide: sections 1 to S carry the right-going waves on
            the upper rail and the left-going waves on the lower rail, each
            through the gain g_i and half a sample of delay. The inner
            junctions, such as 1 and S - 1, scatter R_j and L_{j+1} into R'_j
            and L'_j with the branches 1 + k_j, 1 - k_j, k_j and -k_j;
            junction 0 reflects L_1 into R'_0 with -k_0, and junction S
            reflects R_S into L'_S with k_S.

    With the reflection coefficient :math:`k_j` that a right-going wave sees
    there, the junction is that of `Kelly-Lochbaum Scattering Junctions`_
    (Smith, 2010):

    .. math::
        R'_j &= (1 + k_j) R_j - k_j L_{j+1}, \\
        L'_j &= k_j R_j + (1 - k_j) L_{j+1}.

    Nothing arrives from beyond the ends, :math:`R_0 = L_{S+1} = 0`, so
    junction 0 only reflects :math:`L_1` and junction :math:`S` only
    :math:`R_S`.

    The waves are pressure waves or volume-velocity waves, the volume
    velocity being positive towards larger :math:`j`. No argument selects
    them: the formula that computes :math:`k_j` does, as the table below
    shows. Section :math:`i` has the cross-sectional area
    :math:`\mathcal{A}_i` and the impedance :math:`Z_i \propto
    1 / \mathcal{A}_i`: for air, the density times the speed of sound over
    :math:`\mathcal{A}_i`. The tubes beyond the ends are sections 0 and
    :math:`S + 1`.

    .. list-table::
        :header-rows: 1
        :stub-columns: 1

        * -
          - pressure waves
          - volume-velocity waves
        * - :math:`k_j`
          - :math:`(\mathcal{A}_j - \mathcal{A}_{j+1}) /
            (\mathcal{A}_j + \mathcal{A}_{j+1})`
          - :math:`(\mathcal{A}_{j+1} - \mathcal{A}_j) /
            (\mathcal{A}_j + \mathcal{A}_{j+1})`
        * - :math:`Z_{j+1} / Z_j`
          - :math:`(1 + k_j) / (1 - k_j)`
          - :math:`(1 - k_j) / (1 + k_j)`
        * - closed ends
          - :math:`k_0 = -1`, :math:`k_S = 1`
          - :math:`k_0 = 1`, :math:`k_S = -1`
        * - open ends
          - :math:`k_0 = 1`, :math:`k_S = -1`
          - :math:`k_0 = -1`, :math:`k_S = 1`
        * - the wave variable, the sum of the two waves
          - the pressure
          - the volume velocity

    With ``normalised=True``, the junctions are the rotations of `Normalized
    Scattering Junctions`_ (Smith, 2010), with
    :math:`c_j = \sqrt{1 - k_j^2}`, which is NaN for :math:`|k_j| > 1`:

    .. image:: /figures/waveguide_normalised.svg
        :alt: The normalised waveguide: as the waveguide, with the gain c_j
            in place of 1 + k_j and 1 - k_j at the inner junctions.

    .. math::
        R'_j &= c_j R_j - k_j L_{j+1}, \\
        L'_j &= k_j R_j + c_j L_{j+1}.

    The waves are then in normalised units, and so are :attr:`x` and the
    outputs. The caller converts an input to them by dividing a pressure by
    :math:`\sqrt{Z}`, or multiplying a volume velocity by it, and converts an
    output back the opposite way. :math:`Z` is

    - for a wave, and an input added to it, the :math:`Z_i` of the section
      the wave is in or enters;
    - for the wave variable at junction :math:`j`, and a source there as the
      inputs below describe, the :math:`Z_j` of section :math:`j`, left of
      the junction.

    At :math:`|k_j| = 1`, the derivative of :math:`c_j` is infinite, so the
    gradient of :math:`k_j` is infinite, or NaN where the gradient reaching
    :math:`c_j` is zero. Pass such a fixed :math:`k_j` as a constant, for
    example by concatenating constant ends with the junctions that are
    trained.

    The filter is the state-space model of :func:`philtorch.lti.state_space`,
    with the matrices :math:`A`, :math:`B`, :math:`C` and :math:`D` of
    :func:`wg2ss`:

    .. math::
        \mathbf{h}[n + 1] &= A \mathbf{h}[n] + B \mathbf{x}[n], \\
        \mathbf{y}[n] &= C \mathbf{h}[n] + D \mathbf{x}[n].

    As in `Half-Rate Ladder Waveguide Filters`_ (Smith, 2010), the even
    junctions scatter at step :math:`n` and the odd ones half a sample later,
    and the inputs and outputs of the odd junctions at step :math:`n` are
    those of that later instant. The state :math:`\mathbf{h}[n]` holds the
    :math:`S` waves that arrive at the even junctions at step :math:`n`,
    :math:`(L_1, R_2, L_3, R_4, \dots)`.

    The inputs:

    - An input is added to the wave that leaves its junction, :math:`R'_j`
      for :attr:`right_in_idx` and :math:`L'_j` for :attr:`left_in_idx`, so
      the gain of the section it enters scales it too.
    - A junction listed twice adds up its inputs.
    - A source at an end feeds the only wave that leaves it into the chain,
      :math:`R'_0` or :math:`L'_S`.
    - A source at an inner junction :math:`j` makes the pressure or the
      volume velocity jump across the junction, from its value on the left
      to its value on the right: :math:`s` is a jump in the wave variable,
      and :math:`w` one in the other quantity. In pressure waves, :math:`s`
      is a series pressure source and :math:`w` a parallel flow source; in
      volume-velocity waves, the reverse. A jump feeds both waves: list
      :math:`j` in both indices, and give the two columns of :attr:`x` the
      weights in the table below, which for :math:`w` need :math:`Z_j`
      itself, not only the ratios above. With ``normalised=True``, the jumps
      :math:`\tilde{s}` and :math:`\tilde{w}` are in normalised units.

    .. list-table::
        :header-rows: 1
        :stub-columns: 1

        * - jump
          - into :math:`R'_j`
          - into :math:`L'_j`
        * - :math:`s`
          - :math:`(1 + k_j) s / 2`
          - :math:`-(1 - k_j) s / 2`
        * - :math:`w`, pressure waves
          - :math:`(1 + k_j) Z_j w / 2`
          - :math:`(1 + k_j) Z_j w / 2`
        * - :math:`w`, volume-velocity waves
          - :math:`(1 + k_j) w / (2 Z_j)`
          - :math:`(1 + k_j) w / (2 Z_j)`
        * - :math:`\tilde{s}`, normalised
          - :math:`c_j \tilde{s} / 2`
          - :math:`-(1 - k_j) \tilde{s} / 2`
        * - :math:`\tilde{w}`, normalised
          - :math:`c_j \tilde{w} / 2`
          - :math:`(1 + k_j) \tilde{w} / 2`

    The outputs, in the order :attr:`out_idx`, :attr:`right_out_idx`,
    :attr:`left_out_idx`, have a column per index, repeated if the index
    repeats:

    - the wave variable at junction :math:`j`, as the arriving waves give it,
      before the junction's inputs are added:
      :math:`(1 + k_j) R_j + (1 - k_j) L_{j+1}`, or with ``normalised=True``
      :math:`(1 + k_j) R_j + c_j L_{j+1}`. The latter is 0 at junction 0 for
      a closed or open left end, :math:`|k_0| = 1`, where :math:`c_0 = 0`;
    - the arriving wave :math:`R_j` or :math:`L_{j+1}` at junction :math:`j`.

    Args:
        k (Tensor): reflection coefficients :math:`k_0, \dots, k_S`, of shape
            :math:`(\text{batch}, S + 1)`, with :math:`\text{batch}` the number
            of signals, or :math:`(S + 1)` to share them across the signals,
            with :math:`S \ge 1`.
        x (Tensor): input signals of :math:`N` steps, of shape
            :math:`(\text{batch}, N, P)` or :math:`(N, P)`. The first
            ``len(right_in_idx)`` columns feed :attr:`right_in_idx`, in order,
            and the rest feed :attr:`left_in_idx`, so :math:`P` is the total
            number of input indices. With no input, :math:`P = 0`: :attr:`x`
            only sets :math:`N`, and the filter runs from :attr:`zi` alone.
            An unbatched :attr:`x` counts as a batch of one.
        right_in_idx (Tensor, optional): the junctions :math:`0` to
            :math:`S - 1` whose :math:`R'_j` receive inputs, a possibly empty
            1-D integer tensor on the device of :attr:`k`, as are the other
            indices. Default: ``None``, no input.
        left_in_idx (Tensor, optional): the junctions :math:`1` to :math:`S`
            whose :math:`L'_j` receive inputs. Default: ``None``, no input.
        out_idx (Tensor, optional): the junctions :math:`0` to :math:`S` whose
            wave variable is output. Default: ``None``: every junction when
            :attr:`right_out_idx` and :attr:`left_out_idx` are also ``None``,
            and none otherwise.
        right_out_idx (Tensor, optional): the junctions :math:`1` to :math:`S`
            whose arriving :math:`R_j` is output. Default: ``None``, no
            output.
        left_out_idx (Tensor, optional): the junctions :math:`0` to
            :math:`S - 1` whose arriving :math:`L_{j+1}` is output. Default:
            ``None``, no output.
        gain (Tensor, optional): the gains :math:`g_i` of the sections, of
            shape :math:`(\text{batch}, S)`, or :math:`(S)` to share them, with
            :math:`g_1, \dots, g_S` along the last dimension. Default: ``None``,
            all 1.
        normalised (bool, optional): use normalised junctions.
            Default: ``False``.
        zi (Tensor, optional): the initial state :math:`\mathbf{h}[0]`, of
            shape :math:`(\text{batch}, S)` or :math:`(S)`. Default: ``None``,
            all zero.
        unroll_factor (int, optional): see :func:`philtorch.lti.state_space`.
            Default: ``None``.

    Returns:
        Tensor or tuple of Tensor: without :attr:`zi`, the outputs
        :math:`\mathbf{y}`, of shape :math:`(\text{batch}, N, Q)`, with
        :math:`Q` the total number of output indices, or :math:`S + 1` by
        default. With :attr:`zi`, the tuple of :math:`\mathbf{y}` and the final
        state :math:`\mathbf{h}[N]`, of shape :math:`(\text{batch}, S)`. Both
        have the dtype of :attr:`x`, and the shapes :math:`(N, Q)` and
        :math:`(S)` when the given :attr:`k`, :attr:`x`, :attr:`gain` and
        :attr:`zi` are all unbatched; a shared :attr:`zi` with batched signals
        still gives one final state per signal.

    Raises:
        ValueError: if :attr:`k`, :attr:`x`, :attr:`gain` or :attr:`zi` is not
            float16, bfloat16, float32 or float64, doesn't share a dtype and a
            device with the others, or has the wrong number of dimensions; a
            batched :attr:`k`, :attr:`gain` or :attr:`zi` has a batch size
            other than that of :attr:`x`, one for an unbatched :attr:`x`;
            :attr:`k` has fewer than 2 junctions; an index is not a 1-D integer
            tensor on the device of :attr:`k` or is out of range; the number of
            columns of :attr:`x` differs from the number of input indices;
            :attr:`gain` or
            :attr:`zi` has other than :math:`S` entries per signal; or
            ``unroll_factor`` is below 1.
        TypeError: if ``unroll_factor`` is not an integer.
        NotImplementedError: with ``unroll_factor=None``, if :math:`S` is
            larger than 128 on CUDA and MPS; an integer ``unroll_factor`` runs
            PyTorch ops on any device instead.

    Example::

        >>> from philtorch.lti import waveguide
        >>> # A pressure tube of 2 sections with a matched left end, k_0 = 0,
        >>> # and a closed right end, k_2 = 1. An impulse enters the right-going
        >>> # wave at junction 0, and the pressure at junction 2 is output: 1
        >>> # sample later, twice the arriving wave, as at a closed end.
        >>> k = torch.tensor([0.0, 0.0, 1.0])
        >>> x = torch.tensor([[1.0], [0.0], [0.0], [0.0]])
        >>> waveguide(
        ...     k, x, right_in_idx=torch.tensor([0]), out_idx=torch.tensor([2])
        ... )
        tensor([[0.],
                [2.],
                [0.],
                [0.]])

    .. _Kelly-Lochbaum Scattering Junctions:
        https://ccrma.stanford.edu/~jos/pasp/Kelly_Lochbaum_Scattering_Junctions.html
    .. _Normalized Scattering Junctions:
        https://ccrma.stanford.edu/~jos/pasp/Normalized_Scattering_Junctions.html
    .. _Half-Rate Ladder Waveguide Filters:
        https://ccrma.stanford.edu/~jos/pasp/Half_Rate_Ladder_Waveguide_Filters.html
    """
    A, B, C, D, x, unbatched = _waveguide_model(
        False,
        k,
        x,
        right_in_idx,
        left_in_idx,
        out_idx,
        right_out_idx,
        left_out_idx,
        gain,
        normalised,
        zi,
    )
    out = state_space(A, x, B, C, D, zi=zi, unroll_factor=unroll_factor)
    return _squeeze_first_result(out, unbatched)


def sosfilt(
    sos: Tensor, x: Tensor, zi: Tensor | None = None, batch_index: Tensor | None = None
) -> Tensor | tuple[Tensor, Tensor]:
    r"""Filter signals with cascades of second-order sections.

    A signal goes through the :math:`K` sections of its cascade one after
    another, so that the cascade's transfer function is the product of the
    sections':

    .. math::
        H(z) = \prod_{l=1}^{K}
            \frac{b_{l0} + b_{l1} z^{-1} + b_{l2} z^{-2}}
                 {1 + a_{l1} z^{-1} + a_{l2} z^{-2}}.

    Without :attr:`batch_index`, every signal goes through all the sections.
    With it, a signal's cascade is the sections listed for it, in the order
    they are listed, and :math:`K` is their number; a signal without a
    section comes out unchanged.

    Args:
        sos (Tensor): the sections, of shape :math:`(K, 5)` for one cascade,
            :math:`K \ge 1`, or :math:`(S, 5)` with :attr:`batch_index`,
            :math:`S \ge 1`. Each row is one section,
            :math:`b_{l0}, b_{l1}, b_{l2}, a_{l1}, a_{l2}`, :math:`l` being its
            place in its cascade.
        x (Tensor): input signals, of shape :math:`(B, N)` or :math:`(N)`.
        zi (Tensor, optional): the initial state of each section, of the
            dtype of :attr:`x`: of shape :math:`(B, K, 2)` for a 2-D
            :attr:`x` and :math:`(K, 2)` for a 1-D one, or :math:`(S, 2)`
            with :attr:`batch_index`. Each section's state is that of SciPy's
            ``zi``, of the transposed direct form II. Without
            :attr:`batch_index` and with a 2-D :attr:`x`, expand
            :func:`sosfilt_zi`'s :math:`(K, 2)` states to :math:`(B, K, 2)`.
            Default: ``None``, all zero.
        batch_index (Tensor, optional): the signal each section filters, of
            shape :math:`(S)`, int32 or int64 on :attr:`x`'s device, from 0 to
            :math:`B - 1`, where :math:`B = 1` for a 1-D :attr:`x`. Sections of
            the same signal need not be consecutive rows; they run in the
            order they are listed. Default: ``None``, one cascade of all the
            sections for every signal.

    Returns:
        Tensor or tuple of Tensor: the filtered signals, of the shape of
        :attr:`x`, and with :attr:`zi`, the final states, of the shape of
        :attr:`zi`. Pass the final states as the next chunk's :attr:`zi` to
        filter a signal in chunks.

    Raises:
        ValueError: if :attr:`sos` is not 2-D, its last dimension is not 5, or
            it has no section, :attr:`x` is not 1-D or 2-D, :attr:`zi` is not
            of the shape given for it above, :attr:`batch_index` is not of
            shape :math:`(S)`, not int32 or int64, not on :attr:`x`'s device,
            or not from 0 to :math:`B - 1`, or :attr:`sos` or :attr:`zi` has a
            dtype or device other than that of :attr:`x`.

    Example::

        >>> from philtorch.lti import sosfilt
        >>> # two sections, y[n] = 0.5 x[n] + 0.5 y[n - 1] and a gain of 2
        >>> sos = torch.tensor([[0.5, 0.0, 0.0, -0.5, 0.0],
        ...                     [2.0, 0.0, 0.0, 0.0, 0.0]])
        >>> sosfilt(sos, torch.tensor([1.0, 0.0, 0.0, 0.0]))
        tensor([1.0000, 0.5000, 0.2500, 0.1250])
        >>> # the first section for signal 0, both for signal 1, none for
        >>> # signal 2, which comes out unchanged
        >>> batch_index = torch.tensor([0, 1, 1])
        >>> sos3 = torch.cat([sos[:1], sos])
        >>> x = torch.tensor([[1.0, 0.0, 0.0]] * 3)
        >>> sosfilt(sos3, x, batch_index=batch_index)
        tensor([[0.5000, 0.2500, 0.1250],
                [1.0000, 0.5000, 0.2500],
                [1.0000, 0.0000, 0.0000]])
        >>> # The step response of 12 sections of unit gain at DC, poles of
        >>> # radius 0.95, ends at 1: the cascade gets there, while the
        >>> # recursion of the expanded transfer function diverges.
        >>> from philtorch.lti import lfilter, sos2tf
        >>> a1 = -1.9 * torch.linspace(0.02, 0.1, 12).cos()
        >>> a2 = torch.full_like(a1, 0.9025)
        >>> b = (1 + a1 + a2) / 4
        >>> sos = torch.stack([b, 2 * b, b, a1, a2], -1)
        >>> x = torch.ones(1000)
        >>> sosfilt(sos, x)[-1]
        tensor(1.0000)
        >>> lfilter(*sos2tf(sos), x)[-1]
        tensor(nan)
    """
    _check_sos(sos)
    if x.dim() not in (1, 2):
        raise ValueError("Input signal x must be 1D or 2D.")
    batched = x.dim() == 2
    x = x if batched else x.unsqueeze(0)
    B = x.size(0)
    shared = batch_index is None
    K = sos.size(0)
    zshape = (B, K, 2) if shared and batched else (K, 2)
    if zi is not None and zi.shape != zshape:
        raise ValueError(f"zi must have shape {zshape}, got {tuple(zi.shape)}.")
    _check_shared(sos=sos, zi=zi, x=x)

    if shared:
        rows, live = sos, [B] * K
    else:
        # The rows sorted by their number of sections, most first, so that
        # the rows with a section at each position are a prefix; live counts
        # them at each position.
        padded, counts, place = _sections_by_row(sos, batch_index, B)
        order = counts.argsort(descending=True, stable=True)
        rows, x = padded[order], x[order]
        positions = torch.arange(padded.size(1), device=counts.device)
        live = (counts > positions.unsqueeze(-1)).sum(-1).tolist()
    _, a, C, D = _ssm.direct_form(rows[..., :3], rows[..., 3:])
    A = companion(a)
    if not shared:
        # by position first, each position contiguous
        A, C, D = (t.movedim(1, 0).contiguous() for t in (A, C, D))
    if zi is not None:
        if shared:
            z = (zi if batched else zi.unsqueeze(0)).movedim(1, 0)
        else:
            z = zi.new_zeros(B * padded.size(1), 2).index_copy(0, place, zi)
            z = z.view(B, -1, 2)[order].movedim(1, 0).contiguous()

    y, done, zfs = x, [], []
    for pos, n in enumerate(live):
        if n < y.size(0):  # the rows without a section here are finished
            done.append(y[n:])
            y = y[:n]
        at = (lambda t: t[pos]) if shared else (lambda t: t[pos, :n])
        out = state_space(
            at(A).mT, y, B=at(C), D=at(D), zi=at(z) if zi is not None else None, out_idx=0
        )
        y, zf = out if zi is not None else (out, None)
        zfs.append(zf)
    y = torch.cat([y, *done[::-1]]) if done else y
    if shared:
        y = y if batched else y.squeeze(0)
        if zi is None:
            return y
        zf = torch.stack(zfs, 1)
        return y, zf if batched else zf.squeeze(0)
    inverse = order.argsort()
    y = y[inverse] if batched else y[inverse].squeeze(0)
    if zi is None:
        return y
    # the final states of each position, over the rows that ran it
    zf = torch.stack([F.pad(f, (0, 0, 0, B - f.size(0))) for f in zfs], 1)
    return y, zf[inverse].reshape(-1, 2)[place]


@_in_accumulation_dtype
def sosfilt_zi(sos: Tensor, batch_index: Tensor | None = None) -> Tensor:
    r"""Return the initial states of :func:`sosfilt` for a steady step response.

    With these states, as with :func:`scipy.signal.sosfilt_zi`, filtering a
    constant input of 1 starts every section in steady state. Section
    :math:`l` gets the state :func:`lfilter_zi` gives for its own
    coefficients, scaled by :math:`G_1 G_2 \cdots G_{l-1}`, the gain at DC of
    the sections before it in its cascade, where section :math:`l`'s is

    .. math::
        G_l = \frac{b_{l0} + b_{l1} + b_{l2}}{1 + a_{l1} + a_{l2}}.

    With :attr:`batch_index`, a section's cascade is the sections listed for
    the same signal, in the order they are listed, :math:`l` counting places
    in it.

    Args:
        sos (Tensor): the sections, of shape :math:`(K, 5)` for one cascade,
            :math:`K \ge 1`, or :math:`(S, 5)` with :attr:`batch_index`,
            :math:`S \ge 1`, as in :func:`sosfilt`.
        batch_index (Tensor, optional): the signal each section filters, of
            shape :math:`(S)`, int32 or int64 on :attr:`sos`'s device and not
            negative, as in :func:`sosfilt`, which checks it against its
            signals. Default: ``None``, one cascade of all the sections.

    Returns:
        Tensor: the initial states, of :attr:`sos`'s dtype and of shape
        :math:`(K, 2)`, or :math:`(S, 2)` with :attr:`batch_index`, as
        :func:`sosfilt` takes them for a 1-D signal or with
        :attr:`batch_index`. For :math:`B` signals in a 2-D tensor and without
        :attr:`batch_index`, expand them to :math:`(B, K, 2)`.

    Raises:
        ValueError: if :attr:`sos` is not 2-D, its last dimension is not 5, or
            it has no section, :attr:`batch_index` is not of shape
            :math:`(S)`, not int32 or int64, not on :attr:`sos`'s device, or
            negative, or :attr:`sos` is not floating point or complex.

    Example::

        >>> from philtorch.lti import sosfilt, sosfilt_zi
        >>> # 0.5 / (1 - 0.5 z^-1), then a gain of 2
        >>> sos = torch.tensor([[0.5, 0.0, 0.0, -0.5, 0.0],
        ...                     [2.0, 0.0, 0.0, 0.0, 0.0]])
        >>> y, _ = sosfilt(sos, torch.ones(4), zi=sosfilt_zi(sos))
        >>> y
        tensor([2., 2., 2., 2.])
        >>> # two sections of gain 2 at DC: in one cascade, the second
        >>> # section's state is doubled; as the only section of a second
        >>> # signal, it is not
        >>> sos = torch.tensor([[1.0, 0.0, 0.0, -0.5, 0.0]] * 2)
        >>> sosfilt_zi(sos)
        tensor([[1., 0.],
                [2., 0.]])
        >>> sosfilt_zi(sos, torch.tensor([0, 1]))
        tensor([[1., 0.],
                [1., 0.]])
    """
    _check_sos(sos)
    if not (sos.is_floating_point() or sos.is_complex()):
        raise ValueError(f"sos must be floating-point or complex, got {sos.dtype}.")
    if batch_index is None:
        padded = sos
    else:
        padded, _, place = _sections_by_row(sos, batch_index)
    b, a = padded[..., :3], padded[..., 3:]
    gain = b.sum(-1) / (1 + a.sum(-1))
    # the gains of the sections before each one, the first having none
    before = torch.cumprod(F.pad(gain, (1, 0), value=1.0)[..., :-1], dim=-1)
    zi = lfilter_zi(a, b) * before.unsqueeze(-1)
    return zi if batch_index is None else zi.reshape(-1, 2)[place]


def pfefilt(
    r: Tensor,
    p: Tensor,
    g: Tensor,
    x: Tensor,
    zi: Tensor | None = None,
    batch_index: Tensor | None = None,
    multiplicity: Tensor | None = None,
) -> Tensor | tuple[Tensor, Tensor]:
    r"""Filter signals with filters in parallel form.

    The filter is a partial fraction expansion, a sum of sections:

    .. math::
        H(z) = g + \sum_{i=1}^{U} \sum_{j=1}^{m_i}
            \frac{r_{ij} z^{-j}}{(1 - p_i z^{-1})^{j}},

    with :math:`U` poles :math:`p_i`, each of multiplicity :math:`m_i`, and
    :math:`M = m_1 + \dots + m_U` terms. :func:`sos2pfe` expands second-order
    sections into this form, with the :attr:`batch_index` and
    :attr:`multiplicity` to pass on. Term :math:`(i, j)` is
    :math:`r_{ij} s_{ij}`, where :math:`s_{ij}` is the output of the
    first-order section

    .. math::
        s_{ij}[n + 1] = p_i s_{ij}[n] + u_{ij}[n], \quad
        s_{ij}[0] = \text{zi}_{ij},

    whose input :math:`u_{ij}` is :math:`x` for :math:`j = 1` and
    :math:`s_{i,j-1}` for :math:`j > 1`: the powers of a repeated pole are a
    chain of sections, each delaying its input by one sample.

    A real :attr:`g` makes a real filter, which takes a real :attr:`x`. Each
    of its non-real poles stands for itself and its conjugate, whose terms
    have the conjugates of :math:`r_{ij}`, :math:`p_i` and
    :math:`\text{zi}_{ij}`, so that each pair of terms sums to a real one:
    list one pole of each conjugate pair, as :func:`sos2pfe` does, not both,
    as :func:`residuez` does. Its real poles need real residues and
    initial states. For a complex :attr:`x`, filter its real and imaginary
    parts. A complex :attr:`g` makes a complex filter, which lists every pole.

    Args:
        r (Tensor): the residues :math:`r_{ij}`, real or complex, of shape
            :math:`(M)`: each pole's :math:`m_i` residues in a row, by
            ascending :math:`j`, the poles in the order of :attr:`p`.
        p (Tensor): the poles, real or complex, of shape :math:`(U)`.
        g (Tensor): the direct gain, of shape :math:`()` or :math:`(B)`.
        x (Tensor): input signals, of shape :math:`(B, N)` or :math:`(N)`.
        zi (Tensor, optional): the initial states :math:`s_{ij}[0]`, real or
            complex with the precision of :attr:`x`, listed as :attr:`r` is,
            of shape :math:`(B, M)` for a 2-D :attr:`x` without
            :attr:`batch_index`, and :math:`(M)` otherwise. Default:
            ``None``, all zero.
        batch_index (Tensor, optional): the row of :attr:`x` each pole
            filters and adds to, of shape :math:`(U)`, from 0 to
            :math:`B - 1`, where :math:`B = 1` for a 1-D :attr:`x`. Poles may
            come in any order. Default: ``None``, one filter of all the poles
            for every row.
        multiplicity (Tensor, optional): the multiplicities :math:`m_i`, of
            shape :math:`(U)`, int32 or int64 and at least 1. Default:
            ``None``, every pole of multiplicity 1, so that :math:`M = U`.

    Returns:
        Tensor or tuple of Tensor: the filtered signals, of the shape of
        :attr:`x`, real when :attr:`g` is, and with :attr:`zi`, the final
        states :math:`s_{ij}[N]`, complex, of the shape of :attr:`zi`. Pass
        them as the next chunk's :attr:`zi` to filter a signal in chunks.

    Raises:
        ValueError: if :attr:`x` is not 1-D or 2-D, :attr:`g` is not 0-D or
            1-D, :attr:`p` is not 1-D, :attr:`batch_index` or
            :attr:`multiplicity` is not of shape :math:`(U)`, the length of
            :attr:`r` is not :math:`M`, :attr:`zi` or a batched :attr:`g` has
            the wrong shape, :attr:`batch_index` or :attr:`multiplicity` isn't
            int32 or int64 on :attr:`x`'s device, :attr:`batch_index` is out of
            range, :attr:`multiplicity` is below 1, the inputs differ in
            precision or device, are neither floating-point nor complex, or
            are bfloat16, which has no complex dtype, :attr:`g` is real and
            :attr:`x` complex, or a real pole has a complex residue or initial
            state.

    Example::

        >>> from philtorch.lti import pfefilt, sosfilt
        >>> # 1 / (1 - 0.5 z^-1) as a section and as a term
        >>> sos = torch.tensor([[1.0, 0.0, 0.0, -0.5, 0.0]])
        >>> x = torch.tensor([1.0, 0.0, 0.0, 0.0])
        >>> r = p = torch.tensor([0.5])
        >>> pfefilt(r, p, torch.tensor(1.0), x)
        tensor([1.0000, 0.5000, 0.2500, 0.1250])
        >>> sosfilt(sos, x)
        tensor([1.0000, 0.5000, 0.2500, 0.1250])
        >>> # a double pole: 1 / (1 - 0.5 z^-1)^2
        >>> #   = 1 + z^-1 / (1 - 0.5 z^-1) + 0.25 z^-2 / (1 - 0.5 z^-1)^2
        >>> r = torch.tensor([1.0, 0.25])
        >>> pfefilt(r, p, torch.tensor(1.0), x, multiplicity=torch.tensor([2]))
        tensor([1.0000, 1.0000, 0.7500, 0.5000])
    """
    if x.dim() not in (1, 2):
        raise ValueError("Input signal x must be 1D or 2D.")
    if g.dim() not in (0, 1):
        raise ValueError("Gain g must be 0D or 1D.")
    if p.dim() != 1:
        raise ValueError("Poles p must be 1D.")
    U = p.size(0)
    for name, t in (("batch_index", batch_index), ("multiplicity", multiplicity)):
        if t is not None and t.shape != (U,):
            raise ValueError(f"{name} must be 1D of length {U}, got shape {tuple(t.shape)}.")
        if t is not None and t.dtype not in (torch.int32, torch.int64):
            raise ValueError(f"{name} must be int32 or int64, got {t.dtype}.")
        if t is not None and t.device != x.device:
            raise ValueError(f"{name} must be on x's device, {x.device}, got {t.device}.")
    if multiplicity is not None and (multiplicity < 1).any():
        raise ValueError("multiplicity must be at least 1.")
    M = U if multiplicity is None else int(multiplicity.sum())
    if r.shape != (M,):
        raise ValueError(f"r must be 1D of length {M}, one per term, got shape {tuple(r.shape)}.")
    if g.dim() == 1 and (x.dim() == 1 or g.size(0) != x.size(0)):
        raise ValueError(
            f"A 1D g needs a 2D x of its batch size, got g: {tuple(g.shape)}, x: {tuple(x.shape)}"
        )
    batched = x.dim() == 2
    x = x if batched else x.unsqueeze(0)
    B, N = x.shape
    shared = batch_index is None
    zshape = (B, M) if shared and batched else (M,)
    if zi is not None and zi.shape != zshape:
        raise ValueError(f"zi must have shape {zshape}, got {tuple(zi.shape)}.")
    if not shared and ((batch_index < 0) | (batch_index >= B)).any():
        raise ValueError(f"batch_index must be from 0 to B - 1 = {B - 1}.")
    _check_shared(precision=True, r=r, p=p, g=g, zi=zi, x=x)
    if not (x.is_floating_point() or x.is_complex()) or x.dtype == torch.bfloat16:
        raise ValueError(
            f"pfefilt takes floating-point or complex inputs other than bfloat16, which "
            f"has no complex dtype, got {x.dtype}."
        )
    real = not g.is_complex()
    if real and x.is_complex():
        raise ValueError(
            "A real g makes a real filter, which takes a real x; filter the real and "
            "imaginary parts of a complex x."
        )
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
        if (real_pole & ((r.imag != 0) | (zi.imag != 0))).any():
            raise ValueError(
                "A real g makes a real filter, whose real poles need real residues "
                "and initial states."
            )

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
            h = linear_recurrence(a, init, u)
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
    y = y if batched else y.squeeze(0)
    return (y, zf.reshape(zshape)) if return_zf else y


# The keyword arguments the general path forwards: ``state_space`` and
# ``state_space_recursion`` take only ``unroll_factor`` of those that
# ``lfilter`` leaves free, and ``diag_state_space`` also ``L``, ``V`` and
# ``Vinv`` (``delayed_form`` is a parameter of ``_diag_ssm_lfilter``).
_SSM_KWARGS = ("unroll_factor",)
_DIAG_SSM_KWARGS = ("L", "V", "Vinv", "unroll_factor")


def _check_kwargs(kwargs: dict, accepted: tuple[str, ...]) -> None:
    """Raise the ``TypeError`` of the general path for an unknown keyword."""
    for name in kwargs:
        if name not in accepted:
            raise TypeError(f"lfilter() got an unexpected keyword argument {name!r}")


def _check_unroll_factor(kwargs: dict) -> None:
    """Raise the errors of the general path for a bad ``unroll_factor``."""
    unroll_factor = kwargs.get("unroll_factor")
    if unroll_factor is None:
        return
    if unroll_factor < 1:
        raise ValueError(f"unroll_factor must be None or at least 1, got {unroll_factor}")
    # Block sizes are integers: the general path fails on a float in a pad.
    try:
        operator.index(unroll_factor)
    except TypeError:
        raise TypeError(
            f"unroll_factor must be None or an integer, got {unroll_factor!r}"
        ) from None


def _ssm_lfilter(
    b: Tensor,
    a: Tensor,
    x: Tensor,
    zi: Tensor | None = None,
    form: str = "df2",
    **kwargs,
) -> Tensor | tuple[Tensor, Tensor]:
    """Run :func:`lfilter` with the ``"ssm"`` backend."""
    b, a = _ssm.pad_coefficients(b, a)

    if zi is not None and form in ("df1", "tdf1"):
        raise ValueError(f"form={form!r} does not take zi; use 'df2' or 'tdf2'.")

    if a.size(-1) == 0 and form in ("df2", "tdf2", "df1", "tdf1"):
        # A pure gain has no state: the output is b0 * x, and the final state
        # is empty. The state-space functions of the general path would have
        # checked the keyword arguments and unroll_factor.
        _check_kwargs(kwargs, _SSM_KWARGS)
        _check_unroll_factor(kwargs)
        if zi is not None and zi.dim() not in (1, 2):
            raise ValueError(f"Initial conditions zi must be 1D or 2D, got {zi.shape}")
        if zi is not None and zi.size(-1) != 0:
            raise ValueError(f"zi must have 0 states for a pure gain, got {zi.size(-1)}.")
        y = b[..., :1] * x
        return y if zi is None else (y, zi.expand(y.size(0), 0))

    A = companion(a)

    match form:
        case "df2" | "tdf2":
            filt = _ssm.form2_state_space(state_space, form, A, b, a, zi, **kwargs)
        case "df1":
            zi = x.new_zeros((x.size(0), A.size(-1)))
            filt = chain_functions(
                partial(fir, b.broadcast_to((x.size(0), -1))),
                partial(state_space_recursion, A, zi, out_idx=0, **kwargs),
            )
        case "tdf1":
            zi = x.new_zeros((x.size(0), A.size(-1)))
            filt = chain_functions(
                partial(state_space_recursion, A.mT, zi, out_idx=0, **kwargs),
                partial(fir, b.broadcast_to((x.size(0), -1)), transpose=True),
            )
        case _:
            raise ValueError(f"Unknown filter form: {form}")

    return filt(x)


def _diag_ssm_lfilter(
    b: Tensor,
    a: Tensor,
    x: Tensor,
    zi: Tensor | None = None,
    form: str = "df2",
    delayed_form: bool = False,
    **kwargs,
) -> Tensor | tuple[Tensor, Tensor]:
    """Run :func:`lfilter` with the ``"diag_ssm"`` backend."""
    if not (x.is_floating_point() or x.is_complex()):
        raise ValueError(
            f"backend='diag_ssm' takes floating-point or complex inputs, got {x.dtype}; "
            "use backend='ssm'."
        )
    # The eigendecomposition is complex for complex poles, but a real filter
    # still has a real output and state.
    real = not x.is_complex()

    if form not in ("df2", "tdf2"):
        raise ValueError(f"Unknown filter form: {form}")

    too_long = b.size(-1) > a.size(-1) + 1
    if too_long and zi is not None:
        raise ValueError(
            "backend='diag_ssm' does not take zi when b has more than "
            "len(a) + 1 coefficients; use backend='ssm'."
        )

    if a.size(-1) == 0:
        # With no poles, the filter is the FIR filter b. The general path
        # would have checked the keyword arguments and unroll_factor.
        _check_kwargs(kwargs, _DIAG_SSM_KWARGS)
        _check_unroll_factor(kwargs)
        if b.size(-1) == 0:
            # fir needs a tap: no coefficient means a zero filter, as with
            # backend="ssm", which pads b to len(a) + 1.
            b = F.pad(b, (0, 1))
        if zi is not None and zi.dim() == 1:
            zi = zi.unsqueeze(0).expand(x.size(0), -1)
        return fir(b.broadcast_to((x.size(0), -1)), x, zi)

    if too_long:
        # fir takes one filter per signal.
        b = b.broadcast_to((x.size(0), b.size(-1)))
        if delayed_form:
            q, r = polydiv(b, F.pad(a, (1, 0), value=1.0))
            direct_filt = partial(fir, q)
            delay = b.size(-1) - a.size(-1)
            b = r
        else:
            rev_q, rev_r = polydiv(b.flip(-1), F.pad(a.flip(-1), (0, 1), value=1.0))
            direct_filt = partial(fir, rev_q.flip(-1))
            delay = 0
            b = rev_r.flip(-1)
    else:
        direct_filt = None
        delay = 0

    b, a, terms, D = _ssm.direct_form(b, a)
    # The companion matrix's eigendecomposition, or the poles L with its
    # eigenvectors for them, the Vandermonde matrix, unless V or Vinv is given.
    L = kwargs.get("L")
    if L is None:
        if x.dtype == torch.bfloat16:
            raise ValueError(
                "backend='diag_ssm' can't take bfloat16 inputs without the poles L: "
                "PyTorch has no complex dtype of its precision to compute them in."
            )
        A = companion(a)
        kwargs["A"] = A if form == "df2" else A.mT
    elif kwargs.get("V") is None and kwargs.get("Vinv") is None:
        V = vandermonde(L)
        kwargs |= {"V": V} if form == "df2" else {"Vinv": V.mT}

    match form:
        case "df2":
            filt = partial(diag_state_space, B=None, C=terms, D=D, zi=zi, **kwargs)
        case "tdf2":
            filt = partial(diag_state_space, B=terms, C=None, D=D, zi=zi, out_idx=0, **kwargs)

    results = filt(x)
    if isinstance(results, tuple):
        y, zf = results
        return (y.real, zf.real) if real else (y, zf)
    y = results.real if real else results

    if delay > 0:
        # Delay by padding and truncating, which also works when delay > N.
        y = F.pad(y, (delay, 0))[:, : y.size(1)]

    if direct_filt is not None:
        y = y + direct_filt(x)

    return y


def filtfilt(
    b: Tensor,
    a: Tensor,
    x: Tensor,
    padmode: str | None = "replicate",
    padlen: int | None = None,
    method: str = "pad",
    irlen: int | None = None,
    form: str = "tdf2",
    **kwargs,
) -> Tensor:
    r"""Apply a filter forward and backward for zero phase.

    This filters :attr:`x` with :func:`lfilter`, then filters the
    time-reversed result again, so the output has zero phase and the squared
    magnitude response of the filter. Each pass starts from the steady state
    given by :func:`lfilter_zi`, scaled by its first sample, and the signal is
    extended at both ends to reduce transients.

    Args:
        b (Tensor): numerator coefficients, of shape :math:`(B, M_b + 1)` or
            :math:`(M_b + 1)`.
        a (Tensor): denominator coefficients without the leading 1, of shape
            :math:`(B, M_a)` or :math:`(M_a)`.
        x (Tensor): input signals, of shape :math:`(B, N)` or :math:`(N)`.
        padmode (str or None, optional): how to extend the signal, as a mode of
            :func:`torch.nn.functional.pad`: ``"reflect"`` is SciPy's
            ``padtype="even"``, ``"replicate"`` is SciPy's ``"constant"``, and
            ``"constant"`` pads zeros. ``None`` disables the extension.
            Default: ``"replicate"``.
        padlen (int or None, optional): the number of samples to add at each
            end, less than :math:`N`. Default: ``None``, which uses
            :math:`3 \max(M_a + 1, M_b + 1)`, as SciPy does.
        method (str, optional): only ``"pad"`` is implemented; ``"gust"``
            raises :class:`NotImplementedError`. Default: ``"pad"``.
        irlen (int or None, optional): unused, for compatibility with SciPy.
            Default: ``None``.
        form (str, optional): ``"df2"`` or ``"tdf2"``; see :func:`lfilter`.
            Default: ``"tdf2"``.
        **kwargs: passed to :func:`lfilter`, e.g. ``backend`` or
            ``unroll_factor``.

    Returns:
        Tensor: the filtered signals, of the shape of :attr:`x`.

    Raises:
        ValueError: if :attr:`method` is not ``"pad"`` or ``"gust"``,
            :attr:`x`, :attr:`b` or :attr:`a` is not 1-D or 2-D, :attr:`x` is
            not longer than the padding, :attr:`padmode` is not ``None``,
            ``"constant"``, ``"reflect"``, ``"replicate"`` or ``"circular"``,
            :attr:`padlen` is negative, :attr:`form` is not ``"df2"`` or
            ``"tdf2"``, a batched :attr:`b` or :attr:`a` has a batch size
            other than that of :attr:`x`, :attr:`b` or :attr:`a` doesn't share
            a dtype and a device with :attr:`x`, or :attr:`x` is not floating
            point or complex.
        NotImplementedError: if :attr:`method` is ``"gust"``.

    Note:
        SciPy's default ``padtype="odd"`` has no equivalent here.

    Example::

        >>> from philtorch.lti import filtfilt
        >>> # (0.25 + 0.5 z^-1 + 0.25 z^-2) / (1 - 0.2 z^-1)
        >>> b, a = torch.tensor([0.25, 0.5, 0.25]), torch.tensor([-0.2])
        >>> x = torch.zeros(21)
        >>> x[10] = 1.0
        >>> # Zero phase: a symmetric input gives a symmetric output.
        >>> filtfilt(b, a, x)[8:13]
        tensor([0.1350, 0.3625, 0.5000, 0.3625, 0.1350])
    """
    if method not in ("pad", "gust"):
        raise ValueError("Method must be either 'pad' or 'gust'.")

    if method == "gust":
        raise NotImplementedError("Gustafsson's method is not implemented yet.")
    if form not in ("df2", "tdf2"):
        raise ValueError(f"filtfilt needs form 'df2' or 'tdf2', got {form!r}.")
    if x.dim() not in (1, 2):
        raise ValueError("Input signal x must be 1D or 2D.")
    batch_size = x.size(0) if x.dim() == 2 else 1
    for name, t in (("b", b), ("a", a)):
        if t.dim() not in (1, 2):
            raise ValueError(f"{name} must be 1D or 2D, got shape {tuple(t.shape)}.")
        if t.dim() == 2 and t.size(0) != batch_size:
            raise ValueError(
                f"Batch size of {name} must match batch size of x, "
                f"got {name}: {t.size(0)}, x: {batch_size}"
            )
    _check_shared(b=b, a=a, x=x)

    if padlen is None:
        padlen = 3 * max(b.size(-1), a.size(-1) + 1)
    zi = lfilter_zi(a, b, transpose=(form == "tdf2"))

    def run(s: Tensor) -> Tensor:
        return lfilter(b, a, s, zi=zi * s[..., :1], form=form, **kwargs)[0]

    return _forward_backward(run, x, padmode, padlen)


def _forward_backward(
    run: Callable[[Tensor], Tensor], x: Tensor, padmode: str | None, padlen: int
) -> Tensor:
    """Extend x, filter it forward and backward, then drop the extension.

    Args:
        run: filters signals of x's shape, starting from the steady state of a
            constant input, scaled by each signal's first sample.
        x: the signals, (B, N) or (N,).
        padmode: None for no extension, or "constant", "reflect", "replicate"
            or "circular", the modes of F.pad.
        padlen: the number of samples to add at each end, unused without
            padmode.

    Raises:
        ValueError: if padmode is not one of those, padlen is negative, or x
            is not longer than padlen.
    """
    if padmode not in (None, "constant", "reflect", "replicate", "circular"):
        raise ValueError(
            "padmode must be None, 'constant', 'reflect', 'replicate' or 'circular', "
            f"got {padmode!r}."
        )
    if padlen < 0:
        raise ValueError(f"padlen must not be negative, got {padlen}.")
    padlen = 0 if padmode is None else padlen
    if x.size(-1) <= padlen:
        raise ValueError(
            f"Input signal length {x.size(-1)} must be greater than pad length {padlen}."
        )
    if x.numel() == 0:  # no signals, as N > padlen
        return x.new_empty(x.shape)
    if padlen > 0:
        x = F.pad(x.view(-1, x.size(-1)), (padlen, padlen), mode=padmode).view(*x.shape[:-1], -1)
    y = run(x).flip(-1)
    y = run(y).flip(-1)
    return y[..., padlen:-padlen] if padlen > 0 else y


def sosfiltfilt(
    sos: Tensor,
    x: Tensor,
    padmode: str | None = "replicate",
    padlen: int | None = None,
    batch_index: Tensor | None = None,
) -> Tensor:
    r"""Apply second-order sections forward and backward for zero phase.

    The counterpart of :func:`filtfilt` for second-order sections, as
    :func:`sosfilt` is of :func:`lfilter`: this filters :attr:`x` with
    :func:`sosfilt`, then filters the time-reversed result again, so the output
    has zero phase and the squared magnitude response of the cascade. The
    signal is extended at both ends to reduce transients, and each pass starts
    from the steady state given by :func:`sosfilt_zi`, scaled by the first
    sample the pass filters. For high-order filters, the sections keep the
    precision that :func:`filtfilt` loses on the product of their transfer
    functions.

    Args:
        sos (Tensor): the sections, of shape :math:`(K, 5)` for one cascade,
            :math:`K \ge 1`, or :math:`(S, 5)` with :attr:`batch_index`,
            :math:`S \ge 1`, as in :func:`sosfilt`.
        x (Tensor): input signals, of shape :math:`(B, N)` or :math:`(N)`.
        padmode (str or None, optional): how to extend the signal, as in
            :func:`filtfilt`; ``None`` disables the extension, as a
            :attr:`padlen` of 0 does. Default: ``"replicate"``.
        padlen (int or None, optional): the number of samples to add at each
            end, less than :math:`N`. Default: ``None``, which uses
            :math:`3 (2K + 1)`, :math:`K` being the number of sections in the
            cascade or, with :attr:`batch_index`, the most sections any signal
            has.
        batch_index (Tensor, optional): the signal each section filters, as in
            :func:`sosfilt`. Default: ``None``, one cascade of all the sections
            for every signal.

    Returns:
        Tensor: the filtered signals, of the shape of :attr:`x`.

    Raises:
        ValueError: if :attr:`sos` is not 2-D, its last dimension is not 5, or
            it has no section, :attr:`x` is not 1-D or 2-D or not longer than
            the padding, :attr:`batch_index` is not of shape
            :math:`(S)`, not int32 or int64, not on :attr:`x`'s device, or not
            from 0 to :math:`B - 1`, :attr:`padmode` is not ``None``,
            ``"constant"``, ``"reflect"``, ``"replicate"`` or ``"circular"``,
            :attr:`padlen` is negative, :attr:`sos` has a dtype or device
            other than that of :attr:`x`, or :attr:`x` is not floating point
            or complex.

    Note:
        SciPy's default ``padtype="odd"`` has no equivalent here. SciPy's
        default ``padlen`` is shorter than this one when some section's last
        numerator coefficient is 0 and some section's last denominator
        coefficient is 0.

    Example::

        >>> from philtorch.lti import sosfiltfilt
        >>> # (0.25 + 0.5 z^-1 + 0.25 z^-2) / (1 - 0.2 z^-1), twice
        >>> sos = torch.tensor([[0.25, 0.5, 0.25, -0.2, 0.0]] * 2)
        >>> x = torch.zeros(41)
        >>> x[20] = 1.0
        >>> # Zero phase: a symmetric input gives a symmetric output.
        >>> sosfiltfilt(sos, x)[17:24]
        tensor([0.1291, 0.2875, 0.4680, 0.5508, 0.4680, 0.2875, 0.1291])
    """
    if x.dim() not in (1, 2):
        raise ValueError("Input signal x must be 1D or 2D.")
    _check_shared(sos=sos, x=x)
    zi = sosfilt_zi(sos, batch_index)  # checks sos and batch_index's layout
    if batch_index is None:
        K = sos.size(0)
    else:
        _, counts, _ = _sections_by_row(sos, batch_index, x.size(0) if x.dim() == 2 else 1)
        K = int(counts.max())
    if padlen is None:
        padlen = 3 * (2 * K + 1)

    def run(s: Tensor) -> Tensor:
        # each section's state scaled by the first sample of its signal
        s0 = s[..., :1]
        s0 = s0.unsqueeze(-1) if batch_index is None else s0.view(-1, 1)[batch_index]
        return sosfilt(sos, s, zi=zi * s0, batch_index=batch_index)[0]

    return _forward_backward(run, x, padmode, padlen)
