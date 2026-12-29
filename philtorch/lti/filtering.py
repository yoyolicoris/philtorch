"""IIR and FIR filtering with time-invariant coefficients."""

from collections.abc import Callable
from functools import partial

import torch
import torch.nn.functional as F
from torch import Tensor

from .. import _ssm
from ..mat import companion, vandermonde
from ..poly import polydiv
from ..utils import (
    _as_int,
    _check_batching,
    _check_inexact,
    _check_shared,
    _in_accumulation_dtype,
    _positive_int,
    _squeeze_first_result,
    chain_functions,
)
from .conversions import (
    _as_batch,
    _check_sos,
    _half_model,
    _native_model,
    _sections_by_row,
    _waveguide_indices,
    latc2ss,
)
from .recur import linear_recurrence
from .ssm import _pfefilt, diag_state_space, state_space, state_space_recursion


def comb_filter(
    a: Tensor, delay: int, x: Tensor, zi: Tensor | None = None, **kwargs
) -> Tensor | tuple[Tensor, Tensor]:
    r"""Filter signals with an all-pole comb filter.

    This computes

    .. math::
        y[n] = x[n] - a\, y[n - D],

    the filter :math:`1 / (1 + a z^{-D})` with delay :math:`D`.

    Args:
        a (Tensor): the feedback coefficient, of shape :math:`()` to share it
            across the signals, or :math:`(B)` for one per signal.
        delay (int): the delay :math:`D`, at least 1.
        x (Tensor): input signals, of shape :math:`(B, N)` or :math:`(N)`.
        zi (Tensor, optional): the :math:`D` outputs before the signal, newest
            first: :math:`y[-1], \dots, y[-D]`, of shape :math:`(B, D)` or
            :math:`(D)`. Default: ``None``, all zero.
        **kwargs: passed to :func:`linear_recurrence`, e.g. ``unroll_factor``.

    Returns:
        the filtered signals, of shape :math:`(B, N)`, and with :attr:`zi`, the
        final state: the last :math:`D` outputs newest first, of shape
        :math:`(B, D)`, or :math:`(N)` and :math:`(D)` when :attr:`a`,
        :attr:`x` and :attr:`zi` are all unbatched; a shared :attr:`zi` with
        batched signals still gives one final state per signal.

    Raises:
        ValueError: if :attr:`delay` is not an integer or is less than 1,
            :attr:`a` is not 0-D or 1-D, :attr:`x` or :attr:`zi` is not 1-D or
            2-D, a batched argument has a batch size other than that of
            :attr:`x` (one for an unbatched :attr:`x`), :attr:`zi` doesn't have
            :math:`D` states, :attr:`a`, :attr:`x` and :attr:`zi` don't share a
            dtype and a device, or ``unroll_factor`` is below 1.
        TypeError: if ``unroll_factor`` is not an integer.
        NotImplementedError: with ``unroll_factor=None``, if no native kernel
            takes the dtype and device of :attr:`x`.

    See Also:
        - :func:`~philtorch.lti.delay_state_space`: delay lines with a feedback
          matrix, such as a feedback delay network.

    Example::

        >>> from philtorch.lti import comb_filter
        >>> # y[n] = x[n] + 0.5 y[n - 2]
        >>> x = torch.tensor([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
        >>> comb_filter(torch.tensor(-0.5), 2, x)
        tensor([[1.0000, 0.0000, 0.5000, 0.0000, 0.2500, 0.0000]])
    """
    if a.dim() > 1:
        raise ValueError(f"a must be 0D or 1D, got {tuple(a.shape)}.")
    delay = _positive_int(delay, "delay")
    _check_shared(a=a, zi=zi, x=x)
    # a counts as a coefficient of one value
    squeeze_first = _check_batching(False, a=a[..., None], x=x, zi=zi)
    if zi is not None and zi.size(-1) != delay:
        raise ValueError(f"zi must have {delay} states, got {zi.size(-1)}.")
    x = torch.atleast_2d(x)

    remainder = x.size(1) % delay
    if remainder != 0:
        x = F.pad(x, (0, delay - remainder))

    folded_x = x.unflatten(1, (-1, delay)).mT
    if a.dim() == 1:
        a = a.repeat_interleave(delay)
    if zi is not None:
        # The outputs before the signal, newest first, for the final state.
        history = zi.expand(x.size(0), -1)
        init = history.flip(1).flatten()
    else:
        init = torch.zeros_like(a)

    y = (
        linear_recurrence(-a, init, folded_x.flatten(0, 1), **kwargs)
        .unflatten(0, (-1, delay))
        .mT.flatten(1, 2)
    )
    if remainder != 0:
        y = y[:, : -(delay - remainder)]
    if zi is not None:
        # The last D outputs, which reach back into zi when N < D. Only the
        # last D of y can be part of it, so copy just those.
        zf = torch.cat([history.flip(1), y[:, -delay:]], dim=1)[:, -delay:].flip(1)
        return _squeeze_first_result((y, zf), squeeze_first)
    return _squeeze_first_result(y, squeeze_first)


@_in_accumulation_dtype
def lfiltic(b: Tensor, a: Tensor, y: Tensor, x: Tensor | None = None) -> Tensor:
    r"""Construct the initial state of :func:`lfilter` from a signal's past.

    This returns the state, for ``form='tdf2'``, that continues a signal whose
    most recent outputs and inputs were :attr:`y` and :attr:`x`, as
    :func:`scipy.signal.lfiltic` does.

    Args:
        b (Tensor): numerator coefficients :math:`b_0, \dots, b_{M_b}`, of
            shape :math:`(B, M_b + 1)` or :math:`(M_b + 1)`. An unbatched
            argument, here or below, is shared by every filter of the
            batched ones.
        a (Tensor): denominator coefficients :math:`a_1, \dots, a_{M_a}`,
            without the leading 1, of shape :math:`(B, M_a)` or :math:`(M_a)`.
        y (Tensor): past outputs, newest first:
            :math:`y[-1], \dots, y[-M_a]`, of shape :math:`(B, M_a)` or
            :math:`(M_a)`. As in SciPy, fewer values are padded with zeros,
            and only the first :math:`M_a` are used.
        x (Tensor, optional): past inputs, newest first:
            :math:`x[-1], \dots, x[-M_b]`, of shape :math:`(B, M_b)` or
            :math:`(M_b)`, padded or truncated like :attr:`y`. Default:
            ``None``, all zero.

    Returns:
        the initial state, of shape :math:`(B, \max(M_a, M_b))` when any
        argument is batched, or :math:`(\max(M_a, M_b))` when all are
        unbatched. It is empty when :math:`\max(M_a, M_b) = 0`.

    Raises:
        ValueError: if :attr:`b`, :attr:`a`, :attr:`y` or :attr:`x` is not
            1-D or 2-D, if :attr:`b` is empty, if they don't share a dtype and
            a device, or if two batched arguments have different batch sizes.

    See Also:
        - :func:`lfilter`
        - :func:`lfilter_zi`: the initial state for a steady step response.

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
    _check_shared(b=b, a=a, y=y, x=x)
    (b, a, y, x), batched = _as_batch(b=b, a=a, y=y, x=x)
    if b.size(-1) == 0:
        raise ValueError("b must have at least one coefficient.")

    n = a.size(-1)
    m = b.size(-1) - 1
    k = max(n, m)

    # As in SciPy, a shorter history is padded with zeros and a longer one is
    # truncated to the values the filter uses.
    y = F.pad(y, (0, n - y.size(-1)))
    x = b.new_zeros(b.size(0), m) if x is None else F.pad(x, (0, m - x.size(-1)))

    zi = y.new_zeros(y.size(0), k)
    if m > 0:
        b_mat = F.pad(b[..., 1:], (0, m - 1), value=0.0).unfold(-1, m, 1)
        zi = zi + F.pad((b_mat @ x.unsqueeze(-1)).squeeze(-1), (0, k - m))
    if n > 0:
        a_mat = F.pad(a, (0, n - 1), value=0.0).unfold(-1, n, 1)
        zi = zi - F.pad((a_mat @ y.unsqueeze(-1)).squeeze(-1), (0, k - n))
    return zi if batched else zi[0]


@_in_accumulation_dtype
def lfilter_zi(a: Tensor, b: Tensor | None = None, transpose: bool = True) -> Tensor:
    r"""Return the initial state of :func:`lfilter` for a steady step response.

    With this state, filtering a constant input of 1 starts in steady state.
    Scale it by the first input sample for other signals.

    With ``transpose=True``, this is the state for ``form='tdf2'``, the same
    as :func:`scipy.signal.lfilter_zi`. With ``transpose=False``, it is the
    state for ``form='df2'``, whose entries depend on :attr:`a` alone: the
    solution of :math:`(I - A) \mathbf{z} = \mathbf{e}_1` for the
    :func:`~philtorch.mat.companion` matrix :math:`A`. Its entries are all
    :math:`1 / A(1)`, in number :math:`M_a`, or :math:`\max(M_a, M_b)` with
    :attr:`b`, which fits a numerator longer than the denominator.

    Args:
        a (Tensor): denominator coefficients :math:`a_1, \dots, a_{M_a}`,
            without the leading 1, of shape :math:`(B, M_a)` or :math:`(M_a)`.
            An unbatched :attr:`a` or :attr:`b` is shared by every filter of
            the other.
        b (Tensor, optional): numerator coefficients, of shape
            :math:`(B, M_b + 1)` or :math:`(M_b + 1)`. Required with
            ``transpose=True``; with ``transpose=False`` it sets the number
            of states. Default: ``None``.
        transpose (bool, optional): return the state for ``form='tdf2'`` if
            ``True``, or for ``form='df2'`` if ``False``. Default: ``True``.

    Returns:
        the initial state, of shape :math:`(B, M)` when :attr:`a` or :attr:`b`
        is batched, or :math:`(M)` when both are unbatched, where
        :math:`M = \max(M_a, M_b)`, or :math:`M_a` with ``transpose=False`` and
        no :attr:`b`. It is empty when :math:`M = 0`.

    Raises:
        ValueError: if :attr:`a` is not 1-D or 2-D or not floating point or
            complex, if :attr:`b` is ``None`` with ``transpose=True``, or,
            when :attr:`b` is given, if it is not 1-D or 2-D, if two batched
            arguments have different batch sizes, or if :attr:`a` and
            :attr:`b` don't share a dtype and a device.

    See Also:
        - :func:`lfilter`
        - :func:`lfiltic`: the initial state from a signal's past, for
          ``form='tdf2'``.
        - :func:`sosfilt_zi`: the same for second-order sections.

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
    _check_inexact(b=b, a=a)
    if transpose and b is None:
        raise ValueError("Numerator coefficients b must be provided for transpose=True.")
    (a, b), batched = _as_batch(a=a, b=b)
    dc = 1 + a.sum(-1, keepdim=True)  # A(1), the denominator at z = 1
    if not transpose:
        # every state of the steady response to a constant input is the same,
        # one per coefficient of the longer of a and b without its first
        M = a.size(-1) if b is None else max(a.size(-1), b.size(-1) - 1)
        zi = dc.reciprocal().expand(-1, M)
    else:
        b, a = _ssm.pad_coefficients(b, a)
        gain = b.sum(-1, keepdim=True) / dc
        zi = (b[..., 1:] - gain * a).flip(-1).cumsum(-1).flip(-1)
    zi = zi if transpose else zi.clone()
    return zi if batched else zi[0]


def fir(
    b: Tensor,
    x: Tensor,
    zi: Tensor | None = None,
    transpose: bool = True,
) -> Tensor | tuple[Tensor, Tensor]:
    r"""Filter signals with FIR filters.

    This computes

    .. math::
        y[n] = \sum_{i=0}^{M} b_i\, x[n - i].

    Args:
        b (Tensor): filter coefficients :math:`b_0, \dots, b_M`, of shape
            :math:`(B, M + 1)`, or :math:`(M + 1)` to share them across the
            signals.
        x (Tensor): input signals, of shape :math:`(B, N)` or :math:`(N)`.
        zi (Tensor, optional): initial state, of shape :math:`(B, M)` or
            :math:`(M)`. With ``transpose=True``, it is the transposed
            direct-form state, as :func:`lfiltic` gives; with
            ``transpose=False``, the past inputs newest first,
            :math:`x[-1], \dots, x[-M]`. Default: ``None``, all zero.
        transpose (bool, optional): use the transposed direct form if
            ``True``, or the direct form if ``False``. Default: ``True``.

    Returns:
        the filtered signals, of shape :math:`(B, N)`, and with :attr:`zi`, the
        final state in the same convention, of shape :math:`(B, M)`, empty when
        :math:`M = 0`, or :math:`(N)` and :math:`(M)` when :attr:`b`,
        :attr:`x` and :attr:`zi` are all unbatched; a shared :attr:`zi` with
        batched signals still gives one final state per signal.

    Raises:
        ValueError: if :attr:`b`, :attr:`x` or :attr:`zi` is not 1-D or 2-D, a
            batched argument has a batch size other than that of :attr:`x` (one
            for an unbatched :attr:`x`), :attr:`b` is empty, :attr:`zi` doesn't
            have :math:`M` states, or :attr:`b`, :attr:`x` and :attr:`zi` don't
            share a dtype and a device.

    See Also:
        - :func:`lfilter`: a filter with a denominator too.

    Example::

        >>> from philtorch.lti import fir
        >>> # y[n] = x[n] + x[n - 1]
        >>> fir(torch.tensor([1.0, 1.0]), torch.tensor([[1.0, 2.0, 3.0]]))
        tensor([[1., 3., 5.]])
    """
    _check_shared(b=b, zi=zi, x=x)
    squeeze_first = _check_batching(False, b=b, x=x, zi=zi)
    if b.size(-1) == 0:
        raise ValueError("b must have at least one coefficient.")
    M = b.size(-1) - 1
    if zi is not None and zi.size(-1) != M:
        raise ValueError(f"zi must have {M} states, got {zi.size(-1)}.")
    x = torch.atleast_2d(x)
    B, N = x.shape
    if zi is not None:
        zi = zi.expand(B, -1)

    # A shared b filters the signals as the batch of one convolution; a batched
    # one filters each in its own group.
    shared = b.dim() == 1
    b = torch.atleast_2d(b)
    groups, dim = (1, 1) if shared else (B, 0)

    if x.numel() == 0:
        # The convolutions reject empty signals and empty batches.
        y = x.new_empty(x.shape)
        out = y if zi is None else (y, zi.clone())
    elif transpose:
        y = F.conv_transpose1d(x.unsqueeze(dim), b.unsqueeze(1), groups=groups).squeeze(dim)
        # y holds N + M samples; slice by N, as -M is empty when M = 0.
        if zi is None:
            out = y[:, :N]
        else:
            # zi adds to the first M samples, which reach into the final state
            # when N < M.
            y = y + F.pad(zi, (0, N))
            out = y[:, :N], y[:, N:]
    else:
        padded_x = F.pad(x, (M, 0)) if zi is None else torch.cat([zi.flip(1), x], dim=1)
        y = F.conv1d(padded_x.unsqueeze(dim), b.flip(1).unsqueeze(1), groups=groups).squeeze(dim)
        out = y if zi is None else (y, padded_x[:, N:].flip(1))
    return _squeeze_first_result(out, squeeze_first)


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
            shape :math:`(B, M_b + 1)` or :math:`(M_b + 1)`. An unbatched
            :attr:`b`, :attr:`a` or :attr:`zi` is shared by every signal.
        a (Tensor): denominator coefficients :math:`a_1, \dots, a_{M_a}`,
            without the leading 1, of shape :math:`(B, M_a)` or :math:`(M_a)`.
            :math:`M_a` may be 0, for an FIR filter.
        x (Tensor): input signals, of shape :math:`(B, N)` or :math:`(N)`.
        zi (Tensor, optional): initial state, of shape :math:`(B, M)` or
            :math:`(M)`, where :math:`M = \max(M_a, M_b)`. For
            ``form='tdf2'`` it is SciPy's ``zi`` (see :func:`lfiltic` and
            :func:`lfilter_zi`); for ``form='df2'``, the past values, newest
            first, :math:`w[-1], \dots, w[-M]`, of the direct form II signal
            :math:`w[n] = x[n] - \sum_{j=1}^{M_a} a_j\, w[n - j]`. ``'df1'`` and
            ``'tdf1'`` do not take it, nor does ``'diag_ssm'`` when
            :math:`M_b > M_a`. Default: ``None``, all zero.
        form (str, optional): the filter structure: ``'df2'`` or ``'tdf2'``,
            direct form II or its transpose, or ``'df1'`` or ``'tdf1'``,
            direct form I or its transpose. Default: ``'tdf2'``.
        backend (str, optional): ``'ssm'`` runs the filter as a state-space
            model of the :func:`~philtorch.mat.companion` matrix.
            ``'diag_ssm'`` diagonalises it and runs one first-order recurrence
            per pole (see :func:`diag_state_space`); it supports ``'df2'`` and
            ``'tdf2'`` only. Default: ``'ssm'``.
        **kwargs: passed to the backend: ``unroll_factor`` (as in
            :func:`state_space_recursion`) and, for ``'diag_ssm'``, the poles
            ``L``, the eigenvalues of the state matrix, with its eigenvectors
            ``V`` or ``Vinv`` (see :func:`diag_state_space`), computed from
            ``L`` when neither is given, and ``delayed_form``. When
            :math:`M_b > M_a`, ``'diag_ssm'`` splits off an FIR part;
            ``delayed_form=True`` delays the recursive part by
            :math:`M_b - M_a + 1` samples instead. Both give the same output.

    Returns:
        the filtered signals, of shape :math:`(B, N)`, and with :attr:`zi`, the
        final state, of shape :math:`(B, M)`, or :math:`(N)` and :math:`(M)`
        when :attr:`b`, :attr:`a`, :attr:`x` and :attr:`zi` are all unbatched;
        a shared :attr:`zi` with batched signals still gives one final state
        per signal. A pure gain has :math:`M = 0`: no :attr:`a` coefficients
        and one :attr:`b`, so the final state has no entries. A real filter
        gives real outputs with either backend.

    Raises:
        ValueError: if :attr:`form` is unknown or is ``'df1'`` or ``'tdf1'``
            with ``backend='diag_ssm'``, :attr:`backend` is unknown, :attr:`b`,
            :attr:`a` or :attr:`x` is not 1-D or 2-D, :attr:`zi` is not 1-D or
            2-D or is given to a form or backend that does not take it,
            :attr:`zi` doesn't have :math:`M` states, ``unroll_factor`` is below
            1, a batched argument has a batch size other than that of :attr:`x`
            (one for an unbatched :attr:`x`), :attr:`b`, :attr:`x`, :attr:`zi`
            and a non-empty :attr:`a` don't share a dtype and a device,
            :attr:`backend` is ``'diag_ssm'`` and :attr:`x` is neither
            floating-point nor complex, or, with a non-empty :attr:`a`, is
            ``torch.bfloat16`` without the poles ``L`` (PyTorch has no complex
            dtype of its precision to compute them in).
        TypeError: if ``unroll_factor`` is not an integer.
        NotImplementedError: with ``unroll_factor=None``, if no native kernel
            takes the input, such as :math:`M > 128` (64 complex) on CUDA and
            MPS with ``backend='ssm'``.

    See Also:
        - :func:`lfiltic`: the initial state from a signal's past, for
          ``form='tdf2'``.
        - :func:`lfilter_zi`: the initial state for a steady step response.
        - :func:`sosfilt`: filter with second-order sections, more precise for
          high-order filters.
        - :func:`filtfilt`: filter forward and backward for zero phase.
        - :func:`fir`

    Note:
        Unlike :func:`scipy.signal.lfilter`, :attr:`b` and :attr:`a` may be
        batched, one filter per signal.

    Example::

        >>> from philtorch.lti import lfilter
        >>> # y[n] = 0.5 x[n] + 0.5 y[n - 1]
        >>> b, a = torch.tensor([0.5]), torch.tensor([-0.5])
        >>> lfilter(b, a, torch.tensor([1.0, 0.0, 0.0, 0.0]))
        tensor([0.5000, 0.2500, 0.1250, 0.0625])
    """
    squeeze_first = _check_batching(False, b=b, a=a, x=x, zi=zi)
    # An empty a holds no values, so it may have any dtype, as a bare
    # ``torch.tensor([])`` does.
    _check_shared(b=b, a=a if a.size(-1) else None, zi=zi, x=x)
    if zi is not None:
        if form in ("df1", "tdf1"):
            raise ValueError(f"form={form!r} does not take zi; use 'df2' or 'tdf2'.")
        if backend == "diag_ssm" and b.size(-1) > a.size(-1) + 1:
            raise ValueError(
                "backend='diag_ssm' does not take zi when b has more than "
                "len(a) + 1 coefficients; use backend='ssm'."
            )
        M = max(a.size(-1), b.size(-1) - 1)
        if zi.size(-1) != M:
            raise ValueError(f"zi must have {M} states, got {zi.size(-1)}.")
    x = torch.atleast_2d(x)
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
) -> tuple[Tensor, bool]:
    """Check the arguments of a lattice filter and return ``k`` padded with
    zeros to the M' = max(M, M_b) stages of the lattice, M' = M without the
    ladder ``v``, and whether the result is unbatched.

    The shapes are those of :func:`_check_batching`.
    """
    given = {"k": k, "v": v, "x": x, "zi": zi}
    given = {name: t for name, t in given.items() if t is not None}
    _check_inexact(**given)
    unbatched = _check_batching(time_varying, **given)
    if v is not None and v.size(-1) == 0:
        raise ValueError("v must have at least one coefficient.")
    M = k.size(-1) if v is None else max(k.size(-1), v.size(-1) - 1)
    if zi is not None and zi.size(-1) != M:
        raise ValueError(f"zi must have {M} states, got {zi.size(-1)}.")
    return F.pad(k, (0, M - k.size(-1))), unbatched


def _fir_lattice(k: Tensor, x: Tensor, zi: Tensor | None) -> tuple[Tensor, Tensor]:
    """The output and final state of an FIR lattice.

    ``k`` is of shape (B, N, M), (B, 1, M) for constant coefficients, or (N, M)
    shared by every signal, ``x`` of shape (B, N) and ``zi`` of shape (B, M).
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
    :func:`~philtorch.lti.rc2poly`. With :math:`|k_m| < 1`, the zeros of
    :math:`A_M(z)` lie inside the unit circle and the filter is stable. The
    all-pole lattice with gain :math:`g` has :math:`M_b = 0` and
    :math:`v_0 = g`, and :math:`H(z) = g / A_M(z)`.

    With ``normalised=True``, the lattice is that of `A normalized digital
    filter structure`_ (Gray and Markel, 1975), with
    :math:`c_m = \sqrt{1 - |k_m|^2}`, which is NaN for :math:`|k_m| > 1`:

    .. image:: /figures/lattice_normalised.svg
        :alt: The normalised lattice-ladder filter: each stage m has the gain
            c_m on its forward signal and on its delayed backward signal, a
            branch conjugate k_m from its input e_m[n] into the backward
            signal, and a branch -k_m from the delayed backward signal into
            the forward signal; the taps v_m sum the backward signals.

    Its transfer function is that of the plain lattice with the ladder
    coefficients :math:`v_m \prod_{i=m+1}^{M'} c_i`.

    Args:
        k (Tensor): reflection coefficients :math:`k_1, \dots, k_M`, of shape
            :math:`(B, M)` or :math:`(M)`. :math:`M` may be 0. An unbatched
            :attr:`k`, :attr:`v` or :attr:`zi` is shared by every signal.
        v (Tensor): ladder coefficients :math:`v_0, \dots, v_{M_b}`, of shape
            :math:`(B, M_b + 1)` or :math:`(M_b + 1)`, with any
            :math:`M_b \ge 0`.
        x (Tensor): input signals, of shape :math:`(B, N)` or :math:`(N)`.
        zi (Tensor, optional): initial state: the backward signals
            :math:`\tilde{e}_0[-1], \dots, \tilde{e}_{M'-1}[-1]` (of the
            normalised lattice with ``normalised=True``), of shape
            :math:`(B, M')` or :math:`(M')`. Default: ``None``, all zero.
        normalised (bool, optional): run the normalised lattice.
            Default: ``False``.
        unroll_factor (int, optional): as in
            :func:`state_space_recursion`. Default: ``None``.

    Returns:
        the filtered signals, of shape :math:`(B, N)`, and with :attr:`zi`, the
        final state :math:`\tilde{e}_0[N-1], \dots, \tilde{e}_{M'-1}[N-1]`, of
        shape :math:`(B, M')`, or :math:`(N)` and :math:`(M')` when :attr:`k`,
        :attr:`v`, :attr:`x` and :attr:`zi` are all unbatched; a shared
        :attr:`zi` with batched signals still gives one final state per
        signal. The final state is empty when :math:`M' = 0`, where the filter
        is a gain.

    Raises:
        ValueError: if :attr:`k`, :attr:`v`, :attr:`x` or :attr:`zi` is not
            floating-point or complex or not 1-D or 2-D, they don't share a
            dtype and a device, a batched argument has a batch size other than
            that of :attr:`x` (one for an unbatched :attr:`x`), :attr:`v` has no
            coefficient, :attr:`zi` has a number of states other than
            :math:`M'`, or :attr:`unroll_factor` is below 1.
        TypeError: if :attr:`unroll_factor` is not an integer.
        NotImplementedError: with ``unroll_factor=None``, if no native kernel
            takes the input, such as :math:`M' > 128` (64 complex) on CUDA and
            MPS.

    See Also:
        - :func:`latcfir`
        - :func:`~philtorch.lti.tf2latc`
        - :func:`~philtorch.lti.latc2tf`
        - :func:`~philtorch.lti.latc2ss`
        - :func:`waveguide`: a digital waveguide, which with ``half_rate=True``
          can have the poles of a lattice.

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
    """
    k, squeeze_first = _check_lattice_args(False, k, x, v, zi)
    x = torch.atleast_2d(x)
    A, B, C, D = latc2ss(k, v, normalised)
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
            :math:`(B, M)` or :math:`(M)`. :math:`M` may be 0. An unbatched
            :attr:`k` or :attr:`zi` is shared by every signal.
        x (Tensor): input signals, of shape :math:`(B, N)` or :math:`(N)`.
        zi (Tensor, optional): initial state: the backward signals
            :math:`\tilde{e}_0[-1], \dots, \tilde{e}_{M-1}[-1]`, of shape
            :math:`(B, M)` or :math:`(M)`. Default: ``None``, all zero.

    Returns:
        the filtered signals, of shape :math:`(B, N)`, and with :attr:`zi`, the
        final state :math:`\tilde{e}_0[N-1], \dots, \tilde{e}_{M-1}[N-1]`, of
        shape :math:`(B, M)`, or :math:`(N)` and :math:`(M)` when :attr:`k`,
        :attr:`x` and :attr:`zi` are all unbatched; a shared :attr:`zi` with
        batched signals still gives one final state per signal. The final
        state is empty when :math:`M = 0`.

    Raises:
        ValueError: if :attr:`k`, :attr:`x` or :attr:`zi` is not floating-point
            or complex or not 1-D or 2-D, they don't share a dtype and a device,
            a batched argument has a batch size other than that of :attr:`x`
            (one for an unbatched :attr:`x`), or :attr:`zi` has a number of
            states other than :math:`M`.

    See Also:
        - :func:`latcfilt`
        - :func:`~philtorch.lti.rc2poly`: the coefficients of this filter,
          without the leading 1.
        - :func:`~philtorch.lti.poly2rc`

    Example::

        >>> from philtorch.lti import latcfir
        >>> # the FIR lattice 1 + 0.5 z^-1
        >>> x = torch.tensor([1.0, 0.0, 0.0, 0.0])
        >>> latcfir(torch.tensor([0.5]), x)
        tensor([1.0000, 0.5000, 0.0000, 0.0000])

    .. _Digital lattice and ladder filter synthesis:
        https://doi.org/10.1109/TAU.1973.1162522
    """
    k, squeeze_first = _check_lattice_args(False, k, x, zi=zi)
    x = torch.atleast_2d(x)
    if zi is not None:
        zi = zi.expand(x.size(0), -1)
    out = _fir_lattice(torch.atleast_2d(k)[:, None], x, zi)
    return _squeeze_first_result(out if zi is not None else out[0], squeeze_first)


def _swap_odd(a: Tensor, b: Tensor, junctions: Tensor) -> tuple[Tensor, Tensor]:
    """Return ``a`` and ``b``, whose last dimension runs over ``junctions``, with the
    entries of the odd junctions swapped between them."""
    odd = junctions % 2 == 1
    return torch.where(odd, b, a), torch.where(odd, a, b)


def _run_waveguide(
    state_space: Callable,
    time_varying: bool,
    k: Tensor,
    x: Tensor,
    right_in_idx: Tensor | int | None,
    left_in_idx: Tensor | int | None,
    out_idx: Tensor | int | None,
    right_out_idx: Tensor | int | None,
    left_out_idx: Tensor | int | None,
    gain: Tensor | None,
    normalised: bool,
    half_rate: bool,
    zi: Tensor | None,
    unroll_factor: int | None,
) -> Tensor | tuple[Tensor, Tensor]:
    """Check the arguments of :func:`waveguide`, or with ``time_varying`` those of
    :func:`philtorch.lpv.waveguide`, and run it with that module's ``state_space``.

    With ``half_rate``, the filter is one model of :func:`_half_model`. The chain at the
    native rate is two independent halves: at step n, junction j with its inputs and
    outputs belongs to half (j + n) % 2. Each half is such a model, of two steps of the
    chain to one, and the last step of an odd number of steps is run by the matrices of
    :func:`_native_model`.
    """
    _check_shared(k=k, x=x, gain=gain, zi=zi)
    if x.dim() not in (2, 3):
        raise ValueError(f"x must be 2D or 3D, got {tuple(x.shape)}.")
    if zi is not None and zi.dim() not in (1, 2):
        raise ValueError(f"zi must be 1D or 2D, got {tuple(zi.shape)}.")
    N = x.size(-2)
    coef_dim = 1 + time_varying  # the dimensions of an unbatched k or gain
    for name, t in (("k", k), ("gain", gain)):
        if t is None:
            continue
        if t.dim() not in (coef_dim, coef_dim + 1):
            dims = f"{coef_dim}D or {coef_dim + 1}D"
            raise ValueError(f"{name} must be {dims}, got {tuple(t.shape)}.")
        if not time_varying:
            continue
        if name == "gain" and half_rate:
            if t.size(-2) != 2 * N:
                raise ValueError(
                    "gain must have two steps per step of x with half_rate=True, "
                    f"{2 * N}, got {t.size(-2)}"
                )
        elif t.size(-2) != N:
            raise ValueError(
                f"{name} and x must have the same number of steps, got {name}: {t.size(-2)}, x: {N}"
            )
    batch = x.size(0) if x.dim() == 3 else 1
    for name, t, dim in (("k", k, coef_dim), ("gain", gain, coef_dim), ("zi", zi, 1)):
        if t is not None and t.dim() == dim + 1 and t.size(0) != batch:
            raise ValueError(
                f"Batch size of {name} must match batch size of x, "
                f"got {name}: {t.size(0)}, x: {batch}"
            )
    S = k.size(-1) - 1
    if S < 1:
        raise ValueError("k must have at least 2 junctions.")
    if gain is not None and gain.size(-1) != S:
        raise ValueError(f"gain must have {S} sections, got {gain.size(-1)}.")
    n_in = sum(
        idx.numel() if isinstance(idx, Tensor) else int(idx is not None)
        for idx in (right_in_idx, left_in_idx)
    )
    if x.size(-1) != n_in:
        raise ValueError(f"x must have one column per input index, {n_in}, got {x.size(-1)}.")
    M = S if half_rate else 2 * S
    if zi is not None and zi.size(-1) != M:
        raise ValueError(f"zi must have {M} states, got {zi.size(-1)}.")
    indices = _waveguide_indices(k, right_in_idx, left_in_idx, out_idx, right_out_idx, left_out_idx)

    unbatched_result = x.dim() == 2 and all(
        t is None or t.dim() == dim for t, dim in ((k, coef_dim), (gain, coef_dim), (zi, 1))
    )
    if x.dim() == 2:
        x = x.unsqueeze(0)

    # A half model has one step per two of the chain, its first and second.
    steps = N if half_rate else N // 2
    first_steps, second_steps = slice(0, 2 * steps, 2), slice(1, 2 * steps, 2)
    if time_varying and gain is not None:
        gain1, gain2 = gain[..., first_steps, :], gain[..., second_steps, :]
    else:
        gain1 = gain2 = k.new_ones(S) if gain is None else gain

    def run(model, x, zi):
        A, B, C, D = model
        if not time_varying:
            # state_space reads a shared C with as many outputs as signals as one output
            # per signal, so give it a batch dimension.
            C = C.expand(x.size(0), *C.shape[-2:])
        return state_space(A, x, B, C, D, zi=zi, unroll_factor=unroll_factor)

    if half_rate:
        if batch == 0 and k.dim() == coef_dim:
            # no signals: a model of none, rather than a shared one, which lpv builds per step
            k = k.expand(0, *k.shape)
        first = k.new_zeros((), dtype=torch.long)
        out = run(_half_model(k, gain1, gain2, first, indices, normalised), x, zi)
        return _squeeze_first_result(out, unbatched_result)

    # The halves run as one batch of 2 * batch signals, except that shared coefficients
    # take one call per half, as a batch would copy A for every signal.
    per_half = batch > 1 and k.dim() == coef_dim and (gain is None or gain.dim() == coef_dim)
    junctions = torch.arange(S + 1, device=k.device)
    k_half = k.expand(1 if per_half else batch, *k.shape[-coef_dim:])
    if time_varying:
        k_half = torch.stack(_swap_odd(k_half[:, first_steps], k_half[:, second_steps], junctions))
    first = torch.arange(2, device=k.device).view(2, *[1] * coef_dim)
    model = _half_model(k_half, gain1, gain2, first, indices, normalised)

    x_half = torch.stack(_swap_odd(x[:, first_steps], x[:, second_steps], torch.cat(indices[:2])))
    # The state is (f_1^+, ..., f_S^+, f_1^-, ..., f_S^-), of which entry j of half h is
    # f_{j+1}^- if j % 2 == h and f_{j+1}^+ otherwise. perm, its own inverse, lists the
    # entries of half 0 and then those of half 1.
    j = junctions[:S]
    perm = torch.cat(_swap_odd(S + j, j, j))
    zi_full = x.new_zeros(batch, M) if zi is None else zi.expand(batch, M)
    zi_half = zi_full[:, perm].unflatten(1, (2, S)).movedim(1, 0)

    if per_half:
        runs = [run([t[h, 0] for t in model], x_half[h], zi_half[h]) for h in range(2)]
        y, zf = (torch.stack(t) for t in zip(*runs))
    else:
        y, zf = run([t.flatten(0, 1) for t in model], x_half.flatten(0, 1), zi_half.flatten(0, 1))
        y, zf = y.unflatten(0, (2, batch)), zf.unflatten(0, (2, batch))
    y = torch.stack(_swap_odd(y[0], y[1], torch.cat(indices[2:])), 2).flatten(1, 2)
    zf = zf.movedim(0, 1).flatten(1)[:, perm]

    if N % 2:
        if gain is None:
            gain = gain1
        elif time_varying:
            gain = gain[..., -1, :]
        k = k[..., -1, :] if time_varying else k
        A, B, C, _ = _native_model(k, gain, indices, normalised)
        h = zf.unsqueeze(-1)
        y = torch.cat([y, (C @ h).mT], 1)
        zf = (A @ h + B @ x[:, -1:].mT).squeeze(-1)
    return _squeeze_first_result(y if zi is None else (y, zf), unbatched_result)


def waveguide(
    k: Tensor,
    x: Tensor,
    right_in_idx: Tensor | int | None = 0,
    left_in_idx: Tensor | int | None = None,
    out_idx: Tensor | int | None = -1,
    right_out_idx: Tensor | int | None = None,
    left_out_idx: Tensor | int | None = None,
    gain: Tensor | None = None,
    normalised: bool = False,
    half_rate: bool = False,
    zi: Tensor | None = None,
    unroll_factor: int | None = None,
) -> Tensor | tuple[Tensor, Tensor]:
    r"""Filter signals with a digital waveguide.

    The waveguide is a chain of :math:`S` sections, joined at the junctions
    :math:`j = 0, \dots, S`. Section :math:`j`, from 1 to :math:`S`, lies
    between junctions :math:`j - 1` and :math:`j`, so junctions 0 and :math:`S`
    are the chain's ends. At step :math:`n`, a right-going wave
    :math:`f_j^+[n]` enters section :math:`j` at junction :math:`j - 1` and a
    left-going wave :math:`f_j^-[n]` enters it at junction :math:`j`, both
    scaled by the section's gain :math:`g_j`. Each arrives at the other end of
    the section one step later:

    .. image:: /figures/waveguide.svg
        :alt: The waveguide: the junctions 0, 1, S - 1 and S, each a box of
            its reflection coefficient k_j, joined by the sections 1 to S.
            Section j carries the right-going wave f_j^+[n] on the upper path
            and the left-going wave f_j^-[n] on the lower path, each marked
            after the gain g_j and before the delay z^-1.

    Junction :math:`j`, with the reflection coefficient :math:`k_j` that a
    right-going wave sees there, is that of `Kelly-Lochbaum Scattering
    Junctions`_ (Smith, 2010):

    .. image:: /figures/waveguide_junction.svg
        :align: center
        :alt: An inner junction j: f_j^+[n-1] passes through the gain 1 + k_j
            and f_{j+1}^-[n-1] through -k_j into a sum, scaled by g_{j+1} to
            f_{j+1}^+[n]; f_j^+[n-1] passes through k_j and f_{j+1}^-[n-1]
            through 1 - k_j into a sum, scaled by g_j to f_j^-[n].

    .. math::
        f_{j+1}^+[n] &= g_{j+1} \bigl((1 + k_j) f_j^+[n-1]
            - k_j f_{j+1}^-[n-1]\bigr), \\
        f_j^-[n] &= g_j \bigl(k_j f_j^+[n-1]
            + (1 - k_j) f_{j+1}^-[n-1]\bigr),

    the first for :math:`j = 0, \dots, S - 1` and the second for
    :math:`j = 1, \dots, S`. Nothing arrives from beyond the ends,
    :math:`f_0^+ = f_{S+1}^- = 0`, so the ends only reflect:

    .. math::
        f_1^+[n] = -g_1 k_0 f_1^-[n-1], \qquad
        f_S^-[n] = g_S k_S f_S^+[n-1].

    Smith's junction :math:`j` lies between his sections :math:`j - 1` and
    :math:`j`, so section :math:`j` here is his section :math:`j - 1`. He also
    names the left-going wave after its delay: his :math:`f_{j-1}^-` at step
    :math:`n + 1` is :math:`f_j^-[n]` here.

    The waves are pressure waves or volume-velocity waves, whichever
    :math:`k_j` describe, the volume velocity being positive towards larger
    :math:`j`; the wave variable, the sum of the right- and left-going waves
    at a point, is the pressure or the volume velocity. In pressure waves,
    :math:`k_0 = -1` and :math:`k_S = 1` close the ends and :math:`k_0 = 1`
    and :math:`k_S = -1` open them; in volume-velocity waves, every
    :math:`k_j` has the opposite sign.

    With ``normalised=True``, the junctions are those of `Normalized
    Scattering Junctions`_ (Smith, 2010), with
    :math:`c_j = \sqrt{1 - k_j^2}` at the inner junctions, which is NaN for
    :math:`|k_j| > 1`:

    .. image:: /figures/waveguide_junction_normalised.svg
        :align: center
        :alt: A normalised inner junction j: as the junction above, with the
            gain c_j in place of 1 + k_j and 1 - k_j.

    .. math::
        f_{j+1}^+[n] &= g_{j+1} \bigl(c_j f_j^+[n-1]
            - k_j f_{j+1}^-[n-1]\bigr), \\
        f_j^-[n] &= g_j \bigl(k_j f_j^+[n-1] + c_j f_{j+1}^-[n-1]\bigr).

    The waves, and so :attr:`x` and the outputs, are then normalised: a pressure
    divided, or a volume velocity multiplied, by the square root of an
    impedance. The caller scales the inputs and undoes the scaling on the
    outputs, with the impedance of the section a wave travels in, or, for the
    wave variable at junction :math:`j`, of the section to its left, section
    :math:`j`, and of section 1 at junction 0. At an inner junction with
    :math:`|k_j| = 1`, the gradient with respect to :math:`k_j` can be infinite
    or NaN: pass such a fixed :math:`k_j` as a constant.

    An input at junction :math:`j` is added inside the brackets, before the
    gain: to :math:`f_{j+1}^+[n]` for :attr:`right_in_idx` and to
    :math:`f_j^-[n]` for :attr:`left_in_idx`. A junction listed twice adds
    up its inputs. A source inside the chain feeds both waves of its junction:
    list its junction in both indices, with the source's signal weighted for
    each wave.

    The outputs at step :math:`n` come in the order :attr:`out_idx`,
    :attr:`right_out_idx`, :attr:`left_out_idx`, one column per index:

    - :attr:`out_idx`: the wave variable at junction :math:`j`, from the waves
      that arrive there, before its own inputs are added:
      :math:`(1 + k_j) f_j^+[n-1] + (1 - k_j) f_{j+1}^-[n-1]`, or
      :math:`(1 + k_j) f_j^+[n-1] + c_j f_{j+1}^-[n-1]` with
      ``normalised=True``; at the ends, in both forms,
      :math:`(1 - k_0) f_1^-[n-1]` at junction 0 and
      :math:`(1 + k_S) f_S^+[n-1]` at junction :math:`S`;
    - :attr:`right_out_idx`: the arriving wave :math:`f_j^+[n-1]`;
    - :attr:`left_out_idx`: the arriving wave :math:`f_{j+1}^-[n-1]`.

    Each index argument is an integer or a 1-D integer tensor of junctions,
    and a negative index counts back from junction :math:`S`, as in Python:
    ``-1`` is junction :math:`S`. The defaults apply one by one: pass ``None``
    to drop a default index, such as ``out_idx=None`` to output only the
    junctions of :attr:`right_out_idx`.

    With :math:`k_S = 1` and every :math:`g_j = 1`, the transfer function from
    an input in :attr:`right_in_idx` at junction 0 to the output of
    :attr:`right_out_idx` at junction :math:`S` is

    .. math::
        H(z) = \frac{z^{-S} \prod_{j=1}^{S-1} (1 + k_j)}{A_S(z^2)},

    where :math:`c_j` replaces :math:`1 + k_j` if ``normalised=True``, and
    :math:`A_S(z)` is the polynomial that :func:`~philtorch.lti.rc2poly` gives
    for the coefficients :math:`k_{S-1}, \dots, k_0`, in this order. The wave
    variable at junction :math:`S` is twice that output. With any coefficients,
    the magnitude response from one input to one output is symmetric about a
    quarter of the sampling rate, as the paths between two junctions take
    either all an even or all an odd number of steps.

    With ``half_rate=True``, as in `Half-Rate Ladder Waveguide Filters`_
    (Smith, 2010), a step of :attr:`x`, one audio sample, covers two steps of
    the chain, so a section is half an audio sample long rather than one, and
    the response has no such symmetry. Nothing is resampled: :attr:`x` and the
    outputs still have :math:`N` steps, and step :math:`n` at junction
    :math:`j` is step :math:`2n + (j \bmod 2)` of the chain. With
    :math:`z^{-1}` still one step of the chain, one audio sample is
    :math:`z^{-2}`, so the poles of :math:`H(z)`, as values of :math:`z^2`, are
    those of the lattice of :func:`latcfilt` with :math:`S` stages, numbered
    from the other end: junction :math:`j < S` is stage :math:`S - j`. The
    delay in :math:`H(z)` is then :math:`\lfloor S/2 \rfloor` audio samples, as
    an odd junction :math:`S` is read one step of the chain after junction 0.

    Args:
        k (Tensor): reflection coefficients :math:`k_0, \dots, k_S`, of shape
            :math:`(\text{batch}, S + 1)`, with :math:`\text{batch}` the number
            of signals, or :math:`(S + 1)` to share them across the signals,
            with :math:`S \ge 1`.
        x (Tensor): input signals of :math:`N` steps, of shape
            :math:`(\text{batch}, N, F)` or :math:`(N, F)`. The first
            columns are the inputs of :attr:`right_in_idx`, in order, and the
            rest those of :attr:`left_in_idx`, so :math:`F` is the total
            number of input indices. With both input indices ``None``,
            :math:`F = 0`: :attr:`x` only sets :math:`N`, and the filter runs
            from :attr:`zi` alone. An unbatched :attr:`x` counts as a batch
            of one.
        right_in_idx (Tensor or int, optional): the junctions :math:`0` to
            :math:`S - 1` where an input is added to the right-going wave.
            Default: ``0``, an input at junction 0.
        left_in_idx (Tensor or int, optional): the junctions :math:`1` to
            :math:`S` where an input is added to the left-going wave.
            Default: ``None``, no input.
        out_idx (Tensor or int, optional): the junctions :math:`0` to
            :math:`S` whose wave variable is output; with ``None``, every
            junction when :attr:`right_out_idx` and :attr:`left_out_idx` are
            also ``None``, and none otherwise. Default: ``-1``, junction
            :math:`S`.
        right_out_idx (Tensor or int, optional): the junctions :math:`1` to
            :math:`S` whose arriving right-going wave is output. Default:
            ``None``, no output.
        left_out_idx (Tensor or int, optional): the junctions :math:`0` to
            :math:`S - 1` whose arriving left-going wave is output. Default:
            ``None``, no output.
        gain (Tensor, optional): the gains :math:`g_1, \dots, g_S` of the
            sections, of shape :math:`(\text{batch}, S)`, or :math:`(S)` to
            share them. Default: ``None``, all 1.
        normalised (bool, optional): use normalised junctions.
            Default: ``False``.
        half_rate (bool, optional): run two steps of the chain per step of
            :attr:`x`. Default: ``False``.
        zi (Tensor, optional): the initial state: the :math:`M = 2S` waves
            :math:`f_1^+[-1], \dots, f_S^+[-1]`,
            :math:`f_1^-[-1], \dots, f_S^-[-1]`, of shape
            :math:`(\text{batch}, M)` or :math:`(M)`. With
            ``half_rate=True``, the :math:`M = S` of them that arrive at the
            even junctions: for :math:`j = 1, \dots, S`,
            :math:`f_j^-[-1]` if :math:`j` is odd and :math:`f_j^+[-1]` if it
            is even. Default: ``None``, all zero.
        unroll_factor (int, optional): as in :func:`state_space_recursion`.
            Default: ``None``.

    Returns:
        without :attr:`zi`, the outputs :math:`\mathbf{y}`, of shape
        :math:`(\text{batch}, N, P)`, with :math:`P` the total number of output
        indices, 1 by default, or :math:`S + 1` when every output index is
        ``None``. With :attr:`zi`, the tuple of :math:`\mathbf{y}` and the final
        state, laid out as :attr:`zi`, of shape :math:`(\text{batch}, M)`. Both
        have the dtype of :attr:`x`, and the shapes :math:`(N, P)` and
        :math:`(M)` when the given :attr:`k`,
        :attr:`x`, :attr:`gain` and :attr:`zi` are all unbatched; a shared
        :attr:`zi` with batched signals still gives one final state per signal.
        :math:`\mathbf{y}` is empty when :math:`P = 0`.

    Raises:
        ValueError: if :attr:`k`, :attr:`x`, :attr:`gain` or :attr:`zi` is not
            ``torch.float16``, ``torch.bfloat16``, ``torch.float32`` or
            ``torch.float64``, they don't share a dtype and a device, or one has
            the wrong number of dimensions; a batched argument has a batch size
            other than that of :attr:`x` (one for an unbatched :attr:`x`);
            :attr:`k` has fewer than 2 junctions; an index is neither an
            integer nor a 1-D integer tensor on the device of :attr:`k`, or is
            out of range; the number of columns of :attr:`x` differs from the
            number of input indices; :attr:`gain` has other than :math:`S`
            entries per signal, or :attr:`zi` other than :math:`M`; or
            :attr:`unroll_factor` is below 1.
        TypeError: if :attr:`unroll_factor` is not an integer.
        NotImplementedError: with ``unroll_factor=None``, if no native kernel
            takes the input, such as :math:`S > 128` on CUDA and MPS.

    See Also:
        - :func:`~philtorch.lti.wg2ss`
        - :func:`latcfilt`: a lattice-ladder filter, which can have the poles of
          a half-rate waveguide.

    Example::

        >>> from philtorch.lti import waveguide
        >>> # A pressure tube of 2 sections with a matched left end, k_0 = 0,
        >>> # and a closed right end, k_2 = 1. An impulse enters the right-going
        >>> # wave at junction 0, and the pressure at junction 2 is output: 2
        >>> # steps later, twice the arriving wave, as at a closed end.
        >>> k = torch.tensor([0.0, 0.0, 1.0])
        >>> x = torch.tensor([[1.0], [0.0], [0.0], [0.0]])
        >>> waveguide(k, x, right_in_idx=0, out_idx=-1)
        tensor([[0.],
                [0.],
                [2.],
                [0.]])
        >>> # at half rate, the 2 sections take one step of x
        >>> waveguide(k, x, right_in_idx=0, out_idx=-1, half_rate=True)
        tensor([[0.],
                [2.],
                [0.],
                [0.]])

    .. _Kelly-Lochbaum Scattering Junctions:
        https://ccrma.stanford.edu/~jos/pasp/
        Kelly_Lochbaum_Scattering_Junctions.html
    .. _Normalized Scattering Junctions:
        https://ccrma.stanford.edu/~jos/pasp/
        Normalized_Scattering_Junctions.html
    .. _Half-Rate Ladder Waveguide Filters:
        https://ccrma.stanford.edu/~jos/pasp/
        Half_Rate_Ladder_Waveguide_Filters.html
    """
    return _run_waveguide(
        state_space,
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
        half_rate,
        zi,
        unroll_factor,
    )


def sosfilt(
    sos: Tensor,
    x: Tensor,
    zi: Tensor | None = None,
    batch_index: Tensor | None = None,
    *,
    unroll_factor: int | None = None,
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
        zi (Tensor, optional): the initial state of each section: of shape
            :math:`(B, K, 2)` for a 2-D :attr:`x` and :math:`(K, 2)` for a 1-D
            one, or :math:`(S, 2)` with :attr:`batch_index`. Each section's
            state is that of SciPy's ``zi``, of the transposed direct form II.
            Without :attr:`batch_index` and with a 2-D :attr:`x`, expand
            :func:`sosfilt_zi`'s :math:`(K, 2)` states to :math:`(B, K, 2)`.
            Default: ``None``, all zero.
        batch_index (Tensor, optional): the signal each section filters, of
            shape :math:`(S)`, from 0 to :math:`B - 1`, where :math:`B = 1` for
            a 1-D :attr:`x`. Sections of the same signal need not be
            consecutive rows; they run in the order they are listed. Default:
            ``None``, one cascade of all the sections for every signal.
        unroll_factor (int, optional): as in :func:`state_space_recursion`.
            Default: ``None``.

    Returns:
        the filtered signals, of the shape of :attr:`x`, and with :attr:`zi`,
        the final states, of the shape of :attr:`zi`. Pass the final states as
        the next chunk's :attr:`zi` to filter a signal in chunks.

    Raises:
        ValueError: if :attr:`sos` is not 2-D, its last dimension is not 5, or
            it has no section, :attr:`x` is not 1-D or 2-D, :attr:`zi` is not of
            the shape given for it above, :attr:`batch_index` is not of shape
            :math:`(S)`, not ``torch.int32`` or ``torch.int64``, not on
            :attr:`sos`'s device, or not from 0 to :math:`B - 1`, :attr:`sos`,
            :attr:`x` and :attr:`zi` don't share a dtype and a device, or
            :attr:`unroll_factor` is below 1.
        TypeError: if :attr:`unroll_factor` is not an integer.
        NotImplementedError: with ``unroll_factor=None``, if no native kernel
            takes the dtype and device of :attr:`x`.

    See Also:
        - :func:`lfilter`: the same for a transfer function.
        - :func:`sosfilt_zi`: the initial states for a steady step response.
        - :func:`sosfiltfilt`: filter forward and backward for zero phase.
        - :func:`~philtorch.lti.zpk2sos`: find the sections of a filter from its
          zeros, poles and gain.

    Note:
        Unlike :func:`scipy.signal.sosfilt`, :attr:`zi` has the batch dimension
        first, :math:`(B, K, 2)`, where SciPy's is :math:`(K, B, 2)`.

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
        raise ValueError(f"x must be 1D or 2D, got {tuple(x.shape)}.")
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
            at(A).mT,
            y,
            B=at(C),
            D=at(D),
            zi=at(z) if zi is not None else None,
            out_idx=0,
            unroll_factor=unroll_factor,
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
            shape :math:`(S)`, as in :func:`sosfilt`. Default: ``None``, one
            cascade of all the sections.

    Returns:
        the initial states, of :attr:`sos`'s dtype and of shape :math:`(K, 2)`,
        or :math:`(S, 2)` with :attr:`batch_index`, as :func:`sosfilt` takes
        them for a 1-D signal or with :attr:`batch_index`. For :math:`B`
        signals in a 2-D tensor and without :attr:`batch_index`, expand them to
        :math:`(B, K, 2)`.

    Raises:
        ValueError: if :attr:`sos` is not 2-D, its last dimension is not 5, or
            it has no section, :attr:`batch_index` is not of shape :math:`(S)`,
            not ``torch.int32`` or ``torch.int64``, not on :attr:`sos`'s device,
            or negative, or :attr:`sos` is not floating point or complex.

    See Also:
        - :func:`sosfilt`
        - :func:`lfilter_zi`: the same for a transfer function.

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
    _check_inexact(sos=sos)
    if batch_index is None:
        padded = sos
    else:
        padded, _, place = _sections_by_row(sos, batch_index)
    b, a = padded[..., :3], padded[..., 3:]
    gain = b.sum(-1) / (1 + a.sum(-1))
    # the gains of the sections before each one, the first having none
    before = torch.cumprod(F.pad(gain, (1, 0), value=1.0)[..., :-1], dim=-1)
    # lfilter_zi takes one batch dimension: the leading ones are flattened
    zi = lfilter_zi(a.reshape(-1, 2), b.reshape(-1, 3)).reshape(a.shape) * before.unsqueeze(-1)
    return zi if batch_index is None else zi.reshape(-1, 2)[place]


def pfefilt(
    r: Tensor,
    p: Tensor,
    g: Tensor,
    x: Tensor,
    zi: Tensor | None = None,
    batch_index: Tensor | None = None,
    multiplicity: Tensor | None = None,
    *,
    unroll_factor: int | None = None,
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
    :math:`r_{ij} s_{ij}[n]`, where :math:`s_{ij}[n]` is the output of the
    first-order section

    .. math::
        s_{ij}[n + 1] = p_i s_{ij}[n] + u_{ij}[n],

    whose input :math:`u_{ij}[n]` is :math:`x[n]` for :math:`j = 1` and
    :math:`s_{i,j-1}[n]` for :math:`j > 1`: the powers of a repeated pole are
    a chain of sections, each delaying its input by one sample.
    The section's initial state :math:`s_{ij}[0]` is the entry of :attr:`zi`
    for the term, or 0 without :attr:`zi`.

    A real :attr:`g` makes a real filter, which takes a real :attr:`x`. Each
    of its non-real poles stands for itself and its conjugate, whose terms
    have the conjugates of :math:`r_{ij}`, :math:`p_i` and
    :math:`s_{ij}[0]`, so that each pair of terms sums to a real one:
    list one pole of each conjugate pair, as :func:`sos2pfe` does, while
    :func:`residuez` lists both. Its real poles need real residues and
    initial states. For a complex :attr:`x`, filter its real and imaginary
    parts. A complex :attr:`g` makes a complex filter, which lists every pole.

    Args:
        r (Tensor): the residues :math:`r_{ij}`, real or complex, of shape
            :math:`(M)`: each pole's :math:`m_i` residues in a row, by
            ascending :math:`j`, the poles in the order of :attr:`p`.
        p (Tensor): the poles, real or complex, of shape :math:`(U)`.
        g (Tensor): the direct gain, of shape :math:`(B)`, or :math:`()` to
            share it across the signals.
        x (Tensor): input signals, of shape :math:`(B, N)` or :math:`(N)`.
        zi (Tensor, optional): the initial states :math:`s_{ij}[0]`, real or
            complex, listed as :attr:`r` is, of shape :math:`(B, M)` for a 2-D
            :attr:`x` without :attr:`batch_index`, and :math:`(M)` otherwise.
            Default: ``None``, all zero.
        batch_index (Tensor, optional): the row of :attr:`x` each pole
            filters and adds to, of shape :math:`(U)`, from 0 to
            :math:`B - 1`, where :math:`B = 1` for a 1-D :attr:`x`. Poles may
            come in any order. Default: ``None``, one filter of all the poles
            for every row.
        multiplicity (Tensor, optional): the multiplicities :math:`m_i`, of
            shape :math:`(U)`. Default: ``None``, every pole of multiplicity
            1, so that :math:`M = U`.
        unroll_factor (int, optional): as in :func:`state_space_recursion`.
            Default: ``None``.

    Returns:
        the filtered signals, of the shape of :attr:`x`, real when :attr:`g`
        is, and with :attr:`zi`, the final states :math:`s_{ij}[N]`, complex,
        of the shape of :attr:`zi`. Pass them as the next chunk's :attr:`zi` to
        filter a signal in chunks.

    Raises:
        ValueError: if :attr:`x` is not 1-D or 2-D, :attr:`g` is not 0-D or 1-D,
            :attr:`p` is not 1-D, :attr:`batch_index` or :attr:`multiplicity` is
            not of shape :math:`(U)`, :attr:`r` is not of shape :math:`(M)`,
            :attr:`zi` or a batched :attr:`g` has the wrong shape,
            :attr:`batch_index` or :attr:`multiplicity` isn't ``torch.int32`` or
            ``torch.int64`` on :attr:`x`'s device, :attr:`batch_index` is out of
            range, :attr:`multiplicity` is below 1, :attr:`r`, :attr:`p`,
            :attr:`g`, :attr:`zi` and :attr:`x` differ in precision or device,
            are neither floating-point nor complex, or are ``torch.bfloat16``,
            which has no complex dtype, :attr:`g` is real and :attr:`x` complex,
            a real pole has a complex residue or initial state, or
            :attr:`unroll_factor` is below 1.
        TypeError: if :attr:`unroll_factor` is not an integer.

    See Also:
        - :func:`~philtorch.lti.sos2pfe`: expand second-order sections into this
          form.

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
        raise ValueError(f"x must be 1D or 2D, got {tuple(x.shape)}.")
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
    # checked here, as no samples or no poles run no recursion
    unroll_factor = _ssm.check_unroll_factor(unroll_factor)
    M = U if multiplicity is None else int(multiplicity.sum())
    if r.shape != (M,):
        raise ValueError(f"r must be 1D of length {M}, one per term, got shape {tuple(r.shape)}.")
    if g.dim() == 1 and (x.dim() == 1 or g.size(0) != x.size(0)):
        raise ValueError(
            f"A 1D g needs a 2D x of its batch size, got g: {tuple(g.shape)}, x: {tuple(x.shape)}"
        )
    batched = x.dim() == 2
    x = x if batched else x.unsqueeze(0)
    B = x.size(0)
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
    if real:
        cdtype = x.dtype.to_complex()
        poles = p if multiplicity is None else p.repeat_interleave(multiplicity, output_size=M)
        bad = r.to(cdtype).imag != 0
        if zi is not None:
            bad = bad | (zi.to(cdtype).imag != 0)
        if ((poles.to(cdtype).imag == 0) & bad).any():
            raise ValueError(
                "A real g makes a real filter, whose real poles need real residues "
                "and initial states."
            )
    out = _pfefilt(r, p, g, x, zi, batch_index, multiplicity, unroll_factor)
    if zi is None:
        return out if batched else out.squeeze(0)
    y, zf = out
    return (y if batched else y.squeeze(0)), zf.reshape(zshape)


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

    if a.size(-1) == 0 and form in ("df2", "tdf2", "df1", "tdf1"):
        # A pure gain has no state: the output is b0 * x, and the final state
        # is empty. The state-space functions of the general path would have
        # checked the keyword arguments and unroll_factor.
        _check_kwargs(kwargs, _SSM_KWARGS)
        _ssm.check_unroll_factor(kwargs.get("unroll_factor"))
        y = b[..., :1] * x
        return y if zi is None else (y, zi.expand(y.size(0), 0))

    A = companion(a)

    match form:
        case "df2" | "tdf2":
            filt = _ssm.form2_state_space(
                state_space, form, A, b, a, zi, time_varying=False, **kwargs
            )
        case "df1":
            zi = x.new_zeros((x.size(0), A.size(-1)))
            filt = chain_functions(
                partial(fir, b),
                partial(state_space_recursion, A, zi, out_idx=0, **kwargs),
            )
        case "tdf1":
            zi = x.new_zeros((x.size(0), A.size(-1)))
            filt = chain_functions(
                partial(state_space_recursion, A.mT, zi, out_idx=0, **kwargs),
                partial(fir, b, transpose=True),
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

    if a.size(-1) == 0:
        # With no poles, the filter is the FIR filter b. The general path
        # would have checked the keyword arguments and unroll_factor.
        _check_kwargs(kwargs, _DIAG_SSM_KWARGS)
        _ssm.check_unroll_factor(kwargs.get("unroll_factor"))
        if b.size(-1) == 0:
            # fir needs a tap: no coefficient means a zero filter, as with
            # backend="ssm", which pads b to len(a) + 1.
            b = F.pad(b, (0, 1))
        return fir(b, x, zi)

    if too_long:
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
        case _:  # "tdf2", the only other form checked above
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
            :math:`(M_b + 1)`. An unbatched :attr:`b` or :attr:`a` is shared by
            every signal.
        a (Tensor): denominator coefficients without the leading 1, of shape
            :math:`(B, M_a)` or :math:`(M_a)`.
        x (Tensor): input signals, of shape :math:`(B, N)` or :math:`(N)`.
        padmode (str or None, optional): how to extend the signal, as a mode of
            :func:`torch.nn.functional.pad`: ``'reflect'`` is SciPy's
            ``padtype='even'``, ``'replicate'`` is SciPy's ``'constant'``, and
            ``'constant'`` pads zeros. ``None`` disables the extension.
            Default: ``'replicate'``.
        padlen (int, optional): the number of samples to add at each
            end, less than :math:`N`. Default: ``None``, which uses
            :math:`3 \max(M_a + 1, M_b + 1)`, as SciPy does.
        method (str, optional): only ``'pad'`` is implemented; ``'gust'``
            raises ``NotImplementedError``. Default: ``'pad'``.
        irlen (int, optional): unused, for compatibility with SciPy.
            Default: ``None``.
        form (str, optional): ``'df2'`` or ``'tdf2'``; see :func:`lfilter`.
            Default: ``'tdf2'``.
        **kwargs: passed to :func:`lfilter`, e.g. ``backend`` or
            ``unroll_factor``.

    Returns:
        the filtered signals, of the shape of :attr:`x`.

    Raises:
        ValueError: if :attr:`method` is not ``'pad'`` or ``'gust'``, :attr:`x`,
            :attr:`b` or :attr:`a` is not 1-D or 2-D, :attr:`x` is not longer
            than the padding, :attr:`padmode` is not ``None``, ``'constant'``,
            ``'reflect'``, ``'replicate'`` or ``'circular'``, :attr:`padlen` is
            not an integer or is negative, :attr:`form` is not ``'df2'`` or
            ``'tdf2'``, a batched argument has a batch size other than that of
            :attr:`x` (one for an unbatched :attr:`x`), :attr:`b`, :attr:`a` and
            :attr:`x` don't share a dtype and a device, :attr:`x` is not
            floating point or complex, ``backend`` is unknown, ``backend`` is
            ``'diag_ssm'`` and :math:`M_b > M_a` (that backend takes no initial
            state then, and every pass starts from one), or ``unroll_factor`` is
            below 1.
        TypeError: if ``unroll_factor`` is not an integer.
        NotImplementedError: if :attr:`method` is ``'gust'``, or, with
            ``unroll_factor=None``, if no native kernel takes the input, such
            as :math:`\max(M_a, M_b) > 128` (64 complex) on CUDA and MPS with
            ``backend='ssm'``.

    See Also:
        - :func:`lfilter`
        - :func:`sosfiltfilt`: the same with second-order sections, more precise
          for high-order filters.

    Note:
        SciPy's default ``padtype='odd'`` has no equivalent here.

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
    _check_batching(False, b=b, a=a, x=x)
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
        ValueError: if padmode is not one of those, padlen is not an integer
            or is negative, or x is not longer than padlen.
    """
    if padmode not in (None, "constant", "reflect", "replicate", "circular"):
        raise ValueError(
            "padmode must be None, 'constant', 'reflect', 'replicate' or 'circular', "
            f"got {padmode!r}."
        )
    padlen = _as_int(padlen, f"padlen must be an integer or None, got {padlen!r}.")
    if padlen < 0:
        raise ValueError(f"padlen must not be negative, got {padlen}.")
    padlen = 0 if padmode is None else padlen
    if x.size(-1) <= padlen:
        raise ValueError(
            f"Input signal length {x.size(-1)} must be greater than pad length {padlen}."
        )
    if padlen > 0:
        # a channel dimension: "reflect" and "replicate" take no signals only with one
        x = F.pad(x.unsqueeze(-2), (padlen, padlen), mode=padmode).squeeze(-2)
    y = run(x).flip(-1)
    y = run(y).flip(-1)
    return y[..., padlen:-padlen] if padlen > 0 else y


def sosfiltfilt(
    sos: Tensor,
    x: Tensor,
    padmode: str | None = "replicate",
    padlen: int | None = None,
    batch_index: Tensor | None = None,
    *,
    unroll_factor: int | None = None,
) -> Tensor:
    r"""Apply second-order sections forward and backward for zero phase.

    This filters :attr:`x` with :func:`sosfilt`, then filters the time-reversed
    result again, so the output has zero phase and the squared magnitude
    response of the cascade. The signal is extended at both ends to reduce
    transients, and each pass starts from the steady state given by
    :func:`sosfilt_zi`, scaled by the first sample the pass filters. For
    high-order filters, the sections keep the precision that :func:`filtfilt`
    loses on the product of their transfer functions.

    Args:
        sos (Tensor): the sections, of shape :math:`(K, 5)` for one cascade,
            :math:`K \ge 1`, or :math:`(S, 5)` with :attr:`batch_index`,
            :math:`S \ge 1`, as in :func:`sosfilt`.
        x (Tensor): input signals, of shape :math:`(B, N)` or :math:`(N)`.
        padmode (str or None, optional): how to extend the signal, as in
            :func:`filtfilt`; ``None`` disables the extension, as a
            :attr:`padlen` of 0 does. Default: ``'replicate'``.
        padlen (int, optional): the number of samples to add at each
            end, less than :math:`N`. Default: ``None``, which uses
            :math:`3 (2K + 1)`, :math:`K` being the number of sections in the
            cascade or, with :attr:`batch_index`, the most sections any signal
            has.
        batch_index (Tensor, optional): the signal each section filters, as in
            :func:`sosfilt`. Default: ``None``, one cascade of all the sections
            for every signal.
        unroll_factor (int, optional): as in :func:`state_space_recursion`.
            Default: ``None``.

    Returns:
        the filtered signals, of the shape of :attr:`x`.

    Raises:
        ValueError: if :attr:`sos` is not 2-D, its last dimension is not 5, or
            it has no section, :attr:`x` is not 1-D or 2-D or not longer than
            the padding, :attr:`batch_index` is not of shape :math:`(S)`, not
            ``torch.int32`` or ``torch.int64``, not on :attr:`sos`'s device, or
            not from 0 to :math:`B - 1`, :attr:`padmode` is not ``None``,
            ``'constant'``, ``'reflect'``, ``'replicate'`` or ``'circular'``,
            :attr:`padlen` is not an integer or is negative, :attr:`sos` and
            :attr:`x` don't share a dtype and a device, :attr:`x` is not
            floating point or complex, or :attr:`unroll_factor` is below 1.
        TypeError: if :attr:`unroll_factor` is not an integer.
        NotImplementedError: with ``unroll_factor=None``, if no native kernel
            takes the dtype and device of :attr:`x`.

    See Also:
        - :func:`sosfilt`
        - :func:`filtfilt`: the same for a transfer function.

    Note:
        SciPy's default ``padtype='odd'`` has no equivalent here. SciPy's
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
        raise ValueError(f"x must be 1D or 2D, got {tuple(x.shape)}.")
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
        return sosfilt(sos, s, zi=zi * s0, batch_index=batch_index, unroll_factor=unroll_factor)[0]

    return _forward_backward(run, x, padmode, padlen)
