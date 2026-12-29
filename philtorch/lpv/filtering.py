"""IIR and FIR filtering with time-varying coefficients."""

from functools import partial

import torch
import torch.nn.functional as F
from torch import Tensor

from .. import _ssm
from .._torchlpc import lpc
from ..lti.conversions import _lattice_model
from ..lti.filtering import (
    _SSM_KWARGS,
    _check_kwargs,
    _check_lattice_args,
    _fir_lattice,
    _run_waveguide,
)
from ..mat import companion
from ..utils import (
    _check_batching,
    _check_inexact,
    _check_shared,
    _squeeze_first_result,
    chain_functions,
)
from .ssm import state_space, state_space_recursion
from .utils import diag_shift


def fir(
    b: Tensor, x: Tensor, zi: Tensor | None = None, transpose: bool = True
) -> Tensor | tuple[Tensor, Tensor]:
    r"""Filter signals with time-varying FIR filters.

    The direct form, ``transpose=False``, weights each input with the
    coefficients of the output's step:

    .. math::
        y[n] = \sum_{i=0}^{M} b_i[n]\, x[n - i].

    The transposed direct form weights each input with the coefficients of its
    own step:

    .. math::
        y[n] = \sum_{i=0}^{M} b_i[n - i]\, x[n - i].

    The two agree for constant coefficients.

    Args:
        b (Tensor): coefficients :math:`b_i[n]`, of shape
            :math:`(B, N, M + 1)`, or :math:`(N, M + 1)` to share them.
        x (Tensor): input signals, of shape :math:`(B, N)` or :math:`(N)`.
        zi (Tensor, optional): initial state, of shape :math:`(B, M)` or
            :math:`(M)`. With ``transpose=True``, the transposed direct-form
            state; with ``transpose=False``, the past inputs newest first,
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
        ValueError: if :attr:`b`, :attr:`zi` and :attr:`x` don't share a dtype
            and a device, if they are not floating point or complex, if they
            have the wrong number of dimensions, if a batched argument has a
            batch size other than that of :attr:`x` (one for an unbatched
            :attr:`x`), if :attr:`b` has no coefficients, or if the other
            shapes do not match.

    See Also:
        - :func:`lfilter`: a filter with a denominator too.
        - :func:`allpole`

    Example::

        >>> from philtorch.lpv import fir
        >>> b = torch.tensor([[[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]]])
        >>> x = torch.ones(1, 3)
        >>> # direct form: y[n] = b_0[n] x[n] + b_1[n] x[n - 1]
        >>> fir(b, x, transpose=False)
        tensor([[1., 4., 6.]])
        >>> # transposed form: y[n] = b_0[n] x[n] + b_1[n - 1] x[n - 1]
        >>> fir(b, x)
        tensor([[1., 3., 5.]])
    """
    _check_inexact(b=b, zi=zi, x=x)
    squeeze_first = _check_batching(True, b=b, x=x, zi=zi)
    if b.size(-1) == 0:
        raise ValueError("b must have at least one coefficient.")
    if zi is not None and zi.size(-1) != b.size(-1) - 1:
        raise ValueError(f"zi must have {b.size(-1) - 1} states, got {zi.size(-1)}.")
    x = torch.atleast_2d(x)
    B, T = x.shape
    # A shared b keeps a batch of one, which vecdot broadcasts.
    b = b if b.dim() == 3 else b[None]
    return_zf = zi is not None
    zi = x.new_zeros((B, b.size(2) - 1)) if zi is None else zi.expand(B, -1)

    if T == 0:
        # No input: no outputs, and the state the filter started in.
        y, zf = x.new_empty((B, 0)), zi
    elif b.size(2) == 1:
        # A one-tap filter is a gain and keeps no state, so its final state
        # is empty, (B, 0), as in lti.fir. It is a tensor rather than None so
        # callers can chain it and compare its size with other states.
        y, zf = b[..., 0] * x, zi
    elif transpose:
        shifted_b = diag_shift(b, discard_end=not return_zf)
        # vecdot conjugates its first argument, so conjugate b to cancel it.
        y = torch.linalg.vecdot(
            shifted_b.flip(2).conj(),
            F.pad(
                x,
                (shifted_b.size(2) - 1, 0 if not return_zf else shifted_b.size(2) - 1),
            ).unfold(1, shifted_b.size(2), 1),
        )
        if return_zf:
            # y holds T + M samples. zi adds to the first M, which reach into
            # the final state when T < M.
            y, zf = torch.split_with_sizes(y + F.pad(zi, (0, T)), [T, b.size(2) - 1], 1)
    else:
        unfolded_x = torch.cat([zi.flip(1), x], dim=1).unfold(1, b.size(2), 1)
        y = torch.linalg.vecdot(unfolded_x.conj(), b.flip(2))
        if return_zf:
            zf = unfolded_x[:, -1, 1:].flip(1)

    return _squeeze_first_result((y, zf) if return_zf else y, squeeze_first)


def allpole(
    a: Tensor, x: Tensor, zi: Tensor | None = None, transpose: bool = False
) -> Tensor | tuple[Tensor, Tensor]:
    r"""Filter signals with time-varying all-pole filters.

    The direct form, the default, uses the coefficients of the output's step:

    .. math::
        y[n] = x[n] - \sum_{j=1}^{M} a_j[n]\, y[n - j].

    The transposed direct form, ``transpose=True``, uses the coefficients of
    the step each past output was produced at:

    .. math::
        y[n] = x[n] - \sum_{j=1}^{M} a_j[n - j]\, y[n - j].

    The two agree for constant coefficients.

    Args:
        a (Tensor): coefficients :math:`a_j[n]`, of shape :math:`(B, N, M)`,
            or :math:`(N, M)` to share them.
        x (Tensor): input signals, of shape :math:`(B, N)` or :math:`(N)`.
        zi (Tensor, optional): initial state, of shape :math:`(B, M)` or
            :math:`(M)`. With ``transpose=False``, the past outputs newest
            first, :math:`y[-1], \dots, y[-M]`; with ``transpose=True``, the
            transposed direct-form state. Default: ``None``, all zero.
        transpose (bool, optional): use the transposed direct form if
            ``True``, or the direct form if ``False``. Default: ``False``.

    Returns:
        the filtered signals, of shape :math:`(B, N)`, and with :attr:`zi`, the
        final state in the same convention, of shape :math:`(B, M)`, empty when
        :math:`M = 0`, or :math:`(N)` and :math:`(M)` when :attr:`a`,
        :attr:`x` and :attr:`zi` are all unbatched; a shared :attr:`zi` with
        batched signals still gives one final state per signal.

    Raises:
        ValueError: if :attr:`a`, :attr:`zi` and :attr:`x` don't share a dtype
            and a device, if they are not floating point or complex, if they
            have the wrong number of dimensions, if a batched argument has a
            batch size other than that of :attr:`x` (one for an unbatched
            :attr:`x`), or if the other shapes do not match.
        NotImplementedError: if :attr:`x` is of a float8 dtype such as
            ``torch.float8_e4m3fn``: this function takes ``torch.float16``,
            ``torch.bfloat16``, ``torch.float32``, ``torch.float64``,
            ``torch.complex32``, ``torch.complex64`` and ``torch.complex128``
            only.
        RuntimeError: on CUDA and MPS, if :math:`M` is larger than 1024.

    See Also:
        - :func:`lfilter`: a filter with a numerator too.
        - :func:`fir`

    Example::

        >>> from philtorch.lpv import allpole
        >>> # y[n] = x[n] + 0.5 y[n - 1]
        >>> a = torch.full((1, 4, 1), -0.5)
        >>> allpole(a, torch.tensor([[1.0, 0.0, 0.0, 0.0]]))
        tensor([[1.0000, 0.5000, 0.2500, 0.1250]])
    """
    _check_inexact(a=a, zi=zi, x=x)
    squeeze_first = _check_batching(True, a=a, x=x, zi=zi)
    if zi is not None and zi.size(-1) != a.size(-1):
        raise ValueError(f"zi must have {a.size(-1)} states, got {zi.size(-1)}.")
    x = torch.atleast_2d(x)
    B, T = x.shape
    M = a.size(-1)
    return_zf = zi is not None
    zi = x.new_zeros((B, M)) if zi is None else zi.expand(B, -1)

    if transpose:
        # Shifted before it is expanded, so that a shared a is shifted once.
        a = diag_shift(a, offset=1, discard_end=not return_zf).expand(B, -1, -1)
        if return_zf:
            # Run M steps past the signal to read out the final state. zi adds
            # to the first M samples, which reach past the signal when T < M.
            x = torch.cat([x, torch.zeros_like(zi)], dim=1) + F.pad(zi, (0, T))
        y = lpc(x, a, a.new_zeros(B, M))
        if return_zf:
            y, zf = torch.split_with_sizes(y, [T, M], 1)
    else:
        y = lpc(x, a.expand(B, -1, -1), zi)
        if return_zf:
            # The last M outputs, which reach back into zi when T < M. Only the
            # last M of y can be part of it, so copy just those.
            # Explicit starts: -M: would select everything when M = 0.
            tail = torch.cat([zi.flip(1), y[:, max(T - M, 0) :]], dim=1)
            zf = tail[:, min(M, T) :].flip(1)

    return _squeeze_first_result((y, zf) if return_zf else y, squeeze_first)


def lfilter(
    b: Tensor,
    a: Tensor,
    x: Tensor,
    zi: Tensor | None = None,
    form: str | None = None,
    backend: str = "ssm",
    **kwargs,
) -> Tensor | tuple[Tensor, Tensor]:
    r"""Filter signals with time-varying IIR filters.

    The coefficients carry a time dimension aligned with :attr:`x`, so the
    filter can change at every sample. With constant coefficients, every form
    computes what :func:`philtorch.lti.lfilter` does. With time-varying ones,
    the forms are different filters:

    - ``'df1'``, direct form I:
      :math:`v[n] = \sum_{i=0}^{M_b} b_i[n]\, x[n - i]` and
      :math:`y[n] = v[n] - \sum_{j=1}^{M_a} a_j[n]\, y[n - j]`.
    - ``'df2'``, direct form II:
      :math:`w[n] = x[n] - \sum_{j=1}^{M_a} a_j[n]\, w[n - j]` and
      :math:`y[n] = \sum_{i=0}^{M_b} b_i[n]\, w[n - i]`.
    - ``'tdf2'``, transposed direct form II, with
      :math:`M = \max(M_a, M_b)` states and :math:`s_{M+1} = 0`:

      .. math::
          y[n] &= b_0[n]\, x[n] + s_1[n], \\
          s_i[n + 1] &= s_{i+1}[n] + b_i[n]\, x[n] - a_i[n]\, y[n].

    - ``'tdf1'``, transposed direct form I: :func:`allpole` then
      :func:`fir`, both with ``transpose=True``.

    The transposed forms update each state with the coefficients at that
    step.

    Args:
        b (Tensor): numerator coefficients :math:`b_i[n]`, of shape
            :math:`(B, N, M_b + 1)`, or :math:`(N, M_b + 1)` to share them.
        a (Tensor): denominator coefficients :math:`a_j[n]`, without the
            leading 1, of shape :math:`(B, N, M_a)` or :math:`(N, M_a)`.
        x (Tensor): input signals, of shape :math:`(B, N)` or :math:`(N)`.
        zi (Tensor, optional): initial state, of shape :math:`(B, M)` or
            :math:`(M)`, where :math:`M = \max(M_a, M_b)`. For ``'tdf2'``, the
            states :math:`s_i[0]`; for ``'df2'``, the past values of :math:`w`
            newest first, :math:`w[-1], \dots, w[-M]`. ``'df1'`` and
            ``'tdf1'`` do not take it. Default: ``None``, all zero.
        form (str, optional): ``'df2'``, ``'tdf2'``, ``'df1'`` or
            ``'tdf1'``. Default: ``None``, which uses ``'tdf2'`` with the
            ``'ssm'`` backend and ``'df2'`` with ``'torchlpc'``.
        backend (str, optional): ``'ssm'`` runs the filter as a state-space
            model; ``'torchlpc'`` runs :func:`allpole` and :func:`fir`, and has
            no ``'tdf2'``. Default: ``'ssm'``.
        **kwargs: ``unroll_factor`` for the ``'ssm'`` backend, as in
            :func:`philtorch.lti.state_space_recursion`; ignored by
            ``'torchlpc'``.

    Returns:
        the filtered signals, of shape :math:`(B, N)`, and with :attr:`zi`, the
        final state, of shape :math:`(B, M)`, or :math:`(N)` and :math:`(M)`
        when :attr:`b`, :attr:`a`, :attr:`x` and :attr:`zi` are all unbatched;
        a shared :attr:`zi` with batched signals still gives one final state
        per signal. A pure gain has :math:`M = 0`: no :attr:`a` coefficients
        and one :attr:`b`, so the final state has no entries.

    Raises:
        ValueError: if :attr:`b`, :attr:`a`, :attr:`zi` and :attr:`x` don't
            share a dtype and a device, if they have the wrong number of
            dimensions, if :attr:`form` or :attr:`backend` is unknown, if
            :attr:`zi` is given with ``'df1'`` or ``'tdf1'``, if a batched
            argument has a batch size other than that of :attr:`x` (one for an
            unbatched :attr:`x`), if :attr:`zi` has other than :math:`M` states,
            if the numbers of steps differ, if the inputs are not floating point
            or complex (only the ``'ssm'`` backend takes integers, and only
            with ``'tdf2'`` or a pure gain), or, with the ``'ssm'`` backend, if
            ``unroll_factor`` is below 1.
        TypeError: with the ``'ssm'`` backend, if ``unroll_factor`` is not an
            integer.
        NotImplementedError: with ``backend='ssm'`` and ``unroll_factor=None``,
            if no native kernel takes the input, such as :math:`M > 128` (64
            complex) on CUDA and MPS; with ``backend='torchlpc'``, for
            ``form='tdf2'``, or for an :attr:`x` of a float8 dtype such as
            ``torch.float8_e4m3fn``: the backend takes ``torch.float16``,
            ``torch.bfloat16``, ``torch.float32``, ``torch.float64``,
            ``torch.complex32``, ``torch.complex64`` and ``torch.complex128``
            only.
        RuntimeError: with ``backend='torchlpc'``, on CUDA and MPS, if the order
            of :attr:`a` is larger than 1024.

    See Also:
        - :func:`fir`
        - :func:`allpole`

    Example::

        >>> from philtorch.lpv import lfilter
        >>> # Constant coefficients: y[n] = 0.5 x[n] + 0.5 y[n - 1]
        >>> b = torch.tensor([0.5]).expand(4, 1)
        >>> a = torch.tensor([-0.5]).expand(4, 1)
        >>> lfilter(b, a, torch.tensor([1.0, 0.0, 0.0, 0.0]))
        tensor([0.5000, 0.2500, 0.1250, 0.0625])
    """
    _check_shared(b=b, a=a, zi=zi, x=x)
    squeeze_first = _check_batching(True, b=b, a=a, x=x, zi=zi)
    if form is None:
        form = "df2" if backend == "torchlpc" else "tdf2"
    if zi is not None and form in ("df1", "tdf1"):
        raise ValueError(f"form={form!r} does not take zi; use 'df2' or 'tdf2'.")
    M = max(a.size(-1), b.size(-1) - 1)
    if zi is not None and zi.size(-1) != M:
        raise ValueError(f"zi must have {M} states, got {zi.size(-1)}.")
    if backend not in ("ssm", "torchlpc"):
        raise ValueError(f"Unknown backend: {backend}. Supported backends are 'ssm', 'torchlpc'.")
    if not (backend == "ssm" and (form == "tdf2" or M == 0)):
        _check_inexact(x=x)
    x = torch.atleast_2d(x)

    match backend:
        case "ssm":
            y = _ssm_lfilter(b, a, x, zi=zi, form=form, **kwargs)
        case _:  # "torchlpc", the only other backend checked above
            y = _torchlpc_lfilter(b, a, x, zi=zi, form=form)

    return _squeeze_first_result(y, squeeze_first)


def latcfilt(
    k: Tensor,
    v: Tensor,
    x: Tensor,
    zi: Tensor | None = None,
    normalised: bool = False,
    unroll_factor: int | None = None,
) -> Tensor | tuple[Tensor, Tensor]:
    r"""Filter signals with time-varying lattice-ladder filters.

    The :math:`M` stages of the lattice, with the reflection coefficients
    :math:`k_1[n], \dots, k_M[n]`, carry the forward signals :math:`e_m[n]`,
    from :math:`e_M[n] = x[n]` to :math:`e_0[n]`, and the backward signals
    :math:`\tilde{e}_m[n]`, and its ladder sums the backward signals with the
    coefficients :math:`v_0[n], \dots, v_{M_b}[n]`, where
    :math:`\bar{k}_m[n]` is the complex conjugate of :math:`k_m[n]`:

    .. image:: /figures/lattice_ladder_lpv.svg
        :alt: The lattice-ladder filter: stages M to 1 carry x[n] to e_0[n],
            each with a branch -k_m[n] into the forward signal and a branch
            conjugate k_m[n] into the backward signal, and the taps v_m[n] sum
            the backward signals into y[n].

    The figure shows :math:`M_b = M`; otherwise the lattice has
    :math:`M' = \max(M, M_b)` stages, as :func:`philtorch.lti.latcfilt`
    explains. The structure is that of `Digital lattice and ladder filter
    synthesis`_ (Gray and Markel, 1973). The coefficients of step :math:`n` are
    used at step :math:`n`, on the backward signals that earlier steps computed
    with their own coefficients.

    With ``normalised=True``, the lattice is that of `A normalized digital
    filter structure`_ (Gray and Markel, 1975), with
    :math:`c_m[n] = \sqrt{1 - |k_m[n]|^2}`, which is NaN for
    :math:`|k_m[n]| > 1`:

    .. image:: /figures/lattice_normalised_lpv.svg
        :alt: The normalised lattice-ladder filter: each stage m has the gain
            c_m[n] on its forward signal and on its delayed backward signal,
            a branch conjugate k_m[n] from its input e_m[n] into the backward
            signal, and a branch -k_m[n] from the delayed backward signal
            into the forward signal; the taps v_m[n] sum the backward
            signals.

    With constant coefficients, the normalised lattice equals the plain one
    with rescaled ladder coefficients; with time-varying :attr:`k` the two
    differ, since the backward signals were scaled at earlier steps.

    Args:
        k (Tensor): reflection coefficients, of shape :math:`(B, N, M)`, with
            :math:`k_m[n]` at ``k[:, n, m - 1]``, or :math:`(N, M)` to share
            them. :math:`M` may be 0.
        v (Tensor): ladder coefficients, of shape :math:`(B, N, M_b + 1)`,
            with any :math:`M_b \ge 0` and :math:`v_m[n]` at ``v[:, n, m]``,
            or :math:`(N, M_b + 1)` to share them.
        x (Tensor): input signals, of shape :math:`(B, N)` or :math:`(N)`.
        zi (Tensor, optional): initial state: the backward signals
            :math:`\tilde{e}_0[-1], \dots, \tilde{e}_{M'-1}[-1]` (of the
            normalised lattice with ``normalised=True``), of shape
            :math:`(B, M')` or :math:`(M')`. Default: ``None``, all zero.
        normalised (bool, optional): run the normalised lattice.
            Default: ``False``.
        unroll_factor (int, optional): as in
            :func:`philtorch.lti.state_space_recursion`. Default: ``None``.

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
            floating-point or complex, if they don't share a dtype and a device,
            if they have the wrong number of dimensions, if a batched argument
            has a batch size other than that of :attr:`x` (one for an unbatched
            :attr:`x`), if the numbers of steps of :attr:`k`, :attr:`v` and
            :attr:`x` differ, if :attr:`v` has no coefficient, if :attr:`zi` has
            a number of states other than :math:`M'`, or if
            :attr:`unroll_factor` is below 1.
        TypeError: if :attr:`unroll_factor` is not an integer.
        NotImplementedError: with ``unroll_factor=None``, if no native kernel
            takes the input, such as :math:`M' > 128` (64 complex) on CUDA and
            MPS.

    See Also:
        - :func:`latcfir`

    Example::

        >>> from philtorch.lpv import latcfilt
        >>> # the all-pole lattice 1 / (1 + k[n] z^-1), with k[n] from 0 to 0.9
        >>> k = torch.tensor([[[0.0], [0.3], [0.6], [0.9]]])
        >>> v = torch.ones(1, 4, 1)
        >>> latcfilt(k, v, torch.tensor([[1.0, 0.0, 0.0, 0.0]]))
        tensor([[ 1.0000, -0.3000,  0.1800, -0.1620]])

    .. _Digital lattice and ladder filter synthesis:
        https://doi.org/10.1109/TAU.1973.1162522
    .. _A normalized digital filter structure:
        https://doi.org/10.1109/TASSP.1975.1162680
    """
    k, squeeze_first = _check_lattice_args(True, k, x, v, zi)
    A, B, C, D = _lattice_model(k, v, normalised)
    x = torch.atleast_2d(x)
    # As in _ssm.form2_state_space: C gets a unit axis, and D x is added here.
    out = state_space(A, x, B, C[..., None, :], zi=zi, unroll_factor=unroll_factor)
    y, zf = out if zi is not None else (out, None)
    y = y.squeeze(-1) + D * x
    return _squeeze_first_result(y if zf is None else (y, zf), squeeze_first)


def latcfir(k: Tensor, x: Tensor, zi: Tensor | None = None) -> Tensor | tuple[Tensor, Tensor]:
    r"""Filter signals with time-varying FIR lattice filters.

    The :math:`M` stages of the lattice, with the reflection coefficients
    :math:`k_1[n], \dots, k_M[n]`, carry the forward signals :math:`e_m[n]`
    and the backward signals :math:`\tilde{e}_m[n]` from :math:`x[n]` to
    :math:`y[n] = e_M[n]`, where :math:`\bar{k}_m[n]` is the complex conjugate
    of :math:`k_m[n]`:

    .. image:: /figures/lattice_fir_lpv.svg
        :alt: The FIR lattice: x[n] feeds both the forward and the backward
            signal of stage 1, and each stage m adds k_m[n] times the delayed
            backward signal to the forward signal, and conjugate k_m[n] times
            the forward signal to the delayed backward signal.

    The coefficients of step :math:`n` are used at step :math:`n`, on the
    backward signals that earlier steps computed with their own coefficients.
    With constant coefficients, this is :func:`philtorch.lti.latcfir`.

    Args:
        k (Tensor): reflection coefficients, of shape :math:`(B, N, M)`, with
            :math:`k_m[n]` at ``k[:, n, m - 1]``, or :math:`(N, M)` to share
            them. :math:`M` may be 0.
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
            or complex, if they don't share a dtype and a device, if they have
            the wrong number of dimensions, if a batched argument has a batch
            size other than that of :attr:`x` (one for an unbatched :attr:`x`),
            if the numbers of steps of :attr:`k` and :attr:`x` differ, or if
            :attr:`zi` has a number of states other than :math:`M`.

    See Also:
        - :func:`latcfilt`

    Example::

        >>> from philtorch.lpv import latcfir
        >>> # the FIR lattice 1 + k[n] z^-1, with k[n] from 0 to 0.9
        >>> k = torch.tensor([[[0.0], [0.3], [0.6], [0.9]]])
        >>> latcfir(k, torch.ones(1, 4))
        tensor([[1.0000, 1.3000, 1.6000, 1.9000]])
    """
    k, squeeze_first = _check_lattice_args(True, k, x, zi=zi)
    x = torch.atleast_2d(x)
    if zi is not None:
        zi = zi.expand(x.size(0), -1)
    out = _fir_lattice(k, x, zi)
    return _squeeze_first_result(out if zi is not None else out[0], squeeze_first)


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
    r"""Filter signals with a time-varying digital waveguide.

    This is :func:`philtorch.lti.waveguide`, which explains the waves, the
    junctions and the arguments, with the reflection coefficients
    :math:`k_j[n]` and the gains :math:`g_l[n]` of the sections
    :math:`l = 1, \dots, S` of step :math:`n`, section :math:`l` lying between
    junctions :math:`l - 1` and :math:`l`.
    As there, the waves :math:`R_j` (right-going) and :math:`L_{j+1}`
    (left-going) arrive at junction :math:`j`, and :math:`R'_j` and
    :math:`L'_j` leave it:

    .. image:: /figures/waveguide_lpv.svg
        :alt: The waveguide: the junctions 0, 1, S - 1 and S, each a box of
            its reflection coefficient k_j[n], joined by the sections 1 to S,
            which carry the right-going waves on the upper path and the
            left-going waves on the lower path, each through the gain g_l[n]
            and half a sample of delay.

    .. image:: /figures/waveguide_junction_lpv.svg
        :align: center
        :alt: An inner junction j: R_j reaches R'_j through the gain
            1 + k_j[n] and L'_j through k_j[n], and L_{j+1} reaches L'_j
            through 1 - k_j[n] and R'_j through -k_j[n].

    Junction :math:`j` scatters with :math:`k_j[n]`, at step :math:`n` for an
    even :math:`j` and half a sample later for an odd one, and the waves that
    leave it take the gain :math:`g_l[n]` of the section they enter. If the
    coefficients follow a trajectory :math:`k_j(t)`, with :math:`t` in samples,
    pass :math:`k_j[n] = k_j(n)` for an even :math:`j` and
    :math:`k_j[n] = k_j(n + 1/2)` for an odd one, for example the midpoint of
    :math:`k_j(n)` and :math:`k_j(n + 1)`.

    With ``normalised=True``, :math:`c_j[n] = \sqrt{1 - k_j[n]^2}` at the inner
    junctions:

    .. image:: /figures/waveguide_junction_normalised_lpv.svg
        :align: center
        :alt: A normalised inner junction j: as the junction above, with the
            gain c_j[n] in place of 1 + k_j[n] and 1 - k_j[n].

    Then, if :math:`|k_j[n]| \le 1` and :math:`|g_l[n]| \le 1` at every step
    and there is no input, the energy of the state, the sum of squares of its
    entries, never increases from one step to the next, however the
    coefficients vary; with Kelly-Lochbaum junctions it can.

    Args:
        k (Tensor): reflection coefficients :math:`k_j[n]`, of shape
            :math:`(\text{batch}, N, S + 1)`, with :math:`\text{batch}` the
            number of signals and :math:`S \ge 1`, or :math:`(N, S + 1)` to
            share them across the signals. Step :math:`n` is along the
            second-to-last dimension and junction :math:`j` along the last.
        x (Tensor): input signals of :math:`N` steps, of shape
            :math:`(\text{batch}, N, F)` or :math:`(N, F)`, with a column per
            input index and :math:`F = 0` with none, as in
            :func:`philtorch.lti.waveguide`. An unbatched :attr:`x` counts as a
            batch of one.
        right_in_idx (Tensor or int, optional): see
            :func:`philtorch.lti.waveguide`. Default: ``0``, an input at
            junction 0.
        left_in_idx (Tensor or int, optional): see
            :func:`philtorch.lti.waveguide`. Default: ``None``, no input.
        out_idx (Tensor or int, optional): see
            :func:`philtorch.lti.waveguide`. Default: ``-1``, the wave
            variable at junction :math:`S`.
        right_out_idx (Tensor or int, optional): see
            :func:`philtorch.lti.waveguide`. Default: ``None``, no output.
        left_out_idx (Tensor or int, optional): see
            :func:`philtorch.lti.waveguide`. Default: ``None``, no output.
        gain (Tensor, optional): the gains :math:`g_l[n]` of the sections, of
            shape :math:`(\text{batch}, N, S)` or :math:`(N, S)` to share them,
            with step :math:`n` along the second-to-last dimension and
            :math:`g_1, \dots, g_S` along the last. With ``half_rate=True``, it
            has :math:`2N` steps instead, rows :math:`2n` and :math:`2n + 1`
            for the two halves of step :math:`n`: a wave takes the gain of the
            row at which it enters its section. Default: ``None``, all 1.
        normalised (bool, optional): use normalised junctions.
            Default: ``False``.
        half_rate (bool, optional): run the half-rate waveguide, as in
            :func:`philtorch.lti.waveguide`. Default: ``False``.
        zi (Tensor, optional): the initial state :math:`\mathbf{z}_i`, as in
            :func:`philtorch.lti.waveguide`, of shape :math:`(\text{batch}, M)`
            or :math:`(M)`, where :math:`M = 2S`, or :math:`S` with
            ``half_rate=True``. Default: ``None``, all zero.
        unroll_factor (int, optional): as in
            :func:`philtorch.lti.state_space_recursion`. Default: ``None``.

    Returns:
        without :attr:`zi`, the outputs :math:`\mathbf{y}`, of shape
        :math:`(\text{batch}, N, P)`, with :math:`P` the total number of output
        indices, 1 by default, or :math:`S + 1` when every output index is
        ``None``. With :attr:`zi`, the tuple of :math:`\mathbf{y}` and the final
        state, laid out as :attr:`zi`, of shape :math:`(\text{batch}, M)`. Both
        have the dtype of :attr:`x`, and the shapes :math:`(N, P)` and
        :math:`(M)` when the given :attr:`k` (of shape :math:`(N, S + 1)`),
        :attr:`x`, :attr:`gain` and :attr:`zi` are all unbatched; a shared
        :attr:`zi` with batched signals still gives one final state per signal.
        :math:`\mathbf{y}` is empty when :math:`P = 0`.

    Raises:
        ValueError: if :attr:`k`, :attr:`x`, :attr:`gain` or :attr:`zi` is not
            ``torch.float16``, ``torch.bfloat16``, ``torch.float32`` or
            ``torch.float64``, they don't share a dtype and a device, or one has
            the wrong number of dimensions; a batched argument has a batch size
            other than that of :attr:`x` (one for an unbatched :attr:`x`); the
            numbers of steps of :attr:`k` and :attr:`x` differ, or
            :attr:`gain` has other than :math:`N` steps, :math:`2N` with
            ``half_rate=True``; :attr:`k` has fewer than 2 junctions; an index
            is neither an integer nor a 1-D integer tensor on the device of
            :attr:`k`, or is out of range; the number of columns of :attr:`x`
            differs from the number of input indices; :attr:`zi` has other
            than :math:`M` entries per signal, or :attr:`gain` other than
            :math:`S` per step; or :attr:`unroll_factor` is below 1.
        TypeError: if :attr:`unroll_factor` is not an integer.
        NotImplementedError: with ``unroll_factor=None``, if no native kernel
            takes the input, such as :math:`S > 128` on CUDA and MPS.

    Example::

        >>> from philtorch.lpv import waveguide
        >>> # 4 sections in volume-velocity waves, k from the section areas, the
        >>> # last area shrinking; ends k_0 = 0.75, k_4 = 0.85; an impulse into
        >>> # R'_0, and the wave variable at junction 4 as the output.
        >>> area = torch.tensor([1.0, 0.5, 1.5, 2.0]).repeat(8, 1)
        >>> area[:, 3] = torch.linspace(2.0, 1.0, 8)
        >>> k = (area[:, 1:] - area[:, :-1]) / (area[:, :-1] + area[:, 1:])
        >>> ends = torch.tensor([0.75, 0.85]).expand(8, 2)
        >>> k = torch.cat([ends[:, :1], k, ends[:, 1:]], 1)
        >>> x = torch.zeros(1, 8, 1)
        >>> x[:, 0] = 1.0
        >>> y = waveguide(k[None], x, right_in_idx=0, out_idx=-1)
        >>> y.flatten()
        tensor([0.0000, 0.0000, 0.0000, 0.0000, 1.8930, 0.0000, 0.8155, 0.0000])
    """
    return _run_waveguide(
        state_space,
        True,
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


def _torchlpc_lfilter(
    b: Tensor,
    a: Tensor,
    x: Tensor,
    zi: Tensor | None = None,
    form: str = "df2",
) -> Tensor | tuple[Tensor, Tensor]:
    """Run :func:`lfilter` with the ``"torchlpc"`` backend."""
    order = max(a.size(-1), b.size(-1) - 1)
    return_zf = zi is not None
    if zi is None:
        zi = x.new_zeros((x.size(0), order))

    match form:
        case "df2":
            filt = chain_functions(
                partial(allpole, a, zi=zi[..., : a.size(-1)]),
                lambda x, a_zf: (
                    fir(
                        b,
                        x,
                        zi=zi[..., : b.size(-1) - 1],
                        transpose=False,
                    )
                    + (a_zf,)
                ),
                lambda x, b_zf, a_zf: (
                    (
                        x,
                        b_zf if b_zf.size(1) > a_zf.size(1) else a_zf,
                    )
                    if return_zf
                    else x
                ),
            )
        case "tdf2":
            raise NotImplementedError("Transposed Direct Form II (tdf2) is not implemented yet.")
        case "df1":
            # lfilter rejects zi for direct form I.
            filt = chain_functions(
                partial(fir, b, transpose=False),
                partial(allpole, a),
            )
        case "tdf1":
            # lfilter rejects zi for transposed direct form I.
            filt = chain_functions(
                partial(allpole, a, transpose=True),
                partial(fir, b, transpose=True),
            )
        case _:
            raise ValueError(
                f"Unknown filter form: {form}. Supported forms are 'df2', 'tdf2', 'df1', 'tdf1'."
            )

    return filt(x)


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
        # A pure gain has no state: the output is b0[n] * x[n], and the final
        # state is empty. The state-space functions of the general path would
        # have checked the keyword arguments and unroll_factor.
        _check_kwargs(kwargs, _SSM_KWARGS)
        _ssm.check_unroll_factor(kwargs.get("unroll_factor"))
        y = b[..., 0] * x
        return y if zi is None else (y, zi.expand(y.size(0), 0))

    A = companion(a)

    match form:
        case "df2" | "tdf2":
            filt = _ssm.form2_state_space(
                state_space, form, A, b, a, zi, time_varying=True, **kwargs
            )
        case "df1":
            zi = x.new_zeros((x.size(0), A.size(-1)))
            filt = chain_functions(
                partial(fir, b, transpose=False),
                partial(
                    state_space_recursion,
                    A,
                    zi,
                    out_idx=0,
                    **kwargs,
                ),
            )
        case "tdf1":
            zi = x.new_zeros((x.size(0), A.size(-1)))
            # state_space_recursion(A, ...) returns h[1..N] of
            # h[n + 1] = A[n] h[n] + x[n], so its output at step n uses A[n].
            # The textbook update, as in tdf2, uses A[n] to go from step n to
            # n + 1, so the output at step n must use A[n - 1]: pass A one
            # step late. A[0] is never used, as zi is zero.
            A_late = torch.cat([A[..., :1, :, :], A[..., :-1, :, :]], dim=-3)
            filt = chain_functions(
                partial(
                    state_space_recursion,
                    A_late.mT,
                    zi,
                    out_idx=0,
                    **kwargs,
                ),
                partial(fir, b, transpose=True),
            )
        case _:
            raise ValueError(f"Unknown filter form: {form}")

    return filt(x)
