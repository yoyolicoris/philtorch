"""IIR and FIR filtering with time-varying coefficients."""

from functools import partial

import torch
import torch.nn.functional as F
from torch import Tensor

from .. import _ssm
from .._torchlpc import lpc
from ..lti.filtering import (
    _SSM_KWARGS,
    _check_kwargs,
    _check_lattice_types,
    _check_unroll_factor,
    _fir_lattice,
    _lattice_model,
)
from ..mat import companion
from ..utils import _check_shared, _squeeze_first_result, chain_functions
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
        b (Tensor): coefficients :math:`b_i[n]`, of shape :math:`(B, N, M + 1)`.
        x (Tensor): input signals, of shape :math:`(B, N)`.
        zi (Tensor, optional): initial state, of shape :math:`(B, M)`. With
            ``transpose=True``, the transposed direct-form state; with
            ``transpose=False``, the past inputs newest first,
            :math:`x[-1], \dots, x[-M]`. Default: ``None``, all zero.
        transpose (bool, optional): use the transposed direct form if
            ``True``, or the direct form if ``False``. Default: ``True``.

    Returns:
        Tensor or tuple of Tensor: the filtered signals, of shape
        :math:`(B, N)`, and with :attr:`zi`, the final state in the same
        convention, of shape :math:`(B, M)`, empty when :math:`M = 0`.

    Raises:
        ValueError: if :attr:`b`, :attr:`zi` and :attr:`x` don't share a dtype
            and a device, or the shapes do not match.

    Example::

        >>> from philtorch.lpv import fir
        >>> # y[n] = b_0[n] x[n] + b_1[n] x[n - 1]
        >>> b = torch.tensor([[[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]]])
        >>> x = torch.ones(1, 3)
        >>> fir(b, x, transpose=False)
        tensor([[1., 4., 6.]])
        >>> fir(b, x)  # y[n] = b_0[n] x[n] + b_1[n - 1] x[n - 1]
        tensor([[1., 3., 5.]])
    """
    if b.dim() != 3:
        raise ValueError("Numerator coefficients b must be 3D.")
    if x.dim() != 2:
        raise ValueError("Input signal x must be 2D.")
    _check_shared(b=b, zi=zi, x=x)

    B, T = x.shape
    if b.shape[:2] != x.shape:
        raise ValueError("The first two dimensions of b must match the shape of x.")

    if zi is None:
        return_zf = False
        zi = x.new_zeros((B, b.size(2) - 1))
    else:
        if zi.dim() != 2:
            raise ValueError("Initial conditions zi must be 2D.")
        if zi.size(0) != B:
            raise ValueError("The first dimension of zi must match the batch size.")
        if zi.size(1) != b.size(2) - 1:
            raise ValueError("The second dimension of zi must match the filter order.")

        return_zf = True

    if T == 0:
        # No input: no outputs, and the state the filter started in.
        y = x.new_empty((B, 0))
        return (y, zi) if return_zf else y

    if b.size(2) == 1:
        # A one-tap filter is a gain and keeps no state, so its final state
        # is empty, (B, 0), as in lti.fir. It is a tensor rather than None so
        # callers can chain it and compare its size with other states.
        y = b[..., 0] * x
        return (y, zi) if return_zf else y

    if transpose:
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
            y = y + F.pad(zi, (0, T))
            return tuple(torch.split_with_sizes(y, [T, b.size(2) - 1], 1))
        return y

    unfolded_x = torch.cat([zi.flip(1), x], dim=1).unfold(1, b.size(2), 1)
    y = torch.linalg.vecdot(unfolded_x.conj(), b.flip(2))

    if return_zf:
        return y, unfolded_x[:, -1, 1:].flip(1)
    return y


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
        a (Tensor): coefficients :math:`a_j[n]`, of shape :math:`(B, N, M)`.
        x (Tensor): input signals, of shape :math:`(B, N)`.
        zi (Tensor, optional): initial state, of shape :math:`(B, M)`. With
            ``transpose=False``, the past outputs newest first,
            :math:`y[-1], \dots, y[-M]`; with ``transpose=True``, the
            transposed direct-form state. Default: ``None``, all zero.
        transpose (bool, optional): use the transposed direct form if
            ``True``, or the direct form if ``False``. Default: ``False``.

    Returns:
        Tensor or tuple of Tensor: the filtered signals, of shape
        :math:`(B, N)`, and with :attr:`zi`, the final state in the same
        convention, of shape :math:`(B, M)`, empty when :math:`M = 0`.

    Raises:
        ValueError: if :attr:`a`, :attr:`zi` and :attr:`x` don't share a dtype
            and a device, or the shapes do not match.
        NotImplementedError: if :attr:`x` is floating point or complex but not
            float16, bfloat16, float32, float64, complex32, complex64 or
            complex128.
        RuntimeError: on CUDA and MPS, if :math:`M` is larger than 1024.

    Example::

        >>> from philtorch.lpv import allpole
        >>> a = torch.full((1, 4, 1), -0.5)  # y[n] = x[n] + 0.5 y[n - 1]
        >>> allpole(a, torch.tensor([[1.0, 0.0, 0.0, 0.0]]))
        tensor([[1.0000, 0.5000, 0.2500, 0.1250]])
    """
    if a.dim() != 3:
        raise ValueError("Denominator coefficients a must be 3D.")
    if x.dim() != 2:
        raise ValueError("Input signal x must be 2D.")
    _check_shared(a=a, zi=zi, x=x)
    B, T = x.shape
    if a.shape[:2] != x.shape:
        raise ValueError("The first two dimensions of a must match the shape of x.")

    if zi is None:
        return_zf = False
        zi = x.new_zeros((B, a.size(2)))
    else:
        if zi.dim() != 2:
            raise ValueError("Initial conditions zi must be 2D.")
        if zi.size(0) != B:
            raise ValueError("The first dimension of zi must match the batch size.")
        if zi.size(1) != a.size(2):
            raise ValueError(
                f"The second dimension of zi must match the filter order, "
                f"but got {zi.size(1)} instead of {a.size(2)}"
            )

        return_zf = True

    if transpose:
        a = diag_shift(a, offset=1, discard_end=not return_zf)
        if return_zf:
            # Run M steps past the signal to read out the final state. zi adds
            # to the first M samples, which reach past the signal when T < M.
            x = torch.cat([x, torch.zeros_like(zi)], dim=1) + F.pad(zi, (0, T))
        y = lpc(x, a, a.new_zeros(a.size(0), a.size(2)))
        if return_zf:
            return torch.split_with_sizes(y, [T, a.size(2)], 1)
        return y

    y = lpc(x, a, zi)
    if return_zf:
        # The last M outputs, which reach back into zi when T < M. Only the
        # last M of y can be part of it, so copy just those.
        # Explicit starts: -M: would select everything when M = 0.
        M = a.size(2)
        tail = torch.cat([zi.flip(1), y[:, max(T - M, 0) :]], dim=1)
        return y, tail[:, min(M, T) :].flip(1)
    return y  # type: ignore[return-value]


def lfilter(
    b: Tensor,
    a: Tensor,
    x: Tensor,
    zi: Tensor | None = None,
    form: str | None = None,
    backend: str = "ssm",
    **kwargs: dict | None,
) -> Tensor | tuple[Tensor, Tensor]:
    r"""Filter signals with time-varying IIR filters.

    The coefficients carry a time dimension aligned with :attr:`x`, so the
    filter can change at every sample. With constant coefficients, every form
    computes what :func:`philtorch.lti.lfilter` does. With time-varying ones,
    the forms are different filters:

    - ``"df1"``, direct form I:
      :math:`v[n] = \sum_{i=0}^{M_b} b_i[n]\, x[n - i]` and
      :math:`y[n] = v[n] - \sum_{j=1}^{M_a} a_j[n]\, y[n - j]`.
    - ``"df2"``, direct form II:
      :math:`w[n] = x[n] - \sum_{j=1}^{M_a} a_j[n]\, w[n - j]` and
      :math:`y[n] = \sum_{i=0}^{M_b} b_i[n]\, w[n - i]`.
    - ``"tdf2"``, transposed direct form II, with
      :math:`M = \max(M_a, M_b)` states and :math:`s_{M+1} = 0`:

      .. math::
          y[n] &= b_0[n]\, x[n] + s_1[n], \\
          s_i[n + 1] &= s_{i+1}[n] + b_i[n]\, x[n] - a_i[n]\, y[n].

    - ``"tdf1"``, transposed direct form I: :func:`allpole` then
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
            :math:`(M)`, where :math:`M = \max(M_a, M_b)`. For ``"tdf2"``, the
            states :math:`s_i[0]`; for ``"df2"``, the past values of :math:`w`
            newest first, :math:`w[-1], \dots, w[-M]`. ``"df1"`` and
            ``"tdf1"`` do not take it. Default: ``None``, all zero.
        form (str or None, optional): ``"df2"``, ``"tdf2"``, ``"df1"`` or
            ``"tdf1"``. Default: ``None``, which uses ``"tdf2"`` with the
            ``"ssm"`` backend and ``"df2"`` with ``"torchlpc"``.
        backend (str, optional): ``"ssm"`` runs the filter as a state-space
            model of the :func:`~philtorch.mat.companion` matrices (see
            :func:`state_space`); ``"torchlpc"`` runs :func:`allpole` and
            :func:`fir`, and has no ``"tdf2"``. Default: ``"ssm"``.
        **kwargs: ``unroll_factor`` for the ``"ssm"`` backend (see
            :func:`state_space`); ignored by ``"torchlpc"``.

    Returns:
        Tensor or tuple of Tensor: the filtered signals, of shape
        :math:`(B, N)`, and with :attr:`zi`, the final state, of shape
        :math:`(B, M)`, empty for a pure gain. :math:`B` is the batch size
        after broadcasting :attr:`b`, :attr:`a`, :attr:`x` and :attr:`zi`, so
        a shared :attr:`zi` still gives one final state per signal. Both
        outputs are unbatched, :math:`(N)` and :math:`(M)`, only when all
        four inputs are. The ``"torchlpc"`` backend also broadcasts a 1-D
        :attr:`x` across batched coefficients or :attr:`zi`; ``"ssm"`` needs
        :attr:`x` to carry the batch dimension then.

    Raises:
        ValueError: if :attr:`b`, :attr:`a`, :attr:`zi` and :attr:`x` don't
            share a dtype and a device, :attr:`x` has more than 2 dimensions,
            :attr:`form` or :attr:`backend` is unknown, :attr:`zi` is given
            with ``"df1"`` or ``"tdf1"``, a batched :attr:`b` or :attr:`a`
            has a batch size other than that of a batched :attr:`x`, or the
            other shapes do not match.
        NotImplementedError: with ``backend="torchlpc"``, for ``form="tdf2"``
            or an :attr:`x` that is floating point or complex but not float16,
            bfloat16, float32, float64, complex32, complex64 or complex128.
        RuntimeError: with ``backend="torchlpc"``, on CUDA and MPS, if the order
            of :attr:`a` is larger than 1024.

    Example::

        >>> from philtorch.lpv import lfilter
        >>> # Constant coefficients: y[n] = 0.5 x[n] + 0.5 y[n - 1]
        >>> b = torch.tensor([0.5]).expand(4, 1)
        >>> a = torch.tensor([-0.5]).expand(4, 1)
        >>> lfilter(b, a, torch.tensor([1.0, 0.0, 0.0, 0.0]))
        tensor([0.5000, 0.2500, 0.1250, 0.0625])
    """

    squeeze_first = (
        (x.dim() == 1) & (b.dim() == 2) & (a.dim() == 2) & ((zi is None) or (zi.dim() == 1))
    )

    if x.dim() == 2:
        # Batched coefficients must match batched signals: none is broadcast.
        for name, t in (("b", b), ("a", a)):
            if t.dim() == 3 and t.size(0) != x.size(0):
                raise ValueError(
                    f"Batch size of {name} must match batch size of x, "
                    f"got {name}: {t.size(0)}, x: {x.size(0)}"
                )
    if x.dim() == 1:
        x = x.unsqueeze(0)
    elif x.dim() > 2:
        raise ValueError("Input signal x must be 1D or 2D.")

    if b.dim() not in (2, 3):
        raise ValueError("Numerator coefficients b must be 2D or 3D.")
    if a.dim() not in (2, 3):
        raise ValueError("Denominator coefficients a must be 2D or 3D.")
    _check_shared(b=b, a=a, zi=zi, x=x)

    if form is None:
        form = "df2" if backend == "torchlpc" else "tdf2"
    if zi is not None and form in ("df1", "tdf1"):
        raise ValueError(f"form={form!r} does not take zi; use 'df2' or 'tdf2'.")

    match backend:
        case "ssm":
            y = _ssm_lfilter(b, a, x, zi=zi, form=form, **kwargs)
        case "torchlpc":
            y = _torchlpc_lfilter(b, a, x, zi=zi, form=form)
        case _:
            raise ValueError(
                f"Unknown backend: {backend}. Supported backends are 'ssm', 'torchlpc'."
            )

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

    The lattice has :math:`M` stages with the reflection coefficients
    :math:`k_1[n], \dots, k_M[n]`, and its ladder sums the backward signals of
    the stages with the coefficients :math:`v_0[n], \dots, v_{L-1}[n]`. For
    :math:`m = M, \dots, 1`, each sample runs

    .. math::
        e_M[n] &= x[n], \\
        e_{m-1}[n] &= e_m[n] - k_m[n] \tilde{e}_{m-1}[n - 1], \\
        \tilde{e}_m[n] &= \bar{k}_m[n] e_{m-1}[n] + \tilde{e}_{m-1}[n - 1],

    with :math:`\tilde{e}_0[n] = e_0[n]` and

    .. math::
        y[n] = \sum_{m=0}^{L-1} v_m[n] \tilde{e}_m[n],

    where :math:`e_m` and :math:`\tilde{e}_m` are the forward and backward
    signals of stage :math:`m`. With :math:`L > M + 1`, :math:`k` gets
    :math:`L - 1 - M` more stages with zero reflection coefficients, each a
    delay of one sample, and the recursion runs with :math:`L - 1` stages.
    The coefficients of step :math:`n` are used at step :math:`n`, on the
    backward signals that earlier steps computed with their own coefficients.
    With constant coefficients, this is :func:`philtorch.lti.latcfilt`, which
    describes the structure.

    With ``normalised=True``, the stages are those of `A normalized digital
    filter structure`_ (Gray and Markel, 1975), with
    :math:`c_m[n] = \sqrt{1 - |k_m[n]|^2}`, and need :math:`|k_m[n]| < 1`:

    .. math::
        e_{m-1}[n] &= c_m[n] e_m[n] - k_m[n] \tilde{e}_{m-1}[n - 1], \\
        \tilde{e}_m[n] &= \bar{k}_m[n] e_m[n] + c_m[n] \tilde{e}_{m-1}[n - 1].

    With constant coefficients, this is the plain lattice with scaled taps and
    states, as :func:`philtorch.lti.latcfilt` says; once :attr:`k` varies it
    is not, since the backward signals :math:`\tilde{e}_{m-1}[n - 1]` that
    step :math:`n` reads were scaled with the coefficients of earlier steps.

    The lattice-ladder structure is that of `Digital lattice and ladder filter
    synthesis`_ (Gray and Markel, 1973), run as its state-space model, as in
    `State-space structures of ladder canonical forms`_ (Morf and Lee, 1980),
    with :func:`state_space`.

    Args:
        k (Tensor): reflection coefficients :math:`k_m[n]`, of shape
            :math:`(B, N, M)`, floating-point or complex. :math:`M` may be 0.
        v (Tensor): ladder coefficients :math:`v_m[n]`, of shape
            :math:`(B, N, L)`, with :math:`L \ge 1`.
        x (Tensor): input signals, of shape :math:`(B, N)`.
        zi (Tensor, optional): initial state: the backward signals
            :math:`\tilde{e}_0[-1], \dots, \tilde{e}_{M'-1}[-1]`, those of
            the normalised lattice with ``normalised=True``, of shape
            :math:`(B, M')`, where :math:`M' = \max(M, L - 1)` is the number
            of stages. Default: ``None``, all zero.
        normalised (bool, optional): run the normalised lattice.
            Default: ``False``.
        unroll_factor (int, optional): see :func:`state_space`.
            Default: ``None``.

    Returns:
        Tensor or tuple of Tensor: the filtered signals, of shape
        :math:`(B, N)`, and with :attr:`zi`, the final state
        :math:`\tilde{e}_0[N-1], \dots, \tilde{e}_{M'-1}[N-1]`, of shape
        :math:`(B, M')`, empty when :math:`M' = 0`, a pure gain.

    Raises:
        ValueError: if :attr:`k`, :attr:`v`, :attr:`x` or :attr:`zi` is not
            floating-point or complex, or doesn't share a dtype and a device
            with the others, has the wrong number of dimensions, the batch
            sizes or the numbers of steps of :attr:`k`, :attr:`v` and
            :attr:`x` differ, :attr:`v` has no coefficient, :attr:`zi` has a
            number of states other than :math:`M'`, or ``unroll_factor`` is
            below 1.
        TypeError: if ``unroll_factor`` is not an integer.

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
    .. _State-space structures of ladder canonical forms:
        https://doi.org/10.1109/CDC.1980.271997
    """
    _check_lattice_types(k=k, v=v, x=x, zi=zi)
    for (name, t), dim in zip((("k", k), ("v", v), ("x", x), ("zi", zi)), (3, 3, 2, 2)):
        if t is not None and t.dim() != dim:
            raise ValueError(f"{name} must be {dim}D, got {tuple(t.shape)}.")
    for name, t in (("k", k), ("v", v), ("zi", zi)):
        if t is not None and t.size(0) != x.size(0):
            raise ValueError(
                f"Batch size of {name} must match batch size of x, "
                f"got {name}: {t.size(0)}, x: {x.size(0)}"
            )
    if not k.size(1) == v.size(1) == x.size(1):
        raise ValueError(
            f"k, v and x must have the same number of steps, "
            f"got k: {k.size(1)}, v: {v.size(1)}, x: {x.size(1)}"
        )
    if v.size(-1) == 0:
        raise ValueError("v must have at least one coefficient.")
    M = max(k.size(-1), v.size(-1) - 1)
    if zi is not None and zi.size(-1) != M:
        raise ValueError(
            f"zi must have max(M, L - 1) = {M} states for M = {k.size(-1)} and "
            f"L = {v.size(-1)}, got {zi.size(-1)}."
        )
    k = F.pad(k, (0, M - k.size(-1)))

    if M == 0:
        # A pure gain has no state, so state_space would not check unroll_factor.
        _check_unroll_factor({"unroll_factor": unroll_factor})
        y = v[..., 0] * x
        return y if zi is None else (y, zi.expand(y.size(0), 0))

    A, B, C, D = _lattice_model(k, v, normalised)
    return state_space(A, x, B, C, D, zi=zi, unroll_factor=unroll_factor)


def latcfir(k: Tensor, x: Tensor, zi: Tensor | None = None) -> Tensor | tuple[Tensor, Tensor]:
    r"""Filter signals with time-varying FIR lattice filters.

    The lattice has :math:`M` stages with the reflection coefficients
    :math:`k_1[n], \dots, k_M[n]`. For :math:`m = 1, \dots, M`, each sample
    runs

    .. math::
        e_m[n] &= e_{m-1}[n] + k_m[n] \tilde{e}_{m-1}[n - 1], \\
        \tilde{e}_m[n] &= \bar{k}_m[n] e_{m-1}[n] + \tilde{e}_{m-1}[n - 1],

    with :math:`e_0[n] = \tilde{e}_0[n] = x[n]`, where :math:`e_m` and
    :math:`\tilde{e}_m` are the forward and backward signals of stage
    :math:`m`, and :math:`y[n] = e_M[n]`. The coefficients of step :math:`n`
    are used at step :math:`n`, on the backward signals that earlier steps
    computed with their own coefficients. With constant coefficients, this is
    :func:`philtorch.lti.latcfir`, which describes the structure.

    Args:
        k (Tensor): reflection coefficients :math:`k_m[n]`, of shape
            :math:`(B, N, M)`, floating-point or complex. :math:`M` may be 0.
        x (Tensor): input signals, of shape :math:`(B, N)`.
        zi (Tensor, optional): initial state: the backward signals
            :math:`\tilde{e}_0[-1], \dots, \tilde{e}_{M-1}[-1]`, of shape
            :math:`(B, M)`. Default: ``None``, all zero.

    Returns:
        Tensor or tuple of Tensor: the filtered signals, of shape
        :math:`(B, N)`, and with :attr:`zi`, the final state
        :math:`\tilde{e}_0[N-1], \dots, \tilde{e}_{M-1}[N-1]`, of shape
        :math:`(B, M)`.

    Raises:
        ValueError: if :attr:`k`, :attr:`x` or :attr:`zi` is not
            floating-point or complex, or doesn't share a dtype and a device
            with the others, has the wrong number of dimensions, the batch
            sizes or the numbers of steps of :attr:`k` and :attr:`x` differ,
            or :attr:`zi` has a number of states other than :math:`M`.

    Example::

        >>> from philtorch.lpv import latcfir
        >>> # the FIR lattice 1 + k[n] z^-1, with k[n] from 0 to 0.9
        >>> k = torch.tensor([[[0.0], [0.3], [0.6], [0.9]]])
        >>> latcfir(k, torch.ones(1, 4))
        tensor([[1.0000, 1.3000, 1.6000, 1.9000]])
    """
    _check_lattice_types(k=k, x=x, zi=zi)
    for (name, t), dim in zip((("k", k), ("x", x), ("zi", zi)), (3, 2, 2)):
        if t is not None and t.dim() != dim:
            raise ValueError(f"{name} must be {dim}D, got {tuple(t.shape)}.")
    for name, t in (("k", k), ("zi", zi)):
        if t is not None and t.size(0) != x.size(0):
            raise ValueError(
                f"Batch size of {name} must match batch size of x, "
                f"got {name}: {t.size(0)}, x: {x.size(0)}"
            )
    if k.size(1) != x.size(1):
        raise ValueError(
            f"k and x must have the same number of steps, got k: {k.size(1)}, x: {x.size(1)}"
        )
    if zi is not None and zi.size(-1) != k.size(-1):
        raise ValueError(f"zi must have M = {k.size(-1)} states, got {zi.size(-1)}.")
    y, zf = _fir_lattice(k, x, zi)
    return y if zi is None else (y, zf)


def _torchlpc_lfilter(
    b: Tensor,
    a: Tensor,
    x: Tensor,
    zi: Tensor | None = None,
    form: str = "df2",
) -> Tensor | tuple[Tensor, Tensor]:
    """Run :func:`lfilter` with the ``"torchlpc"`` backend."""
    _, T = x.shape

    # lfilter checked that b and a are 2-D or 3-D.
    if b.dim() == 2:
        b = b.unsqueeze(0)
    if a.dim() == 2:
        a = a.unsqueeze(0)

    if not (b.shape[1] == a.shape[1] == T):
        raise ValueError("The number of time steps in b and a must match the input signal x.")

    order = max(a.shape[2], b.shape[2] - 1)

    B = max(b.size(0), a.size(0), x.size(0))

    return_zf = zi is not None
    if zi is None:
        zi = x.new_zeros((B, order))
    elif zi.dim() == 1:
        if zi.shape[0] != order:
            raise ValueError("Initial conditions zi must match filter order.")
        zi = zi.unsqueeze(0).expand(B, -1)
    elif zi.dim() == 2:
        if zi.shape[1] != order:
            raise ValueError("Initial conditions zi must match filter order.")
        B = max(B, zi.size(0))
        zi = zi.expand(B, -1)
    else:
        raise ValueError("Initial conditions zi must be 1D or 2D.")

    broadcasted_b = b.expand(B, -1, -1)
    broadcasted_a = a.expand(B, -1, -1)
    broadcasted_x = x.expand(B, -1)

    match form:
        case "df2":
            filt = chain_functions(
                partial(allpole, broadcasted_a, zi=zi[:, : a.shape[2]]),
                lambda x, a_zf: (
                    fir(
                        broadcasted_b,
                        x,
                        zi=zi[:, : b.shape[2] - 1],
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
                partial(fir, broadcasted_b, transpose=False),
                partial(allpole, broadcasted_a),
            )
        case "tdf1":
            # lfilter rejects zi for transposed direct form I.
            filt = chain_functions(
                partial(
                    allpole,
                    broadcasted_a,
                    transpose=True,
                ),
                partial(fir, broadcasted_b, transpose=True),
            )
        case _:
            raise ValueError(
                f"Unknown filter form: {form}. Supported forms are 'df2', 'tdf2', 'df1', 'tdf1'."
            )

    return filt(broadcasted_x)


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
        _check_unroll_factor(kwargs)
        if not (b.size(-2) == a.size(-2) == x.size(1)):
            raise ValueError("The number of time steps in b and a must match the input signal x.")
        if zi is not None and zi.dim() not in (1, 2):
            raise ValueError(f"Initial conditions zi must be 1D or 2D, got {zi.shape}")
        if zi is not None and zi.size(-1) != 0:
            raise ValueError(f"zi must have 0 states for a pure gain, got {zi.size(-1)}.")
        # x is 2-D here, a 1-D one unsqueezed: batched coefficients or a
        # batched zi don't broadcast across it, as in the general path
        for name, t, unbatched_dims in (("b", b, 2), ("a", a, 2), ("zi", zi, 1)):
            if t is not None and t.dim() > unbatched_dims and t.size(0) != x.size(0):
                raise ValueError(
                    f"Batch size of {name} must match batch size of x, "
                    f"got {name}: {t.size(0)}, x: {x.size(0)}"
                )
        y = b[..., 0] * x
        return y if zi is None else (y, zi.expand(y.size(0), 0))

    A = companion(a)

    match form:
        case "df2" | "tdf2":
            filt = _ssm.form2_state_space(state_space, form, A, b, a, zi, **kwargs)
        case "df1":
            zi = x.new_zeros((x.size(0), A.size(-1)))
            filt = chain_functions(
                partial(
                    fir,
                    b.broadcast_to((x.size(0), -1, -1)),
                    transpose=False,
                ),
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
                partial(fir, b.broadcast_to((x.size(0), -1, -1)), transpose=True),
            )
        case _:
            raise ValueError(f"Unknown filter form: {form}")

    return filt(x)
