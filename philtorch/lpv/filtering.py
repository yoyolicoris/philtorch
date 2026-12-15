"""IIR and FIR filtering with time-varying coefficients."""

from functools import partial

import torch
import torch.nn.functional as F
from torch import Tensor

from .. import _ssm
from .._torchlpc import lpc
from ..lti.conversions import wg2ss
from ..lti.filtering import (
    _SSM_KWARGS,
    _check_kwargs,
    _check_lattice_args,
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
    synthesis`_ (Gray and Markel, 1973). It runs as the state-space model of
    :func:`state_space`, as in `State-space structures of ladder canonical
    forms`_ (Morf and Lee, 1980). Its matrices at step :math:`n` are those of
    :func:`philtorch.lti.latcfilt`, with :math:`k_m[n]` and :math:`v_m[n]`
    in place of :math:`k_m` and :math:`v_m`. They act on the state, the
    backward signals :math:`\tilde{e}_0[n - 1], \dots, \tilde{e}_{M'-1}[n - 1]`,
    which earlier steps computed with their own coefficients.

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
    differ, since the state was scaled at earlier steps.

    Args:
        k (Tensor): reflection coefficients, of shape :math:`(B, N, M)`, with
            :math:`k_m[n]` at ``k[:, n, m - 1]``. :math:`M` may be 0.
        v (Tensor): ladder coefficients, of shape :math:`(B, N, M_b + 1)`,
            with any :math:`M_b \ge 0` and :math:`v_m[n]` at ``v[:, n, m]``.
        x (Tensor): input signals, of shape :math:`(B, N)`.
        zi (Tensor, optional): initial state: the backward signals
            :math:`\tilde{e}_0[-1], \dots, \tilde{e}_{M'-1}[-1]` (of the
            normalised lattice with ``normalised=True``), of shape
            :math:`(B, M')`. Default: ``None``, all zero.
        normalised (bool, optional): run the normalised lattice.
            Default: ``False``.
        unroll_factor (int, optional): see :func:`state_space`.
            Default: ``None``.

    Returns:
        Tensor or tuple of Tensor: the filtered signals, of shape
        :math:`(B, N)`, and with :attr:`zi`, the final state
        :math:`\tilde{e}_0[N-1], \dots, \tilde{e}_{M'-1}[N-1]`, of shape
        :math:`(B, M')`, empty when :math:`M' = 0`, where the filter is a
        gain.

    Raises:
        ValueError: if :attr:`k`, :attr:`v`, :attr:`x` or :attr:`zi` is not
            floating-point or complex, or doesn't share a dtype and a device
            with the others, has the wrong number of dimensions, the batch
            sizes of :attr:`k`, :attr:`v`, :attr:`x` and :attr:`zi` or the
            numbers of steps of :attr:`k`, :attr:`v` and :attr:`x` differ,
            :attr:`v` has no coefficient, :attr:`zi` has a number of states
            other than :math:`M'`, or ``unroll_factor`` is below 1.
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
    k = _check_lattice_args(True, k, x, v, zi)
    A, B, C, D = _lattice_model(k, v, normalised)
    return state_space(A, x, B, C, D, zi=zi, unroll_factor=unroll_factor)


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
            :math:`k_m[n]` at ``k[:, n, m - 1]``. :math:`M` may be 0.
        x (Tensor): input signals, of shape :math:`(B, N)`.
        zi (Tensor, optional): initial state: the backward signals
            :math:`\tilde{e}_0[-1], \dots, \tilde{e}_{M-1}[-1]`, of shape
            :math:`(B, M)`. Default: ``None``, all zero.

    Returns:
        Tensor or tuple of Tensor: the filtered signals, of shape
        :math:`(B, N)`, and with :attr:`zi`, the final state
        :math:`\tilde{e}_0[N-1], \dots, \tilde{e}_{M-1}[N-1]`, of shape
        :math:`(B, M)`, empty when :math:`M = 0`.

    Raises:
        ValueError: if :attr:`k`, :attr:`x` or :attr:`zi` is not
            floating-point or complex, or doesn't share a dtype and a device
            with the others, has the wrong number of dimensions, the batch
            sizes of :attr:`k`, :attr:`x` and :attr:`zi` or the numbers of
            steps of :attr:`k` and :attr:`x` differ, or :attr:`zi` has a
            number of states other than :math:`M`.

    Example::

        >>> from philtorch.lpv import latcfir
        >>> # the FIR lattice 1 + k[n] z^-1, with k[n] from 0 to 0.9
        >>> k = torch.tensor([[[0.0], [0.3], [0.6], [0.9]]])
        >>> latcfir(k, torch.ones(1, 4))
        tensor([[1.0000, 1.3000, 1.6000, 1.9000]])
    """
    _check_lattice_args(True, k, x, zi=zi)
    y, zf = _fir_lattice(k, x, zi)
    return y if zi is None else (y, zf)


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
    r"""Filter signals with time-varying digital waveguides.

    This is :func:`philtorch.lti.waveguide` with the reflection coefficients
    :math:`k_j[n]` and the section gains :math:`g_i[n]` of step :math:`n`,
    which that docstring explains with the waves, the indices, the outputs and
    the state. Junction :math:`j` scatters at step :math:`n` with
    :math:`k_j[n]`: the even junctions at the sample :math:`n`, the odd ones
    half a sample later, with no coefficients interpolated between the steps.
    The waves that leave it, :math:`R'_j` and :math:`L'_j`, are scaled by the
    gain of the section they enter at that step: :math:`R_{j+1} = g_{j+1}[n]
    R'_j` and :math:`L_j = g_j[n] L'_j`. With ``normalised=True``,
    :math:`|k_j[n]| \le 1` and :math:`|g_i[n]| \le 1`, the energy of the waves
    does not grow while the coefficients vary; with Kelly-Lochbaum junctions
    it can.

    Args:
        k (Tensor): reflection coefficients :math:`k_j[n]`, of shape
            :math:`(\text{batch}, N, S + 1)`, with :math:`S \ge 1` and
            :math:`k_j[n]` at ``k[:, n, j]``, or :math:`(N, S + 1)` to share
            them.
        x (Tensor): input signals, one column per input index, of shape
            :math:`(\text{batch}, N, P)` or :math:`(N, P)`.
        right_in_idx (Tensor, optional): see :func:`philtorch.lti.waveguide`.
            Default: ``None``, none.
        left_in_idx (Tensor, optional): see :func:`philtorch.lti.waveguide`.
            Default: ``None``, none.
        out_idx (Tensor, optional): see :func:`philtorch.lti.waveguide`.
            Default: ``None``: every junction when :attr:`right_out_idx` and
            :attr:`left_out_idx` are also ``None``, and none otherwise.
        right_out_idx (Tensor, optional): see
            :func:`philtorch.lti.waveguide`. Default: ``None``, none.
        left_out_idx (Tensor, optional): see :func:`philtorch.lti.waveguide`.
            Default: ``None``, none.
        gain (Tensor, optional): the gains :math:`g_i[n]` of the sections, of
            shape :math:`(\text{batch}, N, S)` or :math:`(N, S)` to share
            them, with section :math:`i` at ``gain[..., n, i - 1]``.
            Default: ``None``, all 1.
        normalised (bool, optional): use normalised junctions.
            Default: ``False``.
        zi (Tensor, optional): the initial state, of shape
            :math:`(\text{batch}, S)` or :math:`(S)`. Default: ``None``, all
            zero.
        unroll_factor (int, optional): see :func:`state_space`. With the
            default, :math:`S` is at most 128 on CUDA and MPS and has no limit
            on CPU; an integer has no limit on any device. Default: ``None``.

    Returns:
        Tensor or tuple of Tensor: the outputs, of shape
        :math:`(\text{batch}, N, Q)`, with :math:`Q` the total number of
        output indices, or :math:`S + 1` by default, and with :attr:`zi`, the
        final state, of shape :math:`(\text{batch}, S)`. They are of shape
        :math:`(N, Q)` and :math:`(S)` when :attr:`k`, :attr:`x`, :attr:`gain`
        and :attr:`zi` are all unbatched; a shared :attr:`zi` with batched
        signals still gives one final state per signal.

    Raises:
        ValueError: if :attr:`k`, :attr:`x`, :attr:`gain` or :attr:`zi` is not
            real, doesn't share a dtype and a device with the others, or has
            the wrong number of dimensions; a batched :attr:`k`, :attr:`gain`
            or :attr:`zi` has a batch size other than that of :attr:`x`; the
            numbers of steps of :attr:`k`, :attr:`x` and :attr:`gain` differ;
            :attr:`k` has fewer than 2 junctions; an index is not a 1-D integer
            tensor on the device of :attr:`k` or is out of range; the number of
            columns of :attr:`x` differs from the number of input indices;
            :attr:`gain` or :attr:`zi` has other than :math:`S` entries per
            step or signal; or ``unroll_factor`` is below 1.
        TypeError: if ``unroll_factor`` is not an integer.
        NotImplementedError: with ``unroll_factor=None``, if :math:`S` is
            larger than 128 on CUDA and MPS.

    Example::

        >>> from philtorch.lpv import waveguide
        >>> # A vocal tract of 4 sections in volume-velocity waves, whose
        >>> # reflections are the negatives of the pressure ones from the
        >>> # section areas, the last area shrinking over 8 samples. The ends
        >>> # k_0 = 0.75 and k_4 = 0.85 are a nearly closed glottis and a nearly
        >>> # open lip end (+1 would be closed and open). A glottal impulse
        >>> # enters the right-going wave at junction 0, and the output is the
        >>> # wave arriving at the lips, junction 4.
        >>> area = torch.tensor([1.0, 0.5, 1.5, 2.0]).repeat(8, 1)
        >>> area[:, 3] = torch.linspace(2.0, 1.0, 8)
        >>> k = (area[:, 1:] - area[:, :-1]) / (area[:, :-1] + area[:, 1:])
        >>> ends = torch.tensor([0.75, 0.85]).expand(8, 2)
        >>> k = torch.cat([ends[:, :1], k, ends[:, 1:]], 1)
        >>> x = torch.zeros(1, 8, 1)
        >>> x[:, 0] = 1.0
        >>> y = waveguide(
        ...     k[None], x, right_in_idx=torch.tensor([0]),
        ...     right_out_idx=torch.tensor([4]),
        ... )
        >>> y.flatten()
        tensor([ 0.0000,  0.0000,  1.1064,  0.3250, -0.6468, -0.1998, -0.1286,
                -0.3099])
    """
    squeeze_first = all(t is None or t.dim() == d for t, d in ((k, 2), (gain, 2), (x, 2), (zi, 1)))
    _check_shared(k=k, x=x, gain=gain, zi=zi)
    batch = x.size(0) if x.dim() == 3 else 1
    for name, t, dims in (
        ("x", x, (2, 3)),
        ("k", k, (2, 3)),
        ("gain", gain, (2, 3)),
        ("zi", zi, (1, 2)),
    ):
        if t is None:
            continue
        if t.dim() not in dims:
            raise ValueError(f"{name} must be {dims[0]}D or {dims[1]}D, got {tuple(t.shape)}.")
        if t.dim() == dims[1] and t.size(0) != batch:
            raise ValueError(
                f"Batch size of {name} must match batch size of x, "
                f"got {name}: {t.size(0)}, x: {batch}"
            )
        if name != "zi" and t.size(-2) != x.size(-2):
            raise ValueError(
                f"{name} and x must have the same number of steps, "
                f"got {name}: {t.size(-2)}, x: {x.size(-2)}"
            )
    # Time goes into the batch dimension: one waveguide per step. A batched
    # coefficient makes the shared one batched, as wg2ss takes a batch or none.
    batched = k.dim() == 3 or (gain is not None and gain.dim() == 3)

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
        A, B, C, D = (t.unflatten(0, (batch, x.size(-2))) for t in (A, B, C, D))
    if x.size(-1) != B.size(-1):
        raise ValueError(f"x must have one column per input index, {B.size(-1)}, got {x.size(-1)}.")
    if zi is not None and zi.size(-1) != A.size(-1):
        raise ValueError(f"zi must have {A.size(-1)} states, got {zi.size(-1)}.")
    if x.dim() == 2:
        x = x.unsqueeze(0)
    out = state_space(A, x, B, C, D, zi=zi, unroll_factor=unroll_factor)
    return _squeeze_first_result(out, squeeze_first)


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
