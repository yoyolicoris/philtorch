"""Signal interpolation and band-limited resampling."""

import math
import numbers
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

from .. import _ssm
from .._ops import (
    _conv_input,
    _resample_gradient,
    _resample_setup_context,
    _tap_columns,
)
from ..utils import _accumulation_dtype, _as_int, _check_inexact
from .recur import linear_recurrence

# (precision in bits, passband_end) of libsoxr 0.1.3's presets, as its
# soxr_quality_spec returns them (LQ's is 1385 / 2048): not ported, it is LGPL.
_QUALITY_RECIPES: dict[str, tuple[int, float]] = {
    "LQ": (16, 0.67626953125),
    "MQ": (16, 0.9158810491765671),
    "HQ": (20, 0.9137436532733066),
    "VHQ": (28, 0.9113283198951663),
}


def _kaiser_design(bits: int, passband_end: float) -> tuple[float, float, int]:
    """(rolloff, beta, num_zeros) for soxr's precision and passband end.

    Kaiser's formulas (J. F. Kaiser, 1974), as in
    :func:`scipy.signal.kaiser_beta` and :func:`scipy.signal.kaiserord`.
    """
    # As soxr does, the attenuation is that of one bit beyond the precision.
    att = (bits + 1) * 20.0 * math.log10(2.0)
    rolloff = 0.5 * (passband_end + 1.0)
    beta = 0.1102 * (att - 8.7)  # for att > 50 dB, as every preset has
    # Half of kaiserord's length, for a transition pi (1 - passband_end) wide.
    half_taps = math.ceil((att - 7.95) / (2.285 * 2.0 * math.pi * (1.0 - passband_end)))
    num_zeros = math.ceil(half_taps * rolloff)
    return rolloff, beta, num_zeros


_QUALITY_PRESETS = {name: _kaiser_design(*recipe) for name, recipe in _QUALITY_RECIPES.items()}

# The most coefficients of the CPU path's dense kernel, p (q + taps).
_MAX_KERNEL = 2**22

_HAS_RESAMPLE_OP = hasattr(torch.ops.philtorch, "resample")


def _positive_int(value: Any, name: str) -> int:
    message = f"{name} must be a positive integer, got {value!r}"
    result = _as_int(value, message)
    if result < 1:
        raise ValueError(message)
    return result


def _as_param(value: Any, name: str) -> float | Tensor:
    """A finite float or a 0-D floating-point tensor, as a design parameter."""
    if isinstance(value, Tensor):
        if value.dim() != 0 or not value.is_floating_point():
            raise ValueError(
                f"{name} must be a real number or a 0-D floating-point tensor, "
                f"got a {value.dim()}-D tensor of {value.dtype}"
            )
        return value
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a real number, got {value!r}")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {float(value)}")
    return float(value)


def _cubic_coeff(
    x: Tensor, parallel_form: bool, scipy_padding: bool, unroll_factor: int | None
) -> Tensor:
    if not scipy_padding and x.shape[-1] == 1:
        # one sample reflects to a constant signal, whose coefficients are its
        # samples, as the B-splines sum to 1; its reflection has no period
        return x.clone()
    # The powers of r are real: computed in the real dtype, as a complex power runs
    # through log and exp.
    r_real = torch.tensor(3**0.5 - 2, device=x.device, dtype=x.dtype.to_real())
    r = r_real.to(x.dtype)

    if scipy_padding:
        # in scipy, a sequence [1, 2, 3] is mirrored to [3, 2, 1, 1, 2, 3, 3, 2, 1]
        signal = x
    else:
        # while in torch reflect padding, [1, 2, 3] is padded to [2, 1, 2, 3, 2],
        # a signal of period P = 2L - 2: the state before x[0] sums one period,
        # x[1], ..., x[L - 1], x[L - 2], ..., x[0], over all periods
        signal = torch.cat([x[..., 1:], x[..., :-1].flip(-1)], dim=-1)
    n = signal.shape[-1]
    powers = r_real ** torch.arange(n, device=x.device, dtype=r_real.dtype)
    causal_zi = signal @ powers.to(x.dtype)
    if not scipy_padding:
        causal_zi = causal_zi / (1 - r_real**n)

    if parallel_form:
        mirrored_x = torch.cat([x, x.flip(-1) if scipy_padding else x[..., :-1].flip(-1)], dim=-1)

        h = linear_recurrence(r, causal_zi, mirrored_x, unroll_factor=unroll_factor)
        causal_h, anticausal_h = h[..., : x.shape[-1]], h[..., -x.shape[-1] :].flip(-1)
        c = -6 * r / (1 - r * r) * (causal_h + anticausal_h - x)
    else:
        # causal inverse filtering
        h = linear_recurrence(r, causal_zi, x, unroll_factor=unroll_factor)
        if scipy_padding:
            zi = r / (r - 1) * h[..., -1]
        else:
            zi = -r / (1 - r * r) * (2 * h[..., -1] - x[..., -1])

        # anticausal inverse filtering
        c_flip = linear_recurrence(
            r, zi, h[..., :-1].flip(-1) * -r, unroll_factor=unroll_factor
        ).flip(-1)
        c = torch.cat([c_flip, zi.unsqueeze(-1)], dim=-1) * 6
    return c


def _cubic_spline_kernel(x: Tensor) -> Tensor:
    abs_x = x.abs()
    mask1 = abs_x <= 1
    mask2 = ~mask1 & (abs_x < 2)
    return torch.where(
        mask1,
        (4 - 6 * abs_x**2 + 3 * abs_x**3) / 6,
        torch.where(
            mask2,
            (2 - abs_x) ** 3 / 6,
            0.0,
        ),
    )


def cspline(
    x: Tensor,
    parallel_form: bool = True,
    scipy_padding: bool = False,
    lamb: float = 0.0,
    *,
    unroll_factor: int | None = None,
) -> Tensor:
    r"""Compute the cubic B-spline coefficients of signals.

    The coefficients come from recursive filtering, as in `B-Spline Signal
    Processing: Part II—Efficient Design and Applications`_ (Unser et al.,
    1993).

    Args:
        x (Tensor): signals, of shape :math:`(B, N)`, real or complex. A
            complex signal's coefficients are those of its real and imaginary
            parts.
        parallel_form (bool, optional): sum a causal and an anticausal filter
            if ``True``, or cascade them if ``False``; both give the same
            coefficients. Default: ``True``.
        scipy_padding (bool, optional): see :func:`cubic_spline`.
            Default: ``False``.
        lamb (float, optional): the smoothing coefficient; only ``0.0`` is
            implemented. Default: 0.0.
        unroll_factor (int, optional): as in
            :func:`~philtorch.lti.state_space_recursion`. Default: ``None``.

    Returns:
        the coefficients, of shape :math:`(B, N)`.

    Raises:
        ValueError: if :attr:`x` is not floating-point or complex, or
            :attr:`unroll_factor` is below 1.
        TypeError: if :attr:`unroll_factor` is not an integer.
        NotImplementedError: if :attr:`lamb` is not zero.

    .. _B-Spline Signal Processing\: Part II—Efficient Design and Applications:
        https://doi.org/10.1109/78.193221
    """
    _check_inexact(x=x)
    if lamb != 0.0:
        raise NotImplementedError(
            "Regularisation for cubic spline interpolation is not implemented."
        )
    # checked here, as one sample runs no recursion
    unroll_factor = _ssm.check_unroll_factor(unroll_factor)
    return _cubic_coeff(x, parallel_form, scipy_padding, unroll_factor)


def cubic_spline(
    x: Tensor,
    m: int,
    scipy_padding: bool = False,
    *,
    parallel_form: bool = True,
    lamb: float = 0.0,
    unroll_factor: int | None = None,
) -> Tensor:
    r"""Upsample signals by an integer factor with cubic B-spline interpolation.

    This interpolates :attr:`x` with cubic B-splines, as in `B-Spline Signal
    Processing: Part II—Efficient Design and Applications`_ (Unser et al.,
    1993), and evaluates the spline at :attr:`m` points per sample interval.
    The spline passes through the original samples; with
    :attr:`scipy_padding`, it does so only approximately for short signals.

    Args:
        x (Tensor): signals, of shape :math:`(B, N)`, real or complex. A
            complex signal is interpolated as its real and imaginary parts are.
        m (int): the upsampling factor, at least 1.
        scipy_padding (bool, optional): the boundary condition. If ``True``,
            the signal is extended by mirror symmetry as in
            :func:`scipy.signal.cspline1d`, and the output equals
            :func:`scipy.signal.cspline1d_eval` on the upsampled grid. If
            ``False``, it is extended like the ``'reflect'`` mode of
            :func:`torch.nn.functional.pad`. Default: ``False``.
        parallel_form (bool, optional): how the spline's coefficients are
            computed from :attr:`x`: as the sum of a causal and an anticausal
            filter if ``True``, or as their cascade if ``False``; both give
            the same result. Default: ``True``.
        lamb (float, optional): the smoothing coefficient; only ``0.0`` is
            implemented. Default: 0.0.
        unroll_factor (int, optional): as in
            :func:`~philtorch.lti.state_space_recursion`. Default: ``None``.

    Returns:
        the upsampled signals, of shape :math:`(B, (N - 1) m + 1)`. With
        ``m=1``, it is :attr:`x` itself.

    Raises:
        ValueError: if :attr:`m` is not an integer of at least 1, :attr:`x`
            is not floating-point or complex, :attr:`unroll_factor` is below
            1, :attr:`x` is not 2-D, or, for :attr:`m` above 1, :attr:`x` has
            fewer than 3 samples, 2 with :attr:`scipy_padding`.
        TypeError: if :attr:`unroll_factor` is not an integer.
        NotImplementedError: if :attr:`lamb` is not zero.

    Example::

        >>> from philtorch.lti import cubic_spline
        >>> # N = 16, m = 4: (N - 1) m + 1 = 61 points
        >>> t = torch.arange(16, dtype=torch.float64)
        >>> x = torch.cos(t / 3).unsqueeze(0)
        >>> y = cubic_spline(x, 4)
        >>> y.shape
        torch.Size([1, 61])
        >>> # every 4th point is a sample of x
        >>> x[:, :3]
        tensor([[1.0000, 0.9450, 0.7859]], dtype=torch.float64)
        >>> y[:, :9:4]
        tensor([[1.0000, 0.9450, 0.7859]], dtype=torch.float64)

    .. _B-Spline Signal Processing\: Part II—Efficient Design and Applications:
        https://doi.org/10.1109/78.193221
    """
    _check_inexact(x=x)
    m = _positive_int(m, "m")
    if x.dim() != 2:
        raise ValueError(f"Input signal x must be 2D (batch, time), got {x.shape}")
    # checked here too, as m = 1 returns without filtering
    unroll_factor = _ssm.check_unroll_factor(unroll_factor)
    if m == 1 and lamb == 0.0:  # cspline below raises for another lamb
        return x
    if m > 1 and x.size(1) < 3 - scipy_padding:
        raise ValueError(
            f"x must have at least {3 - scipy_padding} samples for m > 1"
            f"{' with scipy_padding' if scipy_padding else ''}, got {x.size(1)}"
        )

    c = cspline(
        x,
        parallel_form=parallel_form,
        scipy_padding=scipy_padding,
        lamb=lamb,
        unroll_factor=unroll_factor,
    )

    # the positions and the kernel are real, even for a complex x
    acc_real = _accumulation_dtype(x.dtype).to_real()
    kernel_idx = torch.arange(-2 * m, 2 * m, device=x.device, dtype=acc_real) / m
    kernel = _cubic_spline_kernel(kernel_idx.to(x.dtype.to_real()).reshape(4, m)).flip(0).T
    kernel = kernel.to(x.dtype)

    interped = F.conv1d(
        (
            torch.cat([c[:, :1], c, c[:, -2:].flip(-1)], dim=1).unsqueeze(1)
            if scipy_padding
            else F.pad(c.unsqueeze(1), (1, 2), mode="reflect")
        ),
        kernel.unsqueeze(1),
    ).mT.flatten(1, 2)
    return interped[..., : -(m - 1)]


def _cutoff(p: int, q: int, rolloff: float | Tensor) -> float | Tensor:
    """The cutoff c of the resampler for the rates q -> p."""
    return rolloff * p / q if p < q else rolloff


def _num_taps(p: int, q: int, rolloff: float, num_zeros: int) -> float:
    """The taps of one output of the resampler; inf when the cutoff underflows."""
    # The window is open, |t - n| < S = Z / c: with K = ceil(S), the taps
    # n = floor(t) - K .. floor(t) + K + 1 hold it, 2 K + 2 in all.
    c = _cutoff(p, q, rolloff)
    S = num_zeros / c if c > 0 else math.inf
    return 2 * math.ceil(S) + 2 if math.isfinite(S) else math.inf


def _polyphase_table(
    p: int,
    q: int,
    rolloff: float | Tensor,
    beta: float | Tensor,
    num_zeros: int,
    taps: int,
    device: torch.device,
) -> Tensor:
    """The (p, taps) float64 table of the resampler for rates q -> p.

    Output ``f p + i`` is ``sum_k table[i, k] x[q f + (i q) // p - K + k]``,
    with ``taps = 2 K + 2``, built on ``device`` and differentiable in tensor
    ``rolloff`` and ``beta``.
    """
    # Floats become device scalars by a fill, not a host-to-device copy, so that
    # a call can be captured in a CUDA graph.
    rolloff, beta = (
        v.to(device, torch.float64)
        if isinstance(v, Tensor)
        else torch.full((), v, dtype=torch.float64, device=device)
        for v in (rolloff, beta)
    )
    c = _cutoff(p, q, rolloff)
    frac = (((torch.arange(p, dtype=torch.int64, device=device) * q) % p).double() / p).unsqueeze(1)
    k = torch.arange(taps, dtype=torch.float64, device=device)
    # t - n = frac + K - k for the tap k of the phase starting at floor(t) - K.
    z = c * (frac + ((taps - 2) // 2 - k))
    inside = z.abs() < num_zeros
    # I0(beta sqrt(1 - u^2)) / I0(beta) from i0e, which can't overflow, even in
    # beta; the argument is 1 off the window, where sqrt's derivative is finite.
    arg = beta * torch.sqrt(torch.where(inside, 1 - (z / num_zeros) ** 2, 1.0))
    window = torch.special.i0e(arg) / torch.special.i0e(beta)
    window = window * torch.exp(arg.abs() - beta.abs())
    # sinc by hand: torch.sinc's second derivative is NaN at 0 (pytorch/pytorch#196703),
    # where z = 0 for every c (it is c times an integer).
    nonzero = z != 0
    z_pi = math.pi * torch.where(nonzero, z, 1.0)
    sinc = torch.where(nonzero, torch.sin(z_pi) / z_pi, 1.0)
    return torch.where(inside, c * sinc * window, 0.0)


def _polyphase_conv(x: Tensor, table: Tensor, q: int, out_len: int) -> Tensor:
    """Resample with one strided convolution, for devices without the op."""
    p, taps = table.shape
    xp, width, _ = _conv_input(x, p, q, taps, out_len)
    columns = _tap_columns(p, q, taps, table.device)
    kernel = table.new_zeros(p, width).scatter(1, columns, table)
    y = F.conv1d(xp, kernel.unsqueeze(1), stride=q)
    return y.mT.flatten(1)[:, :out_len]


class _Resample(torch.autograd.Function):
    """The CUDA op in eager mode, with ``jvp`` and ``vmap``.

    Compiled code calls the op, whose autograd shares ``_resample_gradient``.
    """

    @staticmethod
    def forward(x: Tensor, table: Tensor, q: int, out_len: int) -> Tensor:
        return torch.ops.philtorch.resample(x, table, q, out_len)

    @staticmethod
    def setup_context(ctx, inputs, output):
        _resample_setup_context(ctx, inputs, output)
        ctx.save_for_forward(*inputs[:2])
        # Inputs without a tangent reach the jvp as None, not zeros, so that it
        # skips their term; so does an output without a gradient reach backward.
        ctx.set_materialize_grads(False)

    @staticmethod
    def backward(ctx, grad):
        if grad is None:  # no gradient reached the output; see setup_context
            return None, None, None, None
        return _resample_gradient(_Resample.apply, ctx, grad)

    @staticmethod
    def jvp(ctx, dx, dtable, *_):
        # Bilinear in (x, table): one call per tangent.
        x, table = ctx.saved_tensors
        rest = (ctx.q, ctx.out_len)
        if dtable is None:
            return _Resample.apply(dx, table, *rest)
        tangent = _Resample.apply(x, dtable, *rest)
        return tangent if dx is None else tangent + _Resample.apply(dx, table, *rest)

    @staticmethod
    def vmap(info, in_dims, x, *params):
        if in_dims[1] is not None:
            raise NotImplementedError("resample: vmap over rolloff or beta is not supported")
        x = x.movedim(in_dims[0], 0)
        V, B, T = x.shape
        y = _Resample.apply(x.reshape(V * B, T), *params)
        return y.reshape(V, B, params[-1]), 0


def resample(
    x: Tensor,
    orig_freq: int,
    new_freq: int,
    quality: str | None = "HQ",
    *,
    rolloff: float | Tensor | None = None,
    beta: float | Tensor | None = None,
    num_zeros: int | None = None,
) -> Tensor:
    r"""Resample signals between two sampling rates with a Kaiser-sinc filter.

    This low-passes and interpolates each signal with a sinc of cutoff
    :math:`\rho` times the lower Nyquist frequency, under a Kaiser window of
    shape :math:`\beta` over :math:`Z` zero crossings per side, as in
    `A flexible sampling-rate conversion method`_ (Smith and Gossett, 1984). The
    filter also acts at equal rates, where it low-passes at :math:`\rho` times
    the Nyquist frequency. ``torch.float32`` accumulation may miss the precision
    targets of ``'HQ'`` and ``'VHQ'``: use ``torch.float64`` for them.

    Derivatives of any order exist in :attr:`x`, and in :attr:`rolloff` and
    :attr:`beta` when they are 0-D tensors.

    Args:
        x (Tensor): signals, of shape :math:`(B, N)`.
        orig_freq (int): the sampling rate of :attr:`x`, a positive integer.
        new_freq (int): the sampling rate of the output, a positive integer.
        quality (str or None, optional): filter design preset, from
            ``libsoxr``'s targets (the outputs are not bit-identical to
            soxr's), with the parameters :math:`\rho`, :math:`\beta` and
            :math:`Z`:

            - ``'LQ'``: 16-bit precision (:math:`\rho = 0.8381`,
              :math:`\beta \approx 10.32`, :math:`Z = 18`);
            - ``'MQ'``: 16-bit precision (:math:`\rho = 0.9579`,
              :math:`\beta \approx 10.32`, :math:`Z = 76`);
            - ``'HQ'``: 20-bit precision (:math:`\rho = 0.9569`,
              :math:`\beta \approx 12.97`, :math:`Z = 92`);
            - ``'VHQ'``: 28-bit precision (:math:`\rho = 0.9557`,
              :math:`\beta \approx 18.28`, :math:`Z = 126`);
            - ``None``: require explicit :attr:`rolloff`, :attr:`beta` and
              :attr:`num_zeros`.

            Explicit :attr:`rolloff`, :attr:`beta` or :attr:`num_zeros`
            override the preset's values. Default: ``'HQ'``.
        rolloff (float or Tensor, optional): the filter cutoff
            :math:`\rho \in (0, 1]` as a fraction of the lower Nyquist
            frequency. Default: ``None``, the preset's.
        beta (float or Tensor, optional): the Kaiser window shape parameter
            :math:`\beta \ge 0`; a tensor's sign is ignored. Default:
            ``None``, the preset's.
        num_zeros (int, optional): the number of zero-crossings
            :math:`Z \ge 1` per side of the sinc mainlobe. Default:
            ``None``, the preset's.

    Returns:
        the resampled signals, of shape
        :math:`(B, \lceil N \cdot \text{new\_freq} / \text{orig\_freq} \rceil)`.

    Raises:
        ValueError: if :attr:`x` is not a 2-D floating-point tensor, if
            :attr:`orig_freq` or :attr:`new_freq` is not a positive integer,
            if :attr:`quality` is unknown or ``None`` without all of
            :attr:`rolloff`, :attr:`beta` and :attr:`num_zeros`, if
            :attr:`rolloff` or :attr:`beta` is neither a finite real number
            nor a 0-D floating-point tensor, if :attr:`rolloff` is not in
            :math:`(0, 1]`, :attr:`beta` is a negative number, or
            :attr:`num_zeros` is not an integer of at least 1, or if the
            filter would hold more than :math:`2^{22}` coefficients: raise
            :attr:`rolloff`, lower :attr:`num_zeros`, or approximate the ratio.
        NotImplementedError: on CUDA, if :attr:`x` is not ``torch.float16``,
            ``torch.bfloat16``, ``torch.float32`` or ``torch.float64``, which
            the kernel takes.

    Note:
        Unlike :func:`scipy.signal.resample`, which takes the number of output
        samples and treats the signal as periodic, this function takes the two
        sampling rates, and samples outside :attr:`x` count as zero.

    Note:
        A tensor :attr:`rolloff` costs a host sync and a graph break under
        :func:`torch.compile`, as its value sets the number of taps, which its
        gradient holds fixed.

    Example::

        >>> from philtorch.lti import resample
        >>> # 10 ms of a 1 kHz sine, 44100 Hz to 48000 Hz, the default 'HQ'
        >>> t = torch.arange(441, dtype=torch.float64)
        >>> x = torch.sin(2 * torch.pi * 10 * t / 441).unsqueeze(0)
        >>> y = resample(x, 44100, 48000)
        >>> y.shape
        torch.Size([1, 480])
        >>> y[:, :4]
        tensor([[0.0015, 0.1267, 0.2628, 0.3791]], dtype=torch.float64)
        >>> # the same, with the shorter 'LQ' filter
        >>> y = resample(x, 44100, 48000, quality="LQ")
        >>> y[:, :4]
        tensor([[0.0059, 0.1231, 0.2645, 0.3798]], dtype=torch.float64)

    .. _A flexible sampling-rate conversion method:
        https://doi.org/10.1109/ICASSP.1984.1172555
    """
    if x.dim() != 2:
        raise ValueError(f"x must be 2D (B, N), got {x.dim()}D")
    if not x.is_floating_point():
        raise ValueError(f"x must be a floating-point tensor, got {x.dtype}")

    orig = _positive_int(orig_freq, "orig_freq")
    new = _positive_int(new_freq, "new_freq")
    # Euclid's algorithm, as torch.compile can't fold math.gcd on Python 3.15
    # (PyTorch 2.15).
    gcd, rest = orig, new
    while rest:
        gcd, rest = rest, gcd % rest
    orig, new = orig // gcd, new // gcd

    if quality is not None and not (isinstance(quality, str) and quality in _QUALITY_PRESETS):
        valid = ", ".join(repr(k) for k in _QUALITY_PRESETS)
        raise ValueError(f"quality must be one of {{{valid}}} or None, got {quality!r}")
    preset = _QUALITY_PRESETS.get(quality, (None, None, None))
    if quality is None and any(v is None for v in (rolloff, beta, num_zeros)):
        raise ValueError("when quality is None, rolloff, beta and num_zeros must all be given")
    rolloff = preset[0] if rolloff is None else _as_param(rolloff, "rolloff")
    # The filter's length follows rolloff's value: a sync for a CUDA tensor.
    rolloff_value = float(rolloff.detach() if isinstance(rolloff, Tensor) else rolloff)
    if not 0.0 < rolloff_value <= 1.0:
        raise ValueError(f"rolloff must be in (0, 1], got {rolloff_value}")
    beta = preset[1] if beta is None else _as_param(beta, "beta")
    if not isinstance(beta, Tensor) and beta < 0.0:
        raise ValueError(f"beta must be non-negative, got {beta}")
    num_zeros = preset[2] if num_zeros is None else _positive_int(num_zeros, "num_zeros")

    taps = _num_taps(new, orig, rolloff_value, num_zeros)
    if new * (orig + taps) > _MAX_KERNEL:
        raise ValueError(
            f"the filter for the reduced rates {orig} -> {new} needs {new} phases of "
            f"{taps} taps spanning {orig + taps} inputs, more than 2**22 coefficients: "
            "raise rolloff or lower num_zeros for fewer taps, or approximate the ratio, "
            "e.g. f = Fraction(new_freq, orig_freq).limit_denominator(1000), then "
            "resample(x, f.denominator, f.numerator)"
        )

    out_len = -(-x.size(1) * new // orig)
    dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    # The table, built at each call in float64 on x's device (on the CPU for MPS,
    # which has no float64), so that gradients reach tensor parameters.
    device = torch.device("cpu") if x.device.type == "mps" else x.device
    table = _polyphase_table(new, orig, rolloff, beta, num_zeros, taps, device)
    table = table.to(device=x.device, dtype=dtype)
    if x.is_cuda and _HAS_RESAMPLE_OP:
        if x.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            raise NotImplementedError(
                f"resample's CUDA kernel takes float16, bfloat16, float32 and float64, "
                f"got {x.dtype}"
            )
        # Dynamo can't trace an autograd.Function with a jvp: compiled code
        # calls the registered op, whose autograd is the same transpose.
        apply = torch.ops.philtorch.resample if torch.compiler.is_compiling() else _Resample.apply
        return apply(x, table, orig, out_len)
    return _polyphase_conv(x.to(dtype), table, orig, out_len).to(x.dtype)
