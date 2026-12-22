"""Polynomial helpers for batched coefficient tensors."""

import torch
import torch.nn.functional as F
from torch import Tensor

from .utils import _check_inexact, _in_accumulation_dtype


@_in_accumulation_dtype
def polydiv(u: Tensor, v: Tensor) -> tuple[Tensor, Tensor]:
    r"""Divide polynomials, returning the quotient and the remainder.

    This performs long division of :math:`u(x)` by :math:`v(x)` along the last
    dimension, finding the quotient :math:`q(x)` and the remainder :math:`r(x)`
    with

    .. math::
        u(x) = q(x) v(x) + r(x), \quad \deg r < \deg v.

    Coefficients run from the highest degree down, as in :func:`numpy.polydiv`.

    Args:
        u (Tensor): dividend coefficients, of shape :math:`(*, M + 1)`, where
            :math:`*` is zero or more batch dimensions.
        v (Tensor): divisor coefficients, of shape :math:`(*, M' + 1)`. Its
            batch dimensions must broadcast with those of :attr:`u`. A zero
            leading coefficient ``v[..., 0]`` gives an infinite or NaN
            quotient.

    Returns:
        A tuple of two tensors, the quotient, of shape
        :math:`(*, M - M' + 1)`, and the remainder, of shape
        :math:`(*, M')`, which is empty when :math:`M' = 0`, :math:`*` being
        the broadcast batch dimensions.

    Raises:
        ValueError: if :attr:`u` or :attr:`v` is 0-D, :attr:`v` has no
            coefficient, :attr:`u` and :attr:`v` don't share a dtype and a
            device, :attr:`u` has an integer dtype, or :math:`M' > M`.

    See Also:
        - :func:`polymul`

    Note:
        Unlike :func:`numpy.polydiv`, this function keeps the remainder's
        leading zeros instead of trimming them.

    Example::

        >>> from philtorch.poly import polydiv
        >>> # x^3 - 3x^2 + 4 = (x - 1)(x^2 - 2x - 2) + 2
        >>> u = torch.tensor([1.0, -3.0, 0.0, 4.0])
        >>> v = torch.tensor([1.0, -1.0])
        >>> polydiv(u, v)
        (tensor([ 1., -2., -2.]), tensor([2.]))
    """
    if u.ndim < 1 or v.ndim < 1:
        raise ValueError(f"u and v must be at least 1D, got {tuple(u.shape)} and {tuple(v.shape)}")
    if v.size(-1) == 0:
        raise ValueError("v must have at least one coefficient.")
    _check_inexact(u=u, v=v)

    m = u.size(-1) - 1
    n = v.size(-1) - 1
    if n > m:
        raise ValueError(f"v's degree {n} must not exceed u's {m}")
    scale = v[..., 0].reciprocal()
    r = u
    q = []
    for k in range(0, m - n + 1):
        d = scale * r[..., k]
        q.append(d)
        # Out of place: the product above saved r[..., k] for its gradient.
        r = r - F.pad(d.unsqueeze(-1) * v, (k, m - n - k))

    r = r[..., m - n + 1 :]
    return torch.stack(q, dim=-1), r


@_in_accumulation_dtype
def polymul(a: Tensor, b: Tensor) -> Tensor:
    r"""Multiply polynomials, returning the coefficients of the product.

    This computes the product :math:`c(x) = a(x) b(x)` along the last
    dimension. The coefficients run from the highest degree down, as in
    :func:`numpy.polymul`; reversing both inputs reverses the output, so
    ascending coefficients multiply the same way. Integer coefficients give an
    exact integer product, on CPU only.

    Args:
        a (Tensor): coefficients of the first factor, of shape
            :math:`(*, M + 1)`, where :math:`*` is zero or more batch
            dimensions.
        b (Tensor): coefficients of the second factor, of shape
            :math:`(*, M' + 1)`. Its batch dimensions must broadcast with those
            of :attr:`a`.

    Returns:
        the coefficients of the product, of shape :math:`(*, M + M' + 1)`.

    Raises:
        ValueError: if :attr:`a` or :attr:`b` is 0-D, bool or has no
            coefficient, or :attr:`a` and :attr:`b` don't share a dtype and a
            device.

    See Also:
        - :func:`polydiv`

    Note:
        Unlike :func:`numpy.polymul`, this function keeps the product's
        leading zeros instead of trimming them.

    Example::

        >>> from philtorch.poly import polymul
        >>> # (x + 1)(x - 2) = x^2 - x - 2
        >>> polymul(torch.tensor([1.0, 1.0]), torch.tensor([1.0, -2.0]))
        tensor([ 1., -1., -2.])
    """
    if a.ndim < 1 or b.ndim < 1:
        raise ValueError(f"a and b must be at least 1D, got {tuple(a.shape)} and {tuple(b.shape)}")
    if a.size(-1) == 0 or b.size(-1) == 0:
        raise ValueError("a and b must have at least one coefficient.")
    _check_inexact(integers=True, a=a, b=b)

    # conv1d correlates, so the weights are flipped; the batch is one group each
    batch = torch.broadcast_shapes(a.shape[:-1], b.shape[:-1])
    n, m = a.size(-1), b.size(-1)
    if 0 in batch:  # conv1d takes no empty groups
        return F.pad(a.expand(*batch, n), (0, m - 1)) + F.pad(b.expand(*batch, m), (0, n - 1))
    x = a.expand(*batch, n).reshape(1, -1, n)
    w = b.expand(*batch, m).flip(-1).reshape(-1, 1, m)
    return F.conv1d(x, w, padding=m - 1, groups=w.size(0)).view(*batch, n + m - 1)
