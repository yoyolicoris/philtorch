"""Conversions between the forms of time-invariant filters."""

import math
from collections.abc import Sequence
from functools import reduce
from itertools import accumulate, combinations, groupby

import torch
import torch.nn.functional as F
from torch import Tensor

from .. import _ssm
from ..mat import _confluent_vandermonde, companion
from ..poly import polymul
from ..utils import (
    _REAL_DTYPES,
    _abs_squared,
    _as_index,
    _check_inexact,
    _check_integer,
    _check_shared,
    _in_accumulation_dtype,
)

_RTYPES = ("max", "maximum", "min", "minimum", "avg", "mean")


def _check_sos(sos: Tensor) -> None:
    if sos.dim() != 2:
        raise ValueError(
            "Sections sos must be 2D: (K, 5) for one cascade, or (S, 5) with a "
            f"batch_index for one per row, got shape {tuple(sos.shape)}."
        )
    if sos.size(-1) != 5:
        raise ValueError(f"The last dimension of sos must be 5, got {sos.size(-1)}.")
    if sos.size(-2) == 0:
        raise ValueError("sos must have at least one section.")


def _sections_by_row(
    sos: Tensor, batch_index: Tensor, batch_size: int | None = None
) -> tuple[Tensor, Tensor, Tensor]:
    """Group flat sections by their row, keeping their listed order in each.

    Args:
        sos: the sections, (S, 5), checked by :func:`_check_sos`.
        batch_index: the row of each section, (S,).
        batch_size: the number of rows B; ``None`` takes max(batch_index) + 1.

    Returns:
        The sections padded with identity sections [1, 0, 0, 0, 0] to
        (B, K, 5), K being the most sections of a row; each row's number of
        sections, (B,); and each section's place in the padded rows flattened
        to (B * K,), (S,).

    Raises:
        ValueError: if ``batch_index`` is not of shape (S,), not int32 or int64,
            not on sos's device, or out of range.
    """
    S = sos.size(0)
    if batch_index.shape != (S,):
        raise ValueError(f"batch_index must be of shape ({S},), got {tuple(batch_index.shape)}.")
    if batch_index.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"batch_index must be int32 or int64, got {batch_index.dtype}.")
    if batch_index.device != sos.device:
        raise ValueError(
            f"batch_index must be on sos's device, {sos.device}, got {batch_index.device}."
        )
    if (batch_index < 0).any():
        raise ValueError("batch_index must not be negative.")
    if batch_size is None:
        batch_size = int(batch_index.max()) + 1
    elif (batch_index >= batch_size).any():
        raise ValueError(f"batch_index must be from 0 to B - 1 = {batch_size - 1}.")
    batch_index = batch_index.long()
    counts = torch.bincount(batch_index, minlength=batch_size)
    K = int(counts.max())
    order = torch.argsort(batch_index, stable=True)
    rows = batch_index[order]
    position = torch.arange(S, device=sos.device) - (counts.cumsum(0) - counts)[rows]
    place = torch.empty_like(order).index_copy_(0, order, rows * K + position)
    identity = sos.new_tensor([1.0, 0.0, 0.0, 0.0, 0.0]).expand(batch_size * K, 5)
    padded = identity.index_copy(0, place, sos).view(batch_size, K, 5)
    return padded, counts, place


def _tree_prod(polys: Tensor, length: int | None = None) -> Tensor:
    """Multiply the polynomials along dimension -2 in batched products.

    ``polys`` is of shape (..., P, d + 1), P >= 1, in ascending powers, and the
    result of shape (..., P * d + 1), or its first ``length`` coefficients,
    truncated after each level, if given. There are ceil(log2 P) levels of
    products of pairs, an odd P padded with the polynomial 1.
    """

    def halve(polys: Tensor, _) -> Tensor:
        if polys.size(-2) % 2:
            one = F.pad(torch.ones_like(polys[..., :1, :1]), (0, polys.size(-1) - 1))
            polys = torch.cat([polys, one], -2)
        return polymul(polys[..., 0::2, :], polys[..., 1::2, :])[..., :length]

    P, d = polys.size(-2), polys.size(-1) - 1
    end = P * d + 1 if length is None else length
    return reduce(halve, range((P - 1).bit_length()), polys)[..., 0, :end]


def _as_batch(**named: Tensor | None) -> tuple[list[Tensor | None], bool]:
    """Make 1-D and 2-D arguments 2-D with one shared batch size.

    ``None`` arguments are left out of the checks and come back as ``None``.
    Returns the arguments and whether any of them was batched.
    """
    given = {name: t for name, t in named.items() if t is not None}
    for name, t in given.items():
        if t.dim() not in (1, 2):
            raise ValueError(f"{name} must be 1D or 2D, got {tuple(t.shape)}.")
    sizes = [t.size(0) for t in given.values() if t.dim() == 2]
    # compared, not put in a set: hashing a symbolic size specialises it
    if any(n != sizes[0] for n in sizes):
        batched_names = ", ".join(name for name, t in given.items() if t.dim() == 2)
        raise ValueError(f"Batched {batched_names} must share a batch size, got {sizes}.")
    batched = bool(sizes)
    B = sizes[0] if sizes else 1
    tensors = [
        None if t is None else t.unsqueeze(0).expand(B, -1) if t.dim() == 1 else t
        for t in named.values()
    ]
    return tensors, batched


def _reduce_groups(p: Tensor, label: Tensor, rtype: str) -> Tensor:
    """Give each root the value of its group.

    ``label`` holds the group of each root of ``p``, both of shape (B, M), as
    a position from 0 to M - 1. The result has ``p``'s shape: each root's group
    value by ``rtype``.
    """

    # The groups' values land at their labels, which they all read back.
    # Workaround of an upstream bug: with include_self=False, the backward of
    # "amin" and "amax" still splits the gradient with the base wherever the
    # base equals the result, so the base is NaN, which equals nothing.
    def by_group(t: Tensor, reduce: str) -> Tensor:
        base = torch.full_like(t, torch.nan)
        return base.scatter_reduce(-1, label, t, reduce, include_self=False).gather(-1, label)

    if rtype in ("avg", "mean"):
        # CUDA's scatter_reduce takes no complex tensors
        if p.is_complex():
            return torch.complex(by_group(p.real, "mean"), by_group(p.imag, "mean"))
        return by_group(p, "mean")
    reduce = "amin" if rtype in ("min", "minimum") else "amax"
    if not p.is_complex():
        return by_group(p, reduce)
    # Compare by the real part, then by the imaginary parts of the roots of
    # that real part.
    real = by_group(p.real, reduce)
    tied = torch.where(p.real == real, p.imag, torch.inf if reduce == "amin" else -torch.inf)
    return torch.complex(real, by_group(tied, reduce))


def _group_roots(
    roots: Tensor, tol: float, live: Tensor | None = None
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Group the roots within ``tol`` of each other, directly or through a
    chain of such roots.

    ``roots`` is of shape (B, M), M >= 1. A boolean ``live`` of that shape
    keeps the roots where it is ``False`` apart from the others: they group
    only among themselves. Returns the group of each root, the
    position of its first root, of shape (B, M), and the batch index, the
    position of the first root and the number of roots of each group, of
    shape (G), the groups in row order.
    """
    real = roots.dtype.to_real()
    near = (roots.unsqueeze(-1) - roots.unsqueeze(-2)).abs() <= tol
    if live is not None:
        near &= live.unsqueeze(-1) == live.unsqueeze(-2)
    near = near.to(real)
    # each squaring doubles the length of the chains linked
    steps = range((roots.size(-1) - 1).bit_length())
    same = reduce(lambda c, _: (c @ c > 0).to(real), steps, near) > 0
    label = same.to(torch.int8).argmax(-1)
    M = roots.size(-1)
    rows = torch.arange(roots.size(0), device=roots.device).unsqueeze(-1)
    group, multiplicity = (rows * M + label).unique(return_counts=True)
    return label, group // M, group % M, multiplicity


@_in_accumulation_dtype
def sos2tf(sos: Tensor, batch_index: Tensor | None = None) -> tuple[Tensor, Tensor]:
    r"""Convert second-order sections to transfer function coefficients.

    This multiplies the sections' numerators and denominators,

    .. math::
        H(z) = \prod_{l=1}^{K}
            \frac{b_{l0} + b_{l1} z^{-1} + b_{l2} z^{-2}}
                 {1 + a_{l1} z^{-1} + a_{l2} z^{-2}}
            = \frac{b_0 + b_1 z^{-1} + \cdots + b_{2K} z^{-2K}}
                   {1 + a_1 z^{-1} + \cdots + a_{2K} z^{-2K}}.

    With :attr:`batch_index`, each filter is the product of its own sections,
    in the order they are listed, and :math:`K` in the shapes below is the
    most sections of a filter: the coefficients of a filter of fewer
    sections end in zeros, and a filter without a section is 1.
    An integer :attr:`sos` gives exact integer coefficients, on CPU only.

    Args:
        sos (Tensor): the sections, of shape :math:`(K, 5)` for one cascade,
            :math:`K \ge 1`, or :math:`(S, 5)` with :attr:`batch_index`,
            :math:`S \ge 1`. Each row is one section,
            :math:`b_{l0}, b_{l1}, b_{l2}, a_{l1}, a_{l2}`, :math:`l` being its
            place in its cascade, as in :func:`~philtorch.lti.sosfilt`.
        batch_index (Tensor, optional): the filter each section belongs to,
            of shape :math:`(S)`. Sections with the same value are multiplied
            in the order they are listed; they need not be consecutive. The
            filters are numbered 0 to :math:`B - 1`, :math:`B` being the
            largest value plus 1. Default: ``None``, one cascade of all the
            sections.

    Returns:
        the numerator :math:`b`, of shape :math:`(2K + 1)`, and the
        denominator :math:`a` without its leading 1, of shape :math:`(2K)`,
        both of :attr:`sos`'s dtype and in ascending powers of :math:`z^{-1}`.
        With :attr:`batch_index`, of shapes :math:`(B, 2K + 1)` and
        :math:`(B, 2K)`.

    Raises:
        ValueError: if :attr:`sos` is not 2-D, its last dimension is not 5, it
            has no section or it is bool, or :attr:`batch_index` is not of
            shape :math:`(S)`, not ``torch.int32`` or ``torch.int64``, not on
            :attr:`sos`'s device, or negative.

    See Also:
        - :func:`tf2sos`

    Example::

        >>> from philtorch.lti import sos2tf
        >>> # (1 + z^-1) / (1 - 0.5 z^-1), then (1 - z^-1) / (1 + 0.5 z^-1)
        >>> sos = torch.tensor([[1.0, 1.0, 0.0, -0.5, 0.0],
        ...                     [1.0, -1.0, 0.0, 0.5, 0.0]])
        >>> b, a = sos2tf(sos)
        >>> b
        tensor([ 1.,  0., -1.,  0.,  0.])
        >>> a
        tensor([ 0.0000, -0.2500,  0.0000,  0.0000])
        >>> # the same sections as two filters of one section each
        >>> b, a = sos2tf(sos, torch.tensor([0, 1]))
        >>> b
        tensor([[ 1.,  1.,  0.],
                [ 1., -1.,  0.]])
        >>> a
        tensor([[-0.5000,  0.0000],
                [ 0.5000,  0.0000]])
    """
    _check_sos(sos)
    _check_inexact(integers=True, sos=sos)
    if batch_index is not None:
        sos = _sections_by_row(sos, batch_index)[0]
    both = _tree_prod(torch.stack((sos[..., :3], F.pad(sos[..., 3:], (1, 0), value=1)), -3))
    return both[..., 0, :], both[..., 1, 1:]


def sos2ss(sos: Tensor, batch_index: Tensor | None = None) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    r"""Convert second-order sections to one state-space model.

    The model is the cascade of the sections, each in transposed direct form
    II. Its :math:`2K` states are the sections' states in order: the
    :math:`(K, 2)` states of :func:`~philtorch.lti.sosfilt`, flattened.

    With :attr:`batch_index`, each filter is the cascade of its own sections,
    in the order they are listed, and :math:`K` in the shapes below is the
    most sections of a filter: a filter of fewer sections ends in sections
    of gain 1, whose states stay zero from a zero state, and a filter
    without a section is a gain of 1.
    An integer :attr:`sos` gives an exact integer model.

    Args:
        sos (Tensor): the sections, of shape :math:`(K, 5)` for one cascade,
            :math:`K \ge 1`, or :math:`(S, 5)` with :attr:`batch_index`,
            :math:`S \ge 1`, as in :func:`sos2tf`.
        batch_index (Tensor, optional): the filter each section belongs to,
            of shape :math:`(S)`, as in :func:`sos2tf`. Default: ``None``,
            one cascade of all the sections.

    Returns:
        the matrices :math:`A`, :math:`B`, :math:`C` and :math:`D` of
        :func:`~philtorch.lti.state_space`, of :attr:`sos`'s dtype, for a
        scalar input and output. With :attr:`batch_index` they are of shapes
        :math:`(\text{batch}, 2K, 2K)`, :math:`(\text{batch}, 2K)`,
        :math:`(\text{batch}, 2K)` and :math:`(\text{batch})`,
        :math:`\text{batch}` being the largest value of :attr:`batch_index`
        plus 1, and without it of shapes :math:`(2K, 2K)`, :math:`(2K)`,
        :math:`(2K)` and :math:`()`.

    Raises:
        ValueError: if :attr:`sos` or :attr:`batch_index` is invalid, as in
            :func:`sos2tf`.

    See Also:
        - :func:`~philtorch.lti.state_space`
        - :func:`cascade_ss`: combine models in cascade into one.

    Example::

        >>> from philtorch.lti import sos2ss, sosfilt, state_space
        >>> # (1 + z^-1) / (1 - 0.5 z^-1), then (1 - z^-1) / (1 + 0.5 z^-1)
        >>> sos = torch.tensor([[1.0, 1.0, 0.0, -0.5, 0.0],
        ...                     [1.0, -1.0, 0.0, 0.5, 0.0]])
        >>> A, B, C, D = sos2ss(sos)
        >>> A.shape
        torch.Size([4, 4])
        >>> x = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
        >>> state_space(A, x, B, C, D)
        tensor([[ 1.0000,  0.0000, -0.7500,  0.0000]])
        >>> sosfilt(sos, x)
        tensor([[ 1.0000,  0.0000, -0.7500,  0.0000]])
    """
    _check_sos(sos)
    _check_inexact(integers=True, sos=sos)
    if batch_index is not None:
        sos = _sections_by_row(sos, batch_index)[0]
    return _sos2ss(sos)


@_in_accumulation_dtype
def _sos2ss(sos: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """The cascade of sections (..., K, 5) as one model: A (..., 2K, 2K), B and C
    (..., 2K), D (...), each section in transposed direct form II."""
    _, a, B, D = _ssm.direct_form(sos[..., :3], sos[..., 3:])
    C = F.pad(torch.ones_like(B[..., :1]), (0, 1))
    models = zip(
        companion(a).mT.unbind(-3),
        B.unsqueeze(-1).unbind(-3),
        C.unsqueeze(-2).unbind(-3),
        D[..., None, None].unbind(-3),
    )
    A, B, C, D = _cascade([*models])
    return A, B[..., 0], C[..., 0, :], D[..., 0, 0]


def _times_tridiagonal(v: Tensor, diag: Tensor, sub: Tensor, sup: Tensor) -> Tensor:
    """Return ``v @ M`` for the tridiagonal ``M`` given by its three diagonals,
    whose batch dimensions broadcast with those of ``v``."""
    diag, sub, sup = diag[..., None, :], sub[..., None, :], sup[..., None, :]
    out = v * diag
    out[..., :-1].addcmul_(v[..., 1:], sub)
    out[..., 1:].addcmul_(v[..., :-1], sup)
    return out


_Indices = tuple[Tensor, Tensor, Tensor, Tensor, Tensor]


def _waveguide_indices(
    k: Tensor,
    right_in_idx: Tensor | int | None,
    left_in_idx: Tensor | int | None,
    out_idx: Tensor | int | None,
    right_out_idx: Tensor | int | None,
    left_out_idx: Tensor | int | None,
) -> _Indices:
    """Check the dtype of ``k`` and :func:`wg2ss`'s indices for its chain, and return
    each index as a long tensor of junctions, negative ones counted from junction S,
    and empty for ``None``; when the three output indices are ``None``, ``out`` has
    every junction."""
    if k.dtype not in _REAL_DTYPES:
        raise ValueError(f"k must be float16, bfloat16, float32 or float64, got {k.dtype}.")
    S = k.size(-1) - 1
    indices = []
    for name, idx, low, high in (
        ("right_in_idx", right_in_idx, 0, S - 1),
        ("left_in_idx", left_in_idx, 1, S),
        ("out_idx", out_idx, 0, S),
        ("right_out_idx", right_out_idx, 1, S),
        ("left_out_idx", left_out_idx, 0, S - 1),
    ):
        if idx is None:
            indices.append(k.new_empty(0, dtype=torch.long))
            continue
        if not isinstance(idx, Tensor):
            if (value := _as_index(idx)) is None:
                raise ValueError(f"{name} must be an integer or a 1-D integer tensor, got {idx!r}.")
            idx = k.new_tensor([value], dtype=torch.long)
        if idx.dim() != 1:
            raise ValueError(f"{name} must be 1D, got {tuple(idx.shape)}.")
        _check_integer(name, idx)
        if idx.device != k.device:
            raise ValueError(f"{name} must be on k's device, {k.device}, got {idx.device}.")
        # long first: PyTorch compares no unsigned type wider than 8 bits on CPU
        idx = idx.long()
        idx = torch.where(idx < 0, idx + S + 1, idx)  # negative: from junction S, as in Python
        if ((idx < low) | (idx > high)).any():
            raise ValueError(
                f"{name} must be from {low} to {high}, or {low - S - 1} to {high - S - 1}."
            )
        indices.append(idx)
    right_in, left_in, out, right_out, left_out = indices
    if out_idx is None and right_out_idx is None and left_out_idx is None:
        out = torch.arange(S + 1, device=k.device)
    return right_in, left_in, out, right_out, left_out


def _transmission(k: Tensor, normalised: bool) -> tuple[Tensor, Tensor]:
    """Return the transmission coefficients ``rr``, from f_{j-1}^+ into f_j^+, and
    ``ll``, from f_j^- into f_{j-1}^-, of the junctions j, each ``(..., S + 1)``.

    With ``normalised``, both are c_j at the inner junctions, ``ll`` is 1 - k_0 at
    junction 0, where the wave variable is read with it in both forms and it meets no
    wave in A, and the entries that nothing reads are 0.
    """
    if not normalised:
        return 1 + k, 1 - k
    # One square root for both, so that an infinite derivative of c_j is not split
    # over two square roots that cancel to NaN.
    rr = F.pad((1 - k[..., 1:-1].square()).sqrt(), (1, 1))
    return rr, torch.cat([1 - k[..., :1], rr[..., 1:]], -1)


def _waveguide_outputs(k: Tensor, ll: Tensor, indices: _Indices) -> Tensor:
    """Return the matrix of shape ``(..., P, 2S)`` that reads the outputs at
    ``indices`` from the waves in the sections, (f_0^+, ..., f_{S-1}^+, f_0^-, ...,
    f_{S-1}^-), with ``ll`` from :func:`_transmission`."""
    S = k.size(-1) - 1
    _, _, out, right_out, left_out = indices

    # Columns j and S + 1 + j hold the waves that arrive at junction j, f_{j-1}^+
    # and f_j^-. Columns 0 and 2S + 1, f_{-1}^+ and f_S^- from beyond the ends, are
    # cropped.
    order = torch.cat([out, right_out, left_out])
    q = torch.arange(order.numel(), device=k.device)
    Y = k.new_zeros(*k.shape[:-1], order.numel(), 2 * S + 2)
    Y[..., q[: out.numel()], out] = (1 + k)[..., out]
    Y[..., q[: out.numel()], S + 1 + out] = ll[..., out]
    Y[..., q[out.numel() :], torch.cat([right_out, S + 1 + left_out])] = 1
    return Y[..., 1 : 2 * S + 1]


@_in_accumulation_dtype
def _native_model(
    k: Tensor, gain: Tensor, indices: _Indices, normalised: bool
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Return A, B, C and D, which is zero, of the chain read and written at every
    junction on every step."""
    S = k.size(-1) - 1
    batch = torch.broadcast_shapes(k.shape[:-1], gain.shape[:-1])
    gain = gain.expand(*batch, S)
    rr, ll = _transmission(k, normalised)
    # The state is the waves that enter the sections, (f_0^+, ..., f_{S-1}^+,
    # f_0^-, ..., f_{S-1}^-): f_j^+ enters section j, between junctions j and j + 1,
    # at junction j and f_j^- at junction j + 1. A has four diagonals, written at
    # once, so that the backward gathers them from the gradient once.
    section = torch.arange(S, device=k.device)
    rows = torch.cat([section[1:], section, S + section, S + section[:-1]])
    cols = torch.cat([section[:-1], S + section, section, S + section[1:]])
    A = k.new_zeros(*batch, 2 * S, 2 * S)
    A[..., rows, cols] = torch.cat(
        [
            gain[..., 1:] * rr[..., 1:S],
            -gain * k[..., :-1],
            gain * k[..., 1:],
            gain[..., :-1] * ll[..., 1:S],
        ],
        -1,
    )
    # Each input enters the state of its wave, scaled by that section's gain.
    right_in, left_in = indices[:2]
    state = torch.cat([right_in, S + left_in - 1])  # the state entry each input enters
    B = torch.cat([gain, gain], -1)[..., None] * F.one_hot(state, 2 * S).T.to(k.dtype)
    C = _waveguide_outputs(k.expand(*batch, S + 1), ll, indices)
    return A, B, C, k.new_zeros(*batch, C.size(-2), state.numel())


@_in_accumulation_dtype
def _half_model(
    k: Tensor,
    gain1: Tensor,
    gain2: Tensor,
    first: Tensor,
    indices: _Indices,
    normalised: bool,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Return A, B, C and D of the chain read and written at each junction on every
    other step, two steps of the chain to one of the model.

    The junctions of parity ``first``, 0 or 1, broadcasting with the batch dimensions
    of ``k``, scatter at the first of the two steps, the others at the second.
    ``gain1`` and ``gain2``, ``(..., S)``, are the gains of the waves that enter their
    sections at the first and at the second step. State entry j is the wave in section
    j, between junctions j and j + 1, that arrives at whichever of the two has parity
    ``first``: f_j^- if j has that parity, and f_j^+ otherwise.
    """
    S = k.size(-1) - 1
    right_in, left_in, out, right_out, left_out = indices
    state = torch.cat([right_in, left_in - 1])  # the state entry each input enters
    order = torch.cat([out, right_out, left_out])
    batch = torch.broadcast_shapes(k.shape[:-1], gain1.shape[:-1], gain2.shape[:-1], first.shape)
    gain1, gain2 = gain1.expand(*batch, S), gain2.expand(*batch, S)
    first = first.expand(batch)[..., None]

    # The junction's matrix [[rr, lr], [rl, ll]] takes the waves that arrive at
    # junction j, f_{j-1}^+ and f_j^-, to those that leave it.
    rr, ll = _transmission(k, normalised)
    # A scatter matrix takes the waves arriving at the junctions of one step to the
    # waves after their next section. It is tridiagonal, kept as its diagonals,
    # of which the first dimension is the step; A, the product of the two, is
    # pentadiagonal.
    mask = torch.arange(S + 1, device=k.device) % 2 == first
    mask = torch.stack([mask, ~mask])
    gain = torch.stack([gain1, gain2])
    diag = gain * torch.where(mask[..., 1:], k[..., 1:], -k[..., :-1])
    sub = gain[..., 1:] * (rr * mask)[..., 1:S]
    sup = gain[..., :-1] * (ll * mask)[..., 1:S]
    (d1, d2), (l1, l2), (u1, u2) = diag, sub, sup
    pad_sub, pad_sup = F.pad(sub, (1, 1)), F.pad(sup, (1, 1))
    # The five bands are written at once: one write, whose backward gathers
    # the bands from the gradient, rather than one copy of it per band.
    offsets = (0, -1, 1, -2, 2)
    section = torch.arange(S, device=k.device)
    rows = [section[max(0, -o) : S - max(0, o)] for o in offsets]  # empty for a short S
    cols = [r + o for r, o in zip(rows, offsets)]
    A = k.new_zeros(*batch, S, S)
    A[..., torch.cat(rows), torch.cat(cols)] = torch.cat(
        [
            d2 * d1
            + pad_sub[1, ..., :-1] * pad_sup[0, ..., :-1]
            + pad_sup[1, ..., 1:] * pad_sub[0, ..., 1:],
            d2[..., 1:] * l1 + l2 * d1[..., :-1],
            d2[..., :-1] * u1 + u2 * d1[..., 1:],
            l2[..., 1:] * l1[..., :-1],
            u2[..., :-1] * u1[..., 1:],
        ],
        -1,
    )

    # Each input enters the state of its wave, scaled by that section's gain.
    second_in = (torch.cat([right_in, left_in]) % 2 != first)[..., None, :]
    E = F.one_hot(state, S).T.to(k.dtype)
    E1 = gain1[..., None] * E * ~second_in
    E2 = gain2[..., None] * E * second_in
    B = _times_tridiagonal(E1.mT, d2, u2, l2).mT + E2

    # Entry j of the state is one of the two waves in section j.
    Y = _waveguide_outputs(k, ll, indices)
    Y = Y[..., :S] + Y[..., S:]
    second_out = (order % 2 != first)[..., None]
    C = torch.where(second_out, _times_tridiagonal(Y, d1, l1, u1), Y)

    # An output at a junction of the second step reads an input at one of the first.
    D = torch.where(second_out & ~second_in, Y[..., state] * gain1[..., None, state], 0)
    return A, B, C, D


@_in_accumulation_dtype
def wg2ss(
    k: Tensor,
    right_in_idx: Tensor | int | None = 0,
    left_in_idx: Tensor | int | None = None,
    out_idx: Tensor | int | None = -1,
    right_out_idx: Tensor | int | None = None,
    left_out_idx: Tensor | int | None = None,
    gain: Tensor | None = None,
    normalised: bool = False,
    half_rate: bool = False,
) -> tuple[Tensor, Tensor, Tensor, Tensor | None]:
    r"""Convert a waveguide to a state-space model.

    The model has the form of :func:`~philtorch.lti.state_space`, and the
    waveguide is that of :func:`~philtorch.lti.waveguide`, which defines the
    junctions and the arguments. Junction :math:`j` receives the wave
    :math:`R_j` from the left and :math:`L_{j+1}` from the right, and sends out
    :math:`R'_j` to the right and :math:`L'_j` to the left. The state
    :math:`\mathbf{h}[n]` holds the :math:`S` waves that arrive at the even
    junctions at step :math:`n`, one per section,
    :math:`(L_1, R_2, L_3, R_4, \dots)`: entry :math:`l - 1` is the wave in
    section :math:`l`. The input :math:`\mathbf{x}[n]` has :math:`F` entries,
    one per index of :attr:`right_in_idx` and :attr:`left_in_idx`, and the
    output :math:`\mathbf{y}[n]` has :math:`P`, one per index of
    :attr:`out_idx`, :attr:`right_out_idx` and :attr:`left_out_idx`. By
    default, the input enters junction 0 and the output is the wave variable
    at junction :math:`S`.

    Below, the rows and columns of the matrices are numbered by section,
    :math:`1, \dots, S`. With :math:`G = \operatorname{diag}(g_1, \dots, g_S)`
    the section gains, half a sample is the scattering of the junctions of one
    parity, followed by :math:`G`. The subscripts e and o mark the even and
    the odd junctions: :math:`K_\text{e}` scatters at the even ones and
    :math:`K_\text{o}` at the odd ones. For an even :math:`S`,

    .. math::
        K_\text{e} = \begin{bmatrix}
            -k_0 & 0 & 0 & \cdots & 0 & 0 & 0 \\
            0 & k_2 & 1 - k_2 & \cdots & 0 & 0 & 0 \\
            0 & 1 + k_2 & -k_2 & \cdots & 0 & 0 & 0 \\
            \vdots & \vdots & \vdots & \ddots & \vdots & \vdots & \vdots \\
            0 & 0 & 0 & \cdots & k_{S-2} & 1 - k_{S-2} & 0 \\
            0 & 0 & 0 & \cdots & 1 + k_{S-2} & -k_{S-2} & 0 \\
            0 & 0 & 0 & \cdots & 0 & 0 & k_S
        \end{bmatrix},

    .. math::
        K_\text{o} = \begin{bmatrix}
            k_1 & 1 - k_1 & 0 & \cdots & 0 & 0 \\
            1 + k_1 & -k_1 & 0 & \cdots & 0 & 0 \\
            0 & 0 & k_3 & \cdots & 0 & 0 \\
            \vdots & \vdots & \vdots & \ddots & \vdots & \vdots \\
            0 & 0 & 0 & \cdots & k_{S-1} & 1 - k_{S-1} \\
            0 & 0 & 0 & \cdots & 1 + k_{S-1} & -k_{S-1}
        \end{bmatrix};

    for an odd :math:`S`, :math:`K_\text{o}` ends with :math:`k_S` and
    :math:`K_\text{e}` with the block of junction :math:`S - 1`. These shapes
    hold from :math:`S = 3`; with fewer sections only the blocks of the
    junctions that exist remain: :math:`K_\text{e} = [-k_0]` and
    :math:`K_\text{o} = [k_1]` for :math:`S = 1`, and
    :math:`K_\text{e} = \operatorname{diag}(-k_0, k_2)` with
    :math:`K_\text{o}` the block of junction 1 for :math:`S = 2`. With
    ``normalised=True``, :math:`c_j = \sqrt{1 - k_j^2}` replaces
    :math:`1 + k_j` and :math:`1 - k_j` in :math:`K_\text{e}` and
    :math:`K_\text{o}`.

    The odd junctions scatter half a sample after the even ones, so the inputs
    and outputs come in two parts. :math:`U_\text{e}` and :math:`U_\text{o}`
    are the matrices of shape :math:`(S, F)` that put the inputs at the even
    and at the odd junctions into the state, and :math:`Y_\text{e}` and
    :math:`Y_\text{o}` the matrices of shape :math:`(P, S)` that read the
    outputs at the even and at the odd junctions from it; all their other
    entries are 0. Then

    .. math::
        A = G K_\text{o} G K_\text{e}, \qquad
        B = G K_\text{o} G U_\text{e} + G U_\text{o}, \qquad
        C = Y_\text{e} + Y_\text{o} G K_\text{e}, \qquad
        D = Y_\text{o} G U_\text{e}.

    :math:`U_\text{e}` and :math:`U_\text{o}` have a column per input, in the
    order of :attr:`right_in_idx` and then :attr:`left_in_idx`. The column of
    an input at junction :math:`j` has a single 1, in the row of the section
    its wave enters: row :math:`j + 1` for :math:`R'_j` and row :math:`j` for
    :math:`L'_j`.

    :math:`Y_\text{e}` and :math:`Y_\text{o}` have a row per output, in the
    order of :attr:`out_idx`, :attr:`right_out_idx` and :attr:`left_out_idx`.
    An output at junction :math:`j` has these entries in the columns of
    sections :math:`j` and :math:`j + 1`:

    .. list-table::
        :header-rows: 1
        :stub-columns: 1

        * - output
          - column :math:`j`
          - column :math:`j + 1`
        * - wave variable (:attr:`out_idx`)
          - :math:`1 + k_j`
          - :math:`1 - k_j`, or :math:`c_j` with ``normalised=True``
        * - :math:`R_j` (:attr:`right_out_idx`)
          - 1
          - 0
        * - :math:`L_{j+1}` (:attr:`left_out_idx`)
          - 0
          - 1

    At junction 0 there is no column 0, and at junction :math:`S` no column
    :math:`S + 1`: those entries are left out. :math:`c_j` is defined at the
    inner junctions, :math:`j = 1, \dots, S - 1`; the wave variable at
    junction 0 is read from section 1 with :math:`1 - k_0` in both forms.

    Args:
        k (Tensor): reflection coefficients, of shape
            :math:`(\text{batch}, S + 1)`, or :math:`(S + 1)` to share them
            across the batch, with :math:`S \ge 1`.
        right_in_idx (Tensor or int, optional): see
            :func:`~philtorch.lti.waveguide`. Default: ``0``, an input at
            junction 0.
        left_in_idx (Tensor or int, optional): see
            :func:`~philtorch.lti.waveguide`. Default: ``None``, no input.
        out_idx (Tensor or int, optional): see
            :func:`~philtorch.lti.waveguide`. Default: ``-1``, the wave
            variable at junction :math:`S`.
        right_out_idx (Tensor or int, optional): see
            :func:`~philtorch.lti.waveguide`. Default: ``None``, no output.
        left_out_idx (Tensor or int, optional): see
            :func:`~philtorch.lti.waveguide`. Default: ``None``, no output.
        gain (Tensor, optional): see :func:`~philtorch.lti.waveguide`. If
            only one of :attr:`k` and :attr:`gain` is batched, the other is
            shared across the batch. Default: ``None``, all 1.
        normalised (bool, optional): use normalised junctions.
            Default: ``False``.
        half_rate (bool, optional): give the model of the half-rate waveguide,
            whose even junctions scatter at step :math:`n` and odd ones half a
            sample later, with :math:`M = S` states rather than
            :math:`M = 2S`. Default: ``False``.

    Returns:
        the matrices :math:`A`, :math:`B`, :math:`C` and :math:`D`, of
        :attr:`k`'s dtype, of shapes :math:`(\text{batch}, M, M)`,
        :math:`(\text{batch}, M, F)`, :math:`(\text{batch}, P, M)` and
        :math:`(\text{batch}, P, F)`, where :math:`M = 2S`, or :math:`S` with
        ``half_rate=True``; without the batch dimension when
        :attr:`k` and :attr:`gain` are unbatched. :math:`D` is ``None`` when
        there is no input index, :math:`F = 0`; then :math:`B` is empty, of
        shape :math:`(\text{batch}, M, 0)`.

    Raises:
        ValueError: if :attr:`k` is not ``torch.float16``, ``torch.bfloat16``,
            ``torch.float32`` or ``torch.float64``, is not 1-D or 2-D, or has
            fewer than 2 junctions; if :attr:`k` and :attr:`gain` don't share a
            dtype and a device, :attr:`gain` is not 1-D or 2-D, or has other
            than :math:`S` entries per signal; if two batched arguments have
            different batch sizes; or if an index is neither an integer nor a
            1-D integer tensor on :attr:`k`'s device, or is out of range.

    See Also:
        - :func:`~philtorch.lti.waveguide`
        - :func:`~philtorch.lti.state_space`

    Example::

        >>> from philtorch.lti import state_space, wg2ss
        >>> # S = 2 sections, k_0 = k_1 = k_2 = 0
        >>> k = torch.zeros(3)
        >>> # by default, an input at junction 0 and the output at junction S
        >>> A, B, C, D = wg2ss(k)
        >>> A.shape
        torch.Size([4, 4])
        >>> # the input enters entry 0 of h, the right-going wave in section 1;
        >>> # the output is (1 + k_2) times entry 1, that wave in section 2
        >>> B.flatten(), C.flatten()
        (tensor([1., 0., 0., 0.]), tensor([0., 1., 0., 0.]))
        >>> # the input crosses the two sections in two steps: y[n] = x[n - 2]
        >>> x = torch.tensor([[1.0, 2.0, 3.0]])
        >>> state_space(A, x[..., None], B, C, D).flatten()
        tensor([0., 0., 1.])
    """
    if k.dim() not in (1, 2):
        raise ValueError(f"k must be 1D or 2D, got {tuple(k.shape)}.")
    S = k.size(-1) - 1
    if S < 1:
        raise ValueError("k must have at least 2 junctions.")
    if gain is None:
        gain = k.new_ones(S)
    _check_shared(k=k, gain=gain)
    if gain.dim() not in (1, 2) or gain.size(-1) != S:
        raise ValueError(f"gain must be of shape (batch, {S}) or ({S}), got {tuple(gain.shape)}.")
    if k.dim() == gain.dim() == 2 and k.size(0) != gain.size(0):
        raise ValueError(
            f"k and gain must have the same batch size, got k: {k.size(0)}, gain: {gain.size(0)}."
        )

    indices = _waveguide_indices(k, right_in_idx, left_in_idx, out_idx, right_out_idx, left_out_idx)
    if half_rate:
        first = k.new_zeros((), dtype=torch.long)
        A, B, C, D = _half_model(k, gain, gain, first, indices, normalised)
    else:
        A, B, C, D = _native_model(k, gain, indices, normalised)
    return A, B, C, D if D.size(-1) else None


@_in_accumulation_dtype
def unique_roots(
    p: Tensor, tol: float = 1e-3, rtype: str = "min"
) -> tuple[Tensor, Tensor] | tuple[Tensor, Tensor, Tensor]:
    r"""Find the unique roots and their multiplicities.

    Roots within a distance :attr:`tol` of each other, directly or through a
    chain of such roots, are one group, whatever their order. Each group gives
    one unique root, its largest, smallest or mean root as :attr:`rtype` says,
    and a multiplicity, the number of roots in the group.

    Args:
        p (Tensor): the roots, of shape :math:`(M)` or :math:`(B, M)`.
        tol (float, optional): the distance within which two roots are
            considered equal. Default: 1e-3.
        rtype (str, optional): the unique root of a group: its largest root
            (``'max'`` or ``'maximum'``), its smallest (``'min'`` or
            ``'minimum'``), or the mean of its roots (``'avg'`` or
            ``'mean'``). Complex roots are compared by their real parts, then
            by their imaginary parts. Default: ``'min'``.

    Returns:
        A tuple of two tensors, or three for a 2-D :attr:`p`. They are the
        unique roots, of :attr:`p`'s dtype, their multiplicities, of dtype
        ``torch.int64``, and, for a 2-D :attr:`p` only, the batch index of each
        group, the row of :attr:`p` it comes from, of dtype ``torch.int64``.
        Each is of shape :math:`(U)`, with :math:`U` the number of groups, and
        empty, :math:`U = 0`, when :attr:`p` has no roots. The groups are in the
        order of their first roots, one row of :attr:`p` after the other, so
        the output is flat, not padded: use the batch indices in scatter
        operations such as :meth:`torch.Tensor.index_add`.

    Raises:
        ValueError: if :attr:`p` is not 1-D or 2-D, or neither floating-point
            nor complex, or :attr:`rtype` is unknown.

    See Also:
        - :func:`residuez`: expand a transfer function into partial fractions.

    Note:
        Unlike :func:`scipy.signal.unique_roots`, which groups the roots
        greedily in their order, a chain of roots, each within :attr:`tol` of
        the next, is one group even when its ends are farther apart.

    Example::

        >>> from philtorch.lti import unique_roots
        >>> # 1.3 and 1.31 are within tol: one root, of multiplicity 2
        >>> p = torch.tensor([0.0, 1.3, 1.31, 2.8, 1.25, 2.2, 10.3])
        >>> unique, multiplicity = unique_roots(p, tol=2e-2, rtype="avg")
        >>> unique[multiplicity > 1]
        tensor([1.3050])
    """
    if rtype not in _RTYPES:
        raise ValueError(f"rtype must be one of {_RTYPES}, got {rtype!r}")
    (roots,), batched = _as_batch(p=p)
    _check_inexact(p=p)

    if roots.size(-1) == 0:
        none = torch.empty(0, dtype=torch.int64, device=p.device)
        return (roots.new_empty(0), none, none) if batched else (roots.new_empty(0), none)
    label, batch_index, first, multiplicity = _group_roots(roots, tol)
    unique = _reduce_groups(roots, label, rtype)[batch_index, first]
    return (unique, multiplicity, batch_index) if batched else (unique, multiplicity)


@_in_accumulation_dtype
def residuez(
    b: Tensor, a: Tensor, tol: float = 1e-3, rtype: str = "avg", delayed_form: bool = False
) -> tuple[Tensor, Tensor, Tensor]:
    r"""Expand a transfer function into partial fractions.

    For

    .. math::
        H(z) = \frac{b_0 + b_1 z^{-1} + \cdots + b_{M_b} z^{-M_b}}
                    {1 + a_1 z^{-1} + \cdots + a_M z^{-M}},

    this returns the residues :math:`r_i`, the poles :math:`p_i` and the direct
    term :math:`k` of

    .. math::
        H(z) = F(z) + \sum_{i=1}^{M} \frac{r_i}{(1 - p_i z^{-1})^{j_i}},

    or, with ``delayed_form=True``, of the delayed form

    .. math::
        H(z) = F(z)
             + z^{-M_k} \sum_{i=1}^{M} \frac{r_i}{(1 - p_i z^{-1})^{j_i}},

    where :math:`F(z) = k_0 + k_1 z^{-1} + \cdots + k_{M_k-1} z^{-(M_k-1)}` is
    the FIR part, of :math:`M_k = \max(M_b + 1 - M, 0)` coefficients. The two
    forms agree when :math:`M_b < M`.
    A pole of multiplicity :math:`m` is listed :math:`m` times in a row, with
    the powers :math:`j_i = 1, \dots, m`. The poles are the roots of
    :math:`z^M + a_1 z^{M-1} + \cdots + a_M`, sorted by magnitude, ascending,
    then by angle in :math:`(-\pi, \pi]`, and grouped by :func:`unique_roots`.

    The roots of :attr:`a` are ill-conditioned at high orders, and so is the
    expansion. For a filter given as sections, use :func:`sos2pfe`, whose poles
    are the sections' own.

    Args:
        b (Tensor): numerator coefficients, of shape :math:`(M_b + 1)` or
            :math:`(B, M_b + 1)`.
        a (Tensor): denominator coefficients without the leading 1, of shape
            :math:`(M)` or :math:`(B, M)`. An unbatched one of :attr:`b` and
            :attr:`a` is shared by the batch.
        tol (float, optional): the distance within which two poles are
            considered equal, as in :func:`unique_roots`. Default: 1e-3.
        rtype (str, optional): how to choose the pole of a group of equal poles,
            as in :func:`unique_roots`. Default: ``'avg'``.
        delayed_form (bool, optional): if ``True``, expand into the delayed
            form, as :func:`lfilter`'s ``delayed_form`` does. Default:
            ``False``, the form SciPy returns.

    Returns:
        the residues :math:`r` and the poles :math:`p`, both complex and of
        shape :math:`(M)` or :math:`(B, M)`, and the direct term :math:`k`,
        complex when :attr:`b` or :attr:`a` is, and of shape :math:`(M_k)` or
        :math:`(B, M_k)`, empty when the numerator's degree is below the
        denominator's. The outputs are batched when :attr:`b` or :attr:`a` is.

    Raises:
        ValueError: if :attr:`b` or :attr:`a` is not 1-D or 2-D or not
            floating-point or complex, if :attr:`b` and :attr:`a` differ in
            precision or device (real and complex inputs of one precision mix),
            if two batched arguments have different batch sizes, :attr:`rtype`
            is unknown, or, without ``delayed_form``, :math:`M_b \ge M` and
            :math:`a_M = 0` for any filter.
        torch.linalg.LinAlgError: if a pole at 0 is repeated, or, without
            ``delayed_form``, :math:`p_i^{M_k}` underflows for a pole, which
            ``delayed_form=True`` avoids.

    See Also:
        - :func:`invresz`
        - :func:`sos2pfe`: expand second-order sections, into the form that
          :func:`~philtorch.lti.pfefilt` takes.
        - :func:`unique_roots`

    Note:
        Unlike :func:`scipy.signal.residuez`, no zero coefficients are
        trimmed, so the output shapes follow from the input shapes: SciPy
        trims a pole at 0 from :attr:`a`, while this keeps it, and raises an
        error when :math:`M_b \ge M` unless ``delayed_form=True``.

    Example::

        >>> from philtorch.lti import residuez
        >>> # (1 + z^-1) / (1 - 0.75 z^-1 + 0.125 z^-2)
        >>> #     = -5 / (1 - 0.25 z^-1) + 6 / (1 - 0.5 z^-1)
        >>> b = torch.tensor([1.0, 1.0])
        >>> a = torch.tensor([-0.75, 0.125])
        >>> r, p, k = residuez(b, a)
        >>> r.real
        tensor([-5.,  6.])
        >>> p.real
        tensor([0.2500, 0.5000])
    """
    if rtype not in _RTYPES:
        raise ValueError(f"rtype must be one of {_RTYPES}, got {rtype!r}")
    (b, a), batched = _as_batch(b=b, a=a)
    _check_inexact(precision=True, b=b, a=a)
    # a real one is made complex, at its own precision, with a complex other
    dtype = b.dtype.to_complex() if b.is_complex() or a.is_complex() else b.dtype
    b, a = b.to(dtype), a.to(dtype)
    B, M = a.shape
    L = b.size(-1)

    if M == 0:
        r = p = b.new_empty(B, 0, dtype=b.dtype.to_complex())
        return (r, p, b) if batched else (r[0], p[0], b[0])
    if not delayed_form and L > M and (a[:, -1] == 0).any():
        raise ValueError(
            "A pole at 0 (a_M = 0) with a numerator longer than the denominator "
            "has no unique expansion; pass delayed_form=True."
        )

    poles = torch.linalg.eigvals(companion(a))
    # by ascending magnitude, then angle, in each row, so that the groups come
    # out in order and tied poles don't keep the solver's order
    poles = poles.gather(-1, poles.angle().argsort(dim=-1))
    poles = poles.gather(-1, poles.abs().argsort(dim=-1, stable=True))
    unique, multiplicity, _ = unique_roots(poles, tol, rtype)
    # every row has M entries, one per power of each unique pole
    n = B * M
    first = multiplicity.cumsum(0) - multiplicity
    extra = torch.arange(n, device=a.device) - first.repeat_interleave(multiplicity, output_size=n)
    p = unique.repeat_interleave(multiplicity, output_size=n).view(B, M)

    # The impulse response h = b / a: T h = b, T the lower Toeplitz matrix of
    # [1, a], whose unit diagonal the solver doesn't read.
    N = max(L, M)
    T = F.pad(a, (N, N - 1 - M)).unfold(-1, N, 1).flip(-1)
    h = torch.linalg.solve_triangular(
        T, F.pad(b, (0, N - L)).unsqueeze(-1), upper=False, unitriangular=True
    )
    h = h.squeeze(-1)

    # after the direct term, h[D:] = V r, V's rows starting at D - d
    D = N - M
    V = _confluent_vandermonde(p, extra.view(B, M), M if delayed_form else N)
    r = torch.linalg.solve(V[:, -M:], h[:, D:].to(p.dtype))
    k = h[:, :D]
    if not delayed_form and D > 0:
        k = torch.baddbmm(k.to(p.dtype).unsqueeze(-1), V[:, :D], r.unsqueeze(-1), alpha=-1)
        k = k.squeeze(-1) if b.is_complex() else k.squeeze(-1).real
    return (r, p, k) if batched else (r[0], p[0], k[0])


@_in_accumulation_dtype
def invresz(
    r: Tensor,
    p: Tensor,
    k: Tensor,
    tol: float = 1e-3,
    rtype: str = "avg",
    delayed_form: bool = False,
) -> tuple[Tensor, Tensor]:
    r"""Convert a partial fraction expansion to transfer function coefficients.

    This is the inverse of :func:`residuez`: it multiplies out

    .. math::
        H(z) = F(z) + \sum_{i=1}^{M} \frac{r_i}{(1 - p_i z^{-1})^{j_i}},

    or, with ``delayed_form=True``,

    .. math::
        H(z) = F(z)
             + z^{-M_k} \sum_{i=1}^{M} \frac{r_i}{(1 - p_i z^{-1})^{j_i}},

    where :math:`F(z) = k_0 + k_1 z^{-1} + \cdots + k_{M_k-1} z^{-(M_k-1)}` is
    the FIR part, of :math:`M_k` coefficients, and equal poles are adjacent,
    with the powers :math:`j_i = 1, 2, \dots` in a row.

    Args:
        r (Tensor): the residues, of shape :math:`(M)` or :math:`(B, M)`. A
            repeated pole's residues go by ascending power.
        p (Tensor): the poles, of shape :math:`(M)` or :math:`(B, M)`. Equal
            poles must be adjacent.
        k (Tensor): the direct term, of shape :math:`(M_k)` or
            :math:`(B, M_k)`, possibly empty. An unbatched one of :attr:`r`,
            :attr:`p` and :attr:`k` is shared by the batch.
        tol (float, optional): the distance within which two adjacent poles
            are considered equal. Default: 1e-3.
        rtype (str, optional): how to choose the pole of a group of equal poles,
            as in :func:`unique_roots`. Default: ``'avg'``.
        delayed_form (bool, optional): if ``True``, multiply out the delayed
            form above. Default: ``False``.

    Returns:
        the numerator :math:`b`, of shape :math:`(M + M_k)` or
        :math:`(B, M + M_k)`,
        and the denominator :math:`a` without its leading 1, of shape
        :math:`(M)` or :math:`(B, M)`, both complex and in ascending powers of
        :math:`z^{-1}`. The outputs are batched when any input is.

    Raises:
        ValueError: if :attr:`r`, :attr:`p` or :attr:`k` is not 1-D or 2-D,
            is not floating-point or complex, if :attr:`r`, :attr:`p` and
            :attr:`k` differ in precision or device (real and complex inputs of
            one precision mix), if two batched arguments have different batch
            sizes, :attr:`r` and :attr:`p` differ in length, or :attr:`rtype`
            is unknown.

    See Also:
        - :func:`residuez`

    Note:
        Unlike :func:`scipy.signal.invresz`, no zero coefficients are
        trimmed.

    Example::

        >>> from philtorch.lti import invresz
        >>> # 1.5 / (1 - 0.5 z^-1) - 0.5 / (1 + 0.5 z^-1)
        >>> #     = (1 + z^-1) / (1 - 0.25 z^-2), with no direct term
        >>> r = torch.tensor([1.5, -0.5])
        >>> p = torch.tensor([0.5, -0.5])
        >>> b, a = invresz(r, p, torch.zeros(0))
        >>> b.real
        tensor([1., 1.])
        >>> a.real
        tensor([ 0.0000, -0.2500])
    """
    if rtype not in _RTYPES:
        raise ValueError(f"rtype must be one of {_RTYPES}, got {rtype!r}")
    (r, p, k), batched = _as_batch(r=r, p=p, k=k)
    if r.size(-1) != p.size(-1):
        raise ValueError(f"r and p must have the same length, got {r.size(-1)} and {p.size(-1)}.")
    _check_inexact(precision=True, r=r, p=p, k=k)
    # real inputs are made complex at their own precision
    cdtype = r.dtype.to_complex()
    r, p, k = r.to(cdtype), p.to(cdtype), k.to(cdtype)
    B, M = p.shape
    L = M + k.size(-1)

    if M == 0:
        return (k, p) if batched else (k[0], p[0])

    # a run of poles, each within tol of the one before; its powers 1, 2, ...
    starts = F.pad(torch.diff(p).abs() > tol, (1, 0), value=True)
    index = torch.arange(M, device=p.device)
    first = (starts * index).cummax(-1).values
    extra = index - first
    poles = _reduce_groups(p, first, rtype)

    denominator = _tree_prod(F.pad(-poles.unsqueeze(-1), (1, 0), value=1))
    # k a, then the fractions' numerator, from their first M samples, delayed by
    # d; a zero pads k, so that an empty k multiplies too
    fractions = (_confluent_vandermonde(poles, extra, M) @ r.unsqueeze(-1)).squeeze(-1)
    numerator = polymul(denominator, fractions)[..., :M]
    d = k.size(-1) if delayed_form else 0
    b = polymul(F.pad(k, (0, 1)), denominator)[..., :L] + F.pad(numerator, (d, L - M - d))
    a = denominator[:, 1:]
    return (b, a) if batched else (b[0], a[0])


def _zpk_inputs(
    z: Tensor, p: Tensor, k: Tensor, integers: bool = False
) -> tuple[Tensor, Tensor, Tensor, bool]:
    """Check zeros, poles and a gain, and make them batched.

    ``z`` is (M_b) or (B, M_b), ``p`` (M) or (B, M) and ``k`` () or (B); an
    unbatched one is shared by the batch. They are floating-point or complex
    of one precision, or with ``integers`` integer of one dtype, and on one
    device. Returns ``z`` as (B, M_b), ``p`` as
    (B, M), ``k`` as (B,), and whether any of them was batched.
    """
    if k.dim() not in (0, 1):
        raise ValueError(f"k must be 0D or 1D, got {tuple(k.shape)}.")
    (z, p, k), batched = _as_batch(z=z, p=p, k=k.unsqueeze(-1))
    _check_inexact(precision=True, integers=integers, z=z, p=p, k=k)
    return z, p, k[:, 0], batched


def _infinity(like: Tensor) -> Tensor:
    """Complex ``inf``, with its real part infinite and its imaginary part 0, shaped like
    the complex tensor ``like``."""
    return torch.full_like(like, complex(math.inf, 0.0))


def _from_roots(roots: Tensor, at_infinity: Tensor | None = None) -> Tensor:
    """The polynomials in z^{-1} with the given roots, monic.

    ``roots`` is of shape (B, N); the result is of shape (B, N + 1), the product of the factors
    (1 - r z^{-1}), or z^{-1} for a root where the boolean ``at_infinity`` is ``True``, which
    must already be finite in ``roots``.
    """
    if roots.numel() == 0:
        # the empty product is 1, built from the roots to stay in their autograd graph
        return F.pad(roots, (1, 0), value=1)
    lead = torch.ones_like(roots)
    tail = -roots
    if at_infinity is not None:
        lead = lead.masked_fill(at_infinity, 0)
        tail = tail.masked_fill(at_infinity, 1)
    return _tree_prod(torch.stack((lead, tail), -1))


def _tf_inputs(b: Tensor, a: Tensor, integers: bool = False) -> tuple[Tensor, Tensor, bool]:
    """Check numerators b and denominators a, as :func:`tf2zpk` and :func:`tf2ss` take them,
    and make them 2-D; returns them and whether either was batched. ``integers`` lets them be
    integer tensors."""
    (b, a), batched = _as_batch(b=b, a=a)
    _check_inexact(integers=integers, b=b, a=a)
    if b.size(-1) == 0:
        raise ValueError("b must have at least one coefficient.")
    return b, a, batched


@_in_accumulation_dtype
def tf2zpk(b: Tensor, a: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    r"""Convert transfer function coefficients to zeros, poles and a gain.

    For

    .. math::
        H(z) = \frac{b_0 + b_1 z^{-1} + \cdots + b_{M_b} z^{-M_b}}
                    {1 + a_1 z^{-1} + \cdots + a_M z^{-M}},

    this returns the zeros :math:`z_i`, the poles :math:`p_j` and the gain
    :math:`k` of

    .. math::
        H(z) = k z^{-D}
            \frac{\prod_{i=1}^{M_b - D} (1 - z_i z^{-1})}
                 {\prod_{j=1}^{M} (1 - p_j z^{-1})},

    where :math:`D` is the number of leading zero coefficients of :attr:`b`,
    capped at :math:`M_b`: :math:`b_0 = \cdots = b_{D-1} = 0`. Each of them
    gives a zero at infinity, listed as ``inf`` after the finite zeros
    :math:`z_1, \dots, z_{M_b - D}`. The gain :math:`k = b_D` is the first
    coefficient that is not zero; with all of :attr:`b` zero, :math:`D = M_b`,
    :math:`k = b_{M_b} = 0` and the :math:`M_b` zeros are at infinity. The
    finite zeros are the roots of :math:`b_D z^{M_b - D} + \cdots + b_{M_b}` and
    the poles those of :math:`z^M + a_1 z^{M-1} + \cdots + a_M`, in no
    particular order.

    The roots of high-order polynomials are ill-conditioned, and the
    gradients with respect to :attr:`b` and :attr:`a` are not finite at a
    repeated root.

    Args:
        b (Tensor): numerator coefficients :math:`b_0, \dots, b_{M_b}`, of
            shape :math:`(M_b + 1)` or :math:`(B, M_b + 1)`, with any
            :math:`M_b \ge 0`.
        a (Tensor): denominator coefficients :math:`a_1, \dots, a_M` without
            the leading 1, of shape :math:`(M)` or :math:`(B, M)`, with any
            :math:`M \ge 0`. An unbatched one of :attr:`b` and :attr:`a` is
            shared by the batch.

    Returns:
        the zeros :math:`z` and the poles :math:`p`, complex of :attr:`b`'s
        precision and of shapes :math:`(M_b)` and :math:`(M)`, and the gain
        :math:`k`, of :attr:`b`'s dtype and shape :math:`()`. With a batched
        :attr:`b` or :attr:`a`, of shapes :math:`(B, M_b)`, :math:`(B, M)` and
        :math:`(B)`. :math:`z` is empty when :math:`M_b = 0` and :math:`p` when
        :math:`M = 0`.

    Raises:
        ValueError: if :attr:`b` or :attr:`a` is not 1-D or 2-D or not
            floating-point or complex, if :attr:`b` and :attr:`a` don't share
            a dtype and a device, if two batched arguments have different
            batch sizes, or if :attr:`b` has no coefficient.

    See Also:
        - :func:`zpk2tf`

    Note:
        Unlike :func:`scipy.signal.tf2zpk`, the leading zero coefficients of
        :attr:`b` are zeros at infinity, which SciPy trims.

    Example::

        >>> from philtorch.lti import tf2zpk
        >>> # (1 - 0.5 z^-1) / (1 - 0.75 z^-1 + 0.125 z^-2)
        >>> #     = (1 - 0.5 z^-1) / ((1 - 0.5 z^-1) (1 - 0.25 z^-1))
        >>> b = torch.tensor([1.0, -0.5])
        >>> z, p, k = tf2zpk(b, torch.tensor([-0.75, 0.125]))
        >>> z.real
        tensor([0.5000])
        >>> p.real.sort().values
        tensor([0.2500, 0.5000])
        >>> k
        tensor(1.)
        >>> # 2 z^-1 (1 - 0.5 z^-1) / (1 - 0.5 z^-1), a zero at infinity
        >>> b = torch.tensor([0.0, 2.0, -1.0])
        >>> z, p, k = tf2zpk(b, torch.tensor([-0.5]))
        >>> z.real
        tensor([0.5000,    inf])
        >>> k
        tensor(2.)
    """
    b, a, batched = _tf_inputs(b, a)
    z, k = _numerator_zeros(b)
    p = torch.linalg.eigvals(companion(a))
    return (z, p, k) if batched else (z[0], p[0], k[0])


def _numerator_zeros(b: Tensor) -> tuple[Tensor, Tensor]:
    """The zeros (B, M_b), complex, and the gain (B,) of numerators b (B, M_b + 1), as
    :func:`tf2zpk` defines them."""
    M_b = b.size(-1) - 1
    # D leading zeros; an all-zero b has M_b zeros at infinity and k = 0
    D = (b == 0).to(torch.int8).cumprod(-1).sum(-1, keepdim=True).clamp(max=M_b)
    k = b.gather(-1, D)
    # the monic polynomial of the finite zeros, padded with zero coefficients to M_b
    shift = D + torch.arange(1, M_b + 1, device=b.device)
    monic = F.pad(b, (0, M_b)).gather(-1, shift) / k.masked_fill(k == 0, 1)
    # Its companion matrix, cut below the diagonal into the block of the finite zeros and a
    # block of zeros, whose D eigenvalues are exactly 0, the smallest.
    C = companion(monic)
    C.diagonal(-1, -2, -1).copy_(shift[:, :-1] < M_b)
    z = torch.linalg.eigvals(C)
    # by magnitude, rolled so that the D smallest come last, as zeros at infinity
    order = z.detach().abs().argsort(dim=-1, stable=True)
    z = z.gather(-1, order.gather(-1, (shift - 1) % M_b))
    return torch.where(shift > M_b, _infinity(z), z), k[:, 0]


@_in_accumulation_dtype
def zpk2tf(z: Tensor, p: Tensor, k: Tensor) -> tuple[Tensor, Tensor]:
    r"""Convert zeros, poles and a gain to transfer function coefficients.

    This is the inverse of :func:`tf2zpk`: it multiplies out

    .. math::
        H(z) = k z^{-D}
            \frac{\prod_{i=1}^{M_b - D} (1 - z_i z^{-1})}
                 {\prod_{j=1}^{M} (1 - p_j z^{-1})},

    where :math:`D` is the number of zeros that are ``inf``, and
    :math:`z_1, \dots, z_{M_b - D}` are the other zeros. The zeros and poles
    are not checked for conjugate pairs. Integer zeros, poles and gain give
    exact integer coefficients, on CPU only.

    Args:
        z (Tensor): the zeros, of shape :math:`(M_b)` or :math:`(B, M_b)`,
            real or complex, with any :math:`M_b \ge 0`. A zero may be
            ``inf``.
        p (Tensor): the poles, of shape :math:`(M)` or :math:`(B, M)`, real or
            complex, with any :math:`M \ge 0`.
        k (Tensor): the gain, of shape :math:`()` or :math:`(B)`, real or
            complex. An unbatched one of :attr:`z`, :attr:`p` and :attr:`k` is
            shared by the batch.

    Returns:
        the numerator :math:`b`, of shape :math:`(M_b + 1)`, and the
        denominator :math:`a` without its leading 1, of shape :math:`(M)`, in
        ascending powers of :math:`z^{-1}`, with a leading batch dimension of
        size :math:`B` when any input is batched. They have the dtype of
        :attr:`z`, :attr:`p` and :attr:`k` when these are all real or integer,
        and are complex, of their precision, when any is complex, even where the
        imaginary parts are zero. :math:`a` is empty when :math:`M = 0`.

    Raises:
        ValueError: if :attr:`z` or :attr:`p` is not 1-D or 2-D, :attr:`k` is
            not 0-D or 1-D, any is not integer, floating-point or complex, if
            :attr:`z`, :attr:`p` and :attr:`k` differ in precision or device,
            or if two batched arguments have different batch sizes.

    See Also:
        - :func:`tf2zpk`
        - :func:`zpk2sos`: second-order sections, more precise for high-order
          filters.

    Note:
        Unlike :func:`scipy.signal.zpk2tf`, which returns infinite coefficients
        for a zero at ``inf``, this function takes the zero as the factor
        :math:`z^{-1}`, a delay of one sample, and returns finite ones.

    Example::

        >>> from philtorch.lti import zpk2tf
        >>> # 2 (1 - 0.5 z^-1) / ((1 - 0.5 z^-1) (1 - 0.25 z^-1))
        >>> z, k = torch.tensor([0.5]), torch.tensor(2.0)
        >>> b, a = zpk2tf(z, torch.tensor([0.5, 0.25]), k)
        >>> b
        tensor([ 2., -1.])
        >>> a
        tensor([-0.7500,  0.1250])
        >>> # 2 z^-1 (1 - 0.5 z^-1) / (1 - 0.5 z^-1), a zero at infinity
        >>> z = torch.tensor([0.5, torch.inf])
        >>> b, a = zpk2tf(z, torch.tensor([0.5]), torch.tensor(2.0))
        >>> b
        tensor([ 0.,  2., -1.])
    """
    z, p, k, batched = _zpk_inputs(z, p, k, integers=True)
    dtype = z.dtype.to_complex() if any(t.is_complex() for t in (z, p, k)) else z.dtype
    z, p, k = z.to(dtype), p.to(dtype), k.to(dtype)
    at_infinity = z.isinf()
    numerator = _from_roots(z.masked_fill(at_infinity, 0), at_infinity)
    b = k.unsqueeze(-1) * numerator
    a = _from_roots(p)[..., 1:]
    return (b, a) if batched else (b[0], a[0])


def _quadratic_roots(c0: Tensor, c1: Tensor, c2: Tensor) -> Tensor:
    """The roots of c0 z^2 + c1 z + c2 for complex coefficients of one shape, as a tensor of
    shape (..., 2); a root of the polynomial of lower degree is inf, a double root at 0 is
    0 twice."""
    inf = _infinity(c1)
    degenerate = c0 == 0
    # a constant polynomial has two roots at infinity, whatever its square root: its
    # discriminant is 0, where the square root has no derivative
    constant = degenerate & (c1 == 0)
    root = torch.sqrt((c1 * c1 - 4 * c0 * c2).masked_fill(constant, 1)).masked_fill(constant, 0)
    # the square root's sign that adds, rather than cancels, the two terms of q; not
    # torch.sign, whose 0 at a tie, such as c1 = 0, would cancel them
    root = torch.where((c1.conj() * root).real < 0, -root, root)
    q = -(c1 + root) / 2
    null = q == 0
    x1 = torch.where(degenerate, inf, q / c0.masked_fill(degenerate, 1))
    x2 = torch.where(null, torch.where(degenerate, inf, 0), c2 / q.masked_fill(null, 1))
    return torch.stack((x1, x2), -1)


@_in_accumulation_dtype
def sos2zpk(sos: Tensor, batch_index: Tensor | None = None) -> tuple[Tensor, Tensor, Tensor]:
    r"""Convert second-order sections to zeros, poles and a gain.

    This finds the zeros, poles and gain of the cascade of the sections,

    .. math::
        H(z) = \prod_{l=1}^{K}
            \frac{b_{l0} + b_{l1} z^{-1} + b_{l2} z^{-2}}
                 {1 + a_{l1} z^{-1} + a_{l2} z^{-2}},

    as :func:`tf2zpk` defines them. Each section's zeros and poles are the
    roots of its own numerator and denominator, as polynomials in :math:`z`,
    listed in the order of the sections, two zeros and two poles per section,
    a zero at infinity before the finite one. A section with
    :math:`b_{l0} = 0` has one zero at infinity, and with
    :math:`b_{l0} = b_{l1} = 0` two. The gain :math:`k` is the product of each
    section's first numerator coefficient that is not zero. As in
    :func:`tf2zpk`, the gradients are not finite at a repeated root, which
    here is a section's double zero or pole, such as the two zeros at 0 that
    :math:`b_{l1} = b_{l2} = 0` gives.

    With :attr:`batch_index`, each filter is the cascade of its own sections,
    in the order they are listed, and :math:`K` in the shapes below is the
    most sections of a filter: a filter of fewer sections, or of none, ends in
    sections of gain 1, :math:`[1, 0, 0, 0, 0]`, whose zeros and poles are at
    0.

    Args:
        sos (Tensor): the sections, of shape :math:`(K, 5)` for one cascade,
            :math:`K \ge 1`, or :math:`(S, 5)` with :attr:`batch_index`,
            :math:`S \ge 1`, the sections of all the filters. Each row is one
            section, :math:`b_{l0}, b_{l1}, b_{l2}, a_{l1}, a_{l2}`, as in
            :func:`sos2tf`.
        batch_index (Tensor, optional): the filter each section belongs to,
            of shape :math:`(S)`, as in :func:`sos2tf`. Default: ``None``,
            one cascade of all the sections.

    Returns:
        the zeros :math:`z` and the poles :math:`p`, complex of :attr:`sos`'s
        precision and of shape :math:`(2K)`, and the gain :math:`k`, of
        :attr:`sos`'s dtype and shape :math:`()`. With :attr:`batch_index`, of
        shapes :math:`(B, 2K)`, :math:`(B, 2K)` and :math:`(B)`, :math:`B`
        being the largest value of :attr:`batch_index` plus 1.

    Raises:
        ValueError: if :attr:`sos` or :attr:`batch_index` is invalid, as in
            :func:`sos2tf`, or :attr:`sos` is not floating-point or complex.

    See Also:
        - :func:`zpk2sos`

    Note:
        Unlike :func:`scipy.signal.sos2zpk`, the leading zero coefficients of
        a section's numerator are zeros at infinity, where SciPy lists zeros
        at 0 in their place.

    Example::

        >>> from philtorch.lti import sos2zpk
        >>> # 2 (1 - 0.25 z^-2) / (1 - 0.5 z^-1 + 0.06 z^-2), then
        >>> # z^-1 (1 - 0.5 z^-1) / (1 - 0.5 z^-1 - 0.06 z^-2)
        >>> sos = torch.tensor([[2.0, 0.0, -0.5, -0.5, 0.06],
        ...                     [0.0, 1.0, -0.5, -0.5, -0.06]])
        >>> z, p, k = sos2zpk(sos)
        >>> z.real
        tensor([-0.5000,  0.5000,     inf,  0.5000])
        >>> p.real
        tensor([ 0.3000,  0.2000,  0.6000, -0.1000])
        >>> k
        tensor(2.)
    """
    _check_sos(sos)
    _check_inexact(sos=sos)
    padded = sos.unsqueeze(0) if batch_index is None else _sections_by_row(sos, batch_index)[0]
    c = padded.to(padded.dtype.to_complex())
    z = _quadratic_roots(c[..., 0], c[..., 1], c[..., 2])
    p = _quadratic_roots(torch.ones_like(c[..., 3]), c[..., 3], c[..., 4])
    b = padded[..., :3]
    # each section's first coefficient that is not zero
    first = b.gather(-1, (b != 0).to(torch.int8).argmax(-1, keepdim=True))[..., 0]
    z, p, k = z.flatten(-2), p.flatten(-2), first.prod(-1)
    return (z, p, k) if batch_index is not None else (z[0], p[0], k[0])


_PAIRINGS = ("nearest", "keep_odd", "optimal")


def _conjugate_items(roots: Tensor, name: str) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Split roots (B, N) into real roots and conjugate pairs, one item each.

    A root within ``100 eps |root|`` of the real axis is real, and so is an
    infinite one. Each complex pair is one item of positive imaginary part, the
    mean of its two roots. Per row, the items are listed as SciPy's
    ``_cplxreal`` lists them, the pairs, then the real roots, which are sorted
    by value with the infinite ones last; the rows are padded to N items.
    Returns the items (B, N), whether each is a pair, whether it is a root and
    not padding, and whether it is infinite, all (B, N). Raises a
    ``ValueError`` for a complex root without its conjugate.
    """
    B, N = roots.shape
    infinite = torch.isinf(roots)
    roots = roots.masked_fill(infinite, 0)
    real = roots.real.detach()
    key = torch.where(infinite, torch.inf, real)
    if not roots.is_complex():
        order = key.argsort(dim=-1, stable=True)
        return (
            roots.gather(-1, order),
            torch.zeros_like(infinite),
            torch.ones_like(infinite),
            infinite.gather(-1, order),
        )

    tol = 100 * torch.finfo(real.dtype).eps
    imag = roots.imag.detach()
    is_real = (imag.abs() <= tol * roots.detach().abs()) | infinite
    # SciPy's lexsort: by real part, then by the size of the imaginary part
    order = imag.abs().argsort(dim=-1, stable=True)
    order = order.gather(-1, key.gather(-1, order).argsort(dim=-1, stable=True))
    is_real = is_real.gather(-1, order)
    imag = imag.gather(-1, order)

    half = N // 2
    columns = torch.arange(N, device=roots.device)

    def listed(mask: Tensor, width: int) -> Tensor:
        """The positions in ``roots`` of the roots where ``mask``, in order."""
        return order.gather(-1, (~mask).argsort(dim=-1, stable=True))[:, :width]

    positive = ~is_real & (imag > 0)
    negative = ~is_real & (imag < 0)
    n_pairs = positive.sum(-1, keepdim=True)
    zp = roots.gather(-1, listed(positive, half))
    zn = roots.gather(-1, listed(negative, half))
    paired = columns[:half] < n_pairs

    # Runs of the same real part are sorted by their imaginary parts, in
    # both lists, as the runs of the positive ones.
    zp_real = zp.real.detach()
    same = (zp_real[:, 1:] - zp_real[:, :-1] <= tol * zp.detach().abs()[:, :-1]) & paired[:, 1:]
    run = torch.cat([same.new_ones(B, min(half, 1)), ~same], -1).cumsum(-1)

    def sorted_in_runs(z: Tensor) -> Tensor:
        size = torch.where(paired, z.imag.detach().abs(), torch.inf)
        first = size.argsort(dim=-1, stable=True)
        return z.gather(-1, first.gather(-1, run.gather(-1, first).argsort(dim=-1, stable=True)))

    zp, zn = sorted_in_runs(zp), sorted_in_runs(zn)
    mismatch = paired & ((zp - zn.conj()).detach().abs() > tol * zn.detach().abs())
    if ((negative.sum(-1, keepdim=True) != n_pairs) | mismatch).any():
        raise ValueError(f"{name} has a complex root without its conjugate.")
    pairs = (zp + zn.conj()) / 2

    n_real = is_real.sum(-1, keepdim=True)
    place = listed(is_real, N)
    reals = roots.gather(-1, place).real.to(roots.dtype)
    real_alive = columns < n_real
    items = torch.cat([pairs, reals], -1)
    is_pair = torch.cat([paired, torch.zeros_like(real_alive)], -1)
    alive = torch.cat([paired, real_alive], -1)
    inf = torch.cat([torch.zeros_like(paired), infinite.gather(-1, place) & real_alive], -1)
    # the pairs and then the real roots first, the padding last
    keep = (~alive).argsort(dim=-1, stable=True)[:, :N]
    return (
        items.gather(-1, keep),
        is_pair.gather(-1, keep),
        alive.gather(-1, keep),
        inf.gather(-1, keep),
    )


def _paired_sections(z: Tensor, p: Tensor, k: Tensor, pairing: str) -> Tensor:
    """The sections of the rows of ``z`` (B, M_b), ``p`` (B, M) and ``k`` (B), paired as
    :func:`zpk2sos`'s ``pairing`` says, all rows at once: (B, K, 5)."""
    # no roots give one section of roots at 0, the gain alone
    B, N = z.size(0), max(z.size(1), p.size(1), 1)
    real = k.dtype
    # as many zeros as poles, and an even number but for "keep_odd", with roots at 0
    N += N % 2 * (pairing != "keep_odd")
    z, p = (torch.cat([t, t.new_zeros(B, N - t.size(1))], -1) for t in (z, p))
    K = (N + 1) // 2
    zv, zc, za, zi = _conjugate_items(z, "z")
    pv, pc, pa, _ = _conjugate_items(p, "p")
    if pairing == "optimal":
        return _with_gain(_optimal_sections(zv, zc, zi, pv, pc, pa), k)
    columns = torch.arange(N, device=z.device)
    far = torch.finfo(real).max

    def at(t: Tensor, i: Tensor) -> Tensor:
        return t.gather(-1, i[:, None])[:, 0]

    def without(alive: Tensor, i: Tensor, rows: Tensor | None = None) -> Tensor:
        gone = columns == i[:, None]
        return alive & ~(gone if rows is None else gone & rows[:, None])

    sections = []
    for _ in range(K):
        # the pole closest to the unit circle
        off = (1 - pv.detach().abs()).abs()
        i_p1 = torch.where(pa, off, torch.inf).argmin(-1)
        p1, p1_pair = at(pv, i_p1), at(pc, i_p1)
        pa = without(pa, i_p1)
        reals_left = (pa & ~pc).sum(-1)
        # A lone real pole (an odd count of them, "keep_odd" only) leaves its section first
        # order. With one real zero left, a section of two poles takes a complex zero, to
        # leave the real one for that first-order section: SciPy does so only for a complex
        # pole with one real pole left, and fails in the other cases.
        lone = ~p1_pair & (reals_left == 0)
        forced = ~lone & ((za & ~zc).sum(-1) == 1)

        # its nearest zero: a real one when lone, a complex one when forced, any otherwise
        near = torch.where(zi, far, (zv.detach() - p1.detach()[:, None]).abs())
        wanted = za & ((zc == forced[:, None]) | (~lone & ~forced)[:, None])
        i_z1 = torch.where(wanted, near, torch.inf).argmin(-1)
        z1, z1_pair, z1_inf = at(zv, i_z1), at(zc, i_z1), at(zi, i_z1)
        za = without(za, i_z1)

        # a real pole takes the real pole next closest to the unit circle, a real zero the
        # real zero next nearest to the first pole; unless lone, or the zero is a pair
        second_pole = ~lone & ~p1_pair
        i_p2 = torch.where(pa & ~pc, off, torch.inf).argmin(-1)
        p2 = at(pv, i_p2).real
        pa = without(pa, i_p2, second_pole)
        second_zero = ~lone & ~z1_pair
        i_z2 = torch.where(za & ~zc, near, torch.inf).argmin(-1)
        z2, z2_inf = at(zv, i_z2).real, at(zi, i_z2)
        za = without(za, i_z2, second_zero)

        inf = torch.stack((z1_inf, second_zero & z2_inf), -1)
        b0, b1, b2 = _numerators(z1, torch.where(second_zero, z2, 0.0), inf, z1_pair).unbind(-1)
        # denominator: (1 - p1 / z) (1 - p2 / z), p2 being 0 for a lone pole
        q = torch.where(second_pole, p2, 0.0)
        a1 = torch.where(p1_pair, -p1.real * 2, -(p1.real + q))
        a2 = torch.where(p1_pair, _abs_squared(p1), p1.real * q)
        sections.append(torch.stack([b0, b1, b2, a1, a2], -1))

    # the poles closest to the unit circle came first, and go last
    return _with_gain(torch.stack(sections[::-1], 1), k)


def _numerators(z1: Tensor, z2: Tensor, inf: Tensor, pair: Tensor) -> Tensor:
    """Section numerators (..., 3): of the pair z1, conj(z1) where ``pair``, otherwise of the
    factors 1 - z_i z^-1 of z1 and z2, a factor z^-1 for a zero where ``inf`` (..., 2) is
    set."""
    u, w = z1.real, z2.real
    lead_u, lead_w = (~inf).to(u.dtype).unbind(-1)
    tail_u, tail_w = (-u).masked_fill(inf[..., 0], 1), (-w).masked_fill(inf[..., 1], 1)
    return torch.stack(
        (
            torch.where(pair, 1.0, lead_u * lead_w),
            torch.where(pair, -2 * u, lead_u * tail_w + tail_u * lead_w),
            torch.where(pair, _abs_squared(z1), tail_u * tail_w),
        ),
        -1,
    )


def _with_gain(sos: Tensor, k: Tensor) -> Tensor:
    """Sections (B, K, 5) with the gains k (B) in the first section's numerator."""
    gain = F.pad(k[:, None], (0, sos.size(1) - 1), value=1.0)
    # + 0.0 turns the -0.0 of a zero coefficient into 0.0
    return torch.cat([sos[..., :3] * gain[..., None], sos[..., 3:]], -1) + 0.0


def _assignment(cost: Tensor, which: Tensor, columns: Tensor) -> Tensor:
    """The column of each row in an assignment of minimum total cost, for P problems at once.

    Problem q's costs are ``cost[which[q]][:, columns[q]]``, n by n, for ``cost`` (R, n, m),
    ``which`` (P,) and ``columns`` (P, n), read a row at a time rather than built. Returns
    (P, n): the Hungarian algorithm by shortest augmenting paths, with loops of fixed lengths,
    so that the problems run in lockstep and nothing waits on the device.
    """
    cost = cost.detach()
    P, n = columns.shape
    # column 0 is a dummy; p holds the row (from 1) of each column, way the path back
    u = cost.new_zeros(P, n + 1)
    v = torch.zeros_like(u)
    p = torch.zeros_like(u, dtype=torch.long)
    way = torch.zeros_like(p)
    for i in range(1, n + 1):
        p[:, 0] = i
        j0 = torch.zeros_like(p[:, :1])
        minv = torch.full_like(u, torch.inf)
        used = torch.zeros_like(p, dtype=torch.bool)
        active = torch.ones_like(j0, dtype=torch.bool)
        # at most i steps find a free column for row i
        for _ in range(i):
            used = used.scatter(1, j0, used.gather(1, j0) | active)
            i0 = p.gather(1, j0)
            # a finished problem reads row -1, which its mask discards
            cur = F.pad(cost[which, i0[:, 0] - 1].gather(1, columns), (1, 0))
            cur = cur - u.gather(1, i0) - v
            better = active & ~used & (cur < minv)
            minv = torch.where(better, cur, minv)
            way = torch.where(better, j0, way)
            delta, j1 = minv.masked_fill(used, torch.inf).min(-1, keepdim=True)
            step = delta.masked_fill(~active, 0) * used
            u = u.scatter_add(1, p, step)
            v = v - step
            minv = minv - delta.masked_fill(~active, 0) + step
            j0 = torch.where(active, j1, j0)
            active = active & (p.gather(1, j0) != 0)
        # and as many steps back along the path move its rows; at column 0, way is 0
        for _ in range(i):
            j1 = way.gather(1, j0)
            p = p.scatter(1, j0, p.gather(1, j1))
            j0 = j1
    rows = torch.arange(n, device=cost.device).expand(P, n)
    return torch.empty_like(rows).scatter(1, p[:, 1:] - 1, rows)


def _optimal_sections(
    zv: Tensor, zc: Tensor, zi: Tensor, pv: Tensor, pc: Tensor, pa: Tensor
) -> Tensor:
    """The sections (B, K, 5), without the gain, whose zeros are placed in the pole groups to
    minimise their total distance, from the items of :func:`_conjugate_items` of N = 2K zeros
    and poles.

    The poles are grouped as the greedy pairing groups them. A complex zero pair takes a whole
    section and real zeros take one slot each, so every choice of sections for the complex
    pairs is solved by two assignments, all at once, and the best is kept; rows with
    different numbers of complex zero pairs are solved apart.
    """
    B, N = zv.shape
    K = N // 2
    # the pole groups: the pairs, then the real poles two by two by closeness to the circle
    off = (1 - pv.detach().abs()).abs()
    order = torch.where(pc, -torch.inf, off.masked_fill(~pa, torch.inf)).argsort(
        dim=-1, stable=True
    )
    pv, pc = pv.gather(1, order), pc.gather(1, order)
    pairs = pc.sum(-1, keepdim=True)
    group = torch.arange(K, device=zv.device)
    paired = group < pairs
    first = torch.where(paired, group, 2 * group - pairs)
    p1 = pv.gather(1, first)
    p2 = torch.where(paired, p1.conj(), pv.gather(1, (first + 1).clamp(max=N - 1)))
    slots = torch.stack((p1, p2), -1)

    # each row's zeros in their sections, and whether they are a pair or infinite
    zs = slots.new_zeros(B, K, 2, dtype=zv.dtype)
    zpair = torch.zeros_like(paired)
    zinf = torch.zeros_like(slots, dtype=torch.bool)
    # the rows by their number of complex zero pairs, read in one sync
    counts = zc.sum(-1)
    read = counts.tolist()
    present = sorted(set(read))
    groups = counts.argsort(stable=True).split([read.count(c) for c in present])
    for c, rows in zip(present, groups):
        n = len(rows)
        zp, zr, zr_inf = zv[rows, :c], zv[rows, c : N - c], zi[rows, c : N - c]
        # a pair's distance to a section's two poles, matched the nearer way
        s1, s2 = slots[rows, None, :, 0], slots[rows, None, :, 1]
        z1, z2 = zp[..., None], zp.conj()[..., None]
        pair_cost = torch.minimum(
            (z1 - s1).abs() + (z2 - s2).abs(), (z1 - s2).abs() + (z2 - s1).abs()
        )
        slot_cost = (
            (zr[..., None] - slots[rows].reshape(n, 1, N)).abs().masked_fill(zr_inf[..., None], 0)
        )
        # every choice of c sections for the pairs; the real zeros take the others' slots
        chosen = torch.tensor(list(combinations(range(K), c)), dtype=torch.long, device=zv.device)
        rest = torch.zeros(len(chosen), K, dtype=torch.int8, device=zv.device)
        rest = rest.scatter(1, chosen, 1).argsort(dim=-1, stable=True)[:, : K - c]
        rest = torch.stack((2 * rest, 2 * rest + 1), -1).flatten(1)
        # problem q is row q // choices with choice q % choices
        which = torch.arange(n, device=zv.device).repeat_interleave(len(chosen))
        total, cols = 0, []
        for cost, columns in ((pair_cost, chosen.repeat(n, 1)), (slot_cost, rest.repeat(n, 1))):
            col = _assignment(cost, which, columns)
            picked = columns.gather(1, col)
            rank = torch.arange(cost.size(1), device=zv.device)
            total = total + cost.detach()[which[:, None], rank, picked].sum(-1)
            cols.append(picked.view(n, len(chosen), -1))
        best = total.view(n, -1).argmin(-1)
        at = torch.arange(n, device=zv.device)
        sections, places = (col[at, best] for col in cols)
        flat = zs.new_zeros(n, N).scatter(1, places, zr)
        flat_inf = torch.zeros_like(flat, dtype=torch.bool).scatter(1, places, zr_inf)
        pair = torch.zeros_like(paired[rows]).scatter(1, sections, True)
        values = flat.view(n, K, 2)
        values = values.scatter(
            1, sections[..., None].expand(-1, -1, 2), torch.stack((zp, zp.conj()), -1)
        )
        zs = zs.index_put((rows,), values)
        zpair = zpair.index_put((rows,), pair)
        zinf = zinf.index_put((rows,), flat_inf.view(n, K, 2))

    b = _numerators(zs[..., 0], zs[..., 1], zinf, zpair)
    a1 = torch.where(paired, -2 * p1.real, -(p1 + p2).real)
    a2 = torch.where(paired, _abs_squared(p1), (p1 * p2).real)
    sos = torch.cat((b, torch.stack((a1, a2), -1)), -1)
    # the poles closest to the unit circle last
    closeness = (1 - slots.detach().abs()).abs().amin(-1)
    order = closeness.argsort(dim=-1, descending=True, stable=True)
    return sos.gather(1, order[..., None].expand(-1, -1, 5))


@_in_accumulation_dtype
def zpk2sos(
    z: Tensor, p: Tensor, k: Tensor, pairing: str = "nearest"
) -> Tensor | tuple[Tensor, Tensor]:
    r"""Convert zeros, poles and a gain to second-order sections.

    The zeros :math:`z_i`, poles :math:`p_j` and gain :math:`k` are those of

    .. math::
        H(z) = k z^{-D}
            \frac{\prod_{i=1}^{M_b - D} (1 - z_i z^{-1})}
                 {\prod_{j=1}^{M} (1 - p_j z^{-1})},

    where :math:`D` is the number of zeros that are ``inf``, and
    :math:`z_1, \dots, z_{M_b - D}` are the other zeros. The result is
    :math:`K` sections, with

    .. math::
        H(z) = \prod_{l=1}^{K}
            \frac{b_{l0} + b_{l1} z^{-1} + b_{l2} z^{-2}}
                 {1 + a_{l1} z^{-1} + a_{l2} z^{-2}},

    where a section's two zeros, and its two poles, are each real or a
    complex-conjugate pair of :math:`H(z)`. The :math:`M_b` zeros, those at
    infinity included, and the :math:`M` poles are :attr:`z` and :attr:`p`.
    The shorter of the two is padded to the length of the other with roots at
    the origin, which leave :math:`H(z)` as it is, so that
    :math:`K = \max(\lceil \max(M_b, M) / 2 \rceil, 1)`; with no roots,
    the one section is the gain alone, :math:`b_{10} = k`.

    With ``'nearest'`` and ``'keep_odd'``, the roots are paired to keep the
    peak gain of each section low, as :func:`scipy.signal.zpk2sos` does.
    Working back from the last section, each takes the remaining pole whose
    magnitude is closest to 1, with its conjugate or a second real pole, and
    the zeros nearest to that pole in the complex plane, where a complex zero
    comes with its conjugate. A zero at infinity is taken as farther than any
    other.

    With ``'optimal'``, the poles are grouped alike, each complex pair in one
    section and the real poles two by two in order of closeness to the unit
    circle, and the zeros are placed to minimise the sum over the sections of
    the distance from a section's two zeros to its two poles, matched the
    nearer way, a zero at infinity adding nothing. Which of several
    placements of equal distance is returned is unspecified, and may differ
    between devices.

    In every pairing, the poles closest to the unit circle are in the last
    sections, and the first section's numerator carries the gain. The pairing
    is a discrete choice: gradients reach the roots through the coefficients
    of their sections, not through the choice.

    Args:
        z (Tensor): the zeros, real or complex, of shape :math:`(M_b)` or
            :math:`(B, M_b)` for :math:`B` filters. The complex ones come in
            conjugate pairs. A zero may be ``inf``, as in :func:`zpk2tf`.
        p (Tensor): the poles, as :attr:`z`, of shape :math:`(M)` or
            :math:`(B, M)`.
        k (Tensor): the gain, of shape :math:`()` or :math:`(B)`. An
            unbatched one of :attr:`z`, :attr:`p` and :attr:`k` is shared by
            the batch.
        pairing (str, optional): ``'nearest'``, ``'keep_odd'`` or
            ``'optimal'``, how to pair the roots, as above. When
            :math:`\max(M_b, M)` is odd, ``'nearest'`` and ``'optimal'`` add
            one more pole and zero at the origin and pair them like the other
            roots; ``'keep_odd'`` keeps one section of first order, with
            :math:`b_{l2} = a_{l2} = 0`, and gives a section of two poles a
            complex pair of zeros when one real zero is left, so that the real
            zero goes to the first-order section. ``'nearest'`` and
            ``'keep_odd'`` are the same when it is even. Default:
            ``'nearest'``.

    Returns:
        the sections, of shape :math:`(K, 5)` and the real dtype of the inputs'
        precision, as :func:`~philtorch.lti.sosfilt` takes them: row :math:`l`
        is :math:`b_{l0}, b_{l1}, b_{l2}, a_{l1}, a_{l2}`. If any input is
        batched, the sections are of shape :math:`(B K, 5)`, those of one filter
        in consecutive rows, and a second tensor gives the filter each belongs
        to, of shape :math:`(B K)` and dtype ``torch.int64``: the two go
        straight into :func:`~philtorch.lti.sosfilt`.

    Raises:
        ValueError: if :attr:`z` or :attr:`p` is not 1-D or 2-D, :attr:`k` is
            not 0-D or 1-D, if two batched arguments have different batch
            sizes, if one is neither floating-point nor complex, if
            :attr:`z`, :attr:`p` and :attr:`k` differ in precision or device,
            :attr:`k` is complex, :attr:`pairing` is unknown, or a complex
            root has no conjugate, up to rounding.

    See Also:
        - :func:`sos2zpk`
        - :func:`~philtorch.lti.sosfilt`
        - :func:`sos2tf`
        - :func:`sos2ss`

    Note:
        Unlike :func:`scipy.signal.zpk2sos`, this function takes batches, which
        it returns as flat sections and a batch index; it takes a zero at
        ``inf`` as the factor :math:`z^{-1}`, a delay of one sample, where SciPy
        returns infinite or NaN coefficients; with ``pairing='keep_odd'`` it
        also pairs the roots that SciPy fails to pair.

    Note:
        ``pairing='optimal'``, which SciPy lacks, solves every choice of
        sections for the :math:`Q` complex zero pairs at once,
        :math:`\binom{K}{Q}` of them: its time and memory grow quickly with the
        order when the zeros mix real ones and complex pairs.

    Example::

        >>> from philtorch.lti import zpk2sos
        >>> # (1 + z^-1)(1 + z^-1 + 0.5 z^-2)
        >>> # / ((1 - 0.75 z^-1)(1 - 1.6 z^-1 + 0.65 z^-2)): 'nearest' adds
        >>> # a pole and a zero at the origin; the poles 0.8 ± 0.1j take the
        >>> # zeros -1 and 0
        >>> z = torch.tensor([-1.0, -0.5 + 0.5j, -0.5 - 0.5j])
        >>> p = torch.tensor([0.75, 0.8 + 0.1j, 0.8 - 0.1j])
        >>> k = torch.tensor(1.0)
        >>> zpk2sos(z, p, k)
        tensor([[ 1.0000,  1.0000,  0.5000, -0.7500,  0.0000],
                [ 1.0000,  1.0000,  0.0000, -1.6000,  0.6500]])
        >>> zpk2sos(z, p, k, pairing="keep_odd")
        tensor([[ 1.0000,  1.0000,  0.0000, -0.7500,  0.0000],
                [ 1.0000,  1.0000,  0.5000, -1.6000,  0.6500]])
        >>> # 2 z^-1 (1 - 0.5 z^-1) / ((1 - 0.9 z^-1)(1 + 0.2 z^-1))
        >>> z = torch.tensor([torch.inf, 0.5])
        >>> p = torch.tensor([0.9, -0.2])
        >>> zpk2sos(z, p, torch.tensor(2.0))
        tensor([[ 0.0000,  2.0000, -1.0000, -0.7000, -0.1800]])
        >>> # two filters of one section each, both in one tensor
        >>> z = torch.tensor([[-1.0, -1.0], [0.5, -0.5]])
        >>> p = torch.tensor([[0.8 + 0.3j, 0.8 - 0.3j], [0.9 + 0j, -0.2 + 0j]])
        >>> sos, batch_index = zpk2sos(z, p, torch.tensor(2.0))
        >>> sos
        tensor([[ 2.0000,  4.0000,  2.0000, -1.6000,  0.7300],
                [ 2.0000,  0.0000, -0.5000, -0.7000, -0.1800]])
        >>> batch_index
        tensor([0, 1])
    """
    if pairing not in _PAIRINGS:
        raise ValueError(f"pairing must be one of {_PAIRINGS}, got {pairing!r}.")
    z, p, k, batched = _zpk_inputs(z, p, k)
    if k.is_complex():
        raise ValueError(f"k must be real, got {k.dtype}.")
    sos = _paired_sections(z, p, k, pairing)
    if not batched:
        return sos[0]
    B, K = sos.shape[:2]
    return sos.reshape(B * K, 5), torch.arange(B * K, device=sos.device) // K


@_in_accumulation_dtype
def tf2sos(b: Tensor, a: Tensor, pairing: str = "nearest") -> Tensor | tuple[Tensor, Tensor]:
    r"""Convert transfer function coefficients to second-order sections.

    For

    .. math::
        H(z) = \frac{b_0 + b_1 z^{-1} + \cdots + b_{M_b} z^{-M_b}}
                    {1 + a_1 z^{-1} + \cdots + a_M z^{-M}},

    this finds the zeros and poles of :math:`H(z)` as :func:`tf2zpk` does and
    pairs them into sections as :func:`zpk2sos` does.

    The roots are ill-conditioned at high orders, as in :func:`tf2zpk`: for
    a filter of a high order, find its sections with :func:`zpk2sos` from its
    zeros and poles, when you have them.

    Args:
        b (Tensor): numerator coefficients, of shape
            :math:`(M_b + 1)` or :math:`(B, M_b + 1)` for :math:`B` filters.
        a (Tensor): denominator coefficients without the leading 1,
            of shape :math:`(M)` or :math:`(B, M)`. An unbatched one of
            :attr:`b` and :attr:`a` is shared by the batch.
        pairing (str, optional): ``'nearest'``, ``'keep_odd'`` or
            ``'optimal'``, how to pair the roots, as in :func:`zpk2sos`.
            Default: ``'nearest'``.

    Returns:
        the sections, as in :func:`zpk2sos`, of shape :math:`(K, 5)` and
        :attr:`b`'s dtype, with
        :math:`K = \max(\lceil \max(M_b, M) / 2 \rceil, 1)`. With a batched
        :attr:`b` or :attr:`a`, a tuple of the sections, of shape
        :math:`(B K, 5)`, and the filter each belongs to, of shape
        :math:`(B K)` and dtype ``torch.int64``.

    Raises:
        ValueError: if :attr:`b` or :attr:`a` is complex, or invalid as in
            :func:`tf2zpk`, or :attr:`pairing` is unknown.

    See Also:
        - :func:`sos2tf`
        - :func:`~philtorch.lti.sosfilt`
        - :func:`zpk2sos`

    Note:
        Unlike :func:`scipy.signal.tf2sos`, this function keeps the leading
        zero coefficients of :attr:`b`, which delay the filter, as zeros at
        infinity instead of trimming them.

    Example::

        >>> from philtorch.lti import tf2sos
        >>> # (1 + z^-1)^2 / (1 - 1.6 z^-1 + 0.73 z^-2)
        >>> b = torch.tensor([1.0, 2.0, 1.0])
        >>> a = torch.tensor([-1.6, 0.73])
        >>> tf2sos(b, a)
        tensor([[ 1.0000,  2.0000,  1.0000, -1.6000,  0.7300]])
    """
    if b.is_complex() or a.is_complex():
        raise ValueError(f"b and a must be real, got {b.dtype} and {a.dtype}.")
    return zpk2sos(*tf2zpk(b, a), pairing=pairing)


@_in_accumulation_dtype
def tf2ss(b: Tensor, a: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    r"""Convert a transfer function to a state-space model.

    For

    .. math::
        H(z) = \frac{b_0 + b_1 z^{-1} + \cdots + b_{M_b} z^{-M_b}}
                    {1 + a_1 z^{-1} + \cdots + a_M z^{-M}},

    the model is the controllable canonical form, in the convention of
    :func:`~philtorch.lti.state_space`. Integer coefficients give an exact
    integer model. With :math:`M' = \max(M, M_b)`,
    :math:`b_i = 0` for :math:`i > M_b` and :math:`a_j = 0` for :math:`j > M`,
    its matrices are

    .. math::
        A = \begin{bmatrix}
            -a_1 & -a_2 & \cdots & -a_{M'-1} & -a_{M'} \\
            1 & 0 & \cdots & 0 & 0 \\
            0 & 1 & \cdots & 0 & 0 \\
            \vdots & \vdots & \ddots & \vdots & \vdots \\
            0 & 0 & \cdots & 1 & 0
        \end{bmatrix}, \quad
        B = \begin{bmatrix} 1 \\ 0 \\ \vdots \\ 0 \end{bmatrix},

    .. math::
        C^\top = \begin{bmatrix}
            b_1 - b_0 a_1 & b_2 - b_0 a_2 & \cdots & b_{M'} - b_0 a_{M'}
        \end{bmatrix}, \quad D = b_0.

    Args:
        b (Tensor): numerator coefficients :math:`b_0, \dots, b_{M_b}`, of
            shape :math:`(M_b + 1)` or :math:`(\text{batch}, M_b + 1)`, with
            any :math:`M_b \ge 0`.
        a (Tensor): denominator coefficients :math:`a_1, \dots, a_M` without
            the leading 1, of shape :math:`(M)` or :math:`(\text{batch}, M)`,
            with any :math:`M \ge 0`. An unbatched one of :attr:`b` and
            :attr:`a` is shared by the batch.

    Returns:
        the matrices :math:`A`, :math:`B`, :math:`C` and :math:`D`, of
        :attr:`b`'s dtype, for a scalar input and output: of shapes
        :math:`(\text{batch}, M', M')`, :math:`(\text{batch}, M')`,
        :math:`(\text{batch}, M')` and :math:`(\text{batch})`, or without the
        batch dimension when :attr:`b` and :attr:`a` are unbatched.
        :math:`A`, :math:`B` and :math:`C` are empty when :math:`M' = 0`,
        where the filter is the gain :math:`D = b_0`.

    Raises:
        ValueError: if :attr:`b` or :attr:`a` is not 1-D or 2-D or not
            integer, floating-point or complex, if :attr:`b` and :attr:`a`
            don't share a dtype and a device, if two batched arguments have
            different batch sizes, or if :attr:`b` has no coefficient.

    See Also:
        - :func:`ss2tf`
        - :func:`~philtorch.lti.state_space`
        - :func:`sos2ss`: a better-conditioned model of a high-order filter,
          from its sections.

    Note:
        Unlike :func:`scipy.signal.tf2ss`, which raises an error when
        :math:`M_b > M`, this pads :attr:`a` with zero coefficients, which are
        poles at the origin.

    Example::

        >>> from philtorch.lti import lfilter, state_space, tf2ss
        >>> # (1 + 0.5 z^-1) / (1 - 0.5 z^-1 + 0.25 z^-2)
        >>> b, a = torch.tensor([1.0, 0.5]), torch.tensor([-0.5, 0.25])
        >>> A, B, C, D = tf2ss(b, a)
        >>> A
        tensor([[ 0.5000, -0.2500],
                [ 1.0000,  0.0000]])
        >>> # the impulse response, both ways
        >>> x = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
        >>> state_space(A, x, B, C, D)
        tensor([[ 1.0000,  1.0000,  0.2500, -0.1250]])
        >>> lfilter(b, a, x)
        tensor([[ 1.0000,  1.0000,  0.2500, -0.1250]])
    """
    b, a, batched = _tf_inputs(b, a, integers=True)
    b, a, C, D = _ssm.direct_form(b, a)
    B = torch.zeros_like(a)
    B[..., :1] = 1
    model = companion(a), B, C, D
    return model if batched else tuple(t[0] for t in model)


def _ss_inputs(
    A: Tensor, B: Tensor, C: Tensor, D: Tensor
) -> tuple[Tensor, Tensor, Tensor, Tensor, bool]:
    """Check a model as :func:`ss2tf` takes it and make it batched: A (batch, M, M), B and C
    (batch, M), D (batch); returns it and whether any argument was batched."""
    if A.dim() not in (2, 3):
        raise ValueError(f"A must be 2D or 3D, got {tuple(A.shape)}.")
    M = A.size(-1)
    if A.size(-2) != M:
        raise ValueError(f"A must be square, got {tuple(A.shape[-2:])}.")
    if D.dim() not in (0, 1):
        raise ValueError(f"D must be 0D or 1D, got {tuple(D.shape)}.")
    (A, B, C, D), batched = _as_batch(A=A.flatten(-2), B=B, C=C, D=D.unsqueeze(-1))
    A, D = A.unflatten(-1, (M, M)), D[:, 0]
    for name, t in (("B", B), ("C", C)):
        if t.size(-1) != M:
            raise ValueError(f"{name} must have length M = {M}, got {t.size(-1)}.")
    _check_inexact(A=A, B=B, C=C, D=D)
    return A, B, C, D, batched


def _characteristic(A: Tensor, B: Tensor, C: Tensor, D: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """The numerator (batch, M + 1) and denominator (batch, M) of :func:`ss2tf` for a batched
    model, and A's eigenvalues (batch, M), complex."""
    poles, shifted = torch.linalg.eigvals(torch.stack((A, A - B[..., :, None] * C[..., None, :])))
    a, b = _from_roots(poles), _from_roots(shifted)
    # the polynomials' first coefficient is 1: b = det(I - (A - B C^T) z^-1) + (D - 1) a
    b = b + (D - 1)[:, None] * a
    a = a[:, 1:]
    if not A.is_complex():
        a, b = a.real, b.real
    return b, a, poles


@_in_accumulation_dtype
def ss2tf(A: Tensor, B: Tensor, C: Tensor, D: Tensor) -> tuple[Tensor, Tensor]:
    r"""Convert a state-space model to a transfer function.

    For the model of :func:`~philtorch.lti.state_space`, this returns the
    coefficients of

    .. math::
        H(z) = D + C^\top (z I - A)^{-1} B
             = \frac{b_0 + b_1 z^{-1} + \cdots + b_M z^{-M}}
                    {1 + a_1 z^{-1} + \cdots + a_M z^{-M}},

    where :math:`M` is the number of states, the denominator is
    :math:`\det(I - A z^{-1})`, and the numerator is
    :math:`\det(I - (A - B C^\top) z^{-1}) + (D - 1) \det(I - A z^{-1})`.
    The determinants are computed from the eigenvalues of :math:`A` and
    :math:`A - B C^\top`, whose accuracy and gradients are those of the roots
    of :func:`tf2zpk`.

    Args:
        A (Tensor): state matrices, of shape :math:`(M, M)` or
            :math:`(\text{batch}, M, M)`, with any :math:`M \ge 0`.
        B (Tensor): input vectors, of shape :math:`(M)` or
            :math:`(\text{batch}, M)`.
        C (Tensor): output vectors, of shape :math:`(M)` or
            :math:`(\text{batch}, M)`.
        D (Tensor): feedthrough gains, of shape :math:`()` or
            :math:`(\text{batch})`. An unbatched one of :attr:`A`, :attr:`B`,
            :attr:`C` and :attr:`D` is shared by the batch.

    Returns:
        the numerator :math:`b`, of shape :math:`(M + 1)`, and the denominator
        :math:`a` without its leading 1, of shape :math:`(M)`, in ascending
        powers of :math:`z^{-1}`, with a leading :math:`\text{batch}` when any
        argument is batched. They are real when the arguments are, and complex
        when they are. For :math:`M = 0`, :math:`b` is the one coefficient
        :math:`D` and :math:`a` is empty.

    Raises:
        ValueError: if :attr:`A` is not 2-D or 3-D and square, :attr:`B` or
            :attr:`C` is not 1-D or 2-D of length :math:`M`, :attr:`D` is not
            0-D or 1-D, if two batched arguments have different batch sizes,
            if an argument is not floating-point or complex, or if
            :attr:`A`, :attr:`B`, :attr:`C` and :attr:`D` don't share a dtype
            and a device.

    See Also:
        - :func:`tf2ss`

    Note:
        Unlike :func:`scipy.signal.ss2tf`, which takes several inputs and
        outputs and an ``input`` index, this takes a single input and output:
        for input :math:`j` and output :math:`i` of a larger model, call
        ``ss2tf(A, B[:, j], C[i], D[i, j])``.

    Example::

        >>> from philtorch.lti import ss2tf
        >>> # the model of (1 + 0.5 z^-1) / (1 - 0.5 z^-1 + 0.25 z^-2)
        >>> A = torch.tensor([[0.5, -0.25], [1.0, 0.0]])
        >>> B, C = torch.tensor([1.0, 0.0]), torch.tensor([1.0, -0.25])
        >>> b, a = ss2tf(A, B, C, torch.tensor(1.0))
        >>> b
        tensor([1.0000, 0.5000, 0.0000])
        >>> a
        tensor([-0.5000,  0.2500])
    """
    A, B, C, D, batched = _ss_inputs(A, B, C, D)
    b, a, _ = _characteristic(A, B, C, D)
    return (b, a) if batched else (b[0], a[0])


@_in_accumulation_dtype
def zpk2ss(z: Tensor, p: Tensor, k: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    r"""Convert zeros, poles and a gain to a state-space model.

    This is the controllable canonical form of :func:`tf2ss` for the
    transfer function of :func:`zpk2tf`,

    .. math::
        H(z) = k \frac{\prod_{i=1}^{M_b} (1 - z_i z^{-1})}
                      {\prod_{j=1}^{M} (1 - p_j z^{-1})},

    with a zero at ``inf`` as :func:`zpk2tf` takes it. Integer zeros, poles
    and gain give an exact integer model, on CPU only. To get a real model of
    a real filter, better conditioned at high orders, pass the sections of
    :func:`zpk2sos` to :func:`sos2ss`.

    Args:
        z (Tensor): the zeros, of shape :math:`(M_b)` or
            :math:`(\text{batch}, M_b)`, with any :math:`M_b \ge 0`. A zero
            may be ``inf``.
        p (Tensor): the poles, of shape :math:`(M)` or
            :math:`(\text{batch}, M)`, with any :math:`M \ge 0`.
        k (Tensor): the gain, of shape :math:`()` or :math:`(\text{batch})`.
            An unbatched one of :attr:`z`, :attr:`p` and :attr:`k` is shared
            by the batch.

    Returns:
        the matrices :math:`A`, :math:`B`, :math:`C` and :math:`D` of
        :func:`~philtorch.lti.state_space`, for a scalar input and output: of
        shapes :math:`(\text{batch}, M', M')`, :math:`(\text{batch}, M')`,
        :math:`(\text{batch}, M')` and :math:`(\text{batch})`, with
        :math:`M' = \max(M, M_b)`, or without the batch dimension when
        :attr:`z`, :attr:`p` and :attr:`k` are unbatched. They have the dtype
        of :attr:`z`, :attr:`p` and :attr:`k` when these are all real or
        integer, and are complex, of their precision, when any is.
        :math:`A`, :math:`B` and :math:`C` are empty when :math:`M' = 0`,
        where the filter is the gain :math:`D = k`.

    Raises:
        ValueError: if :attr:`z`, :attr:`p` or :attr:`k` is invalid, as in
            :func:`zpk2tf`.

    See Also:
        - :func:`ss2zpk`
        - :func:`~philtorch.lti.state_space`
        - :func:`sos2ss`: a better-conditioned model of a high-order filter,
          from its sections.

    Note:
        Unlike :func:`scipy.signal.zpk2ss`, which delays the filter by
        :math:`M - M_b` samples when there are fewer zeros than poles, this
        reads the factors in powers of :math:`z^{-1}`, so only a zero at
        ``inf`` delays it, by one sample each.

    Example::

        >>> from philtorch.lti import lfilter, state_space, zpk2ss, zpk2tf
        >>> # 2 (1 - 0.5 z^-1) / ((1 - 0.75 z^-1) (1 - 0.25 z^-1))
        >>> z, p = torch.tensor([0.5]), torch.tensor([0.75, 0.25])
        >>> k = torch.tensor(2.0)
        >>> A, B, C, D = zpk2ss(z, p, k)
        >>> # the impulse response, both ways
        >>> x = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
        >>> state_space(A, x, B, C, D)
        tensor([[2.0000, 1.0000, 0.6250, 0.4375]])
        >>> lfilter(*zpk2tf(z, p, k), x)
        tensor([[2.0000, 1.0000, 0.6250, 0.4375]])
    """
    return tf2ss(*zpk2tf(z, p, k))


@_in_accumulation_dtype
def ss2zpk(A: Tensor, B: Tensor, C: Tensor, D: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    r"""Convert a state-space model to zeros, poles and a gain.

    For the model of :func:`~philtorch.lti.state_space`, this returns the
    zeros :math:`z_i`, the poles :math:`p_j` and the gain :math:`k` of

    .. math::
        H(z) = D + C^\top (z I - A)^{-1} B
             = k \frac{\prod_{i=1}^{M} (1 - z_i z^{-1})}
                      {\prod_{j=1}^{M} (1 - p_j z^{-1})},

    where :math:`M` is the number of states and a zero at ``inf`` is the
    factor :math:`z^{-1}` in place of :math:`1 - z_i z^{-1}`. The poles are the
    eigenvalues of :math:`A`. The gain :math:`k` is the first coefficient
    :math:`b_i` of the numerator of :math:`H(z)`, in powers of :math:`z^{-1}`,
    that is not zero, and each zero coefficient before it, such as
    :math:`b_0 = D = 0`, gives a zero at ``inf``, listed after the finite ones;
    a numerator whose coefficients are all zero gives :math:`k = 0` and
    :math:`M` zeros at ``inf``. For :math:`M = 0`, :math:`z` and :math:`p` are
    empty and :math:`k = D`. The zeros and poles have the accuracy and
    gradients of those of :func:`tf2zpk`.

    Args:
        A (Tensor): state matrices, of shape :math:`(M, M)` or
            :math:`(\text{batch}, M, M)`, with any :math:`M \ge 0`.
        B (Tensor): input vectors, of shape :math:`(M)` or
            :math:`(\text{batch}, M)`.
        C (Tensor): output vectors, of shape :math:`(M)` or
            :math:`(\text{batch}, M)`.
        D (Tensor): feedthrough gains, of shape :math:`()` or
            :math:`(\text{batch})`. An unbatched one of :attr:`A`, :attr:`B`,
            :attr:`C` and :attr:`D` is shared by the batch.

    Returns:
        the zeros :math:`z` and the poles :math:`p`, complex and of shape
        :math:`(M)`, and the gain :math:`k`, of shape :math:`()`, which is real
        when the arguments are, and complex when they are. With any batched
        argument, they have a leading :math:`\text{batch}`.

    Raises:
        ValueError: if an argument is invalid, as in :func:`ss2tf`.

    See Also:
        - :func:`zpk2ss`

    Note:
        Unlike :func:`scipy.signal.ss2zpk`, this takes a single input and
        output, and lists a zero at infinity as ``inf``, where SciPy trims it.

    Example::

        >>> from philtorch.lti import ss2zpk
        >>> # 0.25 z^-1 (1 - 0.5 z^-1) / ((1 - 0.5 z^-1) (1 - 0.25 z^-1)), a
        >>> # zero at infinity as D = 0, and a common factor kept
        >>> A = torch.tensor([[0.75, -0.125], [1.0, 0.0]])
        >>> B, C = torch.tensor([1.0, 0.0]), torch.tensor([0.25, -0.125])
        >>> z, p, k = ss2zpk(A, B, C, torch.tensor(0.0))
        >>> z.real
        tensor([0.5000,    inf])
        >>> p.real.sort().values
        tensor([0.2500, 0.5000])
        >>> k
        tensor(0.2500)
    """
    A, B, C, D, batched = _ss_inputs(A, B, C, D)
    b, _, p = _characteristic(A, B, C, D)
    z, k = _numerator_zeros(b)
    return (z, p, k) if batched else (z[0], p[0], k[0])


def _lattice_inputs(*, integers: bool = False, **named: Tensor) -> tuple[list[Tensor], bool]:
    """Check the arguments of a lattice conversion and make them 2-D; with ``integers`` they may
    be integer tensors.

    Returns them and whether any was batched.
    """
    tensors, batched = _as_batch(**named)
    _check_inexact(integers=integers, **named)
    return tensors, batched


def _lattice_output(t: Tensor, batched: bool) -> Tensor:
    """Drop a result's batch dimension if no input had one.

    A result with no elements is built anew, outside the autograd graph.
    """
    t = t if batched else t[0]
    return t.new_empty(t.shape) if t.numel() == 0 else t


def _step_up(k: Tensor, v: Tensor | None = None) -> tuple[Tensor, Tensor | None]:
    """The coefficients of A_S, with its leading 1, and with ladder coefficients ``v`` those of
    the numerator, the sum of v_m times the backward polynomial of A_m, for m = 0, ..., L - 1.

    ``k`` is of shape (B, M) and ``v`` of shape (B, L); without ``v``, L = M + 1. The stages
    number S = max(M, L - 1), with zeros appended to ``k``, whose stages leave A unchanged. The
    results are of shapes (B, S + 1) and (B, L).
    """
    L = k.size(-1) + 1 if v is None else v.size(-1)
    k = F.pad(k, (0, max(L - 1 - k.size(-1), 0)))
    A = k.new_ones(k.size(0), 1)
    b = None if v is None else F.pad(v[:, :1], (0, L - 1))
    for m in range(k.size(-1)):
        A = F.pad(A, (0, 1))
        A = A + k[:, m : m + 1] * A.flip(-1).conj()
        if v is not None and m + 1 < L:
            b = b + v[:, m + 1 : m + 2] * F.pad(A.flip(-1).conj(), (0, L - m - 2))
    return A, b


def _step_down(a: Tensor, b: Tensor | None = None) -> tuple[Tensor, Tensor | None]:
    """The reflection coefficients of A_M = 1 + a, and with a numerator ``b`` the ladder
    coefficients of b / A_M.

    ``a`` is of shape (B, M) and ``b`` of shape (B, L) with L <= M + 1; the results are of
    shapes (B, M) and (B, L): the ladder coefficients beyond the L-th are zero.
    """
    A = F.pad(a, (1, 0), value=1)
    ks, vs = [], []
    for m in range(a.size(-1), 0, -1):
        backward = A.flip(-1).conj()
        if b is not None and m < b.size(-1):
            # a copy, so that the earlier stages can be freed
            vs.append(b[:, m : m + 1].clone())
            b = (b - vs[-1] * backward)[:, :m]
        km = A[:, m : m + 1].clone()
        ks.append(km)
        A = ((A - km * backward) / (1 - _abs_squared(km)))[:, :m]
    k = torch.cat([a.new_empty(a.size(0), 0), *ks[::-1]], -1)
    return k, None if b is None else torch.cat([b, *vs[::-1]], -1)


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
    D = (v * Bext[..., :L]).sum(-1, dtype=v.dtype)
    return Aext[..., :M, :], Bext[..., :M], C, D


@_in_accumulation_dtype
def rc2poly(k: Tensor) -> Tensor:
    r"""Convert reflection coefficients to a denominator polynomial.

    The reflection coefficients :math:`k_1, \dots, k_M` are those of a lattice
    of :math:`M` stages. This returns the coefficients of the polynomial
    :math:`A_M(z)` that the stages build up, by the step-up recursion

    .. math::
        A_0(z) = 1, \qquad
        A_m(z) = A_{m-1}(z) + k_m z^{-1} \tilde{A}_{m-1}(z),
        \quad m = 1, \dots, M,

    where :math:`\tilde{A}_m(z) = z^{-m} \overline{A_m(1 / \bar{z})}` has the
    coefficients of :math:`A_m(z)` reversed and conjugated. The last
    coefficient of :math:`A_m(z)` is :math:`k_m`. :math:`A_M(z)` is the
    denominator of the feedback lattice of :func:`latcfilt`, and the transfer
    function of the FIR lattice of :func:`latcfir`. Integer reflection
    coefficients give exact integer coefficients.

    Args:
        k (Tensor): reflection coefficients :math:`k_1, \dots, k_M`, of shape
            :math:`(M)` or :math:`(B, M)`.

    Returns:
        the denominator coefficients :math:`a_1, \dots, a_M` of
        :math:`A_M(z) = 1 + a_1 z^{-1} + \cdots + a_M z^{-M}`, without the
        leading 1, of :attr:`k`'s shape, empty when :math:`M = 0`.

    Raises:
        ValueError: if :attr:`k` is not 1-D or 2-D, or is not integer,
            floating-point or complex.

    See Also:
        - :func:`poly2rc`
        - :func:`~philtorch.lti.latcfilt`
        - :func:`~philtorch.lti.latcfir`

    Example::

        >>> from philtorch.lti import rc2poly
        >>> # A_2(z) = 1 + 0.625 z^-1 + 0.25 z^-2
        >>> rc2poly(torch.tensor([0.5, 0.25]))
        tensor([0.6250, 0.2500])
    """
    (k,), batched = _lattice_inputs(integers=True, k=k)
    return _lattice_output(_step_up(k)[0][:, 1:], batched)


@_in_accumulation_dtype
def poly2rc(a: Tensor) -> Tensor:
    r"""Convert a denominator polynomial to reflection coefficients.

    For :math:`A_M(z) = 1 + a_1 z^{-1} + \cdots + a_M z^{-M}`, this runs the
    step-down recursion

    .. math::
        k_m = a^{(m)}_m, \qquad
        A_{m-1}(z) = \frac{A_m(z) - k_m \tilde{A}_m(z)}{1 - |k_m|^2},
        \quad m = M, \dots, 1,

    where :math:`a^{(m)}_m` is the last coefficient of :math:`A_m(z)`, and
    :math:`\tilde{A}_m(z)` is as in :func:`rc2poly`, whose inverse this is.
    It returns the reflection coefficients :math:`k_1, \dots, k_M` of the
    lattices whose polynomial is :math:`A_M(z)`, the denominator of the
    feedback lattice of :func:`latcfilt` and the transfer function of the FIR
    lattice of :func:`latcfir`. Where some :math:`|k_m| = 1` with
    :math:`m \ge 2`, the recursion divides by zero and the result has
    infinite or NaN coefficients.

    Args:
        a (Tensor): denominator coefficients :math:`a_1, \dots, a_M` without
            the leading 1, of shape :math:`(M)` or :math:`(B, M)`.

    Returns:
        the reflection coefficients, of :attr:`a`'s shape, empty when
        :math:`M = 0`.

    Raises:
        ValueError: if :attr:`a` is not 1-D or 2-D, or is not floating-point
            or complex.

    See Also:
        - :func:`rc2poly`
        - :func:`~philtorch.lti.latcfilt`
        - :func:`~philtorch.lti.latcfir`

    Example::

        >>> from philtorch.lti import poly2rc
        >>> # A_5(z) = 1 + 0.6149 z^-1 + 0.9899 z^-2 + 0.0031 z^-4 - 0.0082 z^-5
        >>> a = torch.tensor([0.6149, 0.9899, 0.0, 0.0031, -0.0082])
        >>> poly2rc(a)
        tensor([ 0.3090,  0.9801,  0.0031,  0.0081, -0.0082])
    """
    (a,), batched = _lattice_inputs(a=a)
    return _lattice_output(_step_down(a)[0], batched)


@_in_accumulation_dtype
def levinson(r: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    r"""Solve the normal equations of linear prediction from an autocorrelation.

    For a signal :math:`x[n]`, the polynomial
    :math:`A_M(z) = 1 + a_1 z^{-1} + \cdots + a_M z^{-M}` that minimises the
    energy :math:`e` of :math:`x[n]` filtered by it, the prediction error,
    solves the normal equations, and gives the error

    .. math::
        \sum_{j=0}^{M} a_j \, r[i - j] = 0, \quad i = 1, \dots, M, \qquad
        e = \sum_{j=0}^{M} a_j \, r[-j],

    with :math:`a_0 = 1`, in the autocorrelation
    :math:`r[i] = \sum_n x[n + i] \overline{x[n]}`,
    :math:`r[-i] = \overline{r[i]}`. This solves them from :attr:`r` by the
    Levinson-Durbin recursion of `Linear prediction\: A tutorial review`_
    (Makhoul, 1975), which also gives the reflection coefficients
    :math:`k_1, \dots, k_M` of :math:`A_M(z)`, those :func:`poly2rc` returns.
    It assumes the Toeplitz matrix :math:`r[i - j]` is positive definite, as
    it is for a nonzero :math:`x[n]`; otherwise some :math:`|k_m| \ge 1` or
    :math:`e \le 0`, and the result may have infinite or NaN entries.

    Args:
        r (Tensor): the autocorrelation :math:`r[0], \dots, r[M]`, of shape
            :math:`(M + 1)` or :math:`(B, M + 1)`.

    Returns:
        a tuple of three tensors, :math:`a_1, \dots, a_M`, :math:`e` in
        :attr:`r`'s real dtype, and :math:`k_1, \dots, k_M`, of shapes
        :math:`(M)`, :math:`()` and :math:`(M)`, with a leading :math:`B` when
        :attr:`r` is batched.

    Raises:
        ValueError: if :attr:`r` is not 1-D or 2-D, has no :math:`r[0]`, or
            is not floating-point or complex.

    See Also:
        - :func:`poly2rc`

    Example::

        >>> from philtorch.lti import levinson
        >>> # A_2(z) = 1 - 1.1111 z^-1 + 0.3889 z^-2
        >>> a, e, k = levinson(torch.tensor([1.0, 0.8, 0.5]))
        >>> a
        tensor([-1.1111,  0.3889])
        >>> e
        tensor(0.3056)
        >>> k
        tensor([-0.8000,  0.3889])

    .. _Linear prediction\: A tutorial review:
        https://doi.org/10.1109/PROC.1975.9792
    """
    (r,), batched = _lattice_inputs(r=r)
    if r.size(-1) == 0:
        raise ValueError("r must have r[0].")
    M = r.size(-1) - 1
    # vecdot conjugates its first argument, so the conjugate here undoes it
    rev = r[:, 1:].flip(-1).conj()
    A = r.new_ones(r.size(0), 1)
    neg_e = -r[:, :1].real
    ks = [r[:, :0]]  # no reflection coefficients when M = 0
    for m in range(1, M + 1):
        k = torch.linalg.vecdot(rev[:, M - m :], A)[:, None] / neg_e
        ks.append(k)
        A = F.pad(A, (0, 1))
        A = torch.addcmul(A, k, A.flip(-1).conj())
        neg_e = torch.addcmul(neg_e, neg_e, _abs_squared(k), value=-1)
    return (
        _lattice_output(A[:, 1:], batched),
        _lattice_output(-neg_e[:, 0], batched),
        _lattice_output(torch.cat(ks, -1), batched),
    )


@_in_accumulation_dtype
def rc2lar(k: Tensor) -> Tensor:
    r"""Convert reflection coefficients to log area ratios.

    The reflection coefficients :math:`k` are those that :func:`rc2poly`
    takes. Their log area ratios are, element-wise,

    .. math::
        \lambda = 2 \operatorname{atanh}(k) = \ln \frac{1 + k}{1 - k}.

    For :math:`|k| < 1`, :math:`\lambda` takes any real value, which suits
    interpolation and gradient-based fitting; it is :math:`\pm\infty` at
    :math:`k = \pm 1` and NaN for :math:`|k| > 1`. :func:`lar2rc` is the
    inverse.

    Args:
        k (Tensor): reflection coefficients, of any shape.

    Returns:
        the log area ratios :math:`\lambda`, of :attr:`k`'s shape.

    Raises:
        ValueError: if :attr:`k` is not real floating-point.

    See Also:
        - :func:`lar2rc`

    Example::

        >>> from philtorch.lti import rc2lar
        >>> # k = +-0.5, so lambda = +-ln 3
        >>> rc2lar(torch.tensor([0.5, -0.5]))
        tensor([ 1.0986, -1.0986])
    """
    if not k.is_floating_point():
        raise ValueError(f"k must be real floating-point, got {k.dtype}.")
    return 2 * torch.atanh(k)


@_in_accumulation_dtype
def lar2rc(lar: Tensor) -> Tensor:
    r"""Convert log area ratios to reflection coefficients.

    The log area ratios :math:`\lambda` give, element-wise, the reflection
    coefficients that :func:`rc2poly` takes:

    .. math::
        k = \tanh\frac{\lambda}{2}.

    Every finite :math:`\lambda` gives :math:`|k| < 1`, though :math:`k` rounds
    to :math:`\pm 1` for :math:`|\lambda|` above about 18 in ``torch.float32``
    and 38 in ``torch.float64``. :func:`rc2lar` is the inverse.

    Args:
        lar (Tensor): log area ratios :math:`\lambda`, of any shape.

    Returns:
        the reflection coefficients :math:`k`, of :attr:`lar`'s shape.

    Raises:
        ValueError: if :attr:`lar` is not real floating-point.

    See Also:
        - :func:`rc2lar`

    Example::

        >>> from philtorch.lti import lar2rc
        >>> # lambda = +-ln 3, so k = +-0.5
        >>> lar2rc(torch.tensor([1.0986, -1.0986]))
        tensor([ 0.5000, -0.5000])
    """
    if not lar.is_floating_point():
        raise ValueError(f"lar must be real floating-point, got {lar.dtype}.")
    return torch.tanh(lar / 2)


@_in_accumulation_dtype
def latc2tf(k: Tensor, v: Tensor) -> tuple[Tensor, Tensor]:
    r"""Convert a lattice-ladder filter to transfer function coefficients.

    The lattice has :math:`M` stages, with the reflection coefficients
    :math:`k_1, \dots, k_M` and the stage polynomials :math:`A_m(z)` and
    :math:`\tilde{A}_m(z)` of :func:`rc2poly`. Its output sums the stages'
    backward polynomials weighted by the ladder coefficients :math:`v_0,
    \dots, v_{M_b}`:

    .. math::
        H(z) = \frac{\sum_{m=0}^{M_b} v_m \tilde{A}_m(z)}{A_M(z)}.

    The reflection coefficients set the denominator, the recursive part, and
    the ladder coefficients the numerator. With :math:`M_b > M`, :attr:`k` is
    extended with zeros to :math:`M_b` stages, each a pure delay, and the
    denominator remains :math:`A_M(z)`. The all-pole lattice with gain :math:`g`
    is :math:`v = (g)`. The FIR lattice, which has no feedback, is converted by
    :func:`rc2poly` and :func:`poly2rc`. Integer coefficients give exact integer
    coefficients.

    The structure is that of `Digital lattice and ladder filter synthesis`_
    (Gray and Markel, 1973). :func:`tf2latc` is the inverse.

    Args:
        k (Tensor): reflection coefficients :math:`k_1, \dots, k_M`, of shape
            :math:`(M)` or :math:`(B, M)`.
        v (Tensor): ladder coefficients :math:`v_0, \dots, v_{M_b}`, of shape
            :math:`(M_b + 1)` or :math:`(B, M_b + 1)`, with any
            :math:`M_b \ge 0`. An unbatched one of :attr:`k` and :attr:`v`
            is shared by the batch.

    Returns:
        the numerator :math:`b` and the denominator :math:`a` without its
        leading 1, in ascending powers of :math:`z^{-1}`, of shapes
        :math:`(M_b + 1)` and :math:`(M)`, with a leading :math:`B` when
        :attr:`k` or :attr:`v` is batched. :math:`a` is empty when
        :math:`M = 0`.

    Raises:
        ValueError: if :attr:`k` or :attr:`v` is not 1-D or 2-D or not
            integer, floating-point or complex, if :attr:`k` and :attr:`v`
            don't share a dtype and a device, if two batched arguments have
            different batch sizes, or if :attr:`v` has no coefficient.

    See Also:
        - :func:`tf2latc`
        - :func:`latc2ss`
        - :func:`~philtorch.lti.latcfilt`

    Example::

        >>> from philtorch.lti import latc2tf
        >>> # M = 3 stages and a ladder of M_b = 3:
        >>> # (1 + 2 z^-1 + 2 z^-2 + z^-3) / A_3(z)
        >>> k = torch.tensor([1 / 4, 1 / 2, 1 / 3])
        >>> v = torch.tensor([-0.2695, 0.8281, 1.4583, 1.0])
        >>> b, a = latc2tf(k, v)
        >>> b
        tensor([1.0000, 2.0000, 2.0000, 1.0000])
        >>> a
        tensor([0.5417, 0.6250, 0.3333])
        >>> # the all-pole lattice with gain 2, 2 / A_3(z)
        >>> b, a = latc2tf(k, torch.tensor([2.0]))
        >>> b
        tensor([2.])
        >>> a
        tensor([0.5417, 0.6250, 0.3333])

    .. _Digital lattice and ladder filter synthesis:
        https://doi.org/10.1109/TAU.1973.1162522
    """
    (k, v), batched = _lattice_inputs(integers=True, k=k, v=v)
    if v.size(-1) == 0:
        raise ValueError("v must have at least one coefficient.")
    A, b = _step_up(k, v)
    a = A[:, 1 : k.size(-1) + 1]
    return _lattice_output(b, batched), _lattice_output(a, batched)


@_in_accumulation_dtype
def tf2latc(b: Tensor, a: Tensor) -> tuple[Tensor, Tensor]:
    r"""Convert transfer function coefficients to a lattice-ladder filter.

    This is the inverse of :func:`latc2tf`, which defines the structure.
    For :math:`B(z) = b_0 + b_1 z^{-1} + \cdots + b_{M_b} z^{-M_b}` and
    :math:`A(z) = 1 + a_1 z^{-1} + \cdots + a_M z^{-M}`, it finds the
    reflection coefficients :math:`k_1, \dots, k_{\max(M, M_b)}` and the
    ladder coefficients :math:`v_0, \dots, v_{M_b}` of the lattice-ladder
    whose transfer function is :math:`B(z) / A(z)`. With :math:`M_b > M`, the
    last :math:`M_b - M` reflection coefficients are zero.

    The all-pole lattice of :math:`g / A(z)` has :math:`b = (g)`. For the FIR
    lattice of an FIR filter :attr:`b`, which has no feedback, use
    ``poly2rc(b[1:] / b[0])`` for its reflection coefficients, and multiply
    its output by ``b[0]``. For :math:`|k_m| = 1`, see :func:`poly2rc`.

    Args:
        b (Tensor): numerator coefficients :math:`b_0, \dots, b_{M_b}`, of
            shape :math:`(M_b + 1)` or :math:`(\text{batch}, M_b + 1)`, with
            any :math:`M_b \ge 0`.
        a (Tensor): denominator coefficients :math:`a_1, \dots, a_M` without
            the leading 1, of shape :math:`(M)` or :math:`(\text{batch}, M)`. An
            unbatched one of :attr:`b` and :attr:`a` is shared by the batch.

    Returns:
        the reflection coefficients :math:`k` and the ladder coefficients
        :math:`v`, of shapes :math:`(\max(M, M_b))` and :math:`(M_b + 1)`, with
        a leading :math:`\text{batch}` when :attr:`b` or :attr:`a` is batched.
        :math:`k` is empty when :math:`\max(M, M_b) = 0`.

    Raises:
        ValueError: if :attr:`b` or :attr:`a` is not 1-D or 2-D or not
            floating-point or complex, if :attr:`b` and :attr:`a` don't share
            a dtype and a device, if two batched arguments have different
            batch sizes, or if :attr:`b` has no coefficient.

    See Also:
        - :func:`latc2tf`
        - :func:`~philtorch.lti.latcfilt`

    Example::

        >>> from philtorch.lti import tf2latc
        >>> a = torch.tensor([13 / 24, 5 / 8, 1 / 3])
        >>> # (1 + 2 z^-1 + 2 z^-2 + z^-3) / (1 + 13/24 z^-1 + 5/8 z^-2
        >>> # + 1/3 z^-3)
        >>> k, v = tf2latc(torch.tensor([1.0, 2.0, 2.0, 1.0]), a)
        >>> k
        tensor([0.2500, 0.5000, 0.3333])
        >>> v
        tensor([-0.2695,  0.8281,  1.4583,  1.0000])
        >>> # the all-pole lattice of 2 / (1 + 13/24 z^-1 + ...)
        >>> k, v = tf2latc(torch.tensor([2.0]), a)
        >>> k
        tensor([0.2500, 0.5000, 0.3333])
        >>> v
        tensor([2.])
    """
    (b, a), batched = _lattice_inputs(b=b, a=a)
    if b.size(-1) == 0:
        raise ValueError("b must have at least one coefficient.")
    k, v = _step_down(F.pad(a, (0, max(b.size(-1) - 1 - a.size(-1), 0))), b)
    return _lattice_output(k, batched), _lattice_output(v, batched)


def latc2ss(
    k: Tensor, v: Tensor, normalised: bool = False
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    r"""Convert a lattice-ladder filter to a state-space model.

    This is the model of `State-space structures of ladder canonical forms`_
    (Morf and Lee, 1980), in the form of :func:`~philtorch.lti.state_space`,
    for the lattice-ladder that :func:`~philtorch.lti.latcfilt` defines from
    :attr:`k` and :attr:`v`. The lattice has :math:`M' = \max(M, M_b)` stages.
    In the matrices, :math:`k_m = 0` for :math:`m > M` and :math:`v_m = 0` for
    :math:`m > M_b`. The state :math:`\mathbf{h}[n]` holds the backward signals
    :math:`\tilde{e}_0[n - 1], \dots, \tilde{e}_{M'-1}[n - 1]`, of the
    normalised lattice with ``normalised=True``, and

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

    where :math:`\bar{k}_m` is the complex conjugate of :math:`k_m`. Integer
    coefficients give an exact integer model, on CPU only.

    With ``normalised=True``, the model is that of the normalised lattice of
    :func:`~philtorch.lti.latcfilt`, with :math:`c_m = \sqrt{1 - |k_m|^2}`:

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

    Args:
        k (Tensor): reflection coefficients :math:`k_1, \dots, k_M`, of shape
            :math:`(M)` or :math:`(\text{batch}, M)`, with any
            :math:`M \ge 0`.
        v (Tensor): ladder coefficients :math:`v_0, \dots, v_{M_b}`, of shape
            :math:`(M_b + 1)` or :math:`(\text{batch}, M_b + 1)`, with any
            :math:`M_b \ge 0`. An unbatched one of :attr:`k` and :attr:`v`
            is shared by the batch.
        normalised (bool, optional): give the model of the normalised
            lattice. Default: ``False``.

    Returns:
        the matrices :math:`A`, :math:`B`, :math:`C` and :math:`D`, of
        :attr:`k`'s dtype, for a scalar input and output: of shapes
        :math:`(\text{batch}, M', M')`, :math:`(\text{batch}, M')`,
        :math:`(\text{batch}, M')` and :math:`(\text{batch})`, or without the
        batch dimension when :attr:`k` and :attr:`v` are unbatched.
        :math:`A`, :math:`B` and :math:`C` are empty when :math:`M' = 0`,
        where the filter is the gain :math:`D = v_0`.

    Raises:
        ValueError: if :attr:`k` or :attr:`v` is not 1-D or 2-D or not
            integer, floating-point or complex, if :attr:`k` and :attr:`v`
            don't share a dtype and a device, if two batched arguments have
            different batch sizes, if :attr:`v` has no coefficient, or if they
            are integer with ``normalised=True``.

    See Also:
        - :func:`latc2tf`
        - :func:`~philtorch.lti.latcfilt`
        - :func:`~philtorch.lti.state_space`

    Example::

        >>> from philtorch.lti import latc2ss, latcfilt, state_space
        >>> # a lattice of M = 2 stages and a ladder of M_b = 2
        >>> k, v = torch.tensor([0.5, 0.25]), torch.tensor([1.0, 2.0, 3.0])
        >>> A, B, C, D = latc2ss(k, v)
        >>> A
        tensor([[-0.5000, -0.2500],
                [ 0.7500, -0.1250]])
        >>> x = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
        >>> state_space(A, x, B, C, D)
        tensor([[ 2.7500,  2.1562,  0.9648, -1.1421]])
        >>> latcfilt(k, v, x)
        tensor([[ 2.7500,  2.1562,  0.9648, -1.1421]])

    .. _State-space structures of ladder canonical forms:
        https://doi.org/10.1109/CDC.1980.271997
    """
    (k, v), batched = _lattice_inputs(integers=True, k=k, v=v)
    if v.size(-1) == 0:
        raise ValueError("v must have at least one coefficient.")
    if normalised:
        _check_inexact(k=k)
    M = max(k.size(-1), v.size(-1) - 1)
    model = _lattice_model(F.pad(k, (0, M - k.size(-1))), v, normalised)
    return model if batched else tuple(t[0] for t in model)


@_in_accumulation_dtype
def sos2pfe(
    sos: Tensor,
    tol: float | None = None,
    rtype: str = "avg",
    batch_index: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor | None, Tensor]:
    r"""Expand second-order sections into partial fractions.

    For the cascade

    .. math::
        H(z) = \prod_{l=1}^{K}
            \frac{b_{l0} + b_{l1} z^{-1} + b_{l2} z^{-2}}
                 {1 + a_{l1} z^{-1} + a_{l2} z^{-2}},

    this returns the residues :math:`r_{ij}`, the poles :math:`p_i`, the direct
    gain :math:`g = \prod_{l=1}^{K} b_{l0}`, the filter each pole belongs to
    and the multiplicities :math:`m_i` of the expansion

    .. math::
        H(z) = g + \sum_{i=1}^{U} \sum_{j=1}^{m_i}
            \frac{r_{ij} z^{-j}}{(1 - p_i z^{-1})^{j}},

    as :func:`~philtorch.lti.pfefilt` takes it, with :math:`U` poles and
    :math:`m_1 + \dots + m_U` terms. Each term is delayed by its power
    :math:`j`, so that the powers of a pole at 0 are the taps
    :math:`r_{ij} z^{-j}` of an FIR filter.
    For simple poles, this is the delayed form of the expansion in
    `Introduction to Digital Filters with Audio Applications`_
    (Smith, 2007), with the FIR part :math:`F(z) = g`. A real :attr:`sos`
    lists one pole of each conjugate pair, that of positive imaginary part,
    standing for both in :func:`~philtorch.lti.pfefilt`, and its real
    poles have real residues. A complex :attr:`sos` lists every pole. For
    simple poles, up to their order and the conjugates a real :attr:`sos`
    leaves out, the expansion is that of :func:`residuez` with
    ``delayed_form=True`` on :func:`sos2tf`'s output.

    Poles within :attr:`tol` of each other, directly or through a chain of
    such poles, are one group, listed as one pole whose multiplicity is the
    group's size.

    With :attr:`batch_index`, each filter's cascade, its sections in the order
    they are listed, is expanded on its own: a filter's expansion is the sum
    above over the poles whose returned batch index is its number, with its
    own :math:`g`. Poles of different filters are never one group, and a
    filter without a section has no term and :math:`g = 1`.

    The outputs aren't differentiable where a section's two poles are exactly
    equal, :math:`a_{l1}^2 = 4 a_{l2}`, as in every FIR section
    (:math:`a_{l1} = a_{l2} = 0`): the gradients of that section's
    :math:`a_{l1}` and :math:`a_{l2}` are then NaN. Poles merged within
    :attr:`tol`, or repeated across sections, keep finite gradients.

    Args:
        sos (Tensor): the sections, of shape :math:`(K, 5)` for one cascade,
            :math:`K \ge 1`, or :math:`(S, 5)` with :attr:`batch_index`,
            :math:`S \ge 1`. Each row is one section,
            :math:`b_{l0}, b_{l1}, b_{l2}, a_{l1}, a_{l2}`, :math:`l` being its
            place in its cascade, as in :func:`~philtorch.lti.sosfilt`.
        tol (float, optional): the distance within which two poles are
            considered equal. ``None`` means :math:`10 \sqrt{\epsilon}`,
            :math:`\epsilon` being the machine epsilon of :attr:`sos`'s
            precision, or ``torch.float32``'s for ``torch.float16`` and
            ``torch.bfloat16``, enough to merge a double root that rounding
            splits. Default: ``None``.
        rtype (str, optional): how to choose the pole of a group of equal poles,
            as in :func:`unique_roots`, up to the conjugate symmetry of a real
            :attr:`sos`. Default: ``'avg'``.
        batch_index (Tensor, optional): the filter each section belongs to,
            of shape :math:`(S)`, as in :func:`sos2tf`: sections with the same
            value form one cascade, in the order they are listed. The filters
            are numbered 0 to :math:`B - 1`, :math:`B` being the largest value
            plus 1. Default: ``None``, one cascade of all the sections.

    Returns:
        five items, the residues :math:`r`, complex of :attr:`sos`'s precision
        and of shape :math:`(m_1 + \dots + m_U)`, the number of terms of all the
        filters, at most two per section; the poles :math:`p`, of the same dtype
        and of shape :math:`(U)`; the direct gain :math:`g`, of :attr:`sos`'s
        dtype and of shape :math:`()`, or :math:`(B)` with :attr:`batch_index`;
        the batch index, the filter each pole belongs to, ``torch.int64`` and of
        shape :math:`(U)`, which is ``None`` when :attr:`batch_index` is not
        given; and the multiplicities :math:`m_i`, ``torch.int64`` and of shape
        :math:`(U)`. The poles are in the order of the filters, and in a filter,
        in the order of their first appearance, the sections' poles one section
        after the other, a section's pole of larger magnitude first; :math:`r`
        lists each pole's residues in a row, by ascending power.

    Raises:
        ValueError: if :attr:`sos` is not 2-D, its last dimension is not 5, it
            has no section, is not floating-point or complex, :attr:`rtype` is
            unknown, or :attr:`batch_index` is not of shape :math:`(S)`, not
            ``torch.int32`` or ``torch.int64``, not on :attr:`sos`'s device,
            or negative.

    See Also:
        - :func:`~philtorch.lti.pfefilt`
        - :func:`residuez`: expand a transfer function, listing both poles of
          each conjugate pair.

    Example::

        >>> from philtorch.lti import sos2pfe
        >>> # (1 + z^-1) / (1 - 0.5 z^-1) = 1 + 1.5 z^-1 / (1 - 0.5 z^-1),
        >>> # and a pole at 0 with residue 0
        >>> sos = torch.tensor([[1.0, 1.0, 0.0, -0.5, 0.0]])
        >>> r, p, g, batch_index, multiplicity = sos2pfe(sos)
        >>> r.real
        tensor([1.5000, 0.0000])
        >>> p.real
        tensor([0.5000, 0.0000])
        >>> g
        tensor(1.)
        >>> multiplicity
        tensor([1, 1])
        >>> # a filter of order 24, 12 sections of unit gain at DC: the
        >>> # expansion filters as the cascade does
        >>> from philtorch.lti import pfefilt, sosfilt
        >>> a1 = -1.9 * torch.linspace(0.05, 0.3, 12, dtype=torch.float64).cos()
        >>> a2 = torch.full_like(a1, 0.9025)
        >>> b = (1 + a1 + a2) / 4
        >>> sos = torch.stack([b, 2 * b, b, a1, a2], -1)
        >>> x = torch.zeros(200, dtype=torch.float64)
        >>> x[0] = 1.0
        >>> r, p, g, batch_index, multiplicity = sos2pfe(sos)
        >>> y = pfefilt(r, p, g, x, batch_index=batch_index,
        ...             multiplicity=multiplicity)
        >>> torch.allclose(y, sosfilt(sos, x))
        True
        >>> # two filters of one section each, the first's as above
        >>> sos = torch.tensor([[1.0, 1.0, 0.0, -0.5, 0.0],
        ...                     [1.0, -1.0, 0.0, 0.5, 0.0]])
        >>> index = torch.tensor([0, 1])
        >>> r, p, g, batch_index, multiplicity = sos2pfe(sos, batch_index=index)
        >>> r.real
        tensor([ 1.5000,  0.0000, -1.5000,  0.0000])
        >>> batch_index
        tensor([0, 0, 1, 1])

    .. _Introduction to Digital Filters with Audio Applications:
        https://ccrma.stanford.edu/~jos/filters/
    """
    if rtype not in _RTYPES:
        raise ValueError(f"rtype must be one of {_RTYPES}, got {rtype!r}")
    _check_sos(sos)
    _check_inexact(sos=sos)
    if tol is None:
        tol = 10 * torch.finfo(sos.dtype).eps ** 0.5
    if batch_index is None:
        sos, live = sos.unsqueeze(0), sos.new_ones(1, sos.size(0), dtype=torch.bool)
    else:
        # the rows' sections, padded with identity sections, which are not live
        sos, counts, _ = _sections_by_row(sos, batch_index)
        live = torch.arange(sos.size(1), device=sos.device) < counts.unsqueeze(-1)
    B, K, _ = sos.shape
    # a padded section's double pole at 0 gives no term: it groups apart from
    # the live poles, and its factors of the products are 1
    live_pole = live.repeat_interleave(2, -1)

    # the roots of z^2 + a1 z + a2: q is the one without cancellation, and the
    # other is a2 / q (q is 0 only where a1 = a2 = 0), or, for a real section,
    # q's conjugate where the roots are conjugates
    a1, a2 = sos[..., 3:].to(sos.dtype.to_complex()).unbind(-1)
    disc = a1 * a1 - 4 * a2
    d = torch.sqrt(disc)
    d = torch.where((a1.conj() * d).real < 0, -d, d)
    q = -(a1 + d) / 2
    # by the discriminant's sign: sqrt's real part isn't exactly 0 on CUDA
    conjugates = (disc.real < 0) & (not sos.is_complex())
    poles = torch.stack((q, torch.where(conjugates, q.conj(), a2 / (q + (q == 0)))), -1)
    poles = poles.view(B, 2 * K)

    # the closure maps the group of p to that of conj(p)
    label, row, first, multiplicity = _group_roots(poles, tol, live_pole)
    keep = live_pole[row, first]
    # each pole's group value; a real sos's are made exact conjugates
    value = _reduce_groups(poles, label, rtype)
    if not sos.is_complex():
        # a section's conjugate poles are adjacent; a real pole is its own
        partner = torch.arange(2 * K, device=sos.device) ^ conjugates.repeat_interleave(2, -1)
        value = (value + value.gather(-1, partner).conj()) / 2
        # a real sos lists one group of each conjugate pair, that of Im >= 0
        keep &= value[row, first].imag >= 0
    row, first, multiplicity = row[keep], first[keep], multiplicity[keep]
    unique = value[row, first]
    # a padded pole counts as a member, which has the factor 1
    member = (label[row] == first.unsqueeze(-1)) | ~live_pole[row]
    m = int(multiplicity.max())
    # each pole's group value minus this group's
    away = (value[row] - unique.unsqueeze(-1)).masked_fill(member, 0).unflatten(-1, (K, 2))

    # the first m terms of the series of 1 / (s - away) are -cumprod(1 / away);
    # a member of the group has 1
    member = member.unflatten(-1, (K, 2))
    series = (
        F.pad(member.unsqueeze(-1), (0, m - 1))
        + torch.cumprod((~member / (away + member)).unsqueeze(-1).expand(-1, -1, -1, m), -1).neg()
    )
    # the numerators at p + s, in ascending powers of s; a padded section's is 1
    b = torch.where(live[row].unsqueeze(-1), sos[row, :, :3], sos.new_tensor([0.0, 0.0, 1.0]))
    b0, b1, b2 = b.unbind(-1)
    u = unique.unsqueeze(-1)
    t = b0 * u + b1
    numerator = torch.stack((t * u + b2, t + b0 * u, b0), -1)
    terms = torch.cat((F.pad(numerator, (0, m - 3)).unsqueeze(-2), series), -2)
    f = _tree_prod(terms.flatten(1, 2), m)

    # r_j = f[m - j]: each group's first m terms, reversed
    keep = torch.arange(1 - m, 1, device=sos.device) + multiplicity.unsqueeze(-1) >= 1
    r = f.flip(-1)[keep]
    if not sos.is_complex():
        # a real pole's residue is real; r.real is made complex as a workaround
        # of an upstream bug: torch.where's backward fails for a real and a
        # complex input
        real_pole = unique.repeat_interleave(multiplicity, output_size=r.size(0)).imag == 0
        r = torch.where(real_pole, r.real.to(r.dtype), r)
    g = sos[..., 0].prod(-1)
    if batch_index is None:
        return r, unique, g[0], None, multiplicity
    return r, unique, g, row, multiplicity


@_in_accumulation_dtype
def cascade_ss(
    A: Sequence[Tensor], B: Sequence[Tensor], C: Sequence[Tensor], D: Sequence[Tensor]
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    r"""Combine state-space models in cascade into one.

    In the cascade, the output of each model is the input of the next. Two
    models :math:`(A_1, B_1, C_1, D_1)` and :math:`(A_2, B_2, C_2, D_2)`, in
    the form of :func:`~philtorch.lti.state_space`, give

    .. math::
        A = \begin{bmatrix} A_1 & 0 \\ B_2 C_1 & A_2 \end{bmatrix},
        \quad
        B = \begin{bmatrix} B_1 \\ B_2 D_1 \end{bmatrix},
        \quad
        C = \begin{bmatrix} D_2 C_1 & C_2 \end{bmatrix},
        \quad
        D = D_2 D_1,

    whose state is that of the first model followed by that of the second. A
    longer cascade of :math:`K` models combines them in the same way, and its
    state lists the states of :math:`l = 1, \dots, K` in order: its initial
    state is the models' initial states concatenated, and its final state
    splits into theirs.
    Integer models give an exact integer cascade.

    Args:
        A (tuple or list of Tensors): the state matrices :math:`A_l`, one for
            each model in cascade order, of shape :math:`(M_l, M_l)`, or
            :math:`(\text{batch}, M_l, M_l)` if batched. The first one decides
            whether the cascade is batched, which every other tensor must
            follow.
        B (tuple or list of Tensors): the input matrices :math:`B_l`, of shape
            :math:`(M_l)` for a scalar input or :math:`(M_l, F_l)`, with a
            leading dimension of size :math:`\text{batch}` if batched.
        C (tuple or list of Tensors): the output matrices :math:`C_l`, of shape
            :math:`(M_l)` for a scalar output or :math:`(P_l, M_l)`, with a
            leading dimension of size :math:`\text{batch}` if batched.
        D (tuple or list of Tensors): the feedthrough matrices :math:`D_l`, of
            shape :math:`()` for a scalar input and output, :math:`(P_l)` for
            a scalar input only, :math:`(F_l)` for a scalar output only, or
            :math:`(P_l, F_l)`, with a leading dimension of size
            :math:`\text{batch}` if batched.

    Returns:
        the matrices :math:`A`, :math:`B`, :math:`C` and :math:`D` of the
        cascade, of the dtype and device of the arguments, with
        :math:`M = M_1 + \cdots + M_K` states. They are of shapes
        :math:`(M, M)`, :math:`(M, F_1)`, :math:`(P_K, M)` and
        :math:`(P_K, F_1)`, each with a leading dimension of size
        :math:`\text{batch}` if batched. Its input is scalar if :math:`B_1` is
        a vector, which drops :math:`F_1` from the shapes of :math:`B` and
        :math:`D`, and its output is scalar if :math:`C_K` is a vector, which
        drops :math:`P_K` from those of :math:`C` and :math:`D`, so that the
        shapes follow the arguments' conventions.

    Raises:
        ValueError: if the arguments aren't tuples or lists of the same
            length, at least 1, if the tensors don't share a dtype and a
            device or are bool, if a shape is not one of those above or is
            not batched as the first tensor of :attr:`A` is, or if a model's
            number of outputs differs from the next one's number of inputs, a
            scalar counting as 1.
        TypeError: if an element of the arguments is not a tensor.

    See Also:
        - :func:`~philtorch.lti.state_space`
        - :func:`sos2ss`: a cascade of second-order sections as one model.

    Example::

        >>> from philtorch.lti import cascade_ss, state_space
        >>> # two models of z^-1 / (1 - z^-1) in cascade
        >>> one, zero = torch.tensor([[1.0]]), torch.tensor(0.0)
        >>> ss = cascade_ss([one] * 2, [one[0]] * 2, [one[0]] * 2, [zero] * 2)
        >>> x = torch.tensor([[1.0, 0.0, 0.0, 0.0, 0.0]])
        >>> state_space(ss[0], x, *ss[1:])
        tensor([[0., 0., 1., 2., 3.]])
    """
    stages = dict(A=A, B=B, C=C, D=D)
    for name, seq in stages.items():
        if not isinstance(seq, (tuple, list)):
            raise ValueError(f"{name} must be a tuple or list of tensors, got {type(seq).__name__}")
    K = len(A)
    if K < 1 or any(len(seq) != K for seq in stages.values()):
        raise ValueError(
            "A, B, C and D must have the same length, at least 1, got "
            + ", ".join(f"{name}: {len(seq)}" for name, seq in stages.items())
        )
    named = {f"{name}[{k}]": t for name, seq in stages.items() for k, t in enumerate(seq)}
    for name, t in named.items():
        if not isinstance(t, Tensor):
            raise TypeError(f"{name} must be a Tensor, got {type(t).__name__}")
    _check_inexact(integers=True, **named)
    if A[0].dim() not in (2, 3):
        raise ValueError(f"A[0] must be 2D or 3D, got {tuple(A[0].shape)}")

    # Lift every model to matrices, A (M, M), B (M, F), C (P, M) and D (P, F).
    lead = A[0].shape[:-2]
    n = len(lead)
    lifted = []
    for k, (a, b, c, d) in enumerate(zip(A, B, C, D)):
        M = a.size(-1)
        D_shape = (*lead, *c.shape[n:-1], *b.shape[n + 1 :])
        for name, t, ok, expected in (
            ("A", a, a.shape == (*lead, M, M), (*lead, M, M)),
            (
                "B",
                b,
                b.dim() - n in (1, 2) and b.shape[: n + 1] == (*lead, M),
                f"{(*lead, M)} or {(*lead, M, 'F')}",
            ),
            (
                "C",
                c,
                c.dim() - n in (1, 2) and c.shape[:n] == lead and c.size(-1) == M,
                f"{(*lead, M)} or {(*lead, 'P', M)}",
            ),
            ("D", d, d.shape == D_shape, D_shape),
        ):
            if not ok:
                raise ValueError(f"{name}[{k}] must be of shape {expected}, got {tuple(t.shape)}")
        b = b if b.dim() > n + 1 else b.unsqueeze(-1)
        c = c if c.dim() > n + 1 else c.unsqueeze(-2)
        if lifted and lifted[-1][2].size(-2) != b.size(-1):
            raise ValueError(
                f"The number of outputs of model {k - 1} ({lifted[-1][2].size(-2)}) must equal "
                f"the number of inputs of model {k} ({b.size(-1)})"
            )
        lifted.append((a, b, c, d.reshape(*lead, c.size(-2), b.size(-1))))

    a, b, c, d = _cascade(lifted)

    # The vector cases drop the unit input or output dimension.
    if C[-1].dim() == n + 1:
        c, d = c[..., 0, :], d[..., 0, :]
    if B[0].dim() == n + 1:
        b, d = b[..., 0], d[..., 0]
    return a, b, c, d


def _merge_order(S: list[int], w: list[int]) -> list[list[int]]:
    """The cheapest merge order of a cascade, by the matrix-chain DP.

    The cost of a merge is not the matrix-chain cost: no state matrices
    are multiplied, only the coupling block [B_R; D_R] @ [C_L, D_L],
    (m_R + P) w (m_L + F) multiplies for the two sides' state counts m,
    the left side's input width F, the right side's output width P and
    the width w between them.

    S (K + 1) holds the prefix sums of the models' states and w (K + 1) the
    widths of the signals between them. Returns the table split, where
    split[i][j] is the split of the chain of models i to j - 1 of least cost,
    the most central one among equals.
    """
    K = len(S) - 1
    best = [[0] * (K + 1) for _ in range(K + 1)]
    split = [[0] * (K + 1) for _ in range(K + 1)]
    for L in range(2, K + 1):
        for i in range(K - L + 1):
            j = i + L
            best[i][j], _, split[i][j] = min(
                (
                    best[i][k] + best[k][j] + (S[j] - S[k] + w[j]) * w[k] * (S[k] - S[i] + w[i]),
                    abs(2 * (k - i) - L),
                    k,
                )
                for k in range(i + 1, j)
            )
    return split


def _cascade(models: list[tuple[Tensor, Tensor, Tensor, Tensor]]) -> tuple[Tensor, ...]:
    """Combine lifted models (a, b, c, d) in cascade, in the fewest multiplies.

    Each level of merges runs one batched matmul per group of equal shapes.
    Returns A, B, C and D.
    """
    K = len(models)
    Ms = [a.size(-1) for a, *_ in models]
    ws = [models[0][1].size(-1)] + [c.size(-2) for _, _, c, _ in models]
    S = [0, *accumulate(Ms)]
    # Equal models and widths: the even split is the cheapest, and the most central.
    split = None if len({*Ms}) == len({*ws}) == 1 else _merge_order(S, ws)

    # The merges in preorder, then their levels, children before parents.
    tree, todo = [], [(0, K)]
    while todo:
        i, j = todo.pop()
        if j - i > 1:
            k = (i + j) // 2 if split is None else split[i][j]
            tree.append((i, k, j))
            todo += [(i, k), (k, j)]
    level, levels = {}, []
    for i, k, j in reversed(tree):
        level[i, j] = 1 + max(level.get((i, k), 0), level.get((k, j), 0))
        levels.extend([] for _ in range(level[i, j] - len(levels)))
        levels[level[i, j] - 1].append((i, k, j))

    def shape(merge: tuple[int, int, int]) -> tuple[int, ...]:
        i, k, j = merge
        return S[k] - S[i], S[j] - S[k], ws[i], ws[k], ws[j]

    def stack(ts: Sequence[Tensor]) -> Tensor:  # a group of one needs no copy
        return ts[0].unsqueeze(-3) if len(ts) == 1 else torch.stack(ts, -3)

    def merge_level(nodes: dict, merges: list[tuple[int, int, int]]) -> dict:
        for (m_l, m_r, *_), group in groupby(sorted(merges, key=shape), shape):
            group = [*group]
            al, bl, cl, dl = (stack(t) for t in zip(*(nodes.pop((i, k)) for i, k, _ in group)))
            ar, br, cr, dr = (stack(t) for t in zip(*(nodes.pop((k, j)) for _, k, j in group)))
            prod = torch.cat([br, dr], -2) @ torch.cat([cl, dl], -1)
            parts = (
                torch.cat([F.pad(al, (0, m_r)), torch.cat([prod[..., :m_r, :m_l], ar], -1)], -2),
                torch.cat([bl, prod[..., :m_r, m_l:]], -2),
                torch.cat([prod[..., m_r:, :m_l], cr], -1),
                prod[..., m_r:, m_l:],
            )
            for (i, _, j), node in zip(group, zip(*(t.unbind(-3) for t in parts))):
                nodes[i, j] = node
        return nodes

    return reduce(merge_level, levels, {(t, t + 1): m for t, m in enumerate(models)})[0, K]
