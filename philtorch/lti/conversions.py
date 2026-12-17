"""Conversions between the forms of time-invariant filters.

The coefficients follow :mod:`scipy.signal`'s functions of the same names, with
the differences noted in each docstring, except the lattice conversions
(:func:`rc2poly`, :func:`poly2rc`, :func:`latc2tf`, :func:`tf2latc` and
:func:`latc2ss`), which follow MATLAB's sign convention, with the differences
noted in each docstring.
"""

from collections.abc import Sequence
from functools import reduce
from itertools import accumulate, groupby

import torch
import torch.nn.functional as F
from torch import Tensor

from .. import _ssm
from ..mat import _confluent_vandermonde, companion
from ..poly import polymul
from ..utils import (
    _REAL_DTYPES,
    _abs_squared,
    _check_integer,
    _check_shared,
    _in_accumulation_dtype,
)

_RTYPES = ("max", "maximum", "min", "minimum", "avg", "mean")


def _check_lattice_types(**named: Tensor) -> None:
    """Check that the tensors of a lattice function are floating-point or complex and
    share a dtype and a device."""
    for name, t in named.items():
        if not (t.is_floating_point() or t.is_complex()):
            raise ValueError(f"{name} must be floating-point or complex, got {t.dtype}.")
    _check_shared(**named)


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

    Args:
        sos (Tensor): the sections, of shape :math:`(K, 5)` for one cascade,
            :math:`K \ge 1`, or :math:`(S, 5)` with :attr:`batch_index`,
            :math:`S \ge 1`. Each row is one section,
            :math:`b_{l0}, b_{l1}, b_{l2}, a_{l1}, a_{l2}`, :math:`l` being its
            place in its cascade, as in :func:`~philtorch.lti.sosfilt`.
        batch_index (Tensor, optional): the filter each section belongs to,
            of shape :math:`(S)`, int32 or int64 on :attr:`sos`'s device and
            not negative. Sections with the same value are multiplied in the
            order they are listed; they need not be consecutive. The filters
            are numbered 0 to :math:`B - 1`, :math:`B` being the largest value
            plus 1; the filters past it, being 1, are left out. Default:
            ``None``, one cascade of all the sections.

    Returns:
        tuple of Tensor: the numerator :math:`b`, of shape :math:`(2K + 1)`,
        and the denominator :math:`a` without its leading 1, of shape
        :math:`(2K)`, both of :attr:`sos`'s dtype and in ascending powers of
        :math:`z^{-1}`, as :func:`~philtorch.lti.lfilter` takes them. With
        :attr:`batch_index`, of shapes :math:`(B, 2K + 1)` and
        :math:`(B, 2K)`.

    Raises:
        ValueError: if :attr:`sos` is not 2-D, its last dimension is not 5, or
            it has no section, or :attr:`batch_index` is not of shape
            :math:`(S)`, not int32 or int64, not on :attr:`sos`'s device, or
            negative.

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
    if batch_index is not None:
        sos = _sections_by_row(sos, batch_index)[0]
    both = _tree_prod(torch.stack((sos[..., :3], F.pad(sos[..., 3:], (1, 0), value=1)), -3))
    return both[..., 0, :], both[..., 1, 1:]


def sos2ss(sos: Tensor, batch_index: Tensor | None = None) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    r"""Convert second-order sections to one state-space model.

    Each section is the state-space model :func:`~philtorch.lti.sosfilt`
    runs, in transposed direct form II, and the model returned is their
    cascade, as :func:`cascade_ss` combines them: its state is the
    sections' states in order, so the :math:`(K, 2)` states of
    :func:`~philtorch.lti.sosfilt` flattened are its :math:`2K` states, and
    back.

    With :attr:`batch_index`, each filter is the cascade of its own sections,
    in the order they are listed, and :math:`K` in the shapes below is the
    most sections of a filter: a filter of fewer sections ends in sections
    of gain 1, whose states stay zero from a zero state, and a filter
    without a section is a gain of 1.

    Args:
        sos (Tensor): the sections, of shape :math:`(K, 5)` for one cascade,
            :math:`K \ge 1`, or :math:`(S, 5)` with :attr:`batch_index`,
            :math:`S \ge 1`, as in :func:`sos2tf`.
        batch_index (Tensor, optional): the filter each section belongs to,
            of shape :math:`(S)`, as in :func:`sos2tf`. Default: ``None``,
            one cascade of all the sections.

    Returns:
        tuple of Tensor: the matrices :math:`A`, :math:`B`, :math:`C` and
        :math:`D` of :func:`~philtorch.lti.state_space`, of :attr:`sos`'s
        dtype, for a scalar input and output: of shapes :math:`(2K, 2K)`,
        :math:`(2K)`, :math:`(2K)` and :math:`()`, or with :attr:`batch_index`
        :math:`(\text{batch}, 2K, 2K)`, :math:`(\text{batch}, 2K)`,
        :math:`(\text{batch}, 2K)` and :math:`(\text{batch})`,
        :math:`\text{batch}` being the largest value of :attr:`batch_index`
        plus 1.

    Raises:
        ValueError: if :attr:`sos` or :attr:`batch_index` is invalid, as in
            :func:`sos2tf`.

    Example::

        >>> from philtorch.lti import sos2ss, sosfilt, state_space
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


@_in_accumulation_dtype
def wg2ss(
    k: Tensor,
    right_in_idx: Tensor | None = None,
    left_in_idx: Tensor | None = None,
    out_idx: Tensor | None = None,
    right_out_idx: Tensor | None = None,
    left_out_idx: Tensor | None = None,
    gain: Tensor | None = None,
    normalised: bool = False,
) -> tuple[Tensor, Tensor, Tensor, Tensor | None]:
    r"""Convert a waveguide to a state-space model.

    The matrices are those of the model of :func:`~philtorch.lti.state_space`
    that runs :func:`~philtorch.lti.waveguide`, which defines the waves, the
    junctions and the arguments. The state :math:`\mathbf{h}[n]` holds the
    :math:`S` waves that arrive at the even junctions at step :math:`n`, one
    per section, :math:`(L_1, R_2, L_3, R_4, \dots)`: entry :math:`i - 1` is
    the wave in section :math:`i`. The input :math:`\mathbf{x}[n]` has an
    entry per input index, and the output :math:`\mathbf{y}[n]` one per
    output index.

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
    ``normalised=True``, :math:`\sqrt{1 - k_j^2}` replaces :math:`1 + k_j` and
    :math:`1 - k_j` in :math:`K_\text{e}` and :math:`K_\text{o}`. Then

    .. math::
        A = G K_\text{o} G K_\text{e}, \qquad
        B = G K_\text{o} G U_\text{e} + G U_\text{o}, \qquad
        C = Y_\text{e} + Y_\text{o} G K_\text{e}, \qquad
        D = Y_\text{o} G U_\text{e}.

    :math:`U` places the inputs in the state and :math:`Y` reads the outputs
    from it. The odd junctions scatter half a sample after the even ones, so
    each comes in two parts: the inputs and outputs at even junctions go in
    :math:`U_\text{e}` and :math:`Y_\text{e}`, those at odd junctions in
    :math:`U_\text{o}` and :math:`Y_\text{o}`, and all other entries are 0.

    :math:`U_\text{e}` and :math:`U_\text{o}`, of shape :math:`(S, F)`, have a
    column per input, in the order of :attr:`right_in_idx` and then
    :attr:`left_in_idx`. An input at junction :math:`j` has a single 1, in
    the row of the section its wave enters: row :math:`j + 1` for
    :math:`R'_j` and row :math:`j` for :math:`L'_j`.

    :math:`Y_\text{e}` and :math:`Y_\text{o}`, of shape :math:`(P, S)`, have a
    row per output, in the order of :attr:`out_idx`, :attr:`right_out_idx`
    and :attr:`left_out_idx`. An output at junction :math:`j` has these
    entries in the columns of sections :math:`j` and :math:`j + 1`:

    .. list-table::
        :header-rows: 1
        :stub-columns: 1

        * - output
          - column :math:`j`
          - column :math:`j + 1`
        * - wave variable (:attr:`out_idx`)
          - :math:`1 + k_j`
          - :math:`1 - k_j`, or :math:`\sqrt{1 - k_j^2}` with
            ``normalised=True``
        * - :math:`R_j` (:attr:`right_out_idx`)
          - 1
          - 0
        * - :math:`L_{j+1}` (:attr:`left_out_idx`)
          - 0
          - 1

    At junction 0 there is no column 0, and at junction :math:`S` no column
    :math:`S + 1`: those entries are left out. The wave variable at junction
    0 is read from section 1, so its entry is :math:`1 - k_0` in both forms.

    Args:
        k (Tensor): reflection coefficients, of shape
            :math:`(\text{batch}, S + 1)`, or :math:`(S + 1)` to share them
            across the batch, with :math:`S \ge 1`.
        right_in_idx (Tensor, optional): see :func:`~philtorch.lti.waveguide`.
            Default: ``None``, no input.
        left_in_idx (Tensor, optional): see :func:`~philtorch.lti.waveguide`.
            Default: ``None``, no input.
        out_idx (Tensor, optional): see :func:`~philtorch.lti.waveguide`.
            Default: ``None``, as there.
        right_out_idx (Tensor, optional): see
            :func:`~philtorch.lti.waveguide`. Default: ``None``, no output.
        left_out_idx (Tensor, optional): see :func:`~philtorch.lti.waveguide`.
            Default: ``None``, no output.
        gain (Tensor, optional): see :func:`~philtorch.lti.waveguide`. If
            only one of :attr:`k` and :attr:`gain` is batched, the other is
            shared across the batch. Default: ``None``, all 1.
        normalised (bool, optional): use normalised junctions.
            Default: ``False``.

    Returns:
        tuple of Tensor or None: the matrices :math:`A`, :math:`B`,
        :math:`C` and :math:`D`, of :attr:`k`'s dtype, of shapes
        :math:`(\text{batch}, S, S)`, :math:`(\text{batch}, S, F)`,
        :math:`(\text{batch}, P, S)` and :math:`(\text{batch}, P, F)`, or
        without the batch dimension when :attr:`k` and :attr:`gain` are
        unbatched. :math:`F` is the total number of entries of
        :attr:`right_in_idx` and :attr:`left_in_idx`, and :math:`P` that of
        :attr:`out_idx`, :attr:`right_out_idx` and :attr:`left_out_idx`, or
        :math:`S + 1` by default. With no input index, :math:`F = 0`:
        :math:`B` is empty, of shape :math:`(\text{batch}, S, 0)`, and
        :math:`D` is ``None``, as :func:`~philtorch.lti.state_space` takes
        for no feedthrough.

    Raises:
        ValueError: if :attr:`k` is not float16, bfloat16, float32 or float64,
            is not 1-D or 2-D, or has fewer than 2 junctions; if :attr:`gain`
            doesn't share a dtype and a device with :attr:`k`, is not 1-D or
            2-D, or has other than :math:`S` entries per signal; if
            :attr:`k` and :attr:`gain` are both batched, with different batch
            sizes; or if an index is not a 1-D integer tensor on :attr:`k`'s
            device, or is out of range.

    Example::

        >>> from philtorch.lti import wg2ss
        >>> k = torch.zeros(3)  # 2 sections, no reflection
        >>> A, B, C, D = wg2ss(
        ...     k, right_in_idx=torch.tensor([0]),
        ...     right_out_idx=torch.tensor([2]),
        ... )
        >>> A.shape
        torch.Size([2, 2])
        >>> # the input enters entry 1 of h, the wave R_2, and the output reads
        >>> # it: y[n] = x[n - 1]
        >>> B.flatten(), C.flatten()
        (tensor([0., 1.]), tensor([0., 1.]))
    """
    if k.dtype not in _REAL_DTYPES:
        raise ValueError(f"k must be float16, bfloat16, float32 or float64, got {k.dtype}.")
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
        if idx.dim() != 1:
            raise ValueError(f"{name} must be 1D, got {tuple(idx.shape)}.")
        _check_integer(name, idx)
        if idx.device != k.device:
            raise ValueError(f"{name} must be on k's device, {k.device}, got {idx.device}.")
        # long first: PyTorch compares no unsigned type wider than 8 bits on CPU
        idx = idx.long()
        if ((idx < low) | (idx > high)).any():
            raise ValueError(f"{name} must be from {low} to {high}.")
        indices.append(idx)
    right_in, left_in, out, right_out, left_out = indices
    if out_idx is None and right_out_idx is None and left_out_idx is None:
        out = torch.arange(S + 1, device=k.device)
    state = torch.cat([right_in, left_in - 1])  # the state entry each input enters
    order = torch.cat([out, right_out, left_out])
    batch = torch.broadcast_shapes(k.shape[:-1], gain.shape[:-1])

    # The junction's matrix [[rr, lr], [rl, ll]]; the waves are R_j and L_{j+1}
    # arriving at junction j.
    if normalised:  # c_0 and c_S meet no wave in A
        rr = ll = F.pad((1 - k[..., 1:S].square()).sqrt(), (1, 1))
    else:
        rr, ll = 1 + k, 1 - k
    # State p holds R_{p+1} or L_{p+1}, whichever arrives at an even junction. A scatter
    # matrix takes the waves arriving at the junctions of one parity to the
    # waves after their next section. It is tridiagonal, kept as its diagonals,
    # of which the first dimension is the parity; A, the product of the two, is
    # pentadiagonal.
    parity = torch.arange(2, device=k.device).view(2, *[1] * max(k.dim(), gain.dim()))
    mask = torch.arange(S + 1, device=k.device) % 2 == parity
    diag = gain * torch.where(mask[..., 1:], k[..., 1:], -k[..., :-1])
    sub = gain[..., 1:] * (rr * mask)[..., 1:S]
    sup = gain[..., :-1] * (ll * mask)[..., 1:S]
    (de, do), (le, lo), (ue, uo) = diag, sub, sup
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
            do * de
            + pad_sub[1, ..., :-1] * pad_sup[0, ..., :-1]
            + pad_sup[1, ..., 1:] * pad_sub[0, ..., 1:],
            do[..., 1:] * le + lo * de[..., :-1],
            do[..., :-1] * ue + uo * de[..., 1:],
            lo[..., 1:] * le[..., :-1],
            uo[..., :-1] * ue[..., 1:],
        ],
        -1,
    )

    # Each input enters the state of its wave, scaled by that section's gain.
    odd_in = torch.cat([right_in, left_in]) % 2 == 1
    E = gain[..., None] * F.one_hot(state, S).T.to(k.dtype)
    Eo = E * odd_in
    B = _times_tridiagonal((E - Eo).mT, do, uo, lo).mT + Eo

    # Output rows over columns 0 to S + 1, one per section, sections 0 and S + 1
    # lying beyond the ends; they are cropped to the S sections of the chain.
    if normalised:
        # The inner c_j come from rr, so that an infinite derivative of c_j is
        # not split over two square roots that cancel to NaN; c_S is padded,
        # as L_{S+1} = 0. Junction 0 is read from section 1, R'_0 + L_1.
        ll_out = (1 - k[..., out]).where(out == 0, rr[..., out])
    else:
        ll_out = 1 - k[..., out]
    q = torch.arange(order.numel(), device=k.device)
    Y = k.new_zeros(*k.shape[:-1], order.numel(), S + 2)
    Y[..., q[: out.numel()], out] = (1 + k)[..., out]
    Y[..., q[: out.numel()], out + 1] = ll_out
    Y[..., q[out.numel() :], torch.cat([right_out, left_out + 1])] = 1
    Y = Y[..., 1 : S + 1]
    odd = (order % 2 == 1)[:, None]
    C = torch.where(odd, _times_tridiagonal(Y, de, le, ue), Y)

    if not state.numel():
        return A, B, C, None
    # An output at an odd junction reads an input at an even one in the same step.
    D = torch.where(odd & ~odd_in, Y[..., state] * gain[..., None, state], 0)
    return A, B, C, D


@_in_accumulation_dtype
def unique_roots(p: Tensor, tol: float = 1e-3, rtype: str = "min") -> tuple[Tensor, ...]:
    r"""Find the unique roots and their multiplicities.

    Roots within a distance :attr:`tol` of each other, directly or through a
    chain of such roots, are one group, whatever their order. Each group gives
    one unique root, chosen by :attr:`rtype`.

    Args:
        p (Tensor): the roots, floating-point or complex, of shape
            :math:`(M)` or :math:`(B, M)`.
        tol (float, optional): the distance within which two roots are
            considered equal. Default: ``1e-3``.
        rtype (str, optional): how to choose the root of a group: ``"max"`` or
            ``"maximum"``, ``"min"`` or ``"minimum"``, or ``"avg"`` or
            ``"mean"``. Complex roots are compared by their real parts, then
            by their imaginary parts. Default: ``"min"``.

    Returns:
        tuple of Tensor: the unique roots, of :attr:`p`'s dtype, and their
        multiplicities, of dtype ``torch.int64``, both of shape :math:`(U)`,
        where :math:`U` is the number of groups, and for a 2-D :attr:`p` also
        the batch index of each, of shape :math:`(U)` and dtype
        ``torch.int64``. The groups are in the order of their first roots, one
        row of :attr:`p` after the other, so the output is flat, not padded:
        use the batch indices in scatter operations such as
        :meth:`torch.Tensor.index_add`.

    Raises:
        ValueError: if :attr:`p` is not 1-D or 2-D, or neither floating-point
            nor complex, or :attr:`rtype` is unknown.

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
    if not (p.is_floating_point() or p.is_complex()):
        raise ValueError(f"p must be floating-point or complex, got {p.dtype}")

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
        H(z) = \frac{B(z)}{A(z)}
             = \frac{b_0 + b_1 z^{-1} + \cdots + b_{L-1} z^{-(L-1)}}
                    {1 + a_1 z^{-1} + \cdots + a_M z^{-M}},

    this returns the residues :math:`r_i`, the poles :math:`p_i` and the direct
    term :math:`k` of

    .. math::
        H(z) = F(z) + \sum_{i=1}^{M} \frac{r_i}{(1 - p_i z^{-1})^{j_i}},

    as SciPy does, or, with ``delayed_form=True``, of

    .. math::
        H(z) = F(z) + z^{-D} \sum_{i=1}^{M} \frac{r_i}{(1 - p_i z^{-1})^{j_i}},

    where :math:`F(z) = k_0 + k_1 z^{-1} + \cdots + k_{D-1} z^{-(D-1)}` is the
    FIR part, :math:`D = \max(L - M, 0)`. The two agree when :math:`L \le M`.
    A pole of multiplicity :math:`m` is listed :math:`m` times in a row, with
    the powers :math:`j_i = 1, \dots, m`. The poles are the roots of the
    denominator, sorted by magnitude, ascending, then by angle in
    :math:`(-\pi, \pi]`, and grouped by :func:`unique_roots`.

    The roots of :attr:`a` are ill-conditioned at high orders, and so is the
    expansion. For a filter given as sections, use :func:`sos2pfe`, whose poles
    are the sections' own.

    Args:
        b (Tensor): numerator coefficients, of shape :math:`(L)` or
            :math:`(B, L)`.
        a (Tensor): denominator coefficients without the leading 1, of shape
            :math:`(M)` or :math:`(B, M)`. Batched :attr:`b` and :attr:`a`
            have the same batch size.
        tol (float, optional): the distance within which two poles are
            considered equal, as in :func:`unique_roots`. Default: ``1e-3``.
        rtype (str, optional): how to choose the pole of a group of equal poles,
            as in :func:`unique_roots`. Default: ``"avg"``.
        delayed_form (bool, optional): if ``True``, delay the fractions until
            the direct term has ended, as :func:`lfilter`'s ``delayed_form``
            does. Default: ``False``.

    Returns:
        tuple of Tensor: the residues :math:`r` and the poles :math:`p`, both
        complex and of shape :math:`(M)` or :math:`(B, M)`, and the direct term
        :math:`k`, complex when :attr:`b` or :attr:`a` is, and of shape
        :math:`(\max(L - M, 0))` or :math:`(B, \max(L - M, 0))`, empty when
        the numerator's degree is below the denominator's. The outputs are
        batched when :attr:`b` or :attr:`a` is.

    Raises:
        ValueError: if :attr:`b` or :attr:`a` is not 1-D or 2-D, their batch
            sizes, precisions or devices differ (real and complex inputs of
            one precision mix), :attr:`rtype` is unknown, or, without
            ``delayed_form``, :math:`L > M` and :math:`a_M = 0` for any filter.
        torch.linalg.LinAlgError: if a pole at 0 is repeated, or, without
            ``delayed_form``, :math:`p_i^D` underflows for a pole, which
            ``delayed_form=True`` avoids.

    Note:
        Unlike :func:`scipy.signal.residuez`, no zero coefficients are
        trimmed, so the output shapes follow from the input shapes: where
        SciPy trims a pole at 0 from :attr:`a` when :math:`L > M`, this raises
        an error, unless ``delayed_form=True``.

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
    _check_shared(precision=True, b=b, a=a)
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
        H(z) = F(z) + z^{-D} \sum_{i=1}^{M} \frac{r_i}{(1 - p_i z^{-1})^{j_i}},

    where :math:`F(z) = k_0 + k_1 z^{-1} + \cdots + k_{D-1} z^{-(D-1)}` is the
    FIR part, and equal poles are adjacent, with the powers
    :math:`j_i = 1, 2, \dots` in a row.

    Args:
        r (Tensor): the residues, of shape :math:`(M)` or :math:`(B, M)`. A
            repeated pole's residues go by ascending power.
        p (Tensor): the poles, of shape :math:`(M)` or :math:`(B, M)`. Equal
            poles must be adjacent.
        k (Tensor): the direct term, of shape :math:`(D)` or
            :math:`(B, D)`, possibly empty. Batched :attr:`r`, :attr:`p` and
            :attr:`k` have the same batch size, and an unbatched one is shared
            by the batch.
        tol (float, optional): the distance within which two adjacent poles
            are considered equal. Default: ``1e-3``.
        rtype (str, optional): how to choose the pole of a group of equal poles,
            as in :func:`unique_roots`. Default: ``"avg"``.
        delayed_form (bool, optional): if ``True``, the fractions are delayed
            until the direct term has ended, as in :func:`residuez`.
            Default: ``False``.

    Returns:
        tuple of Tensor: the numerator :math:`b`, of shape :math:`(M + D)`
        or :math:`(B, M + D)`, and the denominator :math:`a` without its
        leading 1, of shape :math:`(M)` or :math:`(B, M)`, both complex and in
        ascending powers of :math:`z^{-1}`. The outputs are batched when any
        input is.

    Raises:
        ValueError: if :attr:`r`, :attr:`p` or :attr:`k` is not 1-D or 2-D,
            their batch sizes, precisions or devices differ (real and complex
            inputs of one precision mix), :attr:`r` and :attr:`p` differ in
            length, or :attr:`rtype` is unknown.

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
    _check_shared(precision=True, r=r, p=p, k=k)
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


def _lattice_inputs(**named: Tensor) -> tuple[list[Tensor], bool]:
    """Check the arguments of a lattice conversion and make them 2-D.

    Returns them and whether any was batched.
    """
    tensors, batched = _as_batch(**named)
    _check_lattice_types(**named)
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
    # vecdot conjugates its first argument, so conjugate v to cancel it
    D = torch.linalg.vecdot(v.conj(), Bext[..., :L])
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
    function of the FIR lattice of :func:`latcfir`.

    Args:
        k (Tensor): reflection coefficients :math:`k_1, \dots, k_M`, of shape
            :math:`(M)` or :math:`(B, M)`.

    Returns:
        Tensor: the denominator coefficients :math:`a_1, \dots, a_M` of
        :math:`A_M(z) = 1 + a_1 z^{-1} + \cdots + a_M z^{-M}`, without the
        leading 1, of :attr:`k`'s shape, empty when :math:`M = 0`.

    Raises:
        ValueError: if :attr:`k` is not 1-D or 2-D, or is not floating-point
            or complex.

    Note:
        This is MATLAB's ``rc2poly``, without the leading 1 that MATLAB
        returns.

    Example::

        >>> from philtorch.lti import rc2poly
        >>> # A_2(z) = 1 + 0.625 z^-1 + 0.25 z^-2
        >>> rc2poly(torch.tensor([0.5, 0.25]))
        tensor([0.6250, 0.2500])
    """
    (k,), batched = _lattice_inputs(k=k)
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
    lattice of :func:`latcfir`.

    Args:
        a (Tensor): denominator coefficients :math:`a_1, \dots, a_M` without
            the leading 1, of shape :math:`(M)` or :math:`(B, M)`.

    Returns:
        Tensor: the reflection coefficients, of :attr:`a`'s shape, empty when
        :math:`M = 0`.

    Raises:
        ValueError: if :attr:`a` is not 1-D or 2-D, or is not floating-point
            or complex.

    Note:
        Unlike MATLAB's ``poly2rc``, this raises no error when some
        :math:`|k_m| = 1`: the result then has infinite or NaN coefficients.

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
def latc2tf(k: Tensor, v: Tensor) -> tuple[Tensor, Tensor]:
    r"""Convert a lattice-ladder filter to transfer function coefficients.

    The lattice has :math:`M` stages, with the reflection coefficients
    :math:`k_1, \dots, k_M` and the stage polynomials :math:`A_m(z)` and
    :math:`\tilde{A}_m(z)` of :func:`rc2poly`. Its output sums the stages'
    backward polynomials weighted by the ladder coefficients :math:`v_0,
    \dots, v_{M_b}`:

    .. math::
        H(z) = \frac{\sum_{m=0}^{M_b} v_m \tilde{A}_m(z)}{A_M(z)}.

    The reflection coefficients set the denominator, the recursive part, as
    the coefficients :math:`a` of :func:`~philtorch.lti.lfilter` do, and the
    ladder coefficients set the numerator, as its :math:`b` do. With
    :math:`M_b > M`, :attr:`k` is extended with zeros to :math:`M_b` stages,
    each a pure delay, and the denominator remains :math:`A_M(z)`. The
    all-pole lattice with gain :math:`g` is :math:`v = (g)`.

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
        tuple of Tensor: the numerator :math:`b` and the denominator :math:`a`
        without its leading 1, in ascending powers of :math:`z^{-1}` as
        :func:`~philtorch.lti.lfilter` takes them, of shapes
        :math:`(M_b + 1)` and :math:`(M)`, with a leading :math:`B` when
        :attr:`k` or :attr:`v` is batched. :math:`a` is empty when
        :math:`M = 0`.

    Raises:
        ValueError: if :attr:`k` or :attr:`v` is not 1-D or 2-D, is not
            floating-point or complex, their dtypes or devices differ, or both
            are batched with different batch sizes; if :attr:`v` has no
            coefficient.

    Note:
        Unlike MATLAB's ``latc2tf``, which chooses the FIR or the all-pole
        lattice by an option, :attr:`v` is always given, and every structure
        with feedback is a lattice-ladder. The FIR lattice's conversions are
        :func:`rc2poly` and :func:`poly2rc`.

    Example::

        >>> from philtorch.lti import latc2tf
        >>> k = torch.tensor([1 / 4, 1 / 2, 1 / 3])
        >>> # the lattice-ladder with these ladder coefficients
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
    (k, v), batched = _lattice_inputs(k=k, v=v)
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
    its output by ``b[0]``.

    Args:
        b (Tensor): numerator coefficients :math:`b_0, \dots, b_{M_b}`, of
            shape :math:`(M_b + 1)` or :math:`(\text{batch}, M_b + 1)`, with
            any :math:`M_b \ge 0`.
        a (Tensor): denominator coefficients :math:`a_1, \dots, a_M` without
            the leading 1, of shape :math:`(M)` or :math:`(\text{batch}, M)`. An
            unbatched one of :attr:`b` and :attr:`a` is shared by the batch.

    Returns:
        tuple of Tensor: the reflection coefficients :math:`k` and the ladder
        coefficients :math:`v`, of shapes :math:`(\max(M, M_b))` and
        :math:`(M_b + 1)`, with a leading :math:`\text{batch}` when :attr:`b` or
        :attr:`a` is batched.

    Raises:
        ValueError: if :attr:`b` or :attr:`a` is not 1-D or 2-D, is not
            floating-point or complex, their dtypes or devices differ, or both
            are batched with different batch sizes; if :attr:`b` has no
            coefficient.

    Note:
        Unlike MATLAB's ``tf2latc``, which chooses the FIR or the all-pole
        lattice by an option or a numerator of 1, :attr:`a` is always given,
        and every structure with feedback is a lattice-ladder. For
        :math:`|k_m| = 1`, see :func:`poly2rc`.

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
    (Morf and Lee, 1980) that :func:`~philtorch.lti.latcfilt` runs through
    :func:`~philtorch.lti.state_space`, for the lattice-ladder that
    :func:`~philtorch.lti.latcfilt` defines from :attr:`k` and :attr:`v`. The
    lattice has :math:`M' = \max(M, M_b)` stages. In the matrices,
    :math:`k_m = 0` for :math:`m > M` and :math:`v_m = 0` for :math:`m > M_b`.
    The state :math:`\mathbf{h}[n]` holds the backward signals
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

    where :math:`\bar{k}_m` is the complex conjugate of :math:`k_m`.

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
            :math:`(M)` or :math:`(\text{batch}, M)`. :math:`M` may be 0.
        v (Tensor): ladder coefficients :math:`v_0, \dots, v_{M_b}`, of shape
            :math:`(M_b + 1)` or :math:`(\text{batch}, M_b + 1)`, with any
            :math:`M_b \ge 0`. An unbatched one of :attr:`k` and :attr:`v`
            is shared by the batch.
        normalised (bool, optional): give the model of the normalised
            lattice. Default: ``False``.

    Returns:
        tuple of Tensor: the matrices :math:`A`, :math:`B`, :math:`C` and
        :math:`D`, of :attr:`k`'s dtype, for a scalar input and output: of
        shapes :math:`(\text{batch}, M', M')`, :math:`(\text{batch}, M')`,
        :math:`(\text{batch}, M')` and :math:`(\text{batch})`, or without
        the batch dimension when :attr:`k` and :attr:`v` are unbatched.
        :math:`A`, :math:`B` and :math:`C` are empty when :math:`M' = 0`,
        where the filter is the gain :math:`D = v_0`.

    Raises:
        ValueError: if :attr:`k` or :attr:`v` is not 1-D or 2-D, is not
            floating-point or complex, their dtypes or devices differ, or both
            are batched with different batch sizes; if :attr:`v` has no
            coefficient.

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
    (k, v), batched = _lattice_inputs(k=k, v=v)
    if v.size(-1) == 0:
        raise ValueError("v must have at least one coefficient.")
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

    this returns the residues :math:`r_{ij}`, the poles :math:`p_i` with their
    multiplicities :math:`m_i`, and the direct gain :math:`g = \prod_l b_{l0}`
    of the expansion

    .. math::
        H(z) = g + \sum_{i=1}^{U} \sum_{j=1}^{m_i}
            \frac{r_{ij} z^{-j}}{(1 - p_i z^{-1})^{j}},

    as :func:`~philtorch.lti.pfefilt` takes it, with :math:`U` poles and
    :math:`M = m_1 + \dots + m_U` terms. Each term is delayed by its power
    :math:`j`, so that the powers of a pole at 0 are the taps
    :math:`r_{ij} z^{-j}` of an FIR filter.
    For simple poles, this is the delayed form of the partial fraction
    expansion in `Introduction to Digital Filters with Audio Applications`_
    (Smith, 2007), with the FIR part :math:`F(z) = g`. A real :attr:`sos`
    lists one pole of each conjugate pair, that of positive imaginary part,
    which stands for both in :func:`~philtorch.lti.pfefilt`, and its real
    poles have real residues. A complex :attr:`sos` lists every pole.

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
            precision, or float32's for float16 and bfloat16, enough to merge
            a double root that rounding splits.
            Default: ``None``.
        rtype (str, optional): how to choose the pole of a group of equal poles,
            as in :func:`unique_roots`, up to the conjugate symmetry of a real
            :attr:`sos`. Default: ``"avg"``.
        batch_index (Tensor, optional): the filter each section belongs to,
            of shape :math:`(S)`, int32 or int64 on :attr:`sos`'s device and
            not negative, as in :func:`sos2tf`: sections with the same value
            form one cascade, in the order they are listed. The filters are
            numbered 0 to :math:`B - 1`, :math:`B` being the largest value
            plus 1. Default: ``None``, one cascade of all the sections.

    Returns:
        tuple of Tensor: the residues :math:`r`, in ``sos.dtype.to_complex()``
        (complex64 for float32) and of shape :math:`(M)`, :math:`M`
        being the number of terms of all the filters: at most two per section, a
        real :attr:`sos` listing one term for a conjugate pair; the poles
        :math:`p`, of the same dtype and of shape :math:`(U)`; the direct
        gain :math:`g`, of :attr:`sos`'s dtype and of shape :math:`()`, or
        :math:`(B)` with :attr:`batch_index`; the batch index, the filter
        each pole belongs to, int64 and of shape :math:`(U)`, or ``None``
        without :attr:`batch_index`; and the multiplicities :math:`m_i`, int64
        and of shape :math:`(U)`. The poles are in the order of the filters,
        and in a filter, in the order of their first appearance, the
        sections' poles one section after the other, a section's pole of
        larger magnitude first; :math:`r` lists each pole's residues in a
        row, by ascending power.

    Raises:
        ValueError: if :attr:`sos` is not 2-D, its last dimension is not 5, it
            has no section, :attr:`rtype` is unknown, or :attr:`batch_index`
            is not of shape :math:`(S)`, not int32 or int64, not on
            :attr:`sos`'s device, or negative.

    Note:
        For simple poles, the expansion is that of :func:`residuez` with
        ``delayed_form=True`` on :func:`sos2tf`'s output, up to the order of
        the poles and, for a real :attr:`sos`, the conjugates it leaves out;
        :func:`residuez` can't hold a repeated pole at 0, as an FIR
        section has.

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

    Args:
        A (tuple or list of Tensor): the state matrices :math:`A_l`, one for
            each model in cascade order, of shape :math:`(M_l, M_l)`, or
            :math:`(\text{batch}, M_l, M_l)` if batched. The first one decides
            whether the cascade is batched, which every other tensor must
            follow.
        B (tuple or list of Tensor): the input matrices :math:`B_l`, of shape
            :math:`(M_l)` for a scalar input or :math:`(M_l, F_l)`, with a
            leading dimension of size :math:`\text{batch}` if batched.
        C (tuple or list of Tensor): the output matrices :math:`C_l`, of shape
            :math:`(M_l)` for a scalar output or :math:`(P_l, M_l)`, with a
            leading dimension of size :math:`\text{batch}` if batched.
        D (tuple or list of Tensor): the feedthrough matrices :math:`D_l`, of
            shape :math:`()` for a scalar input and output, :math:`(P_l)` for
            a scalar input only, :math:`(F_l)` for a scalar output only, or
            :math:`(P_l, F_l)`, with a leading dimension of size
            :math:`\text{batch}` if batched.

    Returns:
        tuple of Tensor: the matrices :math:`A`, :math:`B`, :math:`C` and
        :math:`D` of the cascade, of the dtype and device of the arguments.
        Its input is scalar if :math:`B_1` is a vector, and its output is
        scalar if :math:`C_K` is a vector, so that the shapes follow the
        arguments' conventions and :func:`~philtorch.lti.state_space` takes
        them.

    Raises:
        ValueError: if the arguments aren't tuples or lists of the same
            length, at least 1, if the tensors don't share a dtype and a
            device, if a shape is not one of those above or is not batched
            as the first tensor of :attr:`A` is, or if a model's number of
            outputs differs from the next one's number of inputs, a scalar
            counting as 1.
        TypeError: if an element of the arguments is not a tensor.

    Example::

        >>> from philtorch.lti import cascade_ss, state_space
        >>> # Two integrators in cascade: y[n + 1] = y[n] + x[n] for each.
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
    _check_shared(**named)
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
