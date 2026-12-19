"""General-purpose helpers."""

import operator
from collections.abc import Callable
from functools import reduce, wraps
from typing import Any

import torch
from torch import Tensor


def chain_functions(*functions: Callable) -> Callable:
    """Compose callables from left to right into a single callable.

    The returned function calls the first callable with its arguments and
    passes each result on to the next callable. A tuple result is unpacked into
    positional arguments; any other result is passed as the single argument.

    Args:
        *functions (Callable): the callables, in the order they are applied.

    Returns:
        a function that returns the last callable's result.

    Raises:
        ValueError: if no callable is given.

    Example::

        >>> from philtorch.utils import chain_functions
        >>> # (x + y)(x - y) at x = 3, y = 2: the tuple is unpacked into s, d
        >>> f = chain_functions(lambda x, y: (x + y, x - y), lambda s, d: s * d)
        >>> f(3, 2)
        5
    """

    if not functions:
        raise ValueError("chain_functions needs at least one callable")

    def closure(*args: tuple) -> tuple:
        return reduce(
            lambda acc, func: func(*acc) if isinstance(acc, tuple) else func(acc),
            functions,
            args,
        )

    return closure


def _check_batching(time_varying: bool, **given: Tensor | None) -> bool:
    """Check the shapes of a filter's tensors, given by name; None is skipped.

    ``x`` is (B, N) or (N,), ``zi`` (B, M) or (M,), and any other name is a
    coefficient: (B, N, M) or (N, M) when ``time_varying``, (B, M) or (M,)
    otherwise. A batched tensor has the batch size of ``x``, one for an
    unbatched ``x``. When ``time_varying``, ``x`` and the coefficients have
    one number of steps. Returns whether every tensor is unbatched, in which
    case the caller drops the batch dimension of its result.
    """
    given = {name: t for name, t in given.items() if t is not None}
    # the number of dimensions of each tensor with its batch dimension
    batched_dim = {name: 3 if time_varying and name not in ("x", "zi") else 2 for name in given}
    for name, t in given.items():
        if t.dim() not in (batched_dim[name] - 1, batched_dim[name]):
            shape = tuple(t.shape)
            raise ValueError(
                f"{name} must be {batched_dim[name] - 1}D or {batched_dim[name]}D, got {shape}."
            )
    batch = given["x"].size(0) if given["x"].dim() == 2 else 1
    for name, t in given.items():
        if t.dim() == batched_dim[name] and t.size(0) != batch:
            raise ValueError(
                f"Batch size of {name} must match batch size of x, "
                f"got {name}: {t.size(0)}, x: {batch}"
            )
    if time_varying:
        steps = {
            name: t.size(-1 if name == "x" else -2) for name, t in given.items() if name != "zi"
        }
        # compared, not put in a set: hashing a symbolic size specialises it
        if any(n != steps["x"] for n in steps.values()):
            names = list(steps)
            raise ValueError(
                f"{', '.join(names[:-1])} and {names[-1]} must have the same number of steps, "
                f"got {', '.join(f'{name}: {n}' for name, n in steps.items())}"
            )
    return all(t.dim() < batched_dim[name] for name, t in given.items())


def _squeeze_first_result(
    y: Tensor | tuple[Tensor, Tensor], squeeze_first: bool
) -> Tensor | tuple[Tensor, Tensor]:
    """Drop the batch axis of lfilter's output, and of its final state if any,
    when ``squeeze_first``."""
    if not squeeze_first:
        return y
    if isinstance(y, tuple):
        return y[0].squeeze(0), y[1].squeeze(0)
    return y.squeeze(0)


# The complex dtype of each real one, the precision of each dtype, and the dtype
# each half precision accumulates in, as maps: torch.compile can't trace
# dtype.to_complex() and dtype.to_real(). bfloat16's complex dtype is bcomplex32,
# or, in PyTorch versions without it, complex64; there, complex64's precision is
# float32 only because float32 comes after bfloat16 here and wins in _PRECISION.
_REAL_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)
_COMPLEX = {d: d.to_complex() for d in _REAL_DTYPES}
_PRECISION = {**{d: d for d in _COMPLEX}, **{c: d for d, c in _COMPLEX.items()}}
_ACCUMULATION = {
    torch.float16: torch.float32,
    torch.bfloat16: torch.float32,
    _COMPLEX[torch.float16]: torch.complex64,
    _COMPLEX[torch.bfloat16]: torch.complex64,
}


def _accumulation_dtype(dtype: torch.dtype) -> torch.dtype:
    """The dtype that values of ``dtype`` accumulate in: float32 for float16 and
    bfloat16, complex64 for their complex dtypes, and ``dtype`` itself otherwise."""
    return _ACCUMULATION.get(dtype, dtype)


def _is_inexact(t: object) -> bool:
    return isinstance(t, Tensor) and (t.is_floating_point() or t.is_complex())


def _in_accumulation_dtype(fn: Callable) -> Callable:
    """Run ``fn``, a function of a filter's coefficients, in the accumulation dtype.

    When its floating-point and complex tensor arguments, alone or in lists and tuples, share a
    half precision, float16 or bfloat16, real or complex, ``fn`` runs on them cast to their
    accumulation dtypes, and its floating-point and complex results are cast back once: real
    ones to that precision, complex ones to its complex dtype. Arguments of different
    precisions or on different devices reach ``fn`` unchanged, so that its own checks report
    them; real and complex ones of one half precision are cast, so that an error about them
    names the accumulation dtypes.
    """

    def back(out, half: torch.dtype):
        if isinstance(out, (list, tuple)):
            return type(out)(back(t, half) for t in out)
        if not _is_inexact(out):
            return out
        return out.to(_COMPLEX[half] if out.is_complex() else half)

    def up(t):
        if isinstance(t, (list, tuple)):
            return type(t)(up(u) for u in t)
        return t.to(_accumulation_dtype(t.dtype)) if _is_inexact(t) else t

    @wraps(fn)
    def wrapper(*args, **kwargs):
        leaves = [
            u
            for t in (*args, *kwargs.values())
            for u in (t if isinstance(t, (list, tuple)) else (t,))
        ]
        inexact = [t for t in leaves if _is_inexact(t)]
        precisions = {_PRECISION.get(t.dtype) for t in inexact}
        one_device = len({t.device for t in inexact}) == 1
        half = precisions.pop() if len(precisions) == 1 and one_device else None
        if half not in (torch.float16, torch.bfloat16):
            return fn(*args, **kwargs)
        out = fn(*map(up, args), **{name: up(t) for name, t in kwargs.items()})
        return back(out, half)

    return wrapper


def _check_shared(precision: bool = False, **tensors: Tensor | None) -> None:
    """Check that the given tensors share a dtype and a device.

    Args:
        precision: compare only the real dtype, for functions that let real
            and complex tensors mix.
        **tensors: the tensors by their argument names; ``None`` is skipped.

    Raises:
        ValueError: if the tensors differ in dtype (or precision) or device.
    """
    named = {name: t for name, t in tensors.items() if t is not None}
    kind = "precision" if precision else "dtype"
    if len({(t.dtype.to_real() if precision else t.dtype, t.device) for t in named.values()}) > 1:
        *head, last = named
        got = ", ".join(f"{name}: {t.dtype} on {t.device}" for name, t in named.items())
        raise ValueError(
            f"{', '.join(head)} and {last} must share a {kind} and a device, got {got}"
        )


def _check_inexact(
    precision: bool = False, *, integers: bool = False, **named: Tensor | None
) -> None:
    """Check that the tensors are floating-point or complex, or with ``integers`` integer
    (not bool) too, and share a dtype, or only a precision with ``precision``, and a device.
    ``None`` is skipped."""
    for name, t in named.items():
        if t is None:
            continue
        if not (_is_inexact(t) or (integers and t.dtype != torch.bool)):
            kinds = (
                "integer, floating-point or complex" if integers else "floating-point or complex"
            )
            raise ValueError(f"{name} must be {kinds}, got {t.dtype}.")
    _check_shared(precision, **named)


# The floating-point and complex dtypes of the native kernels of the recurrence
# and of lpc; the recurrence kernels take int64 too.
_FLOATING_DTYPES = (
    torch.float16,
    torch.bfloat16,
    torch.float32,
    torch.float64,
    torch.complex32,
    torch.complex64,
    torch.complex128,
)


def _abs_squared(t: Tensor) -> Tensor:
    """``|t|^2``, computed without ``abs``, whose second derivative vanishes at 0."""
    return torch.view_as_real(t).square().sum(-1) if t.is_complex() else t.square()


def _dtype_names(dtypes: tuple[torch.dtype, ...]) -> str:
    """The names of ``dtypes`` for an error message: "float16, bfloat16 and float32"."""
    names = [str(dtype).removeprefix("torch.") for dtype in dtypes]
    return f"{', '.join(names[:-1])} and {names[-1]}"


def _via_complex64(op: Callable[..., Tensor], t: Tensor, *args) -> Tensor:
    """``op(t, *args)``, run in complex64 if ``t`` is complex32, which has, on CPU,
    no sum and no flip of an innermost dimension; the kernels accumulate it in
    complex64."""
    if t.dtype != torch.complex32:
        return op(t, *args)
    return op(t.to(torch.complex64), *args).to(torch.complex32)


def _flip(t: Tensor, dim: int) -> Tensor:
    return _via_complex64(torch.flip, t, (dim,))


def _as_index(value: Any, tensors: bool = False) -> int | None:
    """A Python or NumPy integer as ``int``, or ``None`` for anything else,
    booleans included. With ``tensors``, a one-element integer tensor counts
    too."""
    # Booleans are integers to operator.index, so reject them first: Python
    # bools, bool tensors, and NumPy bools (dtype kind "b"), which NumPy
    # before 2.3 still converts to 0 or 1, with only a DeprecationWarning.
    if (
        isinstance(value, bool)
        or (isinstance(value, Tensor) and (not tensors or value.dtype == torch.bool))
        or getattr(getattr(value, "dtype", None), "kind", None) == "b"
    ):
        return None
    try:
        return operator.index(value)
    except TypeError:
        return None


def _as_int(value: Any, message: str, tensors: bool = False) -> int:
    """Convert an integer to ``int``, as :func:`_as_index` reads it."""
    result = _as_index(value, tensors)
    if result is None:
        raise ValueError(message)
    return result


def _positive_int(value: Any, name: str) -> int:
    """Convert a positive integer to ``int``, as :func:`_as_int` reads it."""
    message = f"{name} must be a positive integer, got {value!r}"
    if (result := _as_int(value, message)) < 1:
        raise ValueError(message)
    return result


def _check_out_idx(out_idx: Any, M: int) -> int | None:
    """A state_space's ``out_idx`` as ``int``, or ``None``.

    Raises:
        ValueError: if ``out_idx`` is neither ``None`` nor an integer in
            [-M, M).
    """
    if out_idx is None:
        return None
    index = _as_index(out_idx)
    if index is None or not -M <= index < M:
        raise ValueError(f"out_idx must be None or an integer in [-{M}, {M}), got {out_idx!r}")
    return index


def _check_integer(name: str, t: Tensor) -> None:
    """Raise a ValueError unless ``t`` is an integer tensor (not bool)."""
    if t.is_floating_point() or t.is_complex() or t.dtype == torch.bool:
        raise ValueError(f"{name} must be an integer tensor, got {t.dtype}")


def _check_scalar_batch(t: Tensor, label: str, name: str, x: Tensor) -> None:
    """Check a scalar recurrence's ``a`` or ``init``, 0-D or 1-D, against x.

    Args:
        t: the tensor.
        label: its description in the message, such as "State matrix a".
        name: its name, such as "a".
        x: the input, (B, N).

    Raises:
        ValueError: if ``t`` is not 0-D or 1-D, or its size is neither 1 nor B.
    """
    if t.dim() not in (0, 1):
        raise ValueError(f"{label} {name} must be 1D or 0D, got {t.shape}")
    if t.dim() == 1 and t.size(0) != 1 and t.size(0) != x.size(0):
        raise ValueError(
            f"{label} {name} must be 1D with the same batch size as x, "
            f"got {name}: {t.size(0)}, x: {x.size(0)}"
        )
