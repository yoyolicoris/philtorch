import pytest
import torch

from philtorch.lti import (
    cascade_ss,
    latc2ss,
    latc2tf,
    rc2poly,
    sos2ss,
    sos2tf,
    tf2ss,
    zpk2tf,
)
from philtorch.mat import confluent_vandermonde, vandermonde
from philtorch.poly import polymul

_SOS = torch.tensor([[1, 2, 3, 1, 1], [2, 0, 1, 3, 1]])
# int32, so that the cast to another integer dtype leaves it alone
_MULTIPLICITY = torch.tensor([3, 1, 2], dtype=torch.int32)
_MODEL = (torch.tensor([[1, 2], [0, 1]]), torch.tensor([1, 3]), torch.tensor([2, 1]))


def _cast(obj, dtype):
    if isinstance(obj, (list, tuple)):
        return type(obj)(_cast(o, dtype) for o in obj)
    return obj.to(dtype) if obj.dtype == torch.int64 else obj


_CASES = [
    pytest.param(tf2ss, (torch.tensor([1, 2, 3]), torch.tensor([1, -1])), id="tf2ss"),
    pytest.param(
        zpk2tf, (torch.tensor([1, 2]), torch.tensor([3, -1]), torch.tensor(2)), id="zpk2tf"
    ),
    pytest.param(sos2tf, (_SOS,), id="sos2tf"),
    pytest.param(sos2ss, (_SOS,), id="sos2ss"),
    pytest.param(
        lambda *m: cascade_ss(*([t, t] for t in m)),
        _MODEL + (torch.tensor(2),),
        id="cascade_ss",
    ),
    pytest.param(rc2poly, (torch.tensor([1, 2, 3]),), id="rc2poly"),
    pytest.param(latc2tf, (torch.tensor([1, 2]), torch.tensor([1, 2, 3])), id="latc2tf"),
    pytest.param(latc2ss, (torch.tensor([1, 2]), torch.tensor([1, 2, 3])), id="latc2ss"),
    pytest.param(polymul, (torch.tensor([1, 2, 3]), torch.tensor([1, -2])), id="polymul"),
    pytest.param(vandermonde, (torch.tensor([[1, 2, -3], [4, 0, 5]]),), id="vandermonde"),
    pytest.param(
        confluent_vandermonde,
        (torch.tensor([2, -3, 1]), _MULTIPLICITY),
        id="confluent_vandermonde",
    ),
]

# int32 takes its own path in these: a sum, a cumulative sum or a linalg.vander result
# that PyTorch widens to int64
_INT32 = ("latc2ss", "vandermonde", "confluent_vandermonde")


def _cases():
    for case in _CASES:
        for dtype in (torch.int64, torch.int32) if case.id in _INT32 else (torch.int64,):
            yield pytest.param(*case.values, dtype, id=f"{case.id}-{str(dtype)[6:]}")


@pytest.mark.parametrize("fn, args, dtype", _cases())
def test_integer_inputs_give_the_exact_integer_result(fn, args, dtype):
    out = fn(*_cast(args, dtype))
    # the float64 results are whole numbers up to rounding
    expected = fn(*_cast(args, torch.float64))
    out, expected = (o if isinstance(o, tuple) else (o,) for o in (out, expected))
    for result, reference in zip(out, expected):
        assert result.dtype == dtype
        assert torch.equal(result, reference.round().to(dtype))
