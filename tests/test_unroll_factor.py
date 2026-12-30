"""Functions that run a recurrence pass ``unroll_factor`` on to it."""

from unittest import mock

import pytest
import torch

import philtorch._ssm as _ssm
from philtorch import lpv
from philtorch.lti import cubic_spline, pfefilt, sosfiltfilt, waveguide
from philtorch.lti.interp import cspline

_ONE_POLE = torch.tensor([0.5], dtype=torch.float64)


# The kernels and the PyTorch ops return the same, so this checks that the
# value reaches every recursion. Between them the cases reach every forwarding
# line: sosfiltfilt through sosfilt, and the spline's two forms, one through
# cubic_spline.
@pytest.mark.parametrize(
    "call",
    [
        lambda x, **kw: sosfiltfilt(torch.tensor([[1.0, 0, 0, -0.5, 0]]).double(), x, **kw),
        lambda x, **kw: pfefilt(_ONE_POLE, _ONE_POLE, _ONE_POLE[0], x, **kw),
        lambda x, **kw: cubic_spline(x, 3, **kw),
        lambda x, **kw: cspline(x, parallel_form=False, **kw),
        lambda x, **kw: waveguide(torch.tensor([0.5, 0.2, 0.3]).double(), x[..., None], **kw),
        lambda x, **kw: lpv.waveguide(torch.full((40, 3), 0.5).double(), x[..., None], **kw),
    ],
    ids=["sosfiltfilt", "pfefilt", "cubic-spline", "cspline-cascade", "waveguide", "lpv-waveguide"],
)
def test_forwards_unroll_factor(call, monkeypatch):
    x = torch.randn(2, 40, dtype=torch.float64)
    expected = call(x)
    recursions = [mock.Mock(wraps=_ssm.recursion), mock.Mock(wraps=_ssm.scalar_recursion)]
    monkeypatch.setattr(_ssm, "recursion", recursions[0])
    monkeypatch.setattr(_ssm, "scalar_recursion", recursions[1])

    torch.testing.assert_close(call(x, unroll_factor=3), expected)
    calls = [c for r in recursions for c in r.call_args_list]
    assert calls
    assert all(c.kwargs["unroll_factor"] == 3 for c in calls)
