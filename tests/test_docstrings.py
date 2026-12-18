import doctest
import importlib
import inspect
import re

import pytest
import torch

import philtorch.estimation._em
import philtorch.estimation.kalman
import philtorch.lpv.filtering
import philtorch.lpv.recur
import philtorch.lpv.ssm
import philtorch.lti.conversions
import philtorch.lti.delay
import philtorch.lti.filtering
import philtorch.lti.interp
import philtorch.lti.recur
import philtorch.lti.ssm
import philtorch.mat
import philtorch.nl
import philtorch.poly
import philtorch.utils

from ._cases import REPO_ROOT

# Modules whose docstring examples are checked. Add a module here once its
# docstrings have examples.
MODULES = [
    philtorch.mat,
    philtorch.poly,
    philtorch.utils,
    philtorch.lti.conversions,
    philtorch.lti.delay,
    philtorch.lti.filtering,
    philtorch.lti.interp,
    philtorch.lti.recur,
    philtorch.lti.ssm,
    philtorch.lpv.filtering,
    philtorch.lpv.recur,
    philtorch.lpv.ssm,
    philtorch.nl,
    philtorch.estimation._em,
    philtorch.estimation.kalman,
]
# Modules whose examples run Triton kernels are in test_docstrings_cuda.py.


@pytest.mark.parametrize("module", MODULES, ids=lambda module: module.__name__)
def test_docstring_examples(module):
    # Like PyTorch's, the examples assume torch is already imported.
    results = doctest.testmod(
        module, extraglobs={"torch": torch}, optionflags=doctest.NORMALIZE_WHITESPACE
    )
    assert results.attempted > 0, f"{module.__name__} has no docstring examples"
    assert results.failed == 0


def _documented_functions():
    """The functions the ``docs/api`` pages list, by their documented names."""
    for page in sorted((REPO_ROOT / "docs" / "api").glob("*.rst")):
        module = None
        for line in page.read_text(encoding="utf-8").splitlines():
            if line.startswith(".. currentmodule:: "):
                module = importlib.import_module(line.split()[-1])
            elif module and (entry := re.fullmatch(r"   (\w+)", line)):
                obj = getattr(module, entry[1])
                if inspect.isfunction(obj):
                    yield f"{module.__name__}.{entry[1]}", obj
                else:
                    assert inspect.isclass(obj), f"{entry[1]} is neither a function nor a class"


# Napoleon reads the text before a single colon, outside roles and literals, on
# a Returns section's first line as its type; this is its pattern for those.
_XREF_OR_CODE = re.compile(
    r"((?::(?:[a-zA-Z0-9]+[\-_+:.])*[a-zA-Z0-9]+:`.+?`)|(?:``.+?``)"
    r"|(?::meta .+:.*)|(?:`.+?\s*(?<!\x00)<.*?>`))"
)


@pytest.mark.parametrize(
    "name, function", [pytest.param(*f, id=f[0]) for f in _documented_functions()]
)
def test_return_type_from_annotation(name, function):
    # The docs take the return type from the annotation, as PyTorch's do, so
    # every function has one and no Returns section names a type of its own.
    assert inspect.signature(function).return_annotation is not inspect.Signature.empty
    returns = re.search(r"^Returns:\n +(.*)", inspect.getdoc(function), re.MULTILINE)
    assert returns is not None, f"{name} has no Returns section"
    assert not re.search(r"(?<!:):(?!:)", _XREF_OR_CODE.sub("", returns[1])), (
        f"{name}'s Returns starts with a type: {returns[1]!r}"
    )
