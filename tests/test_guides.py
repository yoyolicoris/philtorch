import pytest

from ._cases import REPO_ROOT


@pytest.mark.parametrize("name", ["AGENTS.md", "CLAUDE.md", "CONTRIBUTING.md", "README.md"])
def test_guide_length(name):
    words = len((REPO_ROOT / name).read_text(encoding="utf-8").split())
    assert words <= 2500, f"{name} has {words} words; the limit is 2,500"
