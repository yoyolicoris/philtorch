"""Sphinx configuration for the PhilTorch documentation.

The docs import the real package, so philtorch must be installed with its
compiled extension: an editable install builds it in place, which also makes
``import philtorch`` work from the repository root (see .readthedocs.yaml).
"""

from sphinx.ext.intersphinx import missing_reference

import philtorch

project = "PhilTorch"
author = "Chin-Yun Yu"
copyright = "2025-2026, Chin-Yun Yu"
release = philtorch.__version__
version = ".".join(release.split(".")[:2])

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.intersphinx",
    "sphinx.ext.mathjax",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
]

exclude_patterns = ["_build"]

# -- API reference -----------------------------------------------------------

autosummary_generate = True
autodoc_member_order = "bysource"
# As in PyTorch's docs, the return type comes from the annotation, and the
# docstrings give every argument's type.
autodoc_typehints = "description"
autodoc_typehints_description_target = "documented_params"
autodoc_typehints_format = "short"

napoleon_google_docstring = True
napoleon_numpy_docstring = False
napoleon_preprocess_types = True
napoleon_type_aliases = {
    "Tensor": "torch.Tensor",
    "Callable": "collections.abc.Callable",
    "Sequence": "collections.abc.Sequence",
}

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "torch": ("https://docs.pytorch.org/docs/stable", None),
    "numpy": ("https://numpy.org/doc/stable", None),
    "scipy": ("https://docs.scipy.org/doc/scipy", None),
}

# Every reference must resolve, except :attr:, which the docstrings use for
# argument names, as PyTorch's do.
nitpicky = True
nitpick_ignore_regex = [("py:attr", ".*")]
nitpick_ignore = [
    # Raised by torch.linalg, but missing from PyTorch's intersphinx inventory.
    ("py:exc", "torch.linalg.LinAlgError"),
]

# PyTorch's pages create their anchors with JavaScript, which linkcheck
# doesn't run, so check only that those pages exist.
linkcheck_anchors_ignore_for_url = [r"https://docs\.pytorch\.org/.*"]

# -- Markdown pages ----------------------------------------------------------

myst_heading_anchors = 3

# -- HTML --------------------------------------------------------------------

html_theme = "pydata_sphinx_theme"
html_title = "PhilTorch"
html_theme_options = {
    "analytics": {"google_analytics_id": "G-XD012C7G3M"},
    "navigation_with_keys": False,
    "show_toc_level": 2,
    "icon_links": [
        {
            "name": "GitHub",
            "url": "https://github.com/yoyolicoris/philtorch",
            "icon": "fa-brands fa-github",
        },
        {
            "name": "PyPI",
            "url": "https://pypi.org/project/philtorch",
            "icon": "fa-brands fa-python",
        },
    ],
    "footer_start": ["copyright"],
    "footer_center": ["sphinx-version"],
    "footer_end": ["theme-version"],
}
html_show_sourcelink = False


# -- Short type names --------------------------------------------------------


# The docstrings name types as PyTorch's do, e.g. "Tensor", "tuple of Tensors"
# or "Sequence[int]". napoleon_type_aliases covers only plain type names, and
# would also rename the plurals; resolve "Sequence[int]" and the plurals
# through intersphinx too, keeping their text.
_PLURAL_TYPES = {"Tensors": "torch.Tensor", "ints": "int"}


def _resolve_type_alias(app, env, node, contnode):
    if node.get("refdomain") != "py":
        return None
    target = node.get("reftarget", "")
    if target.startswith("Sequence["):
        node["reftarget"] = "collections.abc.Sequence"
    elif target in _PLURAL_TYPES:
        node["reftarget"] = _PLURAL_TYPES[target]
    else:
        return None
    return missing_reference(app, env, node, contnode)


def setup(app):
    app.connect("missing-reference", _resolve_type_alias)
