"""Draw the digital waveguide filters of ``philtorch.lti`` and ``philtorch.lpv``.

Writes signal-flow diagrams next to this file, in the symbols of the
Kelly-Lochbaum waveguide of Smith's *Physical Audio Signal Processing*:
``waveguide.svg``, the chain, with each junction a box of its reflection
coefficient, and ``waveguide_junction.svg`` and
``waveguide_junction_normalised.svg``, an inner junction in full. Each is also
written as ``<name>_lpv.svg`` with time-varying coefficients such as
:math:`k_j[n]`. The chain shows the junctions ``0``, ``1``, ``S-1`` and ``S``,
with the sections between them and a dashed gap for those left out. Every adder
sums its inputs: a subtraction is a negative gain. Run it after changing a
diagram, and commit the SVGs::

    pixi exec --spec schemdraw --spec matplotlib-base python docs/figures/waveguide.py
"""

from pathlib import Path

import schemdraw
import schemdraw.dsp as dsp
import schemdraw.elements as elm
from lattice import GAP, ROW, WIDTH_FIT, add_centred, adder, gain, render, tag, tap, wire

SECTION = 5.0  # length of a section
BOX_AT = 3.0  # from the start of a section along its path to the centre of its box
BOX_WIDTH = 2.0  # the width of a box of half a sample's delay
TRIANGLE_AT = 1.2  # likewise, to the centre of its gain triangle
SCATTER_WIDTH = 1.4  # the width of a junction's box in the chain
MARGIN = 2.0  # from a junction's inputs to its first tap
LEFT_TO_RIGHT = 4.2  # between the two vertical branches of a junction
CAPTION = -1.9  # the height of the captions of the junctions
SMALLEST = 0.5  # the least a figure shrinks, relative to one WIDTH_FIT wide

HALF_DELAY = r"$z^{-\frac{1}{2}}$"


def half_delay():
    return dsp.Box(w=BOX_WIDTH, h=0.8).label(HALF_DELAY)


def at_scale(d):
    """Draw ``d`` with its labels at the size of the chain's.

    ``render`` enlarges a drawing wider than ``WIDTH_FIT``; this also shrinks
    a narrower one, which schemdraw would otherwise stretch to the same figure
    and so shrink against its labels, but by no less than ``SMALLEST``, so that
    a small drawing still shows large.
    """
    fig = render(d)
    bbox = d.get_bbox()
    scale = (bbox.xmax - bbox.xmin) / WIDTH_FIT
    if scale < 1:
        fig.set_size_inches(fig.get_size_inches() * max(scale, SMALLEST))
    return fig


def caption(d, x, label):
    """Add a caption under the drawing, its top at the same height for every
    label, whatever its letters."""
    d.add(elm.Label().theta(0).at((x, CAPTION)).label(label, valign="top"))


def leaving(wave, j):
    """The label of the wave that leaves junction ``j``, its prime stacked
    over the index."""
    return rf"${wave}_{{{j}}}^{{\prime}}$"


def section(d, x0, index, n):
    """Draw the section that starts at ``x0``: both paths, each gain then delay.

    The right-going wave runs on the upper path and the left-going wave on the
    lower one. Returns the section's end.
    """
    end = x0 + SECTION
    label = f"$g_{{{index}}}{n}$"
    fwd = add_centred(d, half_delay(), x0 + BOX_AT, ROW)
    bwd = add_centred(d, half_delay(), end - BOX_AT, 0)
    along = TRIANGLE_AT / (BOX_AT - BOX_WIDTH / 2)
    # The gains are labelled between the paths, clear of the boxes.
    gain(d, (x0, ROW), fwd.W, label, along, (0, -0.9))
    wire(d, fwd.E, (end, ROW))
    gain(d, (end, 0), bwd.E, label, along, (0, 0.9))
    wire(d, bwd.W, (x0, 0))
    return end


def scatter(d, x0, j, n):
    """Draw junction ``j`` as a box across both paths, from ``x0``, with its
    reflection coefficient over it and a caption under it. Returns its right
    edge."""
    centre = x0 + SCATTER_WIDTH / 2
    add_centred(d, dsp.Box(w=SCATTER_WIDTH, h=ROW + 0.8), centre, ROW / 2)
    tag(d, centre, ROW + 0.9, f"$k_{{{j}}}{n}$")
    caption(d, centre, f"junction ${j}$")
    return x0 + SCATTER_WIDTH


def draw_chain(n=""):
    """The chain: the junctions 0, 1, S-1 and S, with the sections 1, 2, S-1
    and S between them and a dashed gap for those left out.

    ``n`` is appended to the coefficients: ``"[n]"`` for time-varying ones.
    """
    d = schemdraw.Drawing(show=False)
    x = section(d, scatter(d, 0, "0", n), "1", n)
    x = section(d, scatter(d, x, "1", n), "2", n)
    gap = x + GAP
    wire(d, (x, ROW), (gap, ROW), head=False, dashed=True)
    wire(d, (gap, 0), (x, 0), head=False, dashed=True)
    x = section(d, gap, "S-1", n)
    x = section(d, scatter(d, x, "S-1", n), "S", n)
    scatter(d, x, "S", n)
    return d


def draw_junction(n="", normalised=False):
    """An inner junction ``j``: the two straight branches, and the two that
    cross.

    ``n`` is appended to the coefficients, as in ``draw_chain``.
    ``normalised`` gives the straight branches the gain :math:`c_j` instead of
    :math:`1+k_j` and :math:`1-k_j`.
    """
    if normalised:
        up = down = f"$c_{{j}}{n}$"
    else:
        up, down = f"$1+k_{{j}}{n}$", f"$1-k_{{j}}{n}$"
    d = schemdraw.Drawing(show=False)
    left, right = MARGIN, MARGIN + LEFT_TO_RIGHT
    end = right + MARGIN
    ft, bt = tap(d, left, ROW), tap(d, right, 0)
    f, b = adder(d, right, ROW), adder(d, left, 0)
    wire(d, (0, ROW), ft.center, head=False)
    gain(d, ft.center, f.W, up, 0.5, (0, 0.6))
    wire(d, f.E, (end, ROW))
    wire(d, (end, 0), bt.center, head=False)
    gain(d, bt.center, b.E, down, 0.5, (0, -0.6))
    wire(d, b.W, (0, 0))
    # The labels of the vertical branches are aligned away from them.
    gain(d, ft.center, b.N, "", 0.5, (0, 0))
    gain(d, bt.center, f.S, "", 0.5, (0, 0))
    tag(d, left - 0.35, ROW / 2, f"$k_{{j}}{n}$", "right")
    tag(d, right + 0.35, ROW / 2, f"$-k_{{j}}{n}$", "left")
    tag(d, left / 2, ROW + 0.7, "$R_{j}$")
    tag(d, left / 2, -0.7, leaving("L", "j"))
    tag(d, (right + end) / 2, ROW + 0.7, leaving("R", "j"))
    tag(d, (right + end) / 2, -0.7, "$L_{j+1}$")
    return d


if __name__ == "__main__":
    here = Path(__file__).parent
    figures = {
        "waveguide": draw_chain,
        "waveguide_junction": lambda n: draw_junction(n),
        "waveguide_junction_normalised": lambda n: draw_junction(n, normalised=True),
    }
    for suffix, n in {"": "", "_lpv": "[n]"}.items():
        for name, draw in figures.items():
            at_scale(draw(n)).savefig(
                here / f"{name}{suffix}.svg",
                bbox_inches="tight",
                pad_inches=0.02,
                transparent=True,
                metadata={"Date": None},
            )
