"""Draw the digital waveguide filters of ``philtorch.lti`` and ``philtorch.lpv``.

Writes signal-flow diagrams next to this file, in the symbols of the
Kelly-Lochbaum waveguide of Smith's *Physical Audio Signal Processing*:
``waveguide.svg``, the chain, with each junction a box of its reflection
coefficient, and ``waveguide_junction.svg`` and
``waveguide_junction_normalised.svg``, an inner junction in full. Each is also
written as ``<name>_lpv.svg`` with time-varying coefficients such as
:math:`k_j[n]`. The chain shows the junctions ``0``, ``1``, ``S-1`` and ``S``,
with the sections between them and a dashed gap for those left out. The waves
:math:`f_j^+[n]` and :math:`f_j^-[n]` are marked where they enter the delays of
section ``j``. Every adder sums its inputs: a subtraction is a negative gain.
Run it after changing a diagram, and commit the SVGs::

    pixi exec --spec schemdraw --spec matplotlib-base python docs/figures/waveguide.py
"""

from pathlib import Path

import schemdraw
import schemdraw.dsp as dsp
import schemdraw.elements as elm
from lattice import (
    DELAY,
    GAP,
    ROW,
    WIDTH_FIT,
    add_centred,
    adder,
    box,
    gain,
    render,
    tag,
    tap,
    wire,
)

SECTION = 5.8  # length of a section
TRIANGLE_AT = 1.5  # from the start of a section along its path to its gain triangle
DOT_AT = 2.7  # likewise, to the dot of its wave
BOX_AT = 4.3  # likewise, to the centre of its box
SCATTER_WIDTH = 1.4  # the width of a junction's box in the chain
MARGIN = 2.6  # from a junction's inputs to its first tap
LEFT_TO_RIGHT = 4.2  # between the two vertical branches of a junction
CAPTION = -1.9  # the height of the captions of the junctions
SMALLEST = 0.5  # the least a figure shrinks, relative to one WIDTH_FIT wide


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


def section(d, x0, j, n):
    """Draw section ``j``, which starts at ``x0``: on both paths the gain, the
    dot of the wave that enters the delay, then the delay.

    The right-going wave runs on the upper path and the left-going wave on the
    lower one. Returns the section's end.
    """
    end = x0 + SECTION
    label = f"$g_{{{j}}}{n}$"
    fwd = add_centred(d, box(DELAY), x0 + BOX_AT, ROW)
    bwd = add_centred(d, box(DELAY), end - BOX_AT, 0)
    ft, bt = tap(d, x0 + DOT_AT, ROW), tap(d, end - DOT_AT, 0)
    along = TRIANGLE_AT / DOT_AT
    # The gains are labelled between the paths, clear of the boxes.
    gain(d, (x0, ROW), ft.center, label, along, (0, -0.9), head=False)
    wire(d, ft.center, fwd.W)
    wire(d, fwd.E, (end, ROW))
    gain(d, (end, 0), bt.center, label, along, (0, 0.9), head=False)
    wire(d, bt.center, bwd.E)
    wire(d, bwd.W, (x0, 0))
    tag(d, ft.center.x, ROW + 1.05, f"$f_{{{j}}}^+[n]$")
    tag(d, bt.center.x, -0.85, f"$f_{{{j}}}^-[n]$")
    return end


def scatter(d, x0, j, n):
    """Draw junction ``j`` as a box across both paths, from ``x0``, with its
    reflection coefficient over it and a caption under it. Returns its right
    edge."""
    centre = x0 + SCATTER_WIDTH / 2
    add_centred(d, dsp.Box(w=SCATTER_WIDTH, h=ROW + 0.8), centre, ROW / 2)
    tag(d, centre, ROW + 0.9, f"$k_{{{j}}}{n}$")
    # The caption's top sits at the same height for every label, whatever its letters.
    d.add(elm.Label().theta(0).at((centre, CAPTION)).label(f"junction ${j}$", valign="top"))
    return x0 + SCATTER_WIDTH


def draw_chain(n=""):
    """The chain: the junctions 0, 1, S-1 and S, with the sections 0, 1, S-2
    and S-1 between them and a dashed gap for those left out.

    ``n`` is appended to the coefficients: ``"[n]"`` for time-varying ones.
    """
    d = schemdraw.Drawing(show=False)
    x = section(d, scatter(d, 0, "0", n), "0", n)
    x = section(d, scatter(d, x, "1", n), "1", n)
    gap = x + GAP
    wire(d, (x, ROW), (gap, ROW), head=False, dashed=True)
    wire(d, (gap, 0), (x, 0), head=False, dashed=True)
    x = section(d, gap, "S-2", n)
    x = section(d, scatter(d, x, "S-1", n), "S-1", n)
    scatter(d, x, "S", n)
    return d


def draw_junction(n="", normalised=False):
    """An inner junction ``j``: the two straight branches, and the two that
    cross, each adder followed by its gain.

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
    gain(d, f.E, (end, ROW), f"$g_{{j}}{n}$", 0.3, (0, -0.6))
    wire(d, (end, 0), bt.center, head=False)
    gain(d, bt.center, b.E, down, 0.5, (0, -0.6))
    gain(d, b.W, (0, 0), f"$g_{{j-1}}{n}$", 0.3, (0, 0.6))
    # The labels of the vertical branches are aligned away from them.
    gain(d, ft.center, b.N, "", 0.5, (0, 0))
    gain(d, bt.center, f.S, "", 0.5, (0, 0))
    tag(d, left - 0.35, ROW / 2, f"$k_{{j}}{n}$", "right")
    tag(d, right + 0.35, ROW / 2, f"$-k_{{j}}{n}$", "left")
    tag(d, left / 2, ROW + 0.7, "$f_{j-1}^+[n-1]$")
    tag(d, left / 2, -0.7, "$f_{j-1}^-[n]$")
    tag(d, (right + end) / 2, ROW + 0.7, "$f_{j}^+[n]$")
    tag(d, (right + end) / 2, -0.7, "$f_{j}^-[n-1]$")
    return d


if __name__ == "__main__":
    here = Path(__file__).parent
    figures = {
        "waveguide": draw_chain,
        "waveguide_junction": draw_junction,
        "waveguide_junction_normalised": lambda n: draw_junction(n, normalised=True),
    }
    for suffix, n in {"": "", "_lpv": "[n]"}.items():
        for name, draw in figures.items():
            at_scale(draw(n)).savefig(
                here / f"{name}{suffix}.svg",
                bbox_inches="tight",
                pad_inches=0.05,
                transparent=True,
                metadata={"Date": None},
            )
