"""Draw the digital waveguide filters of ``philtorch.lti`` and ``philtorch.lpv``.

Writes signal-flow diagrams next to this file, in the symbols of the
Kelly-Lochbaum waveguide of Smith's *Physical Audio Signal Processing*:
``waveguide.svg`` and ``waveguide_normalised.svg`` (with the normalised
junctions), each also as ``waveguide_lpv.svg`` and
``waveguide_normalised_lpv.svg`` with time-varying coefficients such as
:math:`k_j[n]`. The junctions ``0``, ``1``, ``S-1`` and ``S`` are drawn, with
the sections between them and a dashed gap for those left out. Every adder sums
its inputs: a subtraction is a negative gain. Run it after changing a diagram,
and commit the SVGs::

    pixi exec --spec schemdraw --spec matplotlib-base python docs/figures/waveguide.py
"""

from pathlib import Path

import schemdraw
import schemdraw.dsp as dsp
import schemdraw.elements as elm
from lattice import GAP, ROW, add_centred, adder, gain, render, tag, tap, wire

SECTION = 6.0  # length of a section
BOX_AT = 3.8  # from the start of a section along its path to the centre of its box
BOX_WIDTH = 2.0  # the width of a box of half a sample's delay
TRIANGLE_AT = 1.5  # likewise, to the centre of its gain triangle
MARGIN = 2.0  # from a junction's section to its first tap
LEFT_TO_RIGHT = 4.2  # between the two vertical branches of an inner junction
CAPTION = -1.9  # the height of the captions of the junctions

HALF_DELAY = r"$z^{-\frac{1}{2}}$"


def half_delay():
    return dsp.Box(w=BOX_WIDTH, h=0.8).label(HALF_DELAY)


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
    gain(d, (x0, ROW), fwd.W, label, along, (0, -0.75))
    wire(d, fwd.E, (end, ROW), head=False)
    gain(d, (end, 0), bwd.E, label, along, (0, 0.75))
    wire(d, bwd.W, (x0, 0), head=False)
    return end


def junction(d, x0, j, after, n, normalised):
    """Draw the inner junction ``j`` after the section that ends at ``x0``:
    the two straight branches, and the two that cross. ``after`` is the index
    of the next junction. Returns where the next section starts.
    """
    if normalised:
        up = down = f"$c_{{{j}}}{n}$"
    else:
        up, down = f"$1+k_{{{j}}}{n}$", f"$1-k_{{{j}}}{n}$"
    left, right = x0 + MARGIN, x0 + MARGIN + LEFT_TO_RIGHT
    ft, bt = tap(d, left, ROW), tap(d, right, 0)
    f, b = adder(d, right, ROW), adder(d, left, 0)
    wire(d, (x0, ROW), ft.center, head=False)
    gain(d, ft.center, f.W, up, 0.5, (0, 0.6))
    wire(d, (right + MARGIN / 2, ROW), f.E, head=False)
    wire(d, b.W, (x0, 0), head=False)
    gain(d, bt.center, b.E, down, 0.5, (0, -0.6))
    wire(d, (right + MARGIN / 2, 0), bt.center, head=False)
    # The labels of the vertical branches are aligned away from them, so that
    # a long index such as S-1 keeps clear of the wires.
    gain(d, ft.center, b.N, "", 0.5, (0, 0))
    gain(d, bt.center, f.S, "", 0.5, (0, 0))
    tag(d, left - 0.35, ROW / 2, f"$k_{{{j}}}{n}$", "right")
    tag(d, right + 0.35, ROW / 2, f"$-k_{{{j}}}{n}$", "left")
    tag(d, (x0 + left) / 2, ROW + 0.7, f"$R_{{{j}}}$")
    tag(d, (x0 + left) / 2, -0.7, leaving("L", j))
    tag(d, right + 1.2, ROW + 0.7, leaving("R", j))
    tag(d, right + 1.0, -0.7, f"$L_{{{after}}}$")
    caption(d, (left + right) / 2, f"junction ${j}$")
    return right + MARGIN / 2


def draw_waveguide(n="", normalised=False):
    """The waveguide: the junctions 0, 1, S-1 and S, with the sections 1, 2,
    S-1 and S between them and a dashed gap for those left out.

    ``n`` is appended to the coefficients: ``"[n]"`` for time-varying ones.
    ``normalised`` draws the inner junctions with the gain :math:`c_j` in
    their two straight branches, instead of :math:`1+k_j` and :math:`1-k_j`.
    """
    d = schemdraw.Drawing(show=False)

    # Junction 0: the left-going wave turns into the right-going one.
    start = 1.0
    tap(d, start, 0)
    gain(d, (start, 0), (start, ROW), "", 0.5, (0, 0), head=False)
    tag(d, start - 0.35, ROW / 2, f"$-k_{{0}}{n}$", "right")
    tag(d, start + 0.7, ROW + 0.7, leaving("R", 0))
    tag(d, start + 0.7, -0.7, "$L_{1}$")
    caption(d, start, "junction $0$")

    x = section(d, start, "1", n)
    x = section(d, junction(d, x, "1", "2", n, normalised), "2", n)
    gap = x + GAP
    wire(d, (x, ROW), (gap, ROW), head=False, dashed=True)
    wire(d, (gap, 0), (x, 0), head=False, dashed=True)
    x = section(d, gap, "S-1", n)
    x = section(d, junction(d, x, "S-1", "S", n, normalised), "S", n)

    # Junction S: the right-going wave turns into the left-going one.
    tap(d, x, ROW)
    gain(d, (x, ROW), (x, 0), "", 0.5, (0, 0), head=False)
    tag(d, x + 0.35, ROW / 2, f"$k_{{S}}{n}$", "left")
    tag(d, x - 0.7, ROW + 0.7, "$R_{S}$")
    tag(d, x - 0.7, -0.7, leaving("L", "S"))
    caption(d, x, "junction $S$")
    return d


if __name__ == "__main__":
    here = Path(__file__).parent
    for suffix, n in {"": "", "_lpv": "[n]"}.items():
        for name, normalised in {"": False, "_normalised": True}.items():
            render(draw_waveguide(n, normalised)).savefig(
                here / f"waveguide{name}{suffix}.svg",
                bbox_inches="tight",
                pad_inches=0.02,
                transparent=True,
                metadata={"Date": None},
            )
