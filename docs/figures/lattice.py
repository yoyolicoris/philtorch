"""Draw the lattice filters of ``philtorch.lti``.

Writes signal-flow diagrams next to this file, in the symbols of the
lattice-ladder figures of Morf and Lee: ``lattice_ladder.svg`` (``latcfilt``),
``lattice_normalised.svg`` (the normalised lattice-ladder) and
``lattice_fir.svg`` (``latcfir``), each also as ``lattice_<name>_lpv.svg`` with
time-varying coefficients such as :math:`k_m[n]`. Stages ``M``, ``2`` and ``1``
are drawn, with a dashed gap for those left out. Every adder sums its inputs: a
subtraction is a negative gain. Run it after changing a diagram, and commit the
SVGs::

    pixi exec --spec schemdraw --spec matplotlib-base python docs/figures/lattice.py
"""

import math
from pathlib import Path

import matplotlib
import schemdraw
import schemdraw.dsp as dsp
import schemdraw.elements as elm
from schemdraw.segments import SegmentPoly

schemdraw.use("matplotlib")
schemdraw.config(fontsize=11, lw=1.25, font="serif")
# Serif maths, and SVGs that only change when the drawing does.
matplotlib.rcParams.update({"mathtext.fontset": "cm", "svg.hashsalt": "philtorch"})

PITCH = 6.8  # distance between the starts of adjacent stages
GAP = 2.4  # extra distance across the dashed gap
ROW = 3.0  # distance between the forward and the backward path
LADDER = 2.6  # distance from the backward path to the ladder
WIDTH = 1.1  # the width of a box
WIRE = 0.7  # length of an input or output wire
TRIANGLE = 0.16  # half the size of a gain triangle
WIDTH_FIT = 28.5  # the widest drawing that the default figure fits at full size
LPV_SHIFT = 0.45  # how far a label moves from its triangle for the extra "[n]"

DELAY = r"$z^{-1}$"
# The stages that are drawn, each with the index of its backward input.
STAGES = [("M", "M-1"), ("2", "1"), ("1", "0")]


def fwd(m):
    return f"$e_{{{m}}}[n]$"


def bwd(m, delay=False):
    return rf"$\tilde{{e}}_{{{m}}}[n{'-1' if delay else ''}]$"


def box(label, width=WIDTH):
    return dsp.Box(w=width, h=0.8).label(label)


def add_centred(d, element, x, y):
    """Add an upright element with its centre at ``(x, y)``."""
    return d.add(element.theta(0).anchor("center").at((x, y)))


def adder(d, x, y):
    return add_centred(d, dsp.Sum().scale(0.4), x, y)


def tap(d, x, y):
    return add_centred(d, dsp.Dot(), x, y)


def wire(d, start, stop, label=None, location="top", head=True, dashed=False):
    """Add an arrow, or a line without ``head``, from ``start`` to ``stop``."""
    element = (dsp.Arrow if head else dsp.Line)().at(start).to(stop)
    if label is not None:
        element.label(label, location)
    return d.add(element.linestyle("--") if dashed else element)


def tag(d, x, y, label, halign="center"):
    """Add a label with its anchor at ``(x, y)``."""
    return d.add(elm.Label().at((x, y)).label(label, halign=halign))


def gain(d, start, stop, label, along, aside, head=True):
    """Add a wire with a gain triangle a fraction ``along`` of it, labelled
    at ``aside``, a shift from the triangle's centre."""
    length = math.hypot(stop[0] - start[0], stop[1] - start[1])
    ux, uy = (stop[0] - start[0]) / length, (stop[1] - start[1]) / length
    cx = start[0] + along * (stop[0] - start[0])
    cy = start[1] + along * (stop[1] - start[1])
    h = TRIANGLE
    triangle = elm.Element()
    triangle.segments.append(
        SegmentPoly(
            [
                (cx - h * ux - h * uy, cy - h * uy + h * ux),
                (cx - h * ux + h * uy, cy - h * uy - h * ux),
                (cx + h * ux, cy + h * uy),
            ]
        )
    )
    d.add(triangle.at((0, 0)).theta(0))
    wire(d, start, (cx - h * ux, cy - h * uy), head=False)
    wire(d, (cx + h * ux, cy + h * uy), stop, head=head)
    tag(d, cx + aside[0], cy + aside[1], label)


def close_path(d, top, end):
    """Turn the forward path down at ``end`` into the backward path."""
    wire(d, top, (end, ROW), head=False)
    wire(d, (end, ROW), (end, 0), head=False)
    tag(d, end + 0.3, ROW / 2, bwd(0) + "$=$" + fwd(0), "left")
    tap(d, end, 0)


def ladder_row(d, nodes, n, wide):
    """Weight the backward signals at ``nodes`` and sum them into ``y[n]``."""
    sums = [adder(d, x, -LADDER) for x in nodes[1:]]
    gain(d, (nodes[0], 0), (nodes[0], -LADDER), f"$v_{{M}}{n}$", 0.5, (0.8 + wide, -0.15), False)
    wire(d, (nodes[0], -LADDER), sums[0].W, dashed=True)
    for i, (s, v) in enumerate(zip(sums, ["2", "1", "0"])):
        gain(d, (s.center.x, 0), s.N, f"$v_{{{v}}}{n}$", 0.5, (0.8 + wide, -0.15))
        if i:
            wire(d, sums[i - 1].E, s.W)
    wire(d, sums[-1].E, (sums[-1].E.x + WIRE, -LADDER), "$y[n]$", "right")


def draw_ladder(n=""):
    """The lattice-ladder: the stages M, 2, 1 from the left, then the ladder.

    ``n`` is appended to the coefficients: ``"[n]"`` for time-varying ones.
    """
    wide = LPV_SHIFT if n else 0
    d = schemdraw.Drawing(show=False)
    adders, taps, delay = 2.0, 4.4, 5.8  # from the start of a stage
    starts = [1.2, 1.2 + PITCH + GAP, 1.2 + 2 * PITCH + GAP]
    end = starts[-1] + PITCH  # where the forward path turns down
    # Where each stage's backward input comes from.
    inputs = [(starts[1], 0), (starts[2], 0), (end, 0)]

    top = (0, ROW)  # where the forward path continues from
    for i, ((m, below), x0) in enumerate(zip(STAGES, starts)):
        f, b = adder(d, x0 + adders, ROW), adder(d, x0 + adders, 0)
        ft, bt = tap(d, x0 + taps, ROW), tap(d, x0 + taps, 0)
        z = add_centred(d, box(DELAY), x0 + delay, 0)
        node = tap(d, x0, 0)  # the backward signal of stage m leaves here

        wire(d, top, f.W, "$x[n]=e_M[n]$" if i == 0 else None, "left", dashed=i == 1)
        wire(d, f.E, ft.center, head=False)
        tag(d, ft.center.x + 0.3, ROW + 0.45, fwd(below), "left")
        top = ft.center
        wire(d, inputs[i], z.E, dashed=i == 0)
        wire(d, z.W, bt.center, head=False)
        tag(d, (z.W.x + bt.center.x) / 2, -1.05, bwd(below, True))
        wire(d, bt.center, b.E)
        wire(d, b.W, node.center, head=False)
        tag(d, x0 + 1.05, -0.4, bwd(m))
        gain(d, bt.center, f.S, f"$-k_{{{m}}}{n}$", 0.3, (1.4 + wide, wide / 2))
        gain(d, ft.center, b.N, rf"$\bar{{k}}_{{{m}}}{n}$", 0.3, (1.1 + wide, 0))
    close_path(d, top, end)
    ladder_row(d, [*starts, end], n, wide)
    return d


def draw_normalised(n=""):
    """The normalised lattice-ladder, with the same layout as ``draw_ladder``.

    ``n`` is appended to the coefficients, as in ``draw_ladder``.
    """
    wide = LPV_SHIFT if n else 0
    d = schemdraw.Drawing(show=False)
    left, right, delay = 2.8, 6.6, 8.1  # from the start of a stage
    pitch = 9.6
    starts = [1.2, 1.2 + pitch + GAP, 1.2 + 2 * pitch + GAP]
    end = starts[-1] + pitch  # where the forward path turns down
    # Where each stage's backward input comes from.
    inputs = [(starts[1], 0), (starts[2], 0), (end, 0)]

    top = (0, ROW)  # where the forward path continues from
    for i, ((m, below), x0) in enumerate(zip(STAGES, starts)):
        ft, bt = tap(d, x0 + left, ROW), tap(d, x0 + right, 0)
        f, b = adder(d, x0 + right, ROW), adder(d, x0 + left, 0)
        z = add_centred(d, box(DELAY, 1.4), x0 + delay, 0)
        node = tap(d, x0, 0)  # the backward signal of stage m leaves here

        label = "$x[n]=e_M[n]$" if i == 0 else None
        wire(d, top, ft.center, label, "left", head=False, dashed=i == 1)
        gain(d, ft.center, f.W, f"$c_{{{m}}}{n}$", 0.5, (0, 0.45))
        tag(d, f.E.x + 0.3, ROW + 0.45, fwd(below), "left")
        top = f.E
        wire(d, inputs[i], z.E, dashed=i == 0)
        wire(d, z.W, bt.center, head=False)
        tag(d, (z.W.x + bt.center.x) / 2, -1.05, bwd(below, True))
        gain(d, bt.center, b.E, f"$c_{{{m}}}{n}$", 0.5, (-0.5 - wide, -0.45))
        wire(d, b.W, node.center, head=False)
        tag(d, x0 + 1.4, -0.4, bwd(m))
        gain(d, ft.center, b.N, rf"$\bar{{k}}_{{{m}}}{n}$", 0.5, (-0.95 - wide, 0))
        gain(d, bt.center, f.S, f"$-k_{{{m}}}{n}$", 0.5, (1.05 + wide, 0))
    close_path(d, top, end)
    ladder_row(d, [*starts, end], n, wide)
    return d


def draw_fir(n=""):
    """The FIR lattice: the stages 1, 2, M from the left.

    ``n`` is appended to the coefficients, as in ``draw_ladder``.
    """
    wide = LPV_SHIFT if n else 0
    d = schemdraw.Drawing(show=False)
    delay, taps, adders = 1.2, 2.6, 4.6  # from the start of a stage
    starts = [1.0, 1.0 + PITCH, 1.0 + 2 * PITCH + GAP]

    wire(d, (-WIRE, ROW / 2), (0, ROW / 2), "$x[n]$", "left", head=False)
    wire(d, (0, 0), (0, ROW), head=False)
    tap(d, 0, ROW / 2)
    top, below = (0, ROW), (0, 0)  # where the two paths continue from
    for i, (x0, (m, previous)) in enumerate(zip(starts, STAGES[::-1])):
        last = m == "M"
        f = adder(d, x0 + adders, ROW)
        z, bt = add_centred(d, box(DELAY), x0 + delay, 0), tap(d, x0 + taps, 0)

        wire(d, below, z.W, bwd(previous), "bottom", dashed=last)
        wire(d, z.E, bt.center, head=False)
        tag(d, (z.E.x + bt.center.x) / 2, -0.95, bwd(previous, True))
        gain(d, bt.center, f.S, f"$k_{{{m}}}{n}$", 0.3, (-1.0 - wide, 0))
        if last:  # the backward signal of the last stage is not needed
            wire(d, top, f.W, fwd(previous), dashed=True)
        else:
            ft = tap(d, x0 + taps, ROW)
            wire(d, top, ft.center, fwd(previous), head=False)
            wire(d, ft.center, f.W)
            b = adder(d, x0 + adders, 0)
            wire(d, bt.center, b.W)
            gain(d, ft.center, b.N, rf"$\bar{{k}}_{{{m}}}{n}$", 0.3, (-1.0 - wide, 0))
            below = b.E
        top = f.E
    wire(d, top, (top.x + WIRE * 3, ROW), "$y[n]=e_M[n]$", "right")
    return d


def render(d):
    """Draw ``d``, enlarging the figure if it is wider than ``WIDTH_FIT``.

    Schemdraw fits the drawing to a fixed figure, so a wider drawing would
    shrink against its labels.
    """
    fig = d.draw(show=False).fig
    bbox = d.get_bbox()
    scale = (bbox.xmax - bbox.xmin) / WIDTH_FIT
    if scale > 1:
        fig.set_size_inches(fig.get_size_inches() * scale)
    return fig


if __name__ == "__main__":
    here = Path(__file__).parent
    figures = {"ladder": draw_ladder, "normalised": draw_normalised, "fir": draw_fir}
    for suffix, n in {"": "", "_lpv": "[n]"}.items():
        for name, draw in figures.items():
            render(draw(n)).savefig(
                here / f"lattice_{name}{suffix}.svg",
                bbox_inches="tight",
                pad_inches=0.02,
                transparent=True,
                metadata={"Date": None},
            )
