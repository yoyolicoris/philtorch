"""Draw the absorption placements of ``philtorch.lti.delay_state_space``.

Writes one signal-flow diagram per ``absorption_position`` next to this file:
``delay_state_space_<position>.svg``. Run it after changing a diagram, and
commit the SVGs::

    pixi exec --spec schemdraw --spec matplotlib-base python docs/figures/delay_state_space.py
"""

from pathlib import Path

import matplotlib
import schemdraw
import schemdraw.dsp as dsp

schemdraw.use("matplotlib")
schemdraw.config(fontsize=14, lw=1.25, font="serif")
# Serif maths, and SVGs that only change when the drawing does.
matplotlib.rcParams.update({"mathtext.fontset": "cm", "svg.hashsalt": "philtorch"})

BLOCK_PITCH = 2.5  # centre-to-centre distance of adjacent blocks
ROW = 1.4  # distance between the feedback, delay and direct paths
WIDTH = 1.1  # the width of a box
WIRE = 0.7  # space from an operation to a neighbouring block

GAMMA = r"$\Gamma(z)$"  # the label of the filters
# The blocks on the feedback path, from the tap back to the input sum.
LOOPS = {"delay": ["$A$"], "matrix": ["$A$", GAMMA], "feedback": [GAMMA, "$A$"]}


def box(label):
    return dsp.Box(w=WIDTH, h=0.8).label(label)


def add_centred(d, element, x, y):
    """Add an element with its centre at ``(x, y)``."""
    return d.add(element.anchor("center").at((x, y)))


def wire(d, start, stop, label=None, location="top", head=True):
    """Add an arrow, or a line without ``head``, from ``start`` to ``stop``."""
    element = (dsp.Arrow if head else dsp.Line)().at(start).to(stop)
    if label is not None:
        element.label(label, location)
    return d.add(element)


def draw(position):
    d = schemdraw.Drawing(show=False)

    B = add_centred(d, box("$B$"), 0, 0)
    add = add_centred(d, dsp.Sum().scale(0.4), BLOCK_PITCH / 2, 0)
    delay = add_centred(d, box(r"$z^{-\mathbf{m}}$"), BLOCK_PITCH, 0)
    C = add_centred(d, box("$C$"), 3 * BLOCK_PITCH, 0)

    split = add_centred(d, dsp.Dot(), B.W.x - WIRE, 0)
    wire(d, (split.center.x - WIRE, 0), split.center, r"$\mathbf{x}$", "left", head=False)

    wire(d, split.center, B.W)
    wire(d, B.E, add.W)
    wire(d, add.E, delay.W)
    tap = add_centred(d, dsp.Dot(), C.W.x - WIRE, 0)
    if position == "delay":
        gamma = add_centred(d, box(GAMMA), 2 * BLOCK_PITCH, 0)
        wire(d, delay.E, gamma.W, r"$\mathbf{s}$")
        wire(d, gamma.E, tap.center, r"$\hat{\mathbf{s}}$", head=False)
    else:
        wire(d, delay.E, tap.center, r"$\mathbf{s}$", head=False)
    wire(d, tap.center, C.W)
    out = add_centred(d, dsp.Sum().scale(0.4), C.E.x + WIRE, 0)
    wire(d, C.E, out.W)
    wire(d, out.E, (out.E.x + WIRE, 0), r"$\mathbf{y}$", "right")

    wire(d, tap.center, (tap.center.x, ROW), head=False)
    loops = [
        add_centred(d, box(label), (2 - i) * BLOCK_PITCH, ROW)
        for i, label in enumerate(LOOPS[position])
    ]
    for i, loop in enumerate(loops):
        start = (tap.center.x, ROW) if i == 0 else loops[i - 1].W
        label = r"$\hat{\mathbf{s}}$" if position == "feedback" and i == 1 else None
        wire(d, start, loop.E, label, "bottom")
    wire(d, loops[-1].W, (add.center.x, ROW), head=False)
    wire(d, (add.center.x, ROW), add.N)

    D = add_centred(d, box("$D$"), delay.center.x, -ROW)
    wire(d, split.center, (split.center.x, -ROW), head=False)
    wire(d, (split.center.x, -ROW), D.W)
    wire(d, D.E, (out.center.x, -ROW), head=False)
    wire(d, (out.center.x, -ROW), out.S)
    return d


if __name__ == "__main__":
    here = Path(__file__).parent
    for position in LOOPS:
        draw(position).draw(show=False).fig.savefig(
            here / f"delay_state_space_{position}.svg",
            bbox_inches="tight",
            pad_inches=0.02,
            transparent=True,
            metadata={"Date": None},
        )
