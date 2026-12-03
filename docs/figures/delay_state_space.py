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

BLOCK_PITCH = 2.5  # center-to-center distance of adjacent blocks
ROW = 1.4  # distance between the feedback, delay and direct paths
WIDTH = 1.1  # the width of a box
WIRE = 0.7  # space from an operation to a neighbouring block

GAMMA = r"$\Gamma(z)$"  # the label of the filters
# The blocks on the feedback path, from the tap back to the input sum.
LOOPS = {"delay": ["$A$"], "matrix": ["$A$", GAMMA], "feedback": [GAMMA, "$A$"]}


def box(label):
    return dsp.Box(w=WIDTH, h=0.8).label(label)


def add_centered(d, element, x, y):
    """Add an element with its center at ``(x, y)``."""
    return d.add(element.anchor("center").at((x, y)))


def line(d, start, stop, label=None, location="top"):
    element = dsp.Line().at(start).to(stop)
    if label is not None:
        element.label(label, location)
    return d.add(element)


def arrow(d, start, stop, label=None, location="top"):
    element = dsp.Arrow().at(start).to(stop)
    if label is not None:
        element.label(label, location)
    return d.add(element)


def draw(position):
    d = schemdraw.Drawing(show=False)

    def block_x(index):
        return index * BLOCK_PITCH

    B = add_centered(d, box("$B$"), block_x(0), 0)
    add = add_centered(d, dsp.Sum().scale(0.4), BLOCK_PITCH / 2, 0)
    delay = add_centered(d, box(r"$z^{-\mathbf{m}}$"), block_x(1), 0)
    C = add_centered(d, box("$C$"), block_x(3), 0)

    split = add_centered(d, dsp.Dot(), B.W.x - WIRE, 0)
    line(d, (split.center.x - WIRE, 0), split.center, r"$\mathbf{x}$", "left")

    arrow(d, split.center, B.W)
    arrow(d, B.E, add.W)
    arrow(d, add.E, delay.W)
    tap = add_centered(d, dsp.Dot(), C.W.x - WIRE, 0)
    if position == "delay":
        gamma = add_centered(d, box(GAMMA), block_x(2), 0)
        arrow(d, delay.E, gamma.W, r"$\mathbf{s}$")
        line(d, gamma.E, tap.center, r"$\hat{\mathbf{s}}$")
    else:
        line(d, delay.E, tap.center, r"$\mathbf{s}$")
    arrow(d, tap.center, C.W)
    out = add_centered(d, dsp.Sum().scale(0.4), C.E.x + WIRE, 0)
    arrow(d, C.E, out.W)
    arrow(d, out.E, (out.E.x + WIRE, 0), r"$\mathbf{y}$", "right")

    line(d, tap.center, (tap.center.x, ROW))
    loops = [
        add_centered(d, box(label), block_x(2 - i), ROW) for i, label in enumerate(LOOPS[position])
    ]
    bend_x = loops[0].E.x + 0.5
    line(d, (tap.center.x, ROW), (bend_x, ROW))
    for i, loop in enumerate(loops):
        start = (bend_x, ROW) if i == 0 else loops[i - 1].W
        label = r"$\hat{\mathbf{s}}$" if position == "feedback" and i == 1 else None
        arrow(d, start, loop.E, label, "bottom")
    line(d, loops[-1].W, (add.center.x, ROW))
    arrow(d, (add.center.x, ROW), add.N)

    D = add_centered(d, box("$D$"), delay.center.x, -ROW)
    line(d, split.center, (split.center.x, -ROW))
    arrow(d, (split.center.x, -ROW), D.W)
    line(d, D.E, (out.center.x, -ROW))
    arrow(d, (out.center.x, -ROW), out.S)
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
