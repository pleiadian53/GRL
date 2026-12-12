"""Draw the two figures of the research pages.

`three-versions.svg` shows how the idea of an action has grown, from a parameter vector
(2022), to an operator the agent builds, to a theory shaped by experiment.
`theory-and-practice.svg` shows how GRL and its sibling project ssl-lab feed each other:
questions go out, answers come back.

Usage: python scripts/figures/research_overview.py
"""
from math import cos, pi, sin
from pathlib import Path

import numpy as np

import cell_perturbation_operator as cp
from action_operator_concept import STYLE, expm

OUT = Path(__file__).resolve().parents[2] / "docs/research/images"
o = cp.o                          # the drawing list the shared helpers append to
A = expm(np.array([[0.05, 0.40], [-0.36, 0.02]]))
EXTRA = cp.EXTRA + """
  .inner { fill: #ffffff; stroke: #d9d9d9; } @media (prefers-color-scheme: dark) { .inner { fill: #191919; stroke: #3d3d3d; } }
"""


def card(x, y, w, h, cls="card"):
    o.append(f'<rect class="{cls}" x="{x}" y="{y}" width="{w}" height="{h}" rx="10"/>')


def line(p, q, cls, width=1.5, dash=""):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    o.append(f'<line class="{cls}" x1="{p[0]:.1f}" y1="{p[1]:.1f}" x2="{q[0]:.1f}" y2="{q[1]:.1f}" '
             f'stroke-width="{width}" stroke-linecap="round"{d}/>')


def arrow(p, q, width=3.0, head=11.0, cls="act"):
    p, q = np.array(p, float), np.array(q, float)
    u = (q - p) / np.hypot(*(q - p))
    b, n = q - head * u, np.array([-u[1], u[0]]) * head * 0.45
    line(p, b, cls, width)
    o.append(f'<path class="{cls}f" d="M{q[0]:.1f},{q[1]:.1f} L{b[0] + n[0]:.1f},{b[1] + n[1]:.1f} L{b[0] - n[0]:.1f},{b[1] - n[1]:.1f} Z"/>')


def dot(x, y, cls, r=6):
    o.append(f'<circle class="{cls}" cx="{x:.1f}" cy="{y:.1f}" r="{r}" stroke-width="2"/>')


def dials(cx, cy, r=58):
    for k in range(12):
        t = k * pi / 6
        line((cx + 10 * cos(t), cy + 10 * sin(t)), (cx + r * cos(t), cy + r * sin(t)), "ghost", 1.3, "2 5")
    end = (cx + r * cos(pi / 6), cy - r * sin(pi / 6))
    arrow((cx, cy), end)
    dot(cx, cy, "before"), dot(end[0] + 6, end[1] - 3, "after")


def warp(cx, cy, unit=78):
    g, shift = np.linspace(-0.5, 0.5, 5), np.array([0.46, 0.22])

    def px(p, m=None):
        q = np.asarray(p, float)
        q = q if m is None else m @ q + shift
        return cx + (q[0] - 0.23) * unit, cy - (q[1] - 0.11) * unit
    for m, cls, w in ((None, "old", 1.3), (A, "new", 1.8)):
        for v in g:
            line(px((v, g[0]), m), px((v, g[-1]), m), cls, w), line(px((g[0], v), m), px((g[-1], v), m), cls, w)
    for p in ((-0.5, 0.5), (0.5, 0.5), (-0.5, -0.5), (0.5, -0.5)):
        arrow(px(p), px(p, A), 2.4, 9)


def compare(cx, cy):
    """Predicted changes next to measured ones: the picture of a theory being checked."""
    for i, (a, b) in enumerate(((52, 46), (-34, -40), (70, 76), (22, 31), (-48, -42))):
        x = cx - 72 + i * 31
        for dx, h, cls in ((0, a, "barold"), (12, b, "after")):
            o.append(f'<rect class="{cls}" x="{x + dx}" y="{cy - max(h, 0) * .72:.1f}" width="10" height="{abs(h) * .72:.1f}" rx="1.5"/>')
    line((cx - 80, cy), (cx + 84, cy), "base", 1.5)


def save(name, w, h, title, desc):
    (OUT / name).write_text("\n".join([
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" role="img" aria-labelledby="t d">',
        f'<title id="t">{title}</title>', f'<desc id="d">{desc}</desc>', f"<style>{STYLE}{EXTRA}</style>",
        f'<rect class="bg" width="{w}" height="{h}" rx="12"/>', *o, "</svg>\n"]))
    o.clear()
    print(OUT / name)


def three_versions():
    cols = [("Version 1 · the 2022 paper", "An action has parameters", dials,
             ("Brought in", "action operators, experience", "particles, reinforcement fields"),
             ("Left open", "one general way to build", "an operator")),
            ("Version 2 · Parts 1 to 3", "An action is built", warp,
             ("Brought in", "generators, an algebra,", "learned kernels"),
             ("Left open", "how it fares against", "real measurements")),
            ("Version 3 · Part 4 onward", "Experiments shape it", compare,
             ("Brought in", "operators trained on real cells,", "checks on what to believe"),
             ("Open now", "actions that follow", "one another"))]
    for i, (kicker, title, draw, new, left) in enumerate(cols):
        x, c = 24 + i * 312, 24 + i * 312 + 144
        card(x, 24, 288, 392)
        cp.text(c, 54, kicker, "ink2", 14.5), cp.text(c, 82, title, "ink", 19, 650)
        draw(c, 172)
        for y, (head, a, b) in ((272, new), (352, left)):
            cp.text(c, y, head, "acttext", 15, 650)
            cp.text(c, y + 22, a, "ink", 15), cp.text(c, y + 42, b, "ink", 15)
    for x in (312, 624):
        arrow((x - 22, 172), (x + 22, 172), 3.4, 13)
    cp.text(480 + 312, 246, "gray: predicted · blue: measured · illustrative", "ink2", 12.5)
    save("three-versions.svg", 960, 440, "Three versions of one idea",
         "Version 1, the 2022 paper: an action has parameters, drawn as a dial with a distance and an angle. Version 2, "
         "Parts 1 to 3: an action is built, drawn as a grid being transformed. Version 3, Part 4 onward: experiments shape "
         "the theory, drawn as predicted bars beside measured bars.")


def theory_and_practice():
    card(24, 24, 270, 336)
    cp.text(159, 58, "GRL", "ink", 22, 650), cp.text(159, 82, "the idea and the theory", "ink2", 15)
    warp(159, 182, 92)
    for k, s in enumerate(("What is an action operator?", "How do operators combine?")):
        cp.text(159, 300 + 24 * k, s, "ink", 15)
    card(446, 24, 490, 336)
    cp.text(691, 58, "ssl-lab", "ink", 22, 650), cp.text(691, 82, "learning to use it, one real problem at a time", "ink2", 15)
    for x in (464, 700):
        card(x, 102, 218, 238, "inner")
    cp.cells(573, 176, "new")
    cp.text(573, 262, "Cells", "ink", 17, 650), cp.text(573, 285, "one action", "ink", 15)
    cp.text(573, 318, "sixteen rounds so far", "acttext", 14.5, 600)
    for k, (dx, dy) in enumerate(((-64, 22), (0, -32), (64, 22))):
        cp.person(809 + dx, 176 + dy, "new" if k else "old")
    arrow((769, 177), (784, 165), 2.4, 9), arrow((834, 165), (849, 177), 2.4, 9)
    cp.text(809, 262, "A person over time", "ink", 17, 650), cp.text(809, 285, "many actions, in order", "ink", 15)
    cp.text(809, 318, "next", "acttext", 14.5, 600)
    arrow((304, 150), (436, 150), 3.4, 13), cp.text(370, 136, "questions", "ink", 16, 600)
    arrow((436, 236), (304, 236), 3.4, 13), cp.text(370, 262, "answers", "ink", 16, 600)
    save("theory-and-practice.svg", 960, 384, "How GRL and ssl-lab work together",
         "On the left GRL holds the idea and the theory. On the right ssl-lab learns to use it on real problems: cells, "
         "where one action is applied, with sixteen rounds so far, and next a person followed over time, where many "
         "actions arrive in order. Questions go from GRL to ssl-lab and answers come back.")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    three_versions(), theory_and_practice()
