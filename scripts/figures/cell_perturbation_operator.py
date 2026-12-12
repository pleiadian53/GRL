"""Draw the cell-perturbation figure in Part 4 of the action-operator series.

Top: one action. Activating a gene turns a cell's expression profile s into a new profile
s' = O(s), and the operator O stands for that change. Bottom: many actions. A person's
state is followed through time, and one operator acts after another.

The bar heights are made up to illustrate the idea, and the figure says so. They are not data.

Usage: python scripts/figures/cell_perturbation_operator.py
"""
from math import cos, pi, sin
from pathlib import Path

from action_operator_concept import STYLE

OUT = Path(__file__).resolve().parents[2] / "docs/action_operator/images/cell-perturbation-operator.svg"

W, H = 960, 560
BEFORE = [0.52, 0.30, 0.14, 0.66, 0.40, 0.24, 0.58, 0.36]
AFTER = [0.50, 0.58, 0.92, 0.64, 0.16, 0.46, 0.57, 0.12]
TARGET = 2                        # the gene that is activated

EXTRA = """
  .cellold { fill: #e4e4e4; stroke: #8a8a8a; } .nucold { fill: #c6c6c6; }
  .cellnew { fill: #d3e5fa; stroke: #257de0; } .nucnew { fill: #8fbdf0; }
  .barold { fill: #a3a3a3; } .box { fill: #fdece3; stroke: #f47230; } .acttext { fill: #b9470c; }
  .base { stroke: #8a8a8a; } .level { stroke: #5c5c5c; }
  @media (prefers-color-scheme: dark) {
    .cellold { fill: #3a3a3a; stroke: #8f8f8f; } .nucold { fill: #5a5a5a; }
    .cellnew { fill: #1d3853; stroke: #338ced; } .nucnew { fill: #2f69a8; }
    .barold { fill: #7d7d7d; } .box { fill: #40271b; stroke: #e76624; } .acttext { fill: #ff9d69; }
    .base { stroke: #8f8f8f; } .level { stroke: #c0c0c0; }
  }
"""

o: list[str] = []


def text(x, y, s, cls="ink", size=15.5, weight=400, anchor="middle"):
    o.append(f'<text class="{cls}" x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" '
             f'text-anchor="{anchor}">{s}</text>')


def card(y, h):
    o.append(f'<rect class="card" x="24" y="{y}" width="{W - 48}" height="{h}" rx="10"/>')


def arrow(x1, x2, y, width=3.0, head=11.0):
    bx = x2 - head
    o.append(f'<line class="act" x1="{x1:.1f}" y1="{y}" x2="{bx:.1f}" y2="{y}" stroke-width="{width}" stroke-linecap="round"/>'
             f'<path class="actf" d="M{x2:.1f},{y} L{bx:.1f},{y - head * .45:.1f} L{bx:.1f},{y + head * .45:.1f} Z"/>')


def cell(cx, cy, r, kind, opacity=1.0):
    """A cell with a slightly uneven outline and a nucleus."""
    pts = []
    for k in range(72):
        t = 2 * pi * k / 72
        rr = r * (1 + 0.035 * sin(3 * t + 0.6) + 0.025 * cos(5 * t))
        pts.append(f"{cx + rr * cos(t):.1f},{cy + rr * sin(t):.1f}")
    o.append(f'<g opacity="{opacity}"><polygon class="cell{kind}" points="{" ".join(pts)}" stroke-width="2"/>'
             f'<circle class="nuc{kind}" cx="{cx - r * .08:.1f}" cy="{cy + r * .05:.1f}" r="{r * .40:.1f}"/></g>')


def cells(cx, cy, kind):
    """One cell in front of the rest of its population."""
    for dx, dy in ((-34, -38), (36, -34), (-42, 26), (38, 34)):
        cell(cx + dx, cy + dy, 25, kind, 0.55)
    cell(cx, cy, 42, kind)


def profile(x, base, heights, after=None):
    """Expression bars; with `after`, changed genes turn blue and a tick keeps the old level."""
    step, bw, top = 21, 14, 112
    for i, h in enumerate(after or heights):
        bx = x + i * step
        cls = "barold"
        if after and abs(after[i] - heights[i]) > 0.05:
            cls = "actf" if i == TARGET else "after"
        o.append(f'<path class="{cls}" d="M{bx},{base} v{-h * top + 3:.1f} q0,-3 3,-3 h{bw - 6} q3,0 3,3 v{h * top - 3:.1f} Z"/>')
        if cls != "barold":
            y = base - heights[i] * top
            o.append(f'<line class="level" x1="{bx - 2}" y1="{y:.1f}" x2="{bx + bw + 2}" y2="{y:.1f}" stroke-width="2"/>')
    o.append(f'<line class="base" x1="{x - 6}" y1="{base}" x2="{x + 8 * step - 1}" y2="{base}" stroke-width="1.5"/>')
    gx = x + TARGET * step + bw / 2
    text(gx, base + 18, "G", "acttext" if after else "ink2", 14.5, 650)


def one_action():
    card(24, 312)
    text(48, 58, "One action: perturb a cell", "ink", 20, 650, "start")
    text(912, 58, "cell-perturbation response", "ink2", 15, anchor="end")
    cy, base = 178, 232
    cells(116, cy, "old"), profile(190, base, BEFORE)
    cells(680, cy, "new"), profile(754, base, BEFORE, AFTER)
    arrow(372, 412, cy)
    o.append(f'<rect class="box" x="420" y="{cy - 48}" width="124" height="96" rx="12" stroke-width="2.5"/>')
    text(482, cy + 2, "Ô", "acttext", 34, 650)
    text(482, cy + 30, "activate gene G", "ink", 14.5)
    arrow(552, 592, cy)
    for x, a, b in ((230, "Control cell", "state s"), (482, "Action operator", "s′ = Ô(s)"), (794, "Perturbed cell", "state s′")):
        text(x, 290, a, "ink", 16.5, 650)
        text(x, 313, b, "ink2", 15.5)


def person(cx, cy, cls):
    ink = "barold" if cls == "old" else "after"
    o.append(f'<circle class="cell{cls}" cx="{cx}" cy="{cy}" r="30" stroke-width="2"/>'
             f'<circle class="{ink}" cx="{cx}" cy="{cy - 8}" r="8"/>'
             f'<path class="{ink}" d="M{cx - 15},{cy + 18} a15,14 0 0 1 30,0 Z"/>')


def many_actions():
    card(352, 156)
    text(48, 386, "Many actions: follow a person through time", "ink", 20, 650, "start")
    text(912, 386, "digital phenotyping, next", "ink2", 15, anchor="end")
    cy, xs = 440, [96, 352, 608, 864]
    for k, x in enumerate(xs):
        person(x, cy, "new" if k else "old")
        text(x, cy + 52, f's<tspan font-size="11" dy="4">{k}</tspan>', "ink2", 16)
    for k, name in enumerate(("a meal", "a medication", "a walk")):
        m = (xs[k] + xs[k + 1]) / 2
        arrow(xs[k] + 38, m - 34, cy), arrow(m + 34, xs[k + 1] - 36, cy)
        o.append(f'<rect class="box" x="{m - 27}" y="{cy - 24}" width="54" height="48" rx="9" stroke-width="2.2"/>')
        text(m, cy + 8, f'Ô<tspan font-size="13" dy="5">{k + 1}</tspan>', "acttext", 21, 650)
        text(m, cy + 52, name, "ink", 15)


def main() -> None:
    one_action(), many_actions()
    text(W / 2, 536, "Bars show how active each gene is; a short line marks its level before. Heights are illustrative, not data.", "ink2", 14.5)
    OUT.write_text("\n".join([
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" role="img" aria-labelledby="t d">',
        '<title id="t">One action on a cell, many actions on a person</title>',
        '<desc id="d">Top: a control cell with its gene-activity bars passes through an action operator labelled '
        'activate gene G and becomes a perturbed cell, in which gene G is much higher and several other genes have '
        'moved up or down. Bottom: a person moves through four states, with a meal, a medication and a walk acting '
        'one after another. Bar heights are illustrative.</desc>',
        f"<style>{STYLE}{EXTRA}</style>", f'<rect class="bg" width="{W}" height="{H}" rx="12"/>', *o, "</svg>\n"]))
    print(OUT)


if __name__ == "__main__":
    main()
