"""Draw the bracket figure in Part 4 of the action-operator series: order matters, and by how much.

It uses the worked case of section 4, the shear A = [[0, 1], [0, 0]] and the stretch
B = [[1, 0], [0, -1]], each applied for a half step, t = 1/2. The top row shears and then
stretches a unit square, the bottom row stretches and then shears it, and the panel on the
right lays the two results over each other. Every shape is computed with exp(tA) and exp(tB).

The arrow in the right panel joins the two places where one marked state ends. Its length is
0.52 in units of the square's side, and the leading-order prediction t^2 [A, B] gives 0.50.

Usage: python scripts/figures/action_operator_bracket.py
"""
from pathlib import Path

import numpy as np

from action_operator_concept import STYLE, expm

OUT = Path(__file__).resolve().parents[2] / "docs/action_operator/images/bracket-order-matters.svg"

T = 0.5
A = np.array([[0.0, 1.0], [0.0, 0.0]])
B = np.array([[1.0, 0.0], [0.0, -1.0]])
EA, EB, I = expm(T * A), expm(T * B), np.eye(2)
AB = EB @ EA                      # A first, then B: the factor nearest the state acts first
BA = EA @ EB                      # B first, then A
MARK = np.array([0.0, 1.0])       # the marked state, the square's top-left corner

W, H = 960, 412
EXTRA = """
  .gap { stroke: #191919; } .gapf { fill: #191919; }
  .alt { stroke: #d6498a; } .altf { fill: #d6498a; }
  @media (prefers-color-scheme: dark) { .gap { stroke: #efefef; } .gapf { fill: #efefef; } .alt { stroke: #e24d8b; } .altf { fill: #e24d8b; } }
"""

o: list[str] = []


def text(x, y, s, cls="ink", size=15.5, weight=400, anchor="start"):
    o.append(f'<text class="{cls}" x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" '
             f'text-anchor="{anchor}">{s}</text>')


def card(x, y, w, h):
    o.append(f'<rect class="card" x="{x}" y="{y}" width="{w}" height="{h}" rx="10"/>')


def arrow(x1, x2, y, cls="act", width=3.0, head=11.0):
    d = 1 if x2 > x1 else -1
    bx = x2 - d * head
    o.append(f'<line class="{cls}" x1="{x1:.1f}" y1="{y:.1f}" x2="{bx:.1f}" y2="{y:.1f}" stroke-width="{width}" '
             f'stroke-linecap="round"/><path class="{cls}f" d="M{x2:.1f},{y:.1f} L{bx:.1f},{y - head * .45:.1f} '
             f'L{bx:.1f},{y + head * .45:.1f} Z"/>')


def grid(m, x, y, unit, cls, width=1.8, dash="", n=4):
    """The unit square's grid carried by the matrix m, with the origin at pixel (x, y)."""
    def px(p):
        q = m @ np.asarray(p, float)
        return x + q[0] * unit, y - q[1] * unit
    d = f' stroke-dasharray="{dash}"' if dash else ""
    for k in range(n + 1):
        v, edge = k / n, k in (0, n)
        for a, b in (((v, 0), (v, 1)), ((0, v), (1, v))):
            (x1, y1), (x2, y2) = px(a), px(b)
            o.append(f'<line class="{cls}" x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
                     f'stroke-width="{width if edge else width * .5:.2f}" stroke-linecap="round"{d if edge else ""}/>')
    return px(MARK)


def dot(p, cls, r=5.5):
    o.append(f'<circle class="{cls}" cx="{p[0]:.1f}" cy="{p[1]:.1f}" r="{r}" stroke-width="2"/>')


def row(y, title, product, moves, final, cls, fill):
    """One order of the two moves: start, after the first, after the second."""
    unit, base = 78, y + 152
    card(24, y, 616, 174)
    text(48, y + 32, title, "ink", 18, 650)
    text(616, y + 32, product, "ink2", 15.5, anchor="end")
    dot(grid(I, 48, base, unit, "old"), "before")
    (name1, word1, first), (name2, word2) = moves
    dot(grid(first, 220, base, unit, "old"), "before")
    dot(grid(final, 438, base, unit, cls), fill)
    for x1, x2, name, word in ((138, 206, name1, word1), (358, 426, name2, word2)):
        arrow(x1, x2, base - 34)
        text((x1 + x2) / 2 - 3, base - 46, name, "ink", 18, 650, "middle")
        text((x1 + x2) / 2 - 3, base - 12, word, "ink2", 14.5, anchor="middle")


def overlay():
    x, w, unit, base = 660, 276, 96, 224
    c = x + w / 2
    card(x, 24, w, 364)
    text(c, 56, "Lay one over the other", "ink", 18, 650, "middle")
    ox = x + 20
    p = grid(AB, ox, base, unit, "new", 2.6, n=1)
    q = grid(BA, ox, base, unit, "alt", 2.6, "7 5", n=1)
    arrow(p[0], q[0], p[1] - 24, "gap", 2.4, 10)
    text((p[0] + q[0]) / 2, p[1] - 38, "the gap", "ink", 16, 600, "middle")
    for (px, py) in (p, q):
        o.append(f'<line class="old" x1="{px:.1f}" y1="{py - 10:.1f}" x2="{px:.1f}" y2="{py - 32:.1f}" stroke-width="1.3"/>')
    dot(p, "after", 6), dot(q, "altf", 6)
    for yy, cls, dash, s in ((268, "new", "", "A, then B"), (294, "alt", ' stroke-dasharray="7 5"', "B, then A")):
        o.append(f'<line class="{cls}" x1="{c - 62}" y1="{yy - 5}" x2="{c - 28}" y2="{yy - 5}" stroke-width="2.6"{dash}/>')
        text(c - 18, yy, s, "ink2", 15)
    text(c, 340, "The bracket [A, B] measures", "ink", 15.5, anchor="middle")
    text(c, 362, "the size and direction of the gap.", "ink", 15.5, anchor="middle")


def main() -> None:
    row(24, "First A, then B", "exp(tB) exp(tA)", (("A", "shear", EA), ("B", "stretch")), AB, "new", "after")
    row(214, "First B, then A", "exp(tA) exp(tB)", (("B", "stretch", EB), ("A", "shear")), BA, "alt", "altf")
    overlay()
    OUT.write_text("\n".join([
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" role="img" aria-labelledby="t d">',
        '<title id="t">The same two moves in two orders</title>',
        '<desc id="d">Top: a square is sheared, then stretched. Bottom: the same square is stretched, then sheared. '
        'Right: the two results share a base and a height but lean by different amounts, and an arrow marks the gap '
        'between the two places where one marked corner ends.</desc>',
        f"<style>{STYLE}{EXTRA}</style>", f'<rect class="bg" width="{W}" height="{H}" rx="12"/>', *o, "</svg>\n"]))
    gap, lead = (BA - AB) @ MARK, T**2 * (A @ B - B @ A) @ MARK
    print(OUT, f"gap {gap.round(3)}, t^2 [A,B] {lead.round(3)}", sep="\n")


if __name__ == "__main__":
    main()
