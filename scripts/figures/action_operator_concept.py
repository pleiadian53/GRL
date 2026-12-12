"""Draw the concept figure in Part 4 of the action-operator series: three ways to say "act".

Left to right, an action is a choice from a menu (standard RL), a parameter vector
(GRL0, with the paper's clock-direction navigation example), and a function that moves
every state at once (the action operator). The third panel is computed, not sketched:
each point z of the gray grid is carried to exp(M) z + b for the M and b below, an
affine operator of the kind Part 4 studies.

The SVG carries its own background and switches colors with the reader's color scheme,
so one file serves GitHub and the documentation site.

Usage: python scripts/figures/action_operator_concept.py
"""
from math import cos, hypot, pi, sin
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[2] / "docs/action_operator/images/action-operator-concept.svg"

# The operator drawn in panel 3: a turn with some shear and stretch, then a shift.
M = np.array([[0.05, 0.40], [-0.36, 0.02]])
B = np.array([0.50, 0.29])


def expm(m: np.ndarray, terms: int = 20) -> np.ndarray:
    """Matrix exponential by its power series; ample for a small matrix."""
    out, term = np.eye(len(m)), np.eye(len(m))
    for k in range(1, terms):
        term = term @ m / k
        out = out + term
    return out


A = expm(M)


def operator(p) -> np.ndarray:
    return A @ np.asarray(p, float) + B


W, H = 960, 452
PW, GAP, LEFT = 288, 24, 24       # panel width, gap between panels, outer margin
CY, SCALE = 224, 122              # vertical center of the drawings, pixels per unit

STYLE = """
  text { font-family: -apple-system, "Segoe UI", Helvetica, Arial, sans-serif; }
  .bg { fill: #ffffff; } .card { fill: #f7f7f7; } .ink { fill: #191919; } .ink2 { fill: #5c5c5c; }
  .old { stroke: #bdbdbd; } .ghost { stroke: #bdbdbd; } .ghostf { fill: #bdbdbd; } .before { fill: #f7f7f7; stroke: #5c5c5c; }
  .act { stroke: #f47230; } .actf { fill: #f47230; } .new { stroke: #257de0; } .after { fill: #257de0; }
  .halo { stroke: #f7f7f7; }
  @media (prefers-color-scheme: dark) {
    .bg { fill: #191919; } .card { fill: #222222; } .ink { fill: #efefef; } .ink2 { fill: #b0b0b0; }
    .old { stroke: #555555; } .ghost { stroke: #5a5a5a; } .ghostf { fill: #5a5a5a; } .before { fill: #222222; stroke: #b0b0b0; }
    .act { stroke: #e76624; } .actf { fill: #e76624; } .new { stroke: #338ced; } .after { fill: #338ced; }
    .halo { stroke: #222222; }
  }
"""


class Panel:
    def __init__(self, i: int):
        self.x0 = LEFT + i * (PW + GAP)
        self.cx = self.x0 + PW / 2
        self.o: list[str] = [f'<rect class="card" x="{self.x0}" y="24" width="{PW}" height="372" rx="10"/>']

    def px(self, p):
        return self.cx + p[0] * SCALE, CY - p[1] * SCALE

    def text(self, x, y, s, cls="ink", size=15, weight=400, anchor="middle", halo=False):
        h = ' stroke-width="5" stroke-linejoin="round" paint-order="stroke"' if halo else ""
        self.o.append(f'<text class="{cls}{" halo" if halo else ""}" x="{x:.1f}" y="{y:.1f}" font-size="{size}" '
                      f'font-weight="{weight}" text-anchor="{anchor}"{h}>{s}</text>')

    def label(self, p, dx, dy, s, cls="ink", size=17):
        x, y = self.px(p)
        self.text(x + dx, y + dy, s, cls, size, 600, halo=True)

    def line(self, p, q, cls, width=1.5, dash=""):
        (x1, y1), (x2, y2) = self.px(p), self.px(q)
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.o.append(f'<line class="{cls}" x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
                      f'stroke-width="{width}" stroke-linecap="round"{d}/>')

    def arrow(self, p, q, cls="act", width=3.0, head=11.0, r0=8.0, r1=9.0):
        """An arrow from p to q that stops short of the dots at both ends (r0, r1 in pixels)."""
        (x1, y1), (x2, y2) = self.px(p), self.px(q)
        n = hypot(x2 - x1, y2 - y1)
        ux, uy = (x2 - x1) / n, (y2 - y1) / n
        x1, y1, x2, y2 = x1 + r0 * ux, y1 + r0 * uy, x2 - r1 * ux, y2 - r1 * uy
        bx, by, w = x2 - head * ux, y2 - head * uy, head * 0.45
        self.o.append(f'<line class="{cls}" x1="{x1:.1f}" y1="{y1:.1f}" x2="{bx:.1f}" y2="{by:.1f}" '
                      f'stroke-width="{width}" stroke-linecap="round"/>')
        self.o.append(f'<path class="{cls}f" d="M{x2:.1f},{y2:.1f} L{bx - w * uy:.1f},{by + w * ux:.1f} '
                      f'L{bx + w * uy:.1f},{by - w * ux:.1f} Z"/>')

    def dot(self, p, cls, r=6.5):
        x, y = self.px(p)
        self.o.append(f'<circle class="{cls}" cx="{x:.1f}" cy="{y:.1f}" r="{r}" stroke-width="2"/>')

    def frame(self, kicker, title, foot, formula):
        self.text(self.cx, 50, kicker, "ink2", 14)
        self.text(self.cx, 76, title, "ink", 20, 650)
        self.text(self.cx, 356, foot, "ink", 15.5)
        self.text(self.cx, 380, formula, "ink2", 15)


def menu() -> Panel:
    p, s, step = Panel(0), (0, 0), 0.68
    p.frame("Standard RL", "Pick from a menu", "An action is a symbol.", "a ∈ { up, down, left, right }")
    for d, name, dx, dy in [((0, 1), "up", 0, -9), ((0, -1), "down", 0, 18), ((-1, 0), "left", -20, 5)]:
        q = (d[0] * step, d[1] * step)
        p.arrow(s, q, "ghost", 2.5, r1=0)
        p.label(q, dx, dy, name, "ink2", 14)
    q = (step, 0)
    p.arrow(s, q)
    p.label((step / 2, 0), 2, -12, "right")
    p.dot(s, "before"), p.dot(q, "after")
    p.label(s, -14, 23, "s"), p.label(q, 6, 26, "s′")
    return p


def dials() -> Panel:
    p, s, r = Panel(1), (0, 0), 0.80
    p.frame("GRL0 (2022)", "Set the dials", "An action is a parameter vector.", "xₐ = (Δr, Δθ)")
    for k in range(12):
        t = k * pi / 6
        p.line((0.14 * cos(t), 0.14 * sin(t)), (r * cos(t), r * sin(t)), "ghost", 1.3, "2 5")
    t = pi / 6
    q = (r * cos(t), r * sin(t))
    (x1, y1), (x2, y2) = p.px((0.42, 0)), p.px((0.42 * cos(t), 0.42 * sin(t)))
    p.line((0.14, 0), (0.62, 0), "ghost", 1.8)
    p.o.append(f'<path class="act" fill="none" stroke-width="2" d="M{x1:.1f},{y1:.1f} '
               f'A{0.42 * SCALE:.1f},{0.42 * SCALE:.1f} 0 0 0 {x2:.1f},{y2:.1f}"/>')
    p.arrow(s, q)
    p.label((0.42 * cos(t / 2), 0.42 * sin(t / 2)), 20, 7, "Δθ")
    p.label((q[0] / 2, q[1] / 2), -13, -10, "Δr")
    p.dot(s, "before"), p.dot(q, "after")
    p.label(s, -14, 23, "s"), p.label(q, 14, -13, "s′")
    return p


def build() -> Panel:
    p = Panel(2)
    p.frame("Action operator", "Build the transformation", "An action is a function.", "s′ = Ô(s), for every state s")
    shift = np.array([-0.35, -0.23])          # centers the before-and-after pair in the panel
    g = np.linspace(-0.55, 0.55, 5)
    for v in g:
        for a, b in [((v, g[0]), (v, g[-1])), ((g[0], v), (g[-1], v))]:
            p.line(np.array(a) + shift, np.array(b) + shift, "old", 1.3)
    for v in g:
        for a, b in [((v, g[0]), (v, g[-1])), ((g[0], v), (g[-1], v))]:
            p.line(operator(a) + shift, operator(b) + shift, "new", 1.8)
    pts = [np.array([u, v]) for u in g[::2] for v in g[::2]]
    for z in pts:
        p.arrow(z + shift, operator(z) + shift, width=2.6, head=9.5, r0=6, r1=6)
    for z in pts:
        p.dot(z + shift, "before", 4.5), p.dot(operator(z) + shift, "after", 5)
    top_left = np.array([g[0], g[-1]])
    p.label(top_left + shift, 0, -13, "s"), p.label(operator(top_left) + shift, -14, -9, "s′")
    return p


def legend() -> str:
    y, o = 425, []
    for x, mark, s in [
        (230, '<circle class="before" cx="{x}" cy="{y}" r="6" stroke-width="2"/>', "state before"),
        (410, '<line class="act" x1="{xa}" y1="{y}" x2="{xb}" y2="{y}" stroke-width="3"/>', "the action"),
        (580, '<circle class="after" cx="{x}" cy="{y}" r="6"/>', "state after"),
    ]:
        o.append(mark.format(x=x, y=y, xa=x - 16, xb=x + 8))
        o.append(f'<text class="ink2" x="{x + 16}" y="{y + 5}" font-size="15">{s}</text>')
    return "\n".join(o)


def main() -> None:
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" role="img" aria-labelledby="t d">',
        '<title id="t">Three ways to say "act"</title>',
        '<desc id="d">Left: standard RL picks one of four arrows, and one state takes one step. Middle: GRL0 sets a '
        'distance and an angle, and one state moves by them. Right: an action operator turns, stretches and shifts a '
        'whole grid, so every state moves at once by one rule.</desc>',
        f"<style>{STYLE}</style>",
        f'<rect class="bg" width="{W}" height="{H}" rx="12"/>',
    ]
    for panel in (menu(), dials(), build()):
        parts += panel.o
    parts += [legend(), "</svg>\n"]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(parts))
    print(OUT)


if __name__ == "__main__":
    main()
