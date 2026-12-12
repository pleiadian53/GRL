"""Draw the model figure in Part 4 of the action-operator series.

Top: the relay. An encoder turns a cell into 256 numbers, the operator moves them, and a
decoder turns the result back into a cell. Bottom: a look inside the operator. A policy
reads which genes are activated and sets 16 sliders, the sliders mix 16 shared matrices into
one generator M, and the exponential turns M into the operator's matrix A. A second small
network supplies the shift b.

Shades and slider positions are made up to illustrate the idea, and the figure says so.

Usage: python scripts/figures/operator_model.py
"""
from pathlib import Path

import numpy as np

import cell_perturbation_operator as cp
from action_operator_concept import STYLE, expm
from cell_perturbation_operator import arrow, card, cells, text

OUT = Path(__file__).resolve().parents[2] / "docs/action_operator/images/operator-model.svg"

W, H = 960, 596
o = cp.o                          # the drawing list the shared helpers append to
EXTRA = cp.EXTRA + """
  .stage { fill: #e9e9e9; stroke: #8a8a8a; } .zoom { stroke: #f47230; }
  .neg { fill: #8a8a8a; } .track { stroke: #bdbdbd; }
  @media (prefers-color-scheme: dark) {
    .stage { fill: #363636; stroke: #8f8f8f; } .zoom { stroke: #e76624; }
    .neg { fill: #a3a3a3; } .track { stroke: #5a5a5a; }
  }
"""
rng = np.random.default_rng(3)
N = 5                             # matrices are drawn 5 x 5 and stand for 256 x 256


def sub(a, b, size=12):
    return f'{a}<tspan font-size="{size}" dy="4">{b}</tspan>'


def trapezoid(x, cy, w, h1, h2, name):
    o.append(f'<path class="stage" stroke-width="2" stroke-linejoin="round" d="M{x},{cy - h1 / 2} L{x + w},{cy - h2 / 2} '
             f'L{x + w},{cy + h2 / 2} L{x},{cy + h1 / 2} Z"/>')
    text(x + w / 2, cy + 5, name, "ink", 16, 650)


def tile(x, cy, m, size=54, frame="base"):
    """A matrix as shaded squares: blue for positive entries, gray for negative ones."""
    c, y0, top = size / len(m), cy - size / 2, np.abs(m).max()
    for i, row in enumerate(m):
        for j, v in enumerate(row):
            o.append(f'<rect class="{"after" if v > 0 else "neg"}" opacity="{0.08 + 0.85 * abs(v) / top:.2f}" '
                     f'x="{x + j * c:.1f}" y="{y0 + i * c:.1f}" width="{c - 1:.1f}" height="{c - 1:.1f}"/>')
    o.append(f'<rect class="{frame}" fill="none" x="{x - 1.5}" y="{y0 - 1.5:.1f}" width="{size + 2}" height="{size + 2}" '
             'rx="3" stroke-width="1.5"/>')


def strip(x, cy, v, size=13):
    """A latent state as a column of shaded squares."""
    y0 = cy - len(v) * size / 2
    for i, a in enumerate(v):
        o.append(f'<rect class="{"after" if a > 0 else "neg"}" opacity="{0.12 + 0.8 * abs(a) / np.abs(v).max():.2f}" '
                 f'x="{x}" y="{y0 + i * size:.1f}" width="{size + 5}" height="{size - 1.5}"/>')
    o.append(f'<rect class="base" fill="none" x="{x - 2}" y="{y0 - 2}" width="{size + 9}" height="{len(v) * size + 2.5}" '
             'rx="3" stroke-width="1.5"/>')


def slider(x, y, w, pos, label):
    kx = x + w * pos
    o.append(f'<line class="track" x1="{x}" y1="{y}" x2="{x + w}" y2="{y}" stroke-width="3" stroke-linecap="round"/>'
             f'<circle class="actf" cx="{kx:.1f}" cy="{y}" r="6"/>')
    text(x + w / 2, y - 13, label, "acttext", 16, 650)


def relay():
    card(24, 250)
    text(48, 58, "A relay of three stages", "ink", 20, 650, "start")
    cy = 150
    z = rng.normal(size=8)
    z2 = z + rng.normal(scale=0.9, size=8)
    cells(104, cy, "old"), cells(856, cy, "new")
    arrow(176, 202, cy), trapezoid(210, cy, 96, 112, 64, "Encoder")
    arrow(314, 340, cy), strip(350, cy, z), arrow(378, 404, cy)
    o.append(f'<rect class="box" x="412" y="{cy - 42}" width="136" height="84" rx="12" stroke-width="2.5"/>')
    text(480, cy + 11, "Ô", "acttext", 34, 650)
    arrow(556, 582, cy), strip(592, cy, z2), arrow(620, 646, cy)
    trapezoid(654, cy, 96, 64, 112, "Decoder"), arrow(758, 784, cy)
    for x, a, b in ((104, "Control cell", ""), (361, "Latent z", "256 numbers"), (480, "Operator", "moves z to z′"),
                    (603, "Latent z′", "256 numbers"), (856, "Perturbed cell", "")):
        text(x, 234, a, "ink", 15.5, 650)
        text(x, 255, b, "ink2", 14.5)


def inside():
    top = 298
    for x1, x2 in ((412, 24), (548, 936)):
        o.append(f'<line class="zoom" x1="{x1}" y1="{192 + 72}" x2="{x2}" y2="{top}" stroke-width="1.6" stroke-dasharray="3 5"/>')
    card(top, 246)
    text(48, top + 34, "Inside the operator", "ink", 20, 650, "start")
    cy = top + 112
    basis = [rng.normal(size=(N, N)) for _ in range(3)]
    dials = (0.82, 0.30, 0.64)
    m = sum((2 * d - 1) * b for d, b in zip(dials, basis))
    o.append(f'<rect class="stage" x="48" y="{cy - 27}" width="84" height="54" rx="9" stroke-width="2"/>')
    text(90, cy - 3, "Genes", "ink", 15, 650), text(90, cy + 16, "to activate", "ink2", 13)
    arrow(138, 164, cy)
    o.append(f'<rect class="box" x="172" y="{cy - 27}" width="84" height="54" rx="9" stroke-width="2.2"/>')
    text(214, cy + 5, "Policy", "acttext", 16, 650)
    arrow(262, 288, cy)
    for x, b, d, k, sep in ((300, basis[0], dials[0], 1, "+"), (388, basis[1], dials[1], 2, "+ … +"), (508, basis[2], dials[2], 16, "=")):
        slider(x, cy - 44, 54, d, sub("α", k))
        tile(x, cy, b)
        text(x + 27, cy + 49, sub("B", k), "ink2", 15.5)
        text(x + {1: 71, 2: 87, 16: 75}[k], cy + 6, sep, "ink", 19)
    tile(602, cy, m)
    text(629, cy + 49, sub("M", "p"), "ink", 16, 650)
    arrow(668, 722, cy), text(692, cy - 10, "exp", "ink2", 15)
    tile(732, cy, expm(0.22 * m), frame="act")
    text(759, cy + 49, sub("A", "p"), "ink", 16, 650)
    by = cy + 92
    o.append(f'<path class="act" fill="none" stroke-width="2.4" stroke-linecap="round" d="M90,{cy + 33} V{by - 8} q0,8 8,8 H156"/>'
             f'<path class="actf" d="M164,{by} l-10,-5 v10 Z"/>')
    o.append(f'<rect class="box" x="172" y="{by - 17}" width="152" height="34" rx="9" stroke-width="2.2"/>')
    text(248, by + 5, "Second network", "acttext", 15, 650)
    arrow(330, 722, by)
    text(759, by + 6, sub("b", "p"), "ink", 18, 650)
    text(526, by - 9, "a shift, the same for every cell", "ink2", 14.5)
    o.append(f'<path class="base" fill="none" stroke-width="1.8" d="M800,{cy - 28} q10,0 10,10 V{(cy + by) / 2 - 8} q0,8 8,8 q-8,0 -8,8 V{by + 4} q0,10 -10,10"/>')
    text(872, (cy + by) / 2 - 8, f"z′ = {sub('A', 'p')}<tspan dy='-4'> z + </tspan>{sub('b', 'p')}", "ink", 17, 650)
    text(872, (cy + by) / 2 + 16, "for every cell", "ink2", 14)


def main() -> None:
    relay(), inside()
    text(W / 2, 574, "Sliders and shades are illustrative. Each matrix is really 256 × 256, and 16 of them are shared by all perturbations.", "ink2", 14.5)
    OUT.write_text("\n".join([
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" role="img" aria-labelledby="t d">',
        '<title id="t">The model: an encoder, an operator and a decoder</title>',
        '<desc id="d">Top: a control cell passes through an encoder and becomes 256 numbers, the operator moves those '
        'numbers, and a decoder turns them into a perturbed cell. Bottom: inside the operator, a policy reads which genes '
        'to activate and sets 16 sliders that mix 16 shared matrices into one generator, the exponential turns the generator '
        'into the matrix A, and a second network supplies the shift b.</desc>',
        f"<style>{STYLE}{EXTRA}</style>", f'<rect class="bg" width="{W}" height="{H}" rx="12"/>', *o, "</svg>\n"]))
    print(OUT)


if __name__ == "__main__":
    main()
