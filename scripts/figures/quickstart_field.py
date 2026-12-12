"""Draw Figure 1 of the quickstart: two operators trained as in step 2, with gentleness 0.5 and 2.

The training function is read from docs/tutorials/quickstart.md, so the figure always shows what
the code on the page produces. Arrows are drawn to scale, from s to O(s).

Usage (needs the grl environment): python scripts/figures/quickstart_field.py
"""
import re
from math import hypot
from pathlib import Path

import torch
from grl.operators import FieldOperator

DOCS = Path(__file__).resolve().parents[2] / "docs/tutorials"
OUT = DOCS / "images/quickstart-learned-field.svg"

SIZE, GAP, LEFT, TOP, LIM = 420, 30, 25, 78, 8      # panel size, gap, margins, axis limit
W, H = 2 * LEFT + 2 * SIZE + GAP, TOP + SIZE + 56
STARTS = [(-7.0, 6.5), (-6.5, -2.0), (1.0, -7.0), (7.0, -5.0)]

STYLE = """
  text { font-family: -apple-system, "Segoe UI", Helvetica, Arial, sans-serif; }
  .bg { fill: #ffffff; } .card { fill: #f7f7f7; } .ink { fill: #191919; } .ink2 { fill: #5c5c5c; } .halo { stroke: #f7f7f7; }
  .act { stroke: #f47230; } .actf { fill: #f47230; } .path { stroke: #257de0; } .pathf { fill: #257de0; stroke: #f7f7f7; }
  .start { fill: #f7f7f7; stroke: #191919; } .goal { fill: #257de0; fill-opacity: 0.16; stroke: #257de0; }
  @media (prefers-color-scheme: dark) {
    .bg { fill: #191919; } .card { fill: #222222; } .ink { fill: #efefef; } .ink2 { fill: #b0b0b0; } .halo { stroke: #222222; }
    .act { stroke: #e76624; } .actf { fill: #e76624; } .path { stroke: #338ced; } .pathf { fill: #338ced; stroke: #222222; }
    .start { fill: #222222; stroke: #efefef; } .goal { fill: #338ced; fill-opacity: 0.22; stroke: #338ced; }
  }
"""


def training_code() -> dict:
    page = (DOCS / "quickstart.md").read_text()
    source = next(b for b in re.findall(r"```python\n(.*?)```", page, re.S) if "def train_operator" in b)
    space = {"torch": torch, "FieldOperator": FieldOperator}
    exec(source[:source.index("operator = train_operator(")], space)
    return space


def panel(x0: float, operator, goal, title: str, sub: str) -> list[str]:
    def px(p):
        return x0 + (p[0] + LIM) / (2 * LIM) * SIZE, TOP + (LIM - p[1]) / (2 * LIM) * SIZE

    @torch.no_grad()
    def apply(p):
        return operator(torch.tensor([p], dtype=torch.float32))[0].tolist()

    o = [f'<text class="ink" x="{x0 + SIZE / 2}" y="36" font-size="19" font-weight="650" text-anchor="middle">{title}</text>',
         f'<text class="ink2" x="{x0 + SIZE / 2}" y="60" font-size="15" text-anchor="middle">{sub}</text>',
         f'<rect class="card" x="{x0}" y="{TOP}" width="{SIZE}" height="{SIZE}" rx="10"/>']
    gx, gy = px(goal)
    o.append(f'<circle class="goal" cx="{gx:.1f}" cy="{gy:.1f}" r="15" stroke-width="2"/>')
    spacing = 2 * LIM / 8
    for i in range(8):
        for j in range(8):
            p = (-LIM + (i + 0.5) * spacing, -LIM + (j + 0.5) * spacing)
            (x1, y1), (x2, y2) = px(p), px(apply(p))
            n = hypot(x2 - x1, y2 - y1)
            if n < 4:
                continue
            head = min(8, 0.6 * n)
            ux, uy = (x2 - x1) / n, (y2 - y1) / n
            bx, by, w = x2 - head * ux, y2 - head * uy, head * 0.5
            o.append(f'<line class="act" x1="{x1:.1f}" y1="{y1:.1f}" x2="{bx:.1f}" y2="{by:.1f}" stroke-width="2" stroke-linecap="round"/>'
                     f'<path class="actf" d="M{x2:.1f},{y2:.1f} L{bx - w * uy:.1f},{by + w * ux:.1f} L{bx + w * uy:.1f},{by - w * ux:.1f} Z"/>')
    for s in STARTS:
        walk = [s]
        while len(walk) < 60 and (len(walk) < 2 or hypot(walk[-1][0] - walk[-2][0], walk[-1][1] - walk[-2][1]) > 0.05):
            walk.append(apply(walk[-1]))
        xy = [px(p) for p in walk]
        print(title, s, "->", [round(v, 2) for v in walk[-1]], "in", len(walk) - 1, "steps")
        o.append('<polyline class="path" fill="none" stroke-width="2.5" points="' + " ".join(f"{x:.1f},{y:.1f}" for x, y in xy) + '"/>')
        o += [f'<circle class="pathf" cx="{x:.1f}" cy="{y:.1f}" r="4.5" stroke-width="1.2"/>' for x, y in xy[1:]]
        o.append(f'<circle class="start" cx="{xy[0][0]:.1f}" cy="{xy[0][1]:.1f}" r="7.5" stroke-width="2.5"/>')
    o.append(f'<text class="ink halo" x="{gx + 22:.1f}" y="{gy - 14:.1f}" font-size="16" font-weight="600" stroke-width="5" '
             f'stroke-linejoin="round" paint-order="stroke">goal</text>')
    return o


def main() -> None:
    space = training_code()
    goal = space["goal"].tolist()
    y = TOP + SIZE + 32
    body = panel(LEFT, space["train_operator"](0.5), goal, "Big strides", "gentleness 0.5") \
        + panel(LEFT + SIZE + GAP, space["train_operator"](2.0), goal, "Small steps", "gentleness 2") + [
        f'<circle class="start" cx="170" cy="{y}" r="7" stroke-width="2.5"/><text class="ink2" x="186" y="{y + 5}" font-size="15">a starting point</text>',
        f'<line class="act" x1="340" y1="{y}" x2="356" y2="{y}" stroke-width="2.5" stroke-linecap="round"/><path class="actf" d="M364,{y} l-9,-5 v10 Z"/>'
        f'<text class="ink2" x="374" y="{y + 5}" font-size="15">the learned move</text>',
        f'<line class="path" x1="540" y1="{y}" x2="568" y2="{y}" stroke-width="2.5"/><circle class="pathf" cx="554" cy="{y}" r="4.5" stroke-width="1.2"/>'
        f'<text class="ink2" x="578" y="{y + 5}" font-size="15">applying it again and again</text>']
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join([
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" role="img" aria-labelledby="t d">',
        '<title id="t">Two operators trained to reach a goal</title>',
        '<desc id="d">Two fields of arrows that point to the same goal. With gentleness 0.5 the arrows are long and paths take a few '
        'large steps. With gentleness 2 the arrows are short and paths take many small steps.</desc>',
        f"<style>{STYLE}</style>", f'<rect class="bg" width="{W}" height="{H}" rx="12"/>', *body, "</svg>\n"]))
    print(OUT)


if __name__ == "__main__":
    main()
