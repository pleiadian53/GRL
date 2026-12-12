"""Draw the two figures that open docs/README.md: one room, one robot, two ideas of an action.

Figure 1 is the standard view. The room is a grid, an action is one of four directions, and the
arrows are the optimal policy found by value iteration (a cost of 1 per step until the dock).

Figure 2 is the operator view of the same room, without the squares. The operator is
O(s) = s + F(s), where F(s) points along the quickest route to the dock and is at most STEP long.
The route comes from a travel-time map solved on a fine grid, in which moving close to a shelf or
a wall is slow. The operator is therefore built from a known map, not learned; every path drawn
is the operator applied again and again to its own output.

The SVGs carry their own background and switch colors with the reader's color scheme.

Usage: python scripts/figures/robot_in_a_room.py
"""
from math import hypot
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[2] / "docs/images"

COLS, ROWS = 10, 6
SHELVES = {(2, 1), (2, 2), (2, 3), (5, 2), (5, 3), (5, 4), (5, 5), (7, 0), (7, 1), (7, 2)}
DOCK, START = (9, 1), (0, 1)                       # grid cells, (column, row) from the bottom left
MOVES = {"right": (1, 0), "up": (0, 1), "left": (-1, 0), "down": (0, -1)}
STEP = 0.55                                        # longest move of the operator, in cells
STARTS = [(0.5, 1.5), (1.4, 5.4), (6.4, 0.6)]      # where the paths of Figure 2 begin

U, LEFT, TOP = 76, 40, 34                          # pixels per cell, margins
W, H = 2 * LEFT + COLS * U, TOP + ROWS * U + 62

STYLE = """
  text { font-family: -apple-system, "Segoe UI", Helvetica, Arial, sans-serif; }
  .bg { fill: #ffffff; } .room { fill: #f7f7f7; stroke: #8a8a8a; } .grid { stroke: #dcdcdc; } .shelf { fill: #c4c4c4; }
  .ink { fill: #191919; } .ink2 { fill: #5c5c5c; } .halo { stroke: #f7f7f7; }
  .act { stroke: #f47230; } .actf { fill: #f47230; } .path { stroke: #257de0; } .pathf { fill: #257de0; stroke: #f7f7f7; }
  .dock { fill: #257de0; fill-opacity: 0.16; stroke: #257de0; } .start { fill: #f7f7f7; stroke: #191919; }
  @media (prefers-color-scheme: dark) {
    .bg { fill: #191919; } .room { fill: #222222; stroke: #7a7a7a; } .grid { stroke: #3a3a3a; } .shelf { fill: #5a5a5a; }
    .ink { fill: #efefef; } .ink2 { fill: #b0b0b0; } .halo { stroke: #222222; }
    .act { stroke: #e76624; } .actf { fill: #e76624; } .path { stroke: #338ced; } .pathf { fill: #338ced; stroke: #222222; }
    .dock { fill: #338ced; fill-opacity: 0.22; stroke: #338ced; } .start { fill: #222222; stroke: #efefef; }
  }
"""


# ---------------------------------------------------------------- the standard view
def is_free(c) -> bool:
    return 0 <= c[0] < COLS and 0 <= c[1] < ROWS and c not in SHELVES


def grid_policy() -> dict:
    """Value iteration; a move into a shelf or a wall leaves the robot where it is."""
    cells = [(i, j) for i in range(COLS) for j in range(ROWS) if is_free((i, j))]
    value = {c: 0.0 for c in cells}

    def after(c, m):
        n = (c[0] + m[0], c[1] + m[1])
        return n if is_free(n) else c

    for _ in range(COLS * ROWS):
        value = {c: 0.0 if c == DOCK else max(-1 + value[after(c, m)] for m in MOVES.values()) for c in cells}
    return {c: max(MOVES.values(), key=lambda m: value[after(c, m)]) for c in cells if c != DOCK}


# ---------------------------------------------------------------- the operator view
class RoomOperator:
    """O(s) = s + F(s), with F built from a travel-time map T of the room."""

    def __init__(self, n: int = 16):
        self.n, self.goal = n, np.array([DOCK[0] + 0.5, DOCK[1] + 0.5])
        nx, ny = COLS * n, ROWS * n
        x, y = np.meshgrid((np.arange(nx) + 0.5) / n, (np.arange(ny) + 0.5) / n, indexing="ij")
        clear = np.minimum.reduce([x, COLS - x, y, ROWS - y])
        for i, j in SHELVES:
            clear = np.minimum(clear, np.hypot(np.maximum(abs(x - i - 0.5) - 0.5, 0), np.maximum(abs(y - j - 0.5) - 0.5, 0)))
        cost = 1 / n / np.clip(clear / 0.5, 0.05, 1)            # time to cross one fine cell
        blocked = clear <= 0
        t = np.where(np.hypot(x - self.goal[0], y - self.goal[1]) < 1.0 / n, 0.0, 1e6)
        for _ in range(6):                                      # fast sweeping for |grad T| = 1 / speed
            for xs in (range(nx), range(nx - 1, -1, -1)):
                for ys in (range(ny), range(ny - 1, -1, -1)):
                    for i in xs:
                        for j in ys:
                            if blocked[i, j]:
                                continue
                            a = min(t[i - 1, j] if i else 1e6, t[i + 1, j] if i < nx - 1 else 1e6)
                            b = min(t[i, j - 1] if j else 1e6, t[i, j + 1] if j < ny - 1 else 1e6)
                            c = cost[i, j]
                            new = min(a, b) + c if abs(a - b) >= c else (a + b + (2 * c * c - (a - b) ** 2) ** 0.5) / 2
                            t[i, j] = min(t[i, j], new)
        t[blocked] = np.nan
        self.t = t

    def time(self, s) -> float:
        """Travel time at s, interpolated over the free cells around it."""
        g = np.asarray(s) * self.n - 0.5
        i0, w, total = np.floor(g).astype(int), 0.0, 0.0
        for di in (0, 1):
            for dj in (0, 1):
                i, j = i0[0] + di, i0[1] + dj
                if 0 <= i < self.t.shape[0] and 0 <= j < self.t.shape[1] and np.isfinite(self.t[i, j]):
                    k = (1 - abs(g[0] - i)) * (1 - abs(g[1] - j))
                    w, total = w + k, total + k * self.t[i, j]
        return total / w if w > 1e-9 else 1e6

    def __call__(self, s) -> np.ndarray:
        """Follow the quickest route from s for a length of STEP, or less if the dock is nearer."""
        s = np.asarray(s, float)
        small = STEP / 10
        for _ in range(10):
            to_goal = self.goal - s
            if hypot(*to_goal) <= 1.5 * small:
                return self.goal.copy()
            e = 1.5 / self.n
            grad = np.array([self.time(s + [e, 0]) - self.time(s - [e, 0]), self.time(s + [0, e]) - self.time(s - [0, e])])
            s = s - small * grad / (hypot(*grad) + 1e-12)
        return s


# ---------------------------------------------------------------- drawing
def px(p):
    return LEFT + p[0] * U, TOP + (ROWS - p[1]) * U


def arrow(p, q, width, head) -> str:
    (x1, y1), (x2, y2) = px(p), px(q)
    n = hypot(x2 - x1, y2 - y1)
    ux, uy = (x2 - x1) / n, (y2 - y1) / n
    bx, by, w = x2 - head * ux, y2 - head * uy, head * 0.5
    return (f'<line class="act" x1="{x1:.1f}" y1="{y1:.1f}" x2="{bx:.1f}" y2="{by:.1f}" stroke-width="{width}" stroke-linecap="round"/>'
            f'<path class="actf" d="M{x2:.1f},{y2:.1f} L{bx - w * uy:.1f},{by + w * ux:.1f} L{bx + w * uy:.1f},{by - w * ux:.1f} Z"/>')


def path(points, dots=True) -> str:
    """With dots, one per step; without, a wide pale band that arrows can be drawn over."""
    xy = [px(p) for p in points]
    look = 'stroke-width="3.5"' if dots else 'stroke-width="22" stroke-opacity="0.28"'
    o = f'<polyline class="path" fill="none" {look} stroke-linejoin="round" stroke-linecap="round" points="' \
        + " ".join(f"{x:.1f},{y:.1f}" for x, y in xy) + '"/>'
    if dots:
        o += "".join(f'<circle class="pathf" cx="{x:.1f}" cy="{y:.1f}" r="5.5" stroke-width="1.5"/>' for x, y in xy[1:])
    return o


def text(x, y, s, cls="ink", size=15, weight=400, anchor="middle") -> str:
    return (f'<text class="{cls} halo" x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" '
            f'stroke-width="5" stroke-linejoin="round" paint-order="stroke">{s}</text>')


def robot(p) -> str:
    x, y = px(p)
    return f'<circle class="start" cx="{x:.1f}" cy="{y:.1f}" r="9" stroke-width="2.5"/>'


def room(grid: bool) -> list[str]:
    x0, y0 = px((0, ROWS))
    o = [f'<rect class="room" x="{x0}" y="{y0}" width="{COLS * U}" height="{ROWS * U}" stroke-width="2.5"/>']
    if grid:
        for i in range(1, COLS):
            o.append(f'<line class="grid" x1="{x0 + i * U}" y1="{y0}" x2="{x0 + i * U}" y2="{y0 + ROWS * U}"/>')
        for j in range(1, ROWS):
            o.append(f'<line class="grid" x1="{x0}" y1="{y0 + j * U}" x2="{x0 + COLS * U}" y2="{y0 + j * U}"/>')
    for i, j in sorted(SHELVES):
        x, y = px((i, j + 1))
        o.append(f'<rect class="shelf" shape-rendering="crispEdges" x="{x}" y="{y}" width="{U}" height="{U}"/>')
    x, y = px((DOCK[0], DOCK[1] + 1))
    o.append(f'<rect class="dock" x="{x + 5}" y="{y + 5}" width="{U - 10}" height="{U - 10}" rx="8" stroke-width="2"/>')
    return o


def legend(items) -> list[str]:
    o, y = [], TOP + ROWS * U + 36
    for x, kind, s in items:
        if kind == "act":
            o.append(f'<line class="act" x1="{x - 24}" y1="{y}" x2="{x - 8}" y2="{y}" stroke-width="3" stroke-linecap="round"/>'
                     f'<path class="actf" d="M{x},{y} l-10,-5 v10 Z"/>')
        elif kind == "band":
            o.append(f'<line class="path" x1="{x - 22}" y1="{y}" x2="{x - 6}" y2="{y}" stroke-width="14" stroke-opacity="0.28" stroke-linecap="round"/>')
        elif kind == "path":
            o.append(f'<line class="path" x1="{x - 26}" y1="{y}" x2="{x}" y2="{y}" stroke-width="3.5" stroke-linecap="round"/>')
        elif kind == "shelf":
            o.append(f'<rect class="shelf" x="{x - 18}" y="{y - 8}" width="16" height="16"/>')
        else:
            o.append(f'<circle class="start" cx="{x - 9}" cy="{y}" r="7.5" stroke-width="2.5"/>')
        o.append(f'<text class="ink2" x="{x + 10}" y="{y + 5}" font-size="15">{s}</text>')
    return o


def save(name: str, title: str, desc: str, body: list[str]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text("\n".join([
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" role="img" aria-labelledby="t d">',
        f'<title id="t">{title}</title>', f'<desc id="d">{desc}</desc>', f"<style>{STYLE}</style>",
        f'<rect class="bg" width="{W}" height="{H}" rx="12"/>', *body, "</svg>\n"]))
    print(OUT / name)


def main() -> None:
    policy, center = grid_policy(), lambda c: (c[0] + 0.5, c[1] + 0.5)
    route, c = [center(START)], START
    while c != DOCK:
        c = (c[0] + policy[c][0], c[1] + policy[c][1])
        route.append(center(c))
    print("grid route:", len(route) - 1, "steps")
    body = room(grid=True) + [path(route, dots=False)]
    for c, m in policy.items():
        (x, y), k = center(c), 0.24
        body.append(arrow((x - k * m[0], y - k * m[1]), (x + k * m[0], y + k * m[1]), 3, 11))
    body += [robot((START[0] + 0.5, START[1] + 0.5)), text(*px((DOCK[0] + 0.5, DOCK[1] + 0.43)), "dock", "ink", 16, 600)]
    body += legend([(70, "start", "robot"), (200, "act", "the action chosen in each square"), (520, "band", "the route it takes"), (720, "shelf", "shelf")])
    save("grid-world-policy.svg", "A robot in a grid world",
         "A room of ten by six squares with three shelves. Every free square holds an arrow, up, down, left or right, "
         "and following the arrows takes the robot around the shelves to its dock.", body)

    op, body = RoomOperator(), room(grid=False)
    for i in range(2 * COLS):
        for j in range(2 * ROWS):
            s = np.array([i / 2 + 0.25, j / 2 + 0.25])
            if is_free((int(s[0]), int(s[1]))) and hypot(*(op.goal - s)) > 0.6:
                d = op(s) - s
                body.append(arrow(s, s + 0.62 * d, 1.8, 7))
    for s in STARTS:
        points = [np.array(s)]
        while hypot(*(op.goal - points[-1])) > 1e-6 and len(points) < 60:
            points.append(op(points[-1]))
            assert is_free((int(points[-1][0]), int(points[-1][1]))), "a path ran into a shelf"
        print("from", s, "the operator is applied", len(points) - 1, "times")
        body += [path(points), robot(s)]
    body.append(text(*px((DOCK[0] + 0.5, DOCK[1] - 0.3)), "dock", "ink", 16, 600))
    body += legend([(70, "start", "three starting points"), (276, "act", "where the operator sends each place"), (576, "path", "the same operator, repeated")])
    save("operator-in-a-room.svg", "The same room with an operator",
         "The same room without squares. Small arrows flow around the shelves toward the dock from everywhere, and three "
         "paths that start in different places all reach the dock by applying the same operator again and again.", body)


if __name__ == "__main__":
    main()
