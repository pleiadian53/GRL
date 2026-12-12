"""Draw the opening picture of the README: a GRL agent planning with ideal action operators.

The scene is a landscape of states. Hills are places that are costly to cross, and the basin on
the right is the goal. An action is an operator that carries the state along a velocity field for
a fixed time, and the agent's path is a sequence of such actions, s1 = O1(s0), s2 = O2(s1), ...
The field points at the goal and is bent around each hill (a standard modulation that cancels the
part of the motion that runs into a round obstacle). It does not change with time here, so every
step uses the same operator; in general each step may use its own. The glowing lines picture the
reinforcement field, the guide that the agent's actions follow, by tracing the velocity field from
many starting states. A faint line across them joins states that have travelled for the
same time. The field is a formula, to show the aim; it is not learned.

Moving lights are a CSS animation, which stops for readers who prefer reduced motion.

Usage: python scripts/figures/ideal_operator.py
"""
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[2] / "docs/images/ideal-action-operator.svg"
W, H = 1200, 540

GOAL = np.array([10.3, 3.5])
HILLS = [(4.3, 4.7, 0.78, 1.55), (5.7, 0.75, 0.62, 0.80), (7.9, 4.15, 0.60, 1.05)]   # x, y, width, height
AGENT = np.array([1.35, 2.35])
DT = 0.02                                         # one integration step
STEP = 60                                         # integration steps in one application of the operator


def height(x, y):
    z = sum(h * np.exp(-((x - a) ** 2 + (y - b) ** 2) / (2 * w * w)) for a, b, w, h in HILLS)
    return z - 0.55 * np.exp(-((x - GOAL[0]) ** 2 + (y - GOAL[1]) ** 2) / (2 * 0.75 ** 2))


def flow(s):
    """Unit-speed motion to the goal, bent around the hills; it slows down on arrival."""
    to_goal = GOAL - s
    d = np.hypot(*to_goal)
    v = to_goal / (d + 1e-9)
    for a, b, w, _ in HILLS:
        r = s - np.array([a, b])
        n = np.hypot(*r) + 1e-9
        n_hat, t_hat = r / n, np.array([-r[1], r[0]]) / n
        g = max((n / (1.75 * w)) ** 2, 1.0)
        v = (1 - 1 / g) * (v @ n_hat) * n_hat + (1 + 1 / g) * (v @ t_hat) * t_hat
    return v / (np.hypot(*v) + 1e-9) * min(1.0, d / 0.6)


def trajectory(s, n=900):
    out = [np.array(s, float)]
    for _ in range(n):
        if np.hypot(*(GOAL - out[-1])) < 0.12:
            break
        out.append(out[-1] + DT * flow(out[-1]))
    return np.array(out)


# ---------------------------------------------------------------- camera
EYE, AIM = np.array([5.9, -6.6, 6.3]), np.array([5.9, 3.0, 0.1])
FWD = (AIM - EYE) / np.linalg.norm(AIM - EYE)
RIGHT = np.array([1.0, 0, 0])
UP = np.cross(RIGHT, FWD)
ZOOM = 1120


def project(x, y, z):
    p = np.stack(np.broadcast_arrays(x, y, z), -1) - EYE
    depth = p @ FWD
    return W / 2 + ZOOM * (p @ RIGHT) / depth, H / 2 - 4 - ZOOM * (p @ UP) / depth


def visible(x, y, z) -> bool:
    """Is the point in view, or is a hill in front of it?"""
    t = np.linspace(0.02, 0.6, 60)
    q = np.array([x, y, z]) + t[:, None] * (EYE - np.array([x, y, z]))
    return bool(np.all(q[:, 2] > height(q[:, 0], q[:, 1]) - 0.01))


def runs(points, lift=0.03):
    """Screen polylines for the visible stretches of a path on the ground."""
    z = height(points[:, 0], points[:, 1]) + lift
    sx, sy = project(points[:, 0], points[:, 1], z)
    out, cur = [], []
    for k in range(len(points)):
        if visible(points[k, 0], points[k, 1], z[k]):
            cur.append((sx[k], sy[k]))
        else:
            out, cur = out + [cur], []
    return [r for r in out + [cur] if len(r) > 1]


def d(run) -> str:
    return "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in run)


# ---------------------------------------------------------------- the scene
def mix(a, b, t):
    t = float(np.clip(t, 0, 1))
    return tuple(a[i] + (b[i] - a[i]) * t for i in range(3))


def ground() -> list[str]:
    """The landscape as shaded tiles, back to front, dissolving into the night at its edges."""
    xs, ys = np.linspace(-4.2, 16.0, 76), np.linspace(-1.3, 10.6, 46)
    light = np.array([-0.5, -0.35, 0.8]) / np.linalg.norm([-0.5, -0.35, 0.8])
    o = []
    for j in range(len(ys) - 2, -1, -1):
        for i in range(len(xs) - 1):
            x, y = np.array([xs[i], xs[i + 1], xs[i + 1], xs[i]]), np.array([ys[j], ys[j], ys[j + 1], ys[j + 1]])
            z = height(x, y)
            px, py = project(x, y, z)
            if px.max() < 0 or px.min() > W or py.min() > H:
                continue
            n = np.array([-(z[1] - z[0] + z[2] - z[3]) / 2 / (x[1] - x[0]), -(z[3] - z[0] + z[2] - z[1]) / 2 / (y[3] - y[0]), 1.0])
            shade = max(0.0, float(n @ light) / np.linalg.norm(n))
            zc, xc, yc = z.mean(), x.mean(), y.mean()
            col = mix((20, 26, 58), (124, 72, 168), zc / 1.35)
            col = mix(col, (214, 158, 60), -zc / 0.8)
            col = tuple(c * (0.45 + 0.75 * shade) for c in col)
            fade = np.clip((10.2 - yc) / 4.5, 0, 1)
            col = mix((9, 12, 30), col, fade)
            edge = mix(col, (126, 140, 220), 0.17 * fade)
            o.append(f'<path d="{d(list(zip(px, py)))}Z" fill="#{"%02x%02x%02x" % tuple(int(min(c, 255)) for c in col)}" '
                     f'stroke="#{"%02x%02x%02x" % tuple(int(min(c, 255)) for c in edge)}"/>')
    return o


def robot(x, y, s=1.0) -> str:
    return (f'<g transform="translate({x:.1f},{y:.1f}) scale({s})">'
            '<ellipse cx="0" cy="2" rx="27" ry="8" fill="#05070f" opacity="0.55"/>'
            '<rect x="-17" y="-34" width="34" height="32" rx="11" fill="#dfe6ff"/>'
            '<rect x="-9" y="-26" width="18" height="10" rx="5" fill="#8fa2f5"/>'
            '<path d="M-17,-24 q-10,4 -9,13 M17,-24 q12,-2 15,-12" fill="none" stroke="#dfe6ff" stroke-width="5.5" stroke-linecap="round"/>'
            '<rect x="-23" y="-72" width="46" height="35" rx="15" fill="#f4f6ff"/>'
            '<rect x="-17" y="-64" width="34" height="19" rx="9.5" fill="#151b3c"/>'
            '<circle cx="-7" cy="-54.500" r="3.800" fill="#6ff0e0"/><circle cx="8" cy="-54.500" r="3.800" fill="#6ff0e0"/>'
            '<path d="M0,-72 v-9" stroke="#dfe6ff" stroke-width="3.500" stroke-linecap="round"/>'
            '<circle cx="0" cy="-85" r="5" fill="#ffd45e"/></g>')


def label(x, y, s, size=20, anchor="middle", weight=600, color="#f1f4ff") -> str:
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" fill="{color}" '
            f'stroke="#0a0d20" stroke-width="5" stroke-opacity="0.75" stroke-linejoin="round" paint-order="stroke">{s}</text>')


def main() -> None:
    starts = [(-1.6, y) for y in np.linspace(-0.9, 7.6, 25)]
    lines = [trajectory(s) for s in starts]
    own = trajectory(AGENT)

    streams = [r for t in lines for r in runs(t[::4])]
    fronts = []
    for k in range(STEP, 780, STEP):
        row = [t[k] for t in lines if len(t) > k]
        for a, b in zip(row, row[1:]):
            if np.hypot(*(a - b)) < 0.75:                    # a hill has come between the two
                fronts += runs(np.linspace(a, b, 5), 0.025)

    gx, gy = (float(v) for v in project(*GOAL, height(*GOAL)))
    ax, ay = (float(v) for v in project(*AGENT, height(*AGENT)))
    hx, hy = (float(v) for v in project(HILLS[0][0], HILLS[0][1], height(*HILLS[0][:2])))
    stops = own[::STEP][1:]
    sx, sy = project(stops[:, 0], stops[:, 1], height(stops[:, 0], stops[:, 1]) + 0.04)
    all_streams = " ".join(d(r) for r in streams)
    own_runs = " ".join(d(r) for r in runs(own[::3], 0.04))

    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" role="img" aria-labelledby="t d">',
         '<title id="t">A GRL agent planning with ideal action operators</title>',
         '<desc id="d">A small robot stands in a night landscape of hills. From everywhere around it, glowing lines, the reinforcement field, flow around the '
         'hills and gather in a golden basin, the goal. The robot\'s own path, drawn brighter, is a sequence of steps, each labelled as one operator.</desc>',
         """<style>
  text { font-family: -apple-system, "Segoe UI", Helvetica, Arial, sans-serif; }
  .lights { stroke-dasharray: 0.1 78; animation: run 5s linear infinite; }
  .beat { animation: beat 3.2s ease-in-out infinite; }
  @keyframes run { from { stroke-dashoffset: 78.1; } to { stroke-dashoffset: 0; } }
  @keyframes beat { 50% { opacity: 0.55; } }
  @media (prefers-reduced-motion: reduce) { .lights, .beat { animation: none; } }
</style>""",
         f'''<defs>
  <clipPath id="frame"><rect width="{W}" height="{H}" rx="16"/></clipPath>
  <linearGradient id="sky" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#060815"/><stop offset="0.45" stop-color="#0b0f26"/><stop offset="1" stop-color="#10142f"/></linearGradient>
  <linearGradient id="go" gradientUnits="userSpaceOnUse" x1="0" y1="0" x2="{gx:.0f}" y2="0"><stop offset="0" stop-color="#8f6bff"/><stop offset="0.45" stop-color="#3fb4ff"/><stop offset="0.78" stop-color="#5ff0d8"/><stop offset="1" stop-color="#ffd45e"/></linearGradient>
  <radialGradient id="sun"><stop offset="0" stop-color="#ffe7a3" stop-opacity="0.95"/><stop offset="0.3" stop-color="#ffc84a" stop-opacity="0.5"/><stop offset="1" stop-color="#ffb02e" stop-opacity="0"/></radialGradient>
  <filter id="glow" x="-5%" y="-20%" width="110%" height="140%"><feGaussianBlur stdDeviation="5"/></filter>
  <filter id="soft" x="-5%" y="-20%" width="110%" height="140%"><feGaussianBlur stdDeviation="2.2"/></filter>
</defs>
<g clip-path="url(#frame)">
<rect width="{W}" height="{H}" fill="url(#sky)"/>''',
         '<g stroke-width="0.7" stroke-linejoin="round">', *ground(), "</g>",
         f'<path d="{" ".join(d(r) for r in fronts)}" fill="none" stroke="#c9d4ff" stroke-opacity="0.28" stroke-width="1.2"/>',
         '<g fill="none" stroke="url(#go)" stroke-linecap="round" stroke-linejoin="round">',
         f'<path d="{all_streams}" stroke-width="5" stroke-opacity="0.35" filter="url(#glow)"/>',
         f'<path d="{all_streams}" stroke-width="1.7" stroke-opacity="0.8"/>',
         f'<path class="lights" d="{all_streams}" stroke-width="5.5" filter="url(#soft)"/>',
         f'<path class="lights" d="{all_streams}" stroke="#ffffff" stroke-width="3.2"/>',
         "</g>",
         f'<ellipse class="beat" cx="{gx:.1f}" cy="{gy:.1f}" rx="120" ry="58" fill="url(#sun)"/>',
         f'<path d="{own_runs}" fill="none" stroke="#ffffff" stroke-opacity="0.55" stroke-width="10" stroke-linecap="round" filter="url(#glow)"/>',
         f'<path d="{own_runs}" fill="none" stroke="#ffffff" stroke-width="3.6" stroke-linecap="round" stroke-linejoin="round"/>']
    for x, y in list(zip(sx, sy))[:-1]:
        o.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="7" fill="#ffffff" stroke="#2a3470" stroke-width="2.5"/>')
    for r in (34, 56, 80):
        o.append(f'<ellipse cx="{ax:.1f}" cy="{ay:.1f}" rx="{r}" ry="{r * 0.42:.1f}" fill="none" stroke="#ffffff" stroke-opacity="{0.55 - r / 200:.2f}" stroke-width="1.6"/>')
    o += [robot(ax, ay, 1.12),
          label(18, ay + 42, "the agent, in state s₀", anchor="start"),
          *[label(sx[k], sy[k] + 32, f"s{'₁₂₃'[k]}") for k in range(3)],
          *[label((a + b) / 2, (c + e) / 2 - 15, f"Ô{n}", 24, color="#ffe08a")
            for n, a, b, c, e in zip("₁₂₃", [ax + 26, *sx], sx, [ay, *sy], sy)],
          label(gx + 6, gy + 58, "the goal"),
          label(60, 66, "the reinforcement field", 20, "start", color="#b9a6ff"),
          label(hx, hy - 16, "costly to cross", 17, weight=500, color="#d9c8f2"),
          label(W - 40, H - 62, "Action operators, one after another", 24, "end", 700), label(W - 40, H - 34, "each transforms the state, and together they make a plan", 18, "end", 450, "#c3cdf7"), "</g>", "</svg>\n"]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(o))
    print(OUT, f"{OUT.stat().st_size / 1024:.0f} KB; the agent takes {len(stops)} steps")


if __name__ == "__main__":
    main()
