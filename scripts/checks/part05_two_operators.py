"""Numerical checks for Action Operators Part 5 (the operator you mean and the one you build).

Run: python scripts/checks/part05_two_operators.py
"""
from __future__ import annotations

import numpy as np

rng = np.random.default_rng(0)


def check(name: str, ok: bool) -> None:
    """Print a pass/fail line and fail loudly on a broken claim."""
    print(f"{'PASS' if ok else 'FAIL'}  {name}")
    assert ok, name


def lift(s: np.ndarray) -> np.ndarray:
    """Encoder phi(x, y, b) = (x, y, cos b, sin b)."""
    x, y, b = s
    return np.array([x, y, np.cos(b), np.sin(b)])


def act(s: np.ndarray, dr: float, db: float) -> np.ndarray:
    """The action in the world: drive dr along the heading, then turn by db."""
    x, y, b = s
    return np.array([x + dr * np.cos(b), y + dr * np.sin(b), b + db])


def f(dr: float, db: float) -> np.ndarray:
    """The latent operator f = R(db) T(dr)."""
    T = np.eye(4)
    T[0, 2] = T[1, 3] = dr
    R = np.eye(4)
    R[2:, 2:] = [[np.cos(db), -np.sin(db)], [np.sin(db), np.cos(db)]]
    return R @ T


# 1. The square commutes exactly, at many states and actions, with one matrix per action.
worst = 0.0
for _ in range(2000):
    s = rng.normal(size=3) * [3, 3, np.pi]
    dr, db = rng.normal(size=2)
    worst = max(worst, np.abs(lift(act(s, dr, db)) - f(dr, db) @ lift(s)).max())
check("phi(O(s)) = f(phi(s)) for 2000 random states and actions", worst < 1e-12)

# 2. GRL0's navigator (no heading) is a pure shift, and shifts commute.
def shift(s: np.ndarray, dr: float, dth: float) -> np.ndarray:
    return s + dr * np.array([np.cos(dth), np.sin(dth)])


s = np.array([0.4, -1.0])
check("GRL0 shifts commute", np.allclose(shift(shift(s, 1.0, 0.3), 0.5, 2.0), shift(shift(s, 0.5, 2.0), 1.0, 0.3)))

# 3. With a heading, order matters: drive-then-turn twice in two orders lands in different places.
a, b = (1.0, np.pi / 2), (0.5, 0.0)
check("navigator with heading: order matters", not np.allclose(act(act(np.zeros(3), *a), *b), act(act(np.zeros(3), *b), *a)))

# 4. Rollout error bound: ||e_k|| <= sum_{j<k} ||A||^j max ||r_t||.
A = rng.normal(size=(4, 4)) * 0.5
r = rng.normal(size=(10, 4)) * 0.01
z, zhat = rng.normal(size=4), None
zhat = z.copy()
ok = True
for k in range(1, 11):
    z = A @ z + r[k - 1]
    zhat = A @ zhat
    bound = sum(np.linalg.norm(A, 2) ** j for j in range(k)) * np.linalg.norm(r, axis=1).max()
    ok &= np.linalg.norm(z - zhat) <= bound + 1e-12
check("compounded rollout error obeys the geometric bound", ok)

# 5. Koopman linearity on observables, for a nonlinear map s -> s^2.
F = lambda s: s**2
g, h = (lambda s: s + 1), (lambda s: 2 * s)
K = lambda obs: (lambda s: obs(F(s)))
xs = rng.normal(size=50)
check("K is linear in the observable", np.allclose(K(lambda s: g(s) + h(s))(xs), K(g)(xs) + K(h)(xs)))

print("all Part 5 checks passed")
