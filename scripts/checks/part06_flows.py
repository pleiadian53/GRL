"""Numerical checks for Action Operators Part 6 (actions as flows, why exp(M)).

Every claim in Part 6 that can be checked by computation is checked here.
Run: python scripts/checks/part06_flows.py
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import expm, logm

rng = np.random.default_rng(0)


def check(name: str, ok: bool) -> None:
    """Print a pass/fail line and fail loudly on a broken claim."""
    print(f"{'PASS' if ok else 'FAIL'}  {name}")
    assert ok, name


def lift(s: np.ndarray) -> np.ndarray:
    """Part 5's encoder for the navigator with heading: (x, y, cos b, sin b)."""
    x, y, b = s
    return np.array([x, y, np.cos(b), np.sin(b)])


# Generators of the navigator in lifted coordinates.
B_drive = np.zeros((4, 4))
B_drive[0, 2] = B_drive[1, 3] = 1.0
B_turn = np.zeros((4, 4))
B_turn[3, 2], B_turn[2, 3] = 1.0, -1.0
I4 = np.eye(4)

# 1. T(dr) = exp(dr B_drive) = I + dr B_drive (B_drive is nilpotent); R(db) = exp(db B_turn).
dr, db = 0.8, 0.5
check("B_drive is nilpotent", np.allclose(B_drive @ B_drive, 0))
check("T(dr) = exp(dr B_drive) = I + dr B_drive", np.allclose(expm(dr * B_drive), I4 + dr * B_drive))
R = np.eye(4)
R[2:, 2:] = [[np.cos(db), -np.sin(db)], [np.sin(db), np.cos(db)]]
check("R(db) = exp(db B_turn)", np.allclose(expm(db * B_turn), R))

# 2. Driving at speed v while turning at rate w for unit time is exp(v B_drive + w B_turn).
def unicycle(s: np.ndarray, v: float, w: float, n: int = 200_000) -> np.ndarray:
    x, y, b = s
    dt = 1.0 / n
    for _ in range(n):
        x, y, b = x + v * np.cos(b) * dt, y + v * np.sin(b) * dt, b + w * dt
    return np.array([x, y, b])


s0, v, w = np.array([0.3, -0.2, 0.7]), 1.3, 0.9
arc = expm(v * B_drive + w * B_turn) @ lift(s0)
check("exp(v B_drive + w B_turn) is the unicycle arc", np.allclose(arc, lift(unicycle(s0, v, w)), atol=1e-4))
check("move-then-turn differs from the arc", not np.allclose(expm(w * B_turn) @ expm(v * B_drive), expm(v * B_drive + w * B_turn)))

# 3. Semigroup and repetition: exp((t+u)M) = exp(tM) exp(uM); exp(M)^k = exp(kM); half steps.
M = rng.normal(size=(5, 5)) * 0.4
check("exp((t+u)M) = exp(tM) exp(uM)", np.allclose(expm(1.7 * M), expm(0.4 * M) @ expm(1.3 * M)))
check("exp(M)^7 = exp(7M)", np.allclose(np.linalg.matrix_power(expm(M), 7), expm(7 * M)))
check("exp(M/2)^2 = exp(M)", np.allclose(expm(M / 2) @ expm(M / 2), expm(M)))
check("exp(M) exp(-M) = I", np.allclose(expm(M) @ expm(-M), np.eye(5)))

# 4. Affine flow z' = Mz + b: time-one map is z -> e^M z + phi1(M) b, phi1(M) = sum M^k/(k+1)!,
#    which is the exponential of the augmented matrix [[M, b], [0, 0]]. Works for singular M.
def phi1_series(M: np.ndarray, terms: int = 40) -> np.ndarray:
    from math import factorial
    out, power = np.zeros_like(M), np.eye(len(M))
    for k in range(terms):
        out = out + power / factorial(k + 1)
        power = power @ M
    return out


b = rng.normal(size=5)
aug = np.zeros((6, 6))
aug[:5, :5], aug[:5, 5] = M, b
E = expm(aug)
check("exp([[M,b],[0,0]]) = [[e^M, phi1(M) b],[0,1]]", np.allclose(E[:5, :5], expm(M)) and np.allclose(E[:5, 5], phi1_series(M) @ b))
check("phi1(M) = M^-1 (e^M - I) when M is invertible", np.allclose(phi1_series(M), np.linalg.solve(M, expm(M) - np.eye(5))))
check("phi1 of the nilpotent B_drive is I + B_drive/2", np.allclose(phi1_series(B_drive), I4 + B_drive / 2))
check("pure shift: M = 0 gives z -> z + b", np.allclose(phi1_series(np.zeros((5, 5))) @ b, b))

# 5. Spectrum: eig(exp M) = exp(eig M). Skew -> rotation; symmetric -> SPD stretch.
ev = np.sort_complex(np.linalg.eigvals(expm(M)))
check("eig(exp M) = exp(eig M)", np.allclose(ev, np.sort_complex(np.exp(np.linalg.eigvals(M)))))
S = rng.normal(size=(5, 5))
K, Sym = S - S.T, S + S.T
Q = expm(K)
check("skew M gives an orthogonal map with det 1", np.allclose(Q.T @ Q, np.eye(5)) and np.isclose(np.linalg.det(Q), 1))
check("symmetric M gives a symmetric positive-definite map", np.allclose(expm(Sym), expm(Sym).T) and np.all(np.linalg.eigvalsh(expm(Sym)) > 0))

# 6. Linear Hamiltonian flow: H = z^T S z / 2 with S symmetric, M = J S, exp(M) is symplectic
#    and conserves H along the flow.
n = 2
J = np.block([[np.zeros((n, n)), np.eye(n)], [-np.eye(n), np.zeros((n, n))]])
S_h = rng.normal(size=(2 * n, 2 * n))
S_h = S_h + S_h.T
A_h = expm(0.7 * J @ S_h)
check("exp(J S) is symplectic: A^T J A = J", np.allclose(A_h.T @ J @ A_h, J))
z0 = rng.normal(size=2 * n)
check("exp(J S) conserves H = z^T S z / 2", np.isclose(z0 @ S_h @ z0, (A_h @ z0) @ S_h @ (A_h @ z0)))

# 7. Limits. det exp(M) = exp(tr M) > 0; exp is not injective; not every A with det > 0 has a real log.
check("det exp(M) = exp(tr M)", np.isclose(np.linalg.det(expm(M)), np.exp(np.trace(M))))
check("exp(2 pi B_turn) = I although 2 pi B_turn != 0", np.allclose(expm(2 * np.pi * B_turn), I4))
A_bad = np.diag([-1.0, -2.0])  # det = 2 > 0, but no real logarithm
L = logm(A_bad)
check("diag(-1,-2) has det > 0 yet its principal log is not real", np.abs(np.imag(L)).max() > 1e-6)
A_rot = expm(np.pi * np.array([[0.0, -1.0], [1.0, 0.0]]))
check("-I in 2D is exp of a real matrix (rotation by pi)", np.allclose(A_rot, -np.eye(2)))
check("diag(-1,-2) is a product of two real exponentials", np.allclose(
    expm(np.pi * np.array([[0.0, -1.0], [1.0, 0.0]])) @ expm(np.diag([0.0, np.log(2.0)])), A_bad))

# 8. Norm bounds used in Part 7: ||e^M|| <= e^{||M||}, ||e^M - I|| <= e^{||M||} - 1.
worst = 0.0
for _ in range(5000):
    Mx = rng.normal(size=(4, 4)) * rng.uniform(0, 2)
    nM = np.linalg.norm(Mx, 2)
    worst = max(worst, np.linalg.norm(expm(Mx), 2) - np.exp(nM), np.linalg.norm(expm(Mx) - np.eye(4), 2) - (np.exp(nM) - 1))
check("||e^M|| <= e^||M|| and ||e^M - I|| <= e^||M|| - 1 (5000 draws)", worst <= 1e-9)

print("all Part 6 checks passed")
