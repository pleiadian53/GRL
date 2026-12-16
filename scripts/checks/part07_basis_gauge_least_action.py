"""Numerical checks for Action Operators Part 7 (basis, gauge and least action).

Run: python scripts/checks/part07_basis_gauge_least_action.py
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import expm

rng = np.random.default_rng(0)


def check(name: str, ok: bool) -> None:
    """Print a pass/fail line and fail loudly on a broken claim."""
    print(f"{'PASS' if ok else 'FAIL'}  {name}")
    assert ok, name


def bracket(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    return X @ Y - Y @ X


D, m = 6, 4
B = rng.normal(size=(m, D, D))
alpha, beta = rng.normal(size=m), rng.normal(size=m)
gen = lambda c, basis: np.einsum("i,ijk->jk", c, basis)

# 1. Bracket confinement: [M_A, M_B] = sum_ij a_i b_j [B_i, B_j].
MA, MB = gen(alpha, B), gen(beta, B)
conf = sum(alpha[i] * beta[j] * bracket(B[i], B[j]) for i in range(m) for j in range(m))
check("[M_A, M_B] lies in span of pairwise basis brackets", np.allclose(bracket(MA, MB), conf))

# 2. Gauge freedom: B -> B S (mixing), alpha -> S^{-1} alpha leaves M unchanged.
S = rng.normal(size=(m, m)) + 3 * np.eye(m)
B_new = np.einsum("ji,jkl->ikl", S, B)          # B'_i = sum_j S_ji B_j
alpha_new = np.linalg.solve(S, alpha)
check("gauge transformation leaves M unchanged", np.allclose(gen(alpha_new, B_new), MA))
check("individual basis elements change under the gauge", not np.allclose(B_new[0], B[0]))
check("brackets of generators are gauge invariant", np.allclose(bracket(gen(alpha_new, B_new), gen(np.linalg.solve(S, beta), B_new)), bracket(MA, MB)))

# 3. The penalty trap: (cB, alpha/c) gives the same M with ||alpha/c|| -> 0.
for c in [10.0, 1e3]:
    check(f"rescaling basis by {c:g} keeps M, shrinks ||alpha|| by {c:g}", np.allclose(gen(alpha / c, c * B), MA))

# 4. With a Frobenius-orthonormal basis, ||M||_F = ||alpha||.
Q, _ = np.linalg.qr(rng.normal(size=(D * D, m)))
B_on = Q.T.reshape(m, D, D)
check("orthonormal basis: ||M||_F = ||alpha||", np.isclose(np.linalg.norm(gen(alpha, B_on)), np.linalg.norm(alpha)))

# 5. Navigator: ||v B_d + w B_t||_F^2 = 2 (v^2 + w^2).
Bd = np.zeros((4, 4)); Bd[0, 2] = Bd[1, 3] = 1
Bt = np.zeros((4, 4)); Bt[3, 2], Bt[2, 3] = 1, -1
v, w = 1.3, -0.4
check("navigator energy is 2 (v^2 + w^2)", np.isclose(np.linalg.norm(v * Bd + w * Bt) ** 2, 2 * (v**2 + w**2)))
check("navigator basis is Frobenius-orthogonal", np.isclose(np.sum(Bd * Bt), 0))

# 6. Kinetic energy: E||Mz||^2 = tr(M Sigma M^T); = ||M||_F^2 for standardized z.
M = rng.normal(size=(D, D))
L = rng.normal(size=(D, D)); Sigma = L @ L.T
Z = rng.multivariate_normal(np.zeros(D), Sigma, size=400_000)
emp = np.mean(np.sum((Z @ M.T) ** 2, axis=1))
check("E||Mz||^2 = tr(M Sigma M^T) (Monte Carlo, 1%)", abs(emp / np.trace(M @ Sigma @ M.T) - 1) < 0.01)
check("standardized latents: tr(M I M^T) = ||M||_F^2", np.isclose(np.trace(M @ M.T), np.linalg.norm(M) ** 2))

# 7. Part 2 §4.2 with squared energy fails; the failure is the alignment term.
def aug(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    X = np.eye(len(b) + 1); X[:-1, :-1] = A; X[:-1, -1] = b; return X


def E_sq(X: np.ndarray) -> float:
    return float(np.linalg.norm(X - np.eye(len(X))) ** 2)


b1 = np.array([1.0, 0.0]); I2 = np.eye(2)
S1 = aug(I2, b1)
check("two equal unit shifts: E(composite) = 4 > 1 + 1 + 1", np.isclose(E_sq(S1 @ S1), 4) and E_sq(S1 @ S1) > E_sq(S1) * 2 + E_sq(S1) ** 2)
b2 = rng.normal(size=2); b3 = rng.normal(size=2)
lhs = E_sq(aug(I2, b3) @ aug(I2, b2))
check("shifts: E(composite) = E1 + E2 + 2<b1,b2> exactly", np.isclose(lhs, b2 @ b2 + b3 @ b3 + 2 * b2 @ b3))
check("opposite shifts cancel: E(composite) = 0", np.isclose(E_sq(aug(I2, -b2) @ aug(I2, b2)), 0))

# 8. Corrected statements. d(A) = ||A - I|| (Frobenius, submultiplicative):
#    d(A2 A1) <= d1 + d2 + d1 d2, i.e. l(A) = log(1 + d(A)) is subadditive.
viol = 0
for _ in range(20_000):
    A1 = aug(np.eye(4) + rng.uniform(0, 2) * rng.normal(size=(4, 4)), rng.uniform(0, 2) * rng.normal(size=4))
    A2 = aug(np.eye(4) + rng.uniform(0, 2) * rng.normal(size=(4, 4)), rng.uniform(0, 2) * rng.normal(size=4))
    d = lambda X: np.linalg.norm(X - np.eye(5))
    if np.log1p(d(A2 @ A1)) > np.log1p(d(A1)) + np.log1p(d(A2)) + 1e-9:
        viol += 1
check("log(1 + ||A - I||) is subadditive under composition (20000 draws)", viol == 0)

#    Plans: ||prod e^{M_k} - I|| <= exp(sum ||M_k||) - 1 and log(1 + ||e^M - I||) <= ||M||.
viol = 0
for _ in range(3000):
    Ms = [rng.normal(size=(4, 4)) * rng.uniform(0, 0.8) for _ in range(5)]
    P = np.eye(4)
    for Mk in Ms:
        P = expm(Mk) @ P
    if np.linalg.norm(P - np.eye(4)) > np.exp(sum(np.linalg.norm(Mk) for Mk in Ms)) - 1 + 1e-9:
        viol += 1
check("plan bound ||prod e^{M_k} - I|| <= exp(sum ||M_k||) - 1 (3000 plans)", viol == 0)
check("median generator norm 12 makes the bound vacuous (e^12 > 1e5)", np.exp(12) > 1e5)

# 9. Modes. Affine maps preserve the number of density modes; a nonlinear invertible map
#    can create them; a mixture of two affine maps can split one population.
xs = np.linspace(-12, 12, 200_001)
p = np.exp(-xs**2 / (2 * 4.0**2))                       # one mode, N(0, 4^2)
def n_modes(y: np.ndarray, dens: np.ndarray) -> int:
    d = np.diff(dens)
    return int(np.sum((d[:-1] > 0) & (d[1:] <= 0)))
y_aff = 2.0 * xs + 1.0
check("affine map of a unimodal density stays unimodal", n_modes(y_aff, p / 2.0) == 1)
f = lambda x: x + 0.95 * np.sin(x)                      # f' = 1 + 0.95 cos x > 0: invertible
fp = 1 + 0.95 * np.cos(xs)
check("x + 0.95 sin x is strictly increasing (invertible)", np.all(fp > 0))
check("its pushforward of a unimodal density has several modes", n_modes(f(xs), p / fp) > 1)
# Each individual of N(0, 1) is sent by z -> 0.3 z - 3 or z -> 0.3 z + 3 with probability 1/2.
gauss = lambda x, mu, sd: np.exp(-(x - mu) ** 2 / (2 * sd**2)) / sd
mix = 0.5 * gauss(xs, -3, 0.3) + 0.5 * gauss(xs, 3, 0.3)
check("a 50/50 mixture of two affine maps splits one population in two", n_modes(xs, mix) == 2)

print("all Part 7 checks passed")
