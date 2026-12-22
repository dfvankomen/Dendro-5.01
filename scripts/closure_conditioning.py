#!/usr/bin/env python3
"""Conditioning of the JTP6 boundary closure, with JTT6 for comparison.

Builds the implicit matrix P of P f' = Q f / h as create_P_from_diagonals does,
with the closure rows at both ends, and again with the interior stencil cut off
at the ends ("cut"), so the difference is the closure's contribution. Sizes for
element order 6: 13 (no wall), 10 (one wall), 7 (two walls).

  cond_2     2-norm condition number of P
  Skeel      || |P^-1| |P| ||_inf, unchanged by row scaling
  D error    max |D_float - D_exact|, D = P^-1 Q solved in double precision and
             in rational arithmetic

A second derivative that is exact to degree 7 on 7 nodes has a singular P: for
f = x (x-1) ... (x-6), Q f = 0 and so P f'' = 0 with f'' not zero.

Self-checks: every row of D is exact on polynomials up to the design degree,
and with --check-spectrum the JTT6 first derivative reproduces a stored
block-operator spectrum (written by scripts/analysis/block_wavenumber.py of the
methods paper's repository, not stored here).
"""

import argparse
import csv
import gzip
from fractions import Fraction as F

import numpy as np

# CITE: src/derivatives/impl_jonathantyler.cpp, create<scheme>Diagonals<order>.
# scheme -> derivative -> (P interior, P closure, Q interior, Q closure)
COEFFS = {
    "JTP6": {
        1: ([F(-1, 114), F(17, 57), F(1), F(17, 57), F(-1, 114)],
            [[F(1), F(5)], [F(1, 8), F(1), F(3, 4)]],
            [F(-15, 19), F(0), F(15, 19)],
            [[F(-197, 60), F(-5, 12), F(5), F(-5, 3), F(5, 12), F(-1, 20)],
             [F(-43, 96), F(-5, 6), F(9, 8), F(1, 6), F(-1, 96)]]),
        2: ([F(-1, 194), F(12, 97), F(1), F(12, 97), F(-1, 194)],
            [[F(1), F(11, 2), F(-131, 4)],
             [F(12, 97), F(1), F(-445, 194)]],
            [F(120, 97), F(-240, 97), F(120, 97)],
            [[F(177, 16), F(-507, 8), F(783, 8), F(-201, 4), F(81, 16),
              F(-3, 8)],
             [F(51851, 34920), F(-11397, 1940), F(2931, 388), F(-5987, 1746),
              F(207, 776), F(3, 1940), F(-31, 8730)]]),
    },
    "JTT6": {
        1: ([F(1, 3), F(1), F(1, 3)],
            [[F(1), F(5)], [F(1, 8), F(1), F(3, 4)]],
            [F(-1, 36), F(-7, 9), F(0), F(7, 9), F(1, 36)],
            [[F(-197, 60), F(-5, 12), F(5), F(-5, 3), F(5, 12), F(-1, 20)],
             [F(-43, 96), F(-5, 6), F(9, 8), F(1, 6), F(-1, 96)]]),
        2: ([F(2, 11), F(1), F(2, 11)],
            [[F(1), F(126, 11)], [F(2, 11), F(1), F(-131, 22)]],
            [F(3, 44), F(12, 11), F(-51, 22), F(12, 11), F(3, 44)],
            [[F(13097, 990), F(-2943, 110), F(573, 44), F(167, 99),
              F(-18, 11), F(57, 110), F(-131, 1980)],
             [F(177, 88), F(-507, 44), F(783, 44), F(-201, 22), F(81, 88),
              F(-3, 44)]]),
    },
}
SIZES = (13, 10, 7)


def assemble(interior, closure, n, parity):
    """n x n matrix with the closure rows at the top and mirrored below."""
    half = len(interior) // 2
    m = [[F(0)] * n for _ in range(n)]
    for i in range(n):
        for k, c in enumerate(interior):
            if 0 <= i + k - half < n:
                m[i][i + k - half] = c
    for i, row in enumerate(closure):
        m[i] = row + [F(0)] * (n - len(row))
        m[n - 1 - i] = [parity * c for c in reversed(m[i])]
    return m


def solve_exact(a, b):
    """Solve a x = b by Gauss-Jordan on rationals; None if a is singular."""
    n = len(a)
    m = [ra + rb for ra, rb in zip(a, b)]
    for c in range(n):
        piv = next((r for r in range(c, n) if m[r][c] != 0), None)
        if piv is None:
            return None
        m[c], m[piv] = m[piv], m[c]
        m[c] = [v / m[c][c] for v in m[c]]
        for r in range(n):
            if r != c and m[r][c] != 0:
                f = m[r][c]
                m[r] = [x - f * y for x, y in zip(m[r], m[c])]
    return [row[n:] for row in m]


def to_float(m):
    return np.array([[float(v) for v in row] for row in m])


def check_exactness(d, deriv, degree):
    """Raise unless D differentiates x^0..x^degree exactly in every row."""
    n = len(d)
    for q in range(degree + 1):
        for i in range(n):
            got = sum(d[i][j] * F(j) ** q for j in range(n))
            fac = F(1)
            for k in range(deriv):
                fac *= q - k
            want = fac * F(i) ** (q - deriv) if q >= deriv else F(0)
            if got != want:
                raise AssertionError(f"row {i} is not exact on x^{q}")


def measures(p):
    """(cond_2, Skeel condition number, ||P^-1||_inf)."""
    a = to_float(p)
    inv = np.linalg.inv(a)
    return (np.linalg.cond(a, 2),
            np.linalg.norm(np.abs(inv) @ np.abs(a), np.inf),
            np.linalg.norm(inv, np.inf))


def spectrum_mismatch(path):
    """Largest |kappa_eff - stored| over every row of a JTT6 spectrum file."""
    with gzip.open(path, "rt") as f:
        rows = list(csv.DictReader(f))
    if {(r["scheme"], r["bflag"]) for r in rows} != {("JTT6", "0")}:
        raise ValueError(f"{path}: expected the JTT6 bflag 0 spectrum")
    n = int(rows[0]["n"])
    pi, pc, qi, qc = COEFFS["JTT6"][1]
    d = to_float(solve_exact(assemble(pi, pc, n, 1), assemble(qi, qc, n, -1)))
    worst = 0.0
    for r in rows:
        kappa, i = float(r["kappa"]), int(r["row"])
        keff = d[i] @ np.exp(1j * kappa * (np.arange(n) - i)) / 1j
        worst = max(worst, abs(keff - complex(float(r["re_keff"]),
                                              float(r["im_keff"]))))
    return worst


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--check-spectrum", metavar="CSV_GZ",
                   help="stored spec_JTT6_bf0.csv.gz to reproduce")
    args = p.parse_args()
    if args.check_spectrum:
        worst = spectrum_mismatch(args.check_spectrum)
        print(f"JTT6 spectrum: largest mismatch {worst:.1e}\n")
        if worst > 1e-8:
            raise SystemExit("the assembly does not reproduce the spectrum")

    print("| scheme | derivative | n | cond_2 | cut | Skeel | cut "
          "| inf-norm of P^-1 | cut | D error | largest D entry |")
    print("|" + "---|" * 11)
    for scheme, derivs in COEFFS.items():
        for deriv, (pi, pc, qi, qc) in derivs.items():
            for n in SIZES:
                pm = assemble(pi, pc, n, 1)
                qm = assemble(qi, qc, n, (-1) ** deriv)
                exact = solve_exact(pm, qm)
                if exact is None:
                    print(f"| {scheme} | {deriv} | {n} | singular |"
                          + " |" * 7)
                    continue
                check_exactness(exact, deriv, 5 + deriv)
                d = np.linalg.solve(to_float(pm), to_float(qm))
                ref = to_float(exact)
                c2, sk, inv = measures(pm)
                c2c, skc, invc = measures(assemble(pi, [], n, 1))
                print(f"| {scheme} | {deriv} | {n} | {c2:.1f} | {c2c:.1f} "
                      f"| {sk:.1f} | {skc:.1f} | {inv:.1f} | {invc:.1f} "
                      f"| {np.abs(d - ref).max():.1e} | {np.abs(ref).max():.1f} |")


if __name__ == "__main__":
    main()
