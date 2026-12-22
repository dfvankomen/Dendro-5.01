#!/usr/bin/env python3
"""Tabulate Im(kappa_eff) per block row from block-operator spectrum files.

Input: `spec_<scheme>_bf<flag>.csv.gz` files with the columns
scheme,n,bflag,row,row_class,kappa,re_keff,im_keff, where
kappa_eff(i) = (D u)_i / (i u_i) for u_j = exp(i kappa j) and unit spacing. They
are written by scripts/analysis/block_wavenumber.py of the methods paper's
repository, not stored here.

Sign: for u_t + u_x = 0, row i alone gives |u_i| ~ exp(+Im(kappa_eff) t), so a
positive value is local growth. A single row does not decide the stability of
the block operator.

Usage: block_keff_imag.py --pw 3 spec_JTT6_bf0.csv.gz [more files]
"""

import argparse
import csv
import gzip
import math
from collections import defaultdict

SAMPLES = (0.25, 0.5, 0.75)  # kappa / pi
RESOLVED_TOL = 0.01  # |Re kappa_eff - kappa| <= 1 % of pi


def read_rows(path):
    """Return (scheme, n, {row: [(kappa, re, im), ...] sorted by kappa})."""
    rows, schemes, sizes = defaultdict(list), set(), set()
    with gzip.open(path, "rt") as f:
        for r in csv.DictReader(f):
            schemes.add(r["scheme"])
            sizes.add(int(r["n"]))
            rows[int(r["row"])].append(
                (float(r["kappa"]), float(r["re_keff"]), float(r["im_keff"])))
    if len(schemes) != 1 or len(sizes) != 1:
        raise ValueError(f"{path}: expected one scheme and one block size")
    return schemes.pop(), sizes.pop(), {k: sorted(v) for k, v in rows.items()}


def resolving_limit(samples):
    """Largest kappa up to which every sample meets RESOLVED_TOL."""
    limit = 0.0
    for kappa, re, _ in samples:
        if abs(re - kappa) > RESOLVED_TOL * math.pi:
            break
        limit = kappa
    return limit


def summarize(samples):
    """Im at SAMPLES, its extreme over the resolved range and over all kappa."""
    at = [min(samples, key=lambda s: abs(s[0] - q * math.pi))[2]
          for q in SAMPLES]
    limit = resolving_limit(samples)
    resolved = [s[2] for s in samples if s[0] <= limit] or [math.nan]
    return at, limit, max(resolved, key=abs), max((s[2] for s in samples),
                                                  key=abs)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("files", nargs="+")
    p.add_argument("--pw", type=int, required=True,
                   help="padding width; rows [pw, n-pw) are the block's output")
    args = p.parse_args()
    for path in args.files:
        scheme, n, rows = read_rows(path)
        print(f"\n{scheme}, n = {n}, active rows {args.pw}..{n - args.pw - 1}")
        print("| row | " + " | ".join(f"Im at {q}π" for q in SAMPLES)
              + " | resolving limit | extreme Im, resolved | extreme Im, all |")
        print("|" + "---|" * (len(SAMPLES) + 4))
        for row in range(args.pw, n - args.pw):
            at, limit, res, ext = summarize(rows[row])
            print(f"| {row} | " + " | ".join(f"{v:+.2e}" for v in at)
                  + f" | {limit / math.pi:.3f}π | {res:+.2e} | {ext:+.2e} |")


if __name__ == "__main__":
    main()
