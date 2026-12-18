"""Exact D4-Quotient Sequence-Form Double-Oracle solver for Abrupt (and Classical)
3x3 Phantom Tic-Tac-Toe.

Exploits exact 8-fold D4 dihedral symmetry directly inside the LP:
  r_p = P_p y_p,  E_{p,sym} = Q_p E_p P_p,  A_sym = P_0^T A P_1
reducing both DO iterations and LP dimensions by ~8x while yielding an exact
D4-invariant Nash Equilibrium.
"""
from __future__ import annotations

import argparse
import time
from fractions import Fraction
from pathlib import Path
from typing import Tuple

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, csc_matrix, hstack

from solve_doefg import PtttOracle, build_treeplex_matrix

D4 = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8),
    (6, 3, 0, 7, 4, 1, 8, 5, 2),
    (8, 7, 6, 5, 4, 3, 2, 1, 0),
    (2, 5, 8, 1, 4, 7, 0, 3, 6),
    (2, 1, 0, 5, 4, 3, 8, 7, 6),
    (0, 3, 6, 1, 4, 7, 2, 5, 8),
    (6, 7, 8, 3, 4, 5, 0, 1, 2),
    (8, 5, 2, 7, 4, 1, 6, 3, 0),
)


def canon_hist(h: int) -> int:
    if h == 0:
        return 0
    evs = []
    t = h
    while t:
        evs.append(t & 31)
        t >>= 5
    evs.reverse()
    best = h
    for sym in range(1, 8):
        perm = D4[sym]
        out = 0
        for ev in evs:
            cell = (ev >> 1) - 1
            succ = ev & 1
            out = (out << 5) | (((perm[cell] + 1) << 1) | succ)
        if out < best:
            best = out
    return best


def canon_seq(info_hist: int, cell: int) -> Tuple[int, int]:
    """Canonical D4 representative of sequence (info_hist, cell)."""
    evs = []
    t = info_hist
    while t:
        evs.append(t & 31)
        t >>= 5
    evs.reverse()
    best = (info_hist, cell)
    for sym in range(1, 8):
        perm = D4[sym]
        out = 0
        for ev in evs:
            c = (ev >> 1) - 1
            succ = ev & 1
            out = (out << 5) | (((perm[c] + 1) << 1) | succ)
        cand = (out, perm[cell])
        if cand < best:
            best = cand
    return best


def build_d4_quotient(oracle: PtttOracle, lp_data):
    n_i0, n_i1, n_s0, n_s1, p0, p1, si0, si1, ps0, ps1, pv = lp_data
    E0 = build_treeplex_matrix(n_i0, n_s0, p0, si0)
    E1 = build_treeplex_matrix(n_i1, n_s1, p1, si1)
    A = coo_matrix((pv, (ps0, ps1)), shape=(n_s0, n_s1)).tocsc()

    Ps = []
    Qs = []
    n_orbs = []
    for p, n_i, n_s, si in ((0, n_i0, n_s0, si0), (1, n_i1, n_s1, si1)):
        # Infoset orbits (keep 1 representative row per orbit; row 0 is root r[0]=1)
        info_hists = [int(oracle.lib.oracle_info_hist(oracle.ptr, p, i)) for i in range(n_i)]
        seen_iorb = {}
        keep_rows = [0]
        for i, h in enumerate(info_hists):
            ch = canon_hist(h)
            if ch not in seen_iorb:
                seen_iorb[ch] = len(keep_rows)
                keep_rows.append(i + 1)
        Q = coo_matrix(
            (np.ones(len(keep_rows)), (np.arange(len(keep_rows)), keep_rows)),
            shape=(len(keep_rows), n_i + 1),
        ).tocsc()

        # Sequence orbits (seq 0 is empty sequence -> orbit 0)
        seq_orb = np.zeros(n_s, dtype=np.int32)
        orb_map = {(-1, -1): 0}
        for s in range(1, n_s):
            ih = info_hists[si[s]]
            cell = int(oracle.lib.oracle_seq_action(oracle.ptr, p, s))
            key = canon_seq(ih, cell)
            oid = orb_map.get(key)
            if oid is None:
                oid = len(orb_map)
                orb_map[key] = oid
            seq_orb[s] = oid
        n_orb = len(orb_map)
        P = coo_matrix(
            (np.ones(n_s), (np.arange(n_s), seq_orb)),
            shape=(n_s, n_orb),
        ).tocsc()
        Ps.append(P)
        Qs.append(Q)
        n_orbs.append(n_orb)

    E0_sym = (Qs[0] @ E0 @ Ps[0]).tocsc()
    E1_sym = (Qs[1] @ E1 @ Ps[1]).tocsc()
    A_sym = (Ps[0].T @ A @ Ps[1]).tocsc()
    return E0_sym, E1_sym, A_sym, Ps[0], Ps[1]


def solve_d4_lp(E0_sym, E1_sym, A_sym):
    n_r0, n_y0 = E0_sym.shape
    n_r1, n_y1 = E1_sym.shape
    c = np.zeros(n_y0 + n_r1, dtype=np.float64)
    c[n_y0] = -1.0
    A_eq = hstack([E0_sym, csc_matrix((n_r0, n_r1))], format="csc")
    b_eq = np.zeros(n_r0, dtype=np.float64)
    b_eq[0] = 1.0
    A_ub = hstack([-A_sym.T, E1_sym.T], format="csc")
    b_ub = np.zeros(n_y1, dtype=np.float64)
    bounds = [(0.0, None)] * n_y0 + [(None, None)] * n_r1
    res = linprog(
        c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds,
        method="highs-ds",
        options={"primal_feasibility_tolerance": 1e-10, "dual_feasibility_tolerance": 1e-10},
    )
    if not res.success:
        raise RuntimeError(f"D4 LP failed: {res.message}")
    v_lp = float(-res.fun)
    y0 = np.maximum(0.0, res.x[:n_y0])
    y1 = np.maximum(0.0, -res.ineqlin.marginals)
    return v_lp, y0, y1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--abrupt", action="store_true", default=True)
    parser.add_argument("--classical", action="store_true")
    parser.add_argument("--max-iters", type=int, default=1000)
    args = parser.parse_args()
    is_abrupt = not args.classical

    here = Path(__file__).parent
    oracle = PtttOracle(here / "libpttt_oracle.dylib", abrupt=is_abrupt)
    t0 = time.time()
    best_lb, best_ub = -1.0, 1.0

    for it in range(1, args.max_iters + 1):
        t_b0 = time.time()
        oracle.build()
        lp_data = oracle.get_lp_data()
        E0_sym, E1_sym, A_sym, P0, P1 = build_d4_quotient(oracle, lp_data)
        t_b = time.time() - t_b0

        t_l0 = time.time()
        v_lp, y0, y1 = solve_d4_lp(E0_sym, E1_sym, A_sym)
        r0 = np.asarray(P0 @ y0).ravel()
        r1 = np.asarray(P1 @ y1).ravel()
        t_l = time.time() - t_l0

        t_r0 = time.time()
        val0, a0, n0 = oracle.br(0, r1, add=True, sym_d4=True)
        val1, a1, n1 = oracle.br(1, r0, add=True, sym_d4=True)
        t_r = time.time() - t_r0

        best_lb = max(best_lb, -val1)
        best_ub = min(best_ub, val0)
        gap = best_ub - best_lb
        elapsed = time.time() - t0

        if it <= 15 or it % 10 == 0 or (a0 == 0 and a1 == 0) or gap <= 1e-9:
            print(
                f"it={it:3d} t={elapsed:6.1f}s | V_lp={v_lp:.12f} LB={best_lb:.10f} UB={best_ub:.10f} "
                f"gap={gap:.2e} | orbs=({E0_sym.shape[1]},{E1_sym.shape[1]}) "
                f"add=({a0},{a1}) dt(b={t_b:.2f},lp={t_l:.2f},br={t_r:.2f})",
                flush=True,
            )

        if (a0 == 0 and a1 == 0) or gap <= 1e-9:
            f_ub, _, _ = oracle.br(0, r1, add=False, sym_d4=False)
            f_v1, _, _ = oracle.br(1, r0, add=False, sym_d4=False)
            f_lb = -f_v1
            if f_ub - f_lb <= 1e-8:
                mode_name = "ABRUPT" if is_abrupt else "CLASSICAL"
                print(f"\n{mode_name} PTTT D4-QUOTIENT CONVERGED at it={it} in {elapsed:.2f}s!")
                print(f"  LB  = {f_lb:.15f}")
                print(f"  V*  = {v_lp:.15f}")
                print(f"  UB  = {f_ub:.15f}")
                print(f"  gap = {f_ub - f_lb:.3e}")
                for md in (100, 1000, 10000, 100000, 1000000, 10000000):
                    fr = Fraction(v_lp).limit_denominator(md)
                    print(f"  approx(denom<={md:8d}): {fr} (err={abs(v_lp - float(fr)):.3e})")
                break
    oracle.close()


if __name__ == "__main__":
    main()
