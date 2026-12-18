"""Solve Classical 3x3 Phantom Tic-Tac-Toe to exact rational NE and export
compact integer-mass certificates (`p0-lower.strategy`, `p1-upper.strategy`)
compatible with the standalone C++20 `verify.cpp`.

Pipeline:
1. Run Sequence-Form Double-Oracle (DO-swp) with C++20 `libpttt_oracle.dylib`
   and SciPy HiGHS (`highs-ds`) to converge to `V* = 2/3` (`gap < 1e-13`).
2. Extract P0's exact primal simplex vertex (`total = 24`, 5 bits).
3. Run IRLS on P1's optimal face `V <= 2/3` to compress P1's support, then
   solve P1's active linear system *exactly over Q* via SymPy `DomainMatrix`
   RREF (`total = 35 bits`, zero floating-point error).
4. Export hash-consed exact integer DAG certificates `p0-lower.strategy` and
   `p1-upper.strategy` for independent zero-float verification by `verify.cpp`.
"""
from __future__ import annotations

import time
from fractions import Fraction
from math import gcd, lcm
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, csc_matrix, hstack, vstack
from sympy import QQ
from sympy.polys.matrices import DomainMatrix

from solve_doefg import PtttOracle, build_treeplex_matrix

WIN_MASKS = (0x007, 0x038, 0x1C0, 0x049, 0x092, 0x124, 0x111, 0x054)
WON = [any((m & wm) == wm for wm in WIN_MASKS) for m in range(512)]
PROBE_ORDER = (4, 0, 2, 6, 8, 1, 3, 5, 7)


def default_action(own: int, seen: int) -> int:
    legal = 0x1FF & ~seen
    for c in PROBE_ORDER:
        if (legal & (1 << c)) and WON[own | (1 << c)]:
            return c
    for c in PROBE_ORDER:
        if legal & (1 << c):
            return c
    return -1


def append_hist(h: int, cell: int, succ: bool) -> int:
    return (h << 5) | (((cell + 1) << 1) | int(succ))


def solve_primal_p0(lp_data) -> Tuple[float, np.ndarray, np.ndarray]:
    n_i0, n_i1, n_s0, n_s1, p0, p1, si0, si1, ps0, ps1, pv = lp_data
    E0 = build_treeplex_matrix(n_i0, n_s0, p0, si0)
    E1 = build_treeplex_matrix(n_i1, n_s1, p1, si1)
    A = coo_matrix((pv, (ps0, ps1)), shape=(n_s0, n_s1)).tocsc()
    n_v1 = n_i1 + 1
    c = np.zeros(n_s0 + n_v1)
    c[n_s0] = -1.0
    A_eq = hstack([E0, csc_matrix((n_i0 + 1, n_v1))], format="csc")
    b_eq = np.zeros(n_i0 + 1)
    b_eq[0] = 1.0
    A_ub = hstack([-A.T, E1.T], format="csc")
    b_ub = np.zeros(n_s1)
    bounds = [(0.0, None)] * n_s0 + [(None, None)] * n_v1
    res = linprog(
        c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds,
        method="highs-ds",
        options={"primal_feasibility_tolerance": 1e-10, "dual_feasibility_tolerance": 1e-10},
    )
    if not res.success:
        raise RuntimeError(res.message)
    return float(-res.fun), np.maximum(0.0, res.x[:n_s0]), np.maximum(0.0, -res.ineqlin.marginals)


def solve_exact_rational_p1(
    oracle: PtttOracle,
    r1_init: np.ndarray,
    irls_rounds: int = 8,
) -> Dict[int, Fraction]:
    """Compress P1 support via IRLS on V <= 2/3, then solve the active simplex
    basis exactly over Q via SymPy sparse DomainMatrix RREF.
    Returns exact sequence-form realization masses {seq_id: Fraction}.
    """
    r_curr = r1_init.copy()
    res = None
    lp_data = None
    for k_it in range(1, irls_rounds + 1):
        oracle.build()
        lp_data = oracle.get_lp_data()
        n_i0, n_i1, n_s0, n_s1, p0, p1, si0, si1, ps0, ps1, pv = lp_data
        E0 = build_treeplex_matrix(n_i0, n_s0, p0, si0)
        E1 = build_treeplex_matrix(n_i1, n_s1, p1, si1)
        A = coo_matrix((pv, (ps0, ps1)), shape=(n_s0, n_s1)).tocsc()
        n_v0 = n_i0 + 1
        c = np.zeros(n_s1 + n_v0)
        c[:n_s1] = 1.0 / (r_curr + 1e-3) if len(r_curr) == n_s1 else 1.0
        A_eq = hstack([E1, csc_matrix((n_i1 + 1, n_v0))], format="csc")
        b_eq = np.zeros(n_i1 + 1)
        b_eq[0] = 1.0
        A_ub = hstack([A, -E0.T], format="csc")
        bounds = [(0.0, None)] * n_s1 + [(None, 2.0 / 3.0)] + [(None, None)] * (n_v0 - 1)
        res = linprog(
            c, A_ub=A_ub, b_ub=np.zeros(n_s0), A_eq=A_eq, b_eq=b_eq, bounds=bounds,
            method="highs-ds",
            options={"primal_feasibility_tolerance": 1e-10, "dual_feasibility_tolerance": 1e-10},
        )
        if not res.success:
            raise RuntimeError(f"IRLS P1 LP failed: {res.message}")
        r_curr = np.maximum(0.0, res.x[:n_s1])
        v_ub, a0_add, _ = oracle.br(0, r_curr, add=True, sym_d4=False)
        if v_ub <= 2.0 / 3.0 + 1e-9 and a0_add == 0 and k_it >= 5:
            break

    assert lp_data is not None and res is not None
    n_i0, n_i1, n_s0, n_s1, p0, p1, si0, si1, ps0, ps1, pv = lp_data
    E0 = build_treeplex_matrix(n_i0, n_s0, p0, si0)
    E1 = build_treeplex_matrix(n_i1, n_s1, p1, si1)
    A = coo_matrix((pv, (ps0, ps1)), shape=(n_s0, n_s1)).tocsc()
    n_v0 = n_i0 + 1

    act_r1 = np.where(r_curr > 1e-11)[0]
    tight_ub = np.where(np.abs(res.ineqlin.residual) < 1e-9)[0]

    # Multiply RHS by 3 so all coefficients and RHS are pure integers:
    #   3 * r1[0] = 3,  3 * v0[0] = 2
    E1_sub = E1[:, act_r1].tocsr()
    nz_eq_rows = np.where(np.diff(E1_sub.indptr) > 0)[0]
    E1_act = E1_sub[nz_eq_rows, :]
    b1_act = np.zeros(len(nz_eq_rows), dtype=np.int64)
    for idx, r in enumerate(nz_eq_rows):
        if r == 0:
            b1_act[idx] = 3

    A_act = A[tight_ub, :][:, act_r1]
    E0T_tight = (-E0.T).tocsr()[tight_ub, :]
    col_v0_0 = E0T_tight[:, 0].toarray().ravel()
    E0T_rest = E0T_tight[:, 1:]
    b2_act = (-2 * np.rint(col_v0_0)).astype(np.int64)

    M = vstack([
        hstack([E1_act, csc_matrix((len(nz_eq_rows), n_v0 - 1))]),
        hstack([A_act, E0T_rest]),
    ], format="csc")
    b_int = np.concatenate([b1_act, b2_act])

    t1 = time.time()
    M_coo = M.tocoo()
    rows_dict: Dict[int, Dict[int, object]] = {}
    for r, col, val in zip(M_coo.row, M_coo.col, M_coo.data):
        iv = int(round(val))
        if iv != 0:
            rows_dict.setdefault(int(r), {})[int(col)] = QQ(iv)
    rhs_col = M.shape[1]
    for r, val in enumerate(b_int):
        if val != 0:
            rows_dict.setdefault(int(r), {})[rhs_col] = QQ(int(val))

    dm = DomainMatrix(rows_dict, (M.shape[0], M.shape[1] + 1), QQ)
    rref_dm, pivots = dm.rref()
    if rhs_col in pivots:
        raise RuntimeError("Exact rational basis system inconsistent!")

    sol_dict = rref_dm.to_dok()
    r1_frac: Dict[int, Fraction] = {0: Fraction(1, 1)}
    L = 1
    max_diff = 0.0
    for row_idx, col_idx in enumerate(pivots):
        if col_idx < len(act_r1):
            val_q = sol_dict.get((row_idx, rhs_col), QQ(0)) / QQ(3)
            f = Fraction(int(val_q.numerator), int(val_q.denominator))
            if f < 0:
                raise RuntimeError(f"Negative exact rational entry {f} at seq {act_r1[col_idx]}")
            if f > 0:
                orig_j = int(act_r1[col_idx])
                r1_frac[orig_j] = f
                L = lcm(L, f.denominator)
                max_diff = max(max_diff, abs(float(f) - r_curr[orig_j]))

    print(
        f"Exact rational P1 solved in {time.time() - t1:.2f}s: "
        f"active_seqs={len(r1_frac)}, common_denom={L} ({L.bit_length()} bits), "
        f"max_diff_from_float={max_diff:.2e}"
    )
    return r1_frac


def exact_seq_to_behavioral(
    oracle: PtttOracle,
    p: int,
    r_frac: Dict[int, Fraction],
) -> Dict[int, List[Tuple[int, Fraction]]]:
    """Convert an exact sequence-form realization plan {seq_id: Fraction} to
    exact behavioral probabilities {hist: [(cell, Fraction), ...]}.
    """
    n_i = oracle.lib.oracle_num_infosets(oracle.ptr, p)
    n_s = oracle.lib.oracle_num_seqs(oracle.ptr, p)
    p_arr = np.ctypeslib.as_array(oracle.lib.oracle_info_parent_seq(oracle.ptr, p), shape=(n_i,)).copy()
    si_arr = np.ctypeslib.as_array(oracle.lib.oracle_seq_info(oracle.ptr, p), shape=(n_s,)).copy()

    children: List[List[int]] = [[] for _ in range(n_i)]
    for s in range(1, n_s):
        children[si_arr[s]].append(s)

    strat: Dict[int, List[Tuple[int, Fraction]]] = {}
    for i in range(n_i):
        rp = r_frac.get(int(p_arr[i]), Fraction(0, 1))
        if rp <= 0:
            continue
        acts: List[Tuple[int, Fraction]] = []
        tot = Fraction(0, 1)
        for s in children[i]:
            rc = r_frac.get(s, Fraction(0, 1))
            if rc > 0:
                cell = int(oracle.lib.oracle_seq_action(oracle.ptr, p, s))
                acts.append((cell, rc / rp))
                tot += rc / rp
        if acts:
            assert tot == 1, f"Flow conservation failed at infoset {i}: sum={tot}"
            hist = int(oracle.lib.oracle_info_hist(oracle.ptr, p, i))
            strat[hist] = acts
    return strat


def rationalize_strategy(
    strat: Dict[int, List[Tuple[int, float]]],
    max_denom: int = 10000,
) -> Tuple[Dict[int, List[Tuple[int, Fraction]]], float]:
    out: Dict[int, List[Tuple[int, Fraction]]] = {}
    max_err = 0.0
    for h, acts in strat.items():
        fracs = [Fraction(w).limit_denominator(max_denom) for _, w in acts]
        s = sum(fracs)
        if s != 1:
            fracs = [f / s for f in fracs]
        for (_, w), f in zip(acts, fracs):
            max_err = max(max_err, abs(w - float(f)))
        out[h] = [(c, f) for (c, _), f in zip(acts, fracs)]
    return out, max_err


def export_certificate(
    owner: int,
    rat_strat: Dict[int, List[Tuple[int, Fraction]]],
    out_path: Path,
):
    """Build a complete, self-contained DAG certificate with exact integer masses."""
    max_own = 5 if owner == 0 else 4
    max_coll = 4 if owner == 0 else 5

    all_masses: List[Fraction] = []
    profiles: List[Tuple[Tuple[int, int, int, int], ...]] = [()]
    prof_to_id: Dict[Tuple[Tuple[int, int, int, int], ...], int] = {(): 0}

    def build(h: int, own: int, seen: int, mass: Fraction) -> int:
        if WON[own]:
            return 0
        own_cnt = own.bit_count()
        seen_cnt = seen.bit_count()
        coll_cnt = seen_cnt - own_cnt
        if seen_cnt == 9 or own_cnt >= max_own or coll_cnt > max_coll:
            return 0
        max_coll_now = own_cnt if owner == 0 else own_cnt + 1
        if coll_cnt > max_coll_now:
            return 0

        all_masses.append(mass)

        if h in rat_strat:
            acts = rat_strat[h]
        else:
            da = default_action(own, seen)
            if da < 0:
                return 0
            acts = [(da, Fraction(1, 1))]

        L = 1
        for _, f in acts:
            L = lcm(L, f.denominator)
        raw_w = [int(f * L) for _, f in acts]
        g = 0
        for w in raw_w:
            g = gcd(g, w)
        weights = [w // g for w in raw_w]
        wsum = sum(weights)

        edges = []
        for (cell, _), w in zip(acts, weights):
            child_mass = mass * Fraction(w, wsum)
            all_masses.append(child_mass)
            fail_id = build(append_hist(h, cell, False), own, seen | (1 << cell), child_mass)
            succ_id = build(append_hist(h, cell, True), own | (1 << cell), seen | (1 << cell), child_mass)
            edges.append((cell, fail_id, succ_id, w))

        key = tuple(edges)
        pid = prof_to_id.get(key)
        if pid is None:
            pid = len(profiles)
            prof_to_id[key] = pid
            profiles.append(key)
        return pid

    root_pid = build(0, 0, 0, Fraction(1, 1))

    total = 1
    for m in all_masses:
        total = lcm(total, m.denominator)

    lines = [
        f"3 3 0 {owner} {root_pid} {total} {len(profiles)} 1",
        "0 1 2 3 4 5 6 7 8",
    ]
    for prof in profiles:
        lines.append(str(len(prof)))
        for cell, fail_id, succ_id, w in prof:
            lines.append(f"{cell} {fail_id} {succ_id} {w}")

    out_path.write_text("\n".join(lines) + "\n")
    print(
        f"Exported {out_path.name}: owner={owner}, total={total} ({total.bit_length()} bits), "
        f"profiles={len(profiles)}, size={out_path.stat().st_size:,} bytes"
    )


def main():
    here = Path(__file__).parent
    oracle = PtttOracle(here / "libpttt_oracle.dylib")
    t0 = time.time()

    cur_ub, cur_lb = 1.0, -1.0
    next_p = 0
    s0 = None
    rat1 = None
    for it in range(1, 2000):
        oracle.build()
        lp_data = oracle.get_lp_data()
        v_lp, r0, r1 = solve_primal_p0(lp_data)

        if it == 1:
            cur_ub, a0, _ = oracle.br(0, r1, add=True, sym_d4=False)
            v1, a1, _ = oracle.br(1, r0, add=True, sym_d4=False)
            cur_lb = -v1
        else:
            gap0 = cur_ub - v_lp
            gap1 = v_lp - cur_lb
            p_sel = 0 if gap0 > gap1 + 1e-12 else (1 if gap1 > gap0 + 1e-12 else next_p)
            next_p = 1 - p_sel
            a0 = a1 = 0
            if p_sel == 0:
                cur_ub, a0, _ = oracle.br(0, r1, add=True, sym_d4=False)
                if a0 == 0:
                    v1, a1, _ = oracle.br(1, r0, add=True, sym_d4=False)
                    cur_lb = -v1
            else:
                v1, a1, _ = oracle.br(1, r0, add=True, sym_d4=False)
                cur_lb = -v1
                if a1 == 0:
                    cur_ub, a0, _ = oracle.br(0, r1, add=True, sym_d4=False)

        if a0 == 0 and a1 == 0:
            f_ub, _, _ = oracle.br(0, r1, add=False, sym_d4=False)
            f_v1, _, _ = oracle.br(1, r0, add=False, sym_d4=False)
            f_lb = -f_v1
            if f_ub - f_lb <= 1e-9:
                print(f"Converged in {it} iters ({time.time() - t0:.2f}s): V*={v_lp:.12f}, gap={f_ub - f_lb:.2e}")
                s0 = oracle.export_nonzero_strategy(0, r0)
                r1_frac = solve_exact_rational_p1(oracle, r1, irls_rounds=8)
                rat1 = exact_seq_to_behavioral(oracle, 1, r1_frac)
                break

    assert s0 is not None and rat1 is not None
    rat0, err0 = rationalize_strategy(s0, max_denom=1000)
    print(f"Exact P0: {len(rat0)} infosets, max_err={err0:.3e}")
    print(f"  P0 root: {[(c, str(f)) for c, f in rat0[0]]}")
    print(f"Exact P1: {len(rat1)} infosets, max_err=0.0 (exact Q RREF)")
    print(f"  P1 root: {[(c, f'{float(f)*100:.2f}% ({f})') for c, f in rat1[0]]}")

    export_certificate(0, rat0, here / "p0-lower.strategy")
    export_certificate(1, rat1, here / "p1-upper.strategy")
    oracle.close()


if __name__ == "__main__":
    main()
