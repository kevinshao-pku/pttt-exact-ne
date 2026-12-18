"""Solve Abrupt 3x3 Phantom Tic-Tac-Toe (`phantom_ttt(gameversion=abrupt)`) to
exact rational Nash Equilibrium via D4-Quotient Double-Oracle + SymPy exact Q RREF.

Saves a checkpoint (`abrupt_allowed.json`) immediately upon DO convergence so
exact rational extraction & certificate export can be iterated in < 2 seconds.
"""
from __future__ import annotations

import ctypes
import json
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

from solve_abrupt_d4 import D4, build_d4_quotient, solve_d4_lp
from solve_doefg import PtttOracle

WIN_MASKS = (0x007, 0x038, 0x1C0, 0x049, 0x092, 0x124, 0x111, 0x054)
WON = [any((m & wm) == wm for wm in WIN_MASKS) for m in range(512)]
PROBE_ORDER = (4, 0, 2, 6, 8, 1, 3, 5, 7)
D4_INV = (0, 3, 2, 1, 4, 5, 6, 7)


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


def transform_hist(h: int, sym: int) -> int:
    if sym == 0 or h == 0:
        return h
    evs = []
    t = h
    while t:
        evs.append(t & 31)
        t >>= 5
    evs.reverse()
    perm = D4[sym]
    out = 0
    for ev in evs:
        out = (out << 5) | (((perm[(ev >> 1) - 1] + 1) << 1) | (ev & 1))
    return out


def transform_mask(m: int, sym: int) -> int:
    if sym == 0:
        return m
    perm = D4[sym]
    out = 0
    for c in range(9):
        if m & (1 << c):
            out |= 1 << perm[c]
    return out


def default_action_d4_acts(h: int, own: int, seen: int) -> List[Tuple[int, Fraction]]:
    best_h = h
    for s in range(1, 8):
        ch = transform_hist(h, s)
        if ch < best_h:
            best_h = ch
    cells = set()
    for s in range(8):
        if transform_hist(h, s) == best_h:
            da = default_action(transform_mask(own, s), transform_mask(seen, s))
            if da >= 0:
                cells.add(D4[D4_INV[s]][da])
    cs = sorted(cells)
    f = Fraction(1, len(cs))
    return [(c, f) for c in cs]


def save_allowed_checkpoint(oracle: PtttOracle, path: Path):
    data = {"0": {}, "1": {}}
    for p in (0, 1):
        n_i = oracle.lib.oracle_num_infosets(oracle.ptr, p)
        n_s = oracle.lib.oracle_num_seqs(oracle.ptr, p)
        si_arr = np.ctypeslib.as_array(oracle.lib.oracle_seq_info(oracle.ptr, p), shape=(n_s,)).copy()
        masks = [0] * n_i
        for s in range(1, n_s):
            cell = int(oracle.lib.oracle_seq_action(oracle.ptr, p, s))
            masks[si_arr[s]] |= 1 << cell
        for i in range(n_i):
            h = int(oracle.lib.oracle_info_hist(oracle.ptr, p, i))
            data[str(p)][str(h)] = masks[i]
    path.write_text(json.dumps(data))
    print(f"Saved checkpoint to {path.name} (P0={len(data['0'])}, P1={len(data['1'])} infosets)")


def load_allowed_checkpoint(oracle: PtttOracle, path: Path):
    oracle.lib.oracle_add_allowed.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_uint64, ctypes.c_int]
    data = json.loads(path.read_text())
    for p in (0, 1):
        for h_str, mask in data[str(p)].items():
            oracle.lib.oracle_add_allowed(oracle.ptr, p, int(h_str), int(mask))
    print(f"Loaded checkpoint {path.name} (P0={len(data['0'])}, P1={len(data['1'])} infosets)")


def solve_exact_d4_primal_p0(E0_sym, E1_sym, A_sym) -> Tuple[Fraction, Dict[int, Fraction]]:
    """Solve D4-quotient primal LP for P0, then extract exact rational (V*, y0) via SymPy RREF."""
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
        raise RuntimeError(res.message)
    y0_flt = np.maximum(0.0, res.x[:n_y0])
    v_flt = float(-res.fun)

    act_y0 = np.where(y0_flt > 1e-11)[0]
    tight_ub = np.where(np.abs(res.ineqlin.residual) < 1e-9)[0]

    E0_sub = E0_sym[:, act_y0].tocsr()
    nz_eq = np.where(np.diff(E0_sub.indptr) > 0)[0]
    E0_act = E0_sub[nz_eq, :]
    b1 = np.zeros(len(nz_eq), dtype=np.int64)
    for idx, r in enumerate(nz_eq):
        if r == 0:
            b1[idx] = 1

    A_ub_act = hstack([(-A_sym.T).tocsr()[tight_ub, :][:, act_y0], E1_sym.T.tocsr()[tight_ub, :]], format="csc")
    M = vstack([
        hstack([E0_act, csc_matrix((len(nz_eq), n_r1))]),
        A_ub_act,
    ], format="csc")
    b_int = np.concatenate([b1, np.zeros(len(tight_ub), dtype=np.int64)])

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
        raise RuntimeError("P0 exact basis system inconsistent!")

    sol_dict = rref_dm.to_dok()
    y0_frac: Dict[int, Fraction] = {0: Fraction(1, 1)}
    v_exact: Fraction | None = None
    v0_col = len(act_y0)  # column of v1[0] == V*
    L = 1
    max_diff = 0.0
    for row_idx, col_idx in enumerate(pivots):
        val_q = sol_dict.get((row_idx, rhs_col), QQ(0))
        f = Fraction(int(val_q.numerator), int(val_q.denominator))
        if col_idx < len(act_y0):
            if f < 0:
                raise RuntimeError(f"Negative exact y0 {f}")
            if f > 0:
                orig_j = int(act_y0[col_idx])
                y0_frac[orig_j] = f
                L = lcm(L, f.denominator)
                max_diff = max(max_diff, abs(float(f) - y0_flt[orig_j]))
        elif col_idx == v0_col:
            v_exact = f
    assert v_exact is not None
    print(
        f"Exact Q RREF P0 ({time.time() - t1:.2f}s): V* = {v_exact} ({float(v_exact):.15f}, diff={abs(float(v_exact)-v_flt):.2e}), "
        f"active_orbs={len(y0_frac)}, denom_bits={L.bit_length()}, max_diff={max_diff:.2e}"
    )
    return v_exact, y0_frac


def solve_exact_d4_primal_p1(E0_sym, E1_sym, A_sym) -> Tuple[Fraction, Dict[int, Fraction]]:
    """Solve D4-quotient primal LP for P1, then extract exact rational (V*, y1) via SymPy RREF."""
    n_r0, n_y0 = E0_sym.shape
    n_r1, n_y1 = E1_sym.shape
    c = np.zeros(n_y1 + n_r0, dtype=np.float64)
    c[n_y1] = 1.0
    A_eq = hstack([E1_sym, csc_matrix((n_r1, n_r0))], format="csc")
    b_eq = np.zeros(n_r1, dtype=np.float64)
    b_eq[0] = 1.0
    A_ub = hstack([A_sym, -E0_sym.T], format="csc")
    b_ub = np.zeros(n_y0, dtype=np.float64)
    bounds = [(0.0, None)] * n_y1 + [(None, None)] * n_r0
    res = linprog(
        c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds,
        method="highs-ds",
        options={"primal_feasibility_tolerance": 1e-10, "dual_feasibility_tolerance": 1e-10},
    )
    if not res.success:
        raise RuntimeError(res.message)
    y1_flt = np.maximum(0.0, res.x[:n_y1])
    v_flt = float(res.fun)

    act_y1 = np.where(y1_flt > 1e-11)[0]
    tight_ub = np.where(np.abs(res.ineqlin.residual) < 1e-9)[0]

    E1_sub = E1_sym[:, act_y1].tocsr()
    nz_eq = np.where(np.diff(E1_sub.indptr) > 0)[0]
    E1_act = E1_sub[nz_eq, :]
    b1 = np.zeros(len(nz_eq), dtype=np.int64)
    for idx, r in enumerate(nz_eq):
        if r == 0:
            b1[idx] = 1

    A_ub_act = hstack([A_sym.tocsr()[tight_ub, :][:, act_y1], (-E0_sym.T).tocsr()[tight_ub, :]], format="csc")
    M = vstack([
        hstack([E1_act, csc_matrix((len(nz_eq), n_r0))]),
        A_ub_act,
    ], format="csc")
    b_int = np.concatenate([b1, np.zeros(len(tight_ub), dtype=np.int64)])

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
        raise RuntimeError("P1 exact basis system inconsistent!")

    sol_dict = rref_dm.to_dok()
    y1_frac: Dict[int, Fraction] = {0: Fraction(1, 1)}
    v_exact: Fraction | None = None
    v0_col = len(act_y1)
    L = 1
    max_diff = 0.0
    for row_idx, col_idx in enumerate(pivots):
        val_q = sol_dict.get((row_idx, rhs_col), QQ(0))
        f = Fraction(int(val_q.numerator), int(val_q.denominator))
        if col_idx < len(act_y1):
            if f < 0:
                raise RuntimeError(f"Negative exact y1 {f}")
            if f > 0:
                orig_j = int(act_y1[col_idx])
                y1_frac[orig_j] = f
                L = lcm(L, f.denominator)
                max_diff = max(max_diff, abs(float(f) - y1_flt[orig_j]))
        elif col_idx == v0_col:
            v_exact = f
    assert v_exact is not None
    print(
        f"Exact Q RREF P1 ({time.time() - t1:.2f}s): V* = {v_exact} ({float(v_exact):.15f}, diff={abs(float(v_exact)-v_flt):.2e}), "
        f"active_orbs={len(y1_frac)}, denom_bits={L.bit_length()}, max_diff={max_diff:.2e}"
    )
    return v_exact, y1_frac


def lift_orbit_to_behavioral(
    oracle: PtttOracle,
    p: int,
    P_mat: csc_matrix,
    y_frac: Dict[int, Fraction],
) -> Dict[int, List[Tuple[int, Fraction]]]:
    """Lift exact D4-orbit realization masses y_frac -> full behavioral strategy."""
    P_coo = P_mat.tocoo()
    r_frac: Dict[int, Fraction] = {}
    for s_idx, orb_idx in zip(P_coo.row, P_coo.col):
        f = y_frac.get(int(orb_idx))
        if f is not None and f > 0:
            r_frac[int(s_idx)] = f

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
            assert tot == 1, f"Flow conservation failed at p={p} infoset={i}: sum={tot}"
            hist = int(oracle.lib.oracle_info_hist(oracle.ptr, p, i))
            strat[hist] = acts
    return strat


def export_abrupt_certificate(
    owner: int,
    rat_strat: Dict[int, List[Tuple[int, Fraction]]],
    out_path: Path,
):
    """Build hash-consed exact integer DAG certificate for Abrupt PTTT (variant=1)."""
    all_masses: List[Fraction] = []
    profiles: List[Tuple[Tuple[int, int, int, int], ...]] = [()]
    prof_to_id: Dict[Tuple[Tuple[int, int, int, int], ...], int] = {(): 0}

    def build(h: int, own: int, seen: int, mass: Fraction) -> int:
        if WON[own] or seen.bit_count() == 9:
            return 0
        all_masses.append(mass)
        if h in rat_strat:
            acts = rat_strat[h]
        else:
            acts = default_action_d4_acts(h, own, seen)
            if not acts:
                return 0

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

    # Header: 3 3 <variant=1 for abrupt> <owner> <root_pid> <total> <num_profiles> 1
    lines = [
        f"3 3 1 {owner} {root_pid} {total} {len(profiles)} 1",
        "0 1 2 3 4 5 6 7 8",
    ]
    for prof in profiles:
        lines.append(str(len(prof)))
        for cell, fail_id, succ_id, w in prof:
            lines.append(f"{cell} {fail_id} {succ_id} {w}")

    out_path.write_text("\n".join(lines) + "\n")
    print(
        f"Exported {out_path.name}: variant=abrupt, owner={owner}, "
        f"total_bits={total.bit_length()}, profiles={len(profiles)}, size={out_path.stat().st_size:,} bytes"
    )


def main():
    here = Path(__file__).parent
    ckpt_path = here / "abrupt_allowed.json"
    oracle = PtttOracle(here / "libpttt_oracle.dylib", abrupt=True)

    if ckpt_path.exists():
        load_allowed_checkpoint(oracle, ckpt_path)
    else:
        t0 = time.time()
        best_lb, best_ub = -1.0, 1.0
        for it in range(1, 1000):
            oracle.build()
            lp_data = oracle.get_lp_data()
            E0_sym, E1_sym, A_sym, P0, P1 = build_d4_quotient(oracle, lp_data)
            v_lp, y0, y1 = solve_d4_lp(E0_sym, E1_sym, A_sym)
            r0 = np.asarray(P0 @ y0).ravel()
            r1 = np.asarray(P1 @ y1).ravel()
            val0, a0, _ = oracle.br(0, r1, add=True, sym_d4=True)
            val1, a1, _ = oracle.br(1, r0, add=True, sym_d4=True)
            best_lb = max(best_lb, -val1)
            best_ub = min(best_ub, val0)
            gap = best_ub - best_lb
            if it % 25 == 0 or (a0 == 0 and a1 == 0) or gap <= 1e-9:
                print(
                    f"it={it:3d} t={time.time()-t0:6.1f}s | V_lp={v_lp:.12f} gap={gap:.2e} "
                    f"orbs=({E0_sym.shape[1]},{E1_sym.shape[1]}) add=({a0},{a1})",
                    flush=True,
                )
            if (a0 == 0 and a1 == 0) or gap <= 1e-9:
                f_ub, _, _ = oracle.br(0, r1, add=False, sym_d4=False)
                f_v1, _, _ = oracle.br(1, r0, add=False, sym_d4=False)
                if f_ub + f_v1 <= 1e-8:
                    print(f"Converged in {it} iters ({time.time()-t0:.2f}s)! Saving checkpoint...")
                    save_allowed_checkpoint(oracle, ckpt_path)
                    break

    # Polish primal P0 and primal P1 vertices (with exact BR check)
    for polish_it in range(1, 20):
        oracle.build()
        lp_data = oracle.get_lp_data()
        E0_sym, E1_sym, A_sym, P0, P1 = build_d4_quotient(oracle, lp_data)
        v_lp, y0, y1 = solve_d4_lp(E0_sym, E1_sym, A_sym)
        # Also check primal P1 vertex
        n_r0, n_y0 = E0_sym.shape
        n_r1, n_y1 = E1_sym.shape
        c1 = np.zeros(n_y1 + n_r0); c1[n_y1] = 1.0
        res1 = linprog(
            c1,
            A_ub=hstack([A_sym, -E0_sym.T], format="csc"), b_ub=np.zeros(n_y0),
            A_eq=hstack([E1_sym, csc_matrix((n_r1, n_r0))], format="csc"),
            b_eq=np.eye(1, n_r1, 0).ravel(),
            bounds=[(0.0, None)] * n_y1 + [(None, None)] * n_r0,
            method="highs-ds",
            options={"primal_feasibility_tolerance": 1e-10, "dual_feasibility_tolerance": 1e-10},
        )
        y1_vtx = np.maximum(0.0, res1.x[:n_y1])
        r0 = np.asarray(P0 @ y0).ravel()
        r1_vtx = np.asarray(P1 @ y1_vtx).ravel()
        v_ub, a0, _ = oracle.br(0, r1_vtx, add=True, sym_d4=True)
        v1_neg, a1, _ = oracle.br(1, r0, add=True, sym_d4=True)
        v_lb = -v1_neg
        print(f"  [Polish {polish_it}] V_lp={v_lp:.12f} LB={v_lb:.12f} UB={v_ub:.12f} add=({a0},{a1})", flush=True)
        if v_ub - v_lb <= 1e-9:
            save_allowed_checkpoint(oracle, ckpt_path)
            break

    # Exact Q RREF for BOTH P0 and P1!
    v0_exact, y0_frac = solve_exact_d4_primal_p0(E0_sym, E1_sym, A_sym)
    v1_exact, y1_frac = solve_exact_d4_primal_p1(E0_sym, E1_sym, A_sym)
    assert v0_exact == v1_exact, f"Value mismatch: {v0_exact} vs {v1_exact}"
    print(f"\nEXACT ABRUPT PTTT VALUE[-1,+1] = {v0_exact}  (in [0,1]: {(v0_exact + 1) / 2})")

    rat0 = lift_orbit_to_behavioral(oracle, 0, P0, y0_frac)
    rat1 = lift_orbit_to_behavioral(oracle, 1, P1, y1_frac)
    print(f"Abrupt P0 root: {[(c, f'{float(f)*100:.2f}% ({f})') for c, f in rat0[0]]}")
    print(f"Abrupt P1 root: {[(c, f'{float(f)*100:.2f}% ({f})') for c, f in rat1[0]]}")

    export_abrupt_certificate(0, rat0, here / "abrupt-p0-lower.strategy")
    export_abrupt_certificate(1, rat1, here / "abrupt-p1-upper.strategy")
    oracle.close()


if __name__ == "__main__":
    main()
