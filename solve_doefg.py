"""Sequence-Form Double-Oracle (DO-swp) exact solver for Classical 3x3 Phantom Tic-Tac-Toe.

Uses C++20 `libpttt_oracle.dylib` for restricted-game construction and exact memoized
Best-Response search, paired with SciPy HiGHS (`scipy.optimize.linprog`) for the
sequence-form LPs.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import time
from pathlib import Path
from typing import Tuple

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, csc_matrix


class PtttOracle:
    def __init__(self, lib_path: Path, abrupt: bool = False):
        self.abrupt = abrupt
        self.lib = ctypes.CDLL(str(lib_path))
        self.lib.oracle_create.restype = ctypes.c_void_p
        self.lib.oracle_create_mode.argtypes = [ctypes.c_int]
        self.lib.oracle_create_mode.restype = ctypes.c_void_p
        self.lib.oracle_destroy.argtypes = [ctypes.c_void_p]
        self.lib.oracle_reset.argtypes = [ctypes.c_void_p]
        self.lib.oracle_build.argtypes = [ctypes.c_void_p]
        self.lib.oracle_num_infosets.argtypes = [ctypes.c_void_p, ctypes.c_int]
        self.lib.oracle_num_infosets.restype = ctypes.c_int
        self.lib.oracle_num_seqs.argtypes = [ctypes.c_void_p, ctypes.c_int]
        self.lib.oracle_num_seqs.restype = ctypes.c_int
        self.lib.oracle_num_payoffs.argtypes = [ctypes.c_void_p]
        self.lib.oracle_num_payoffs.restype = ctypes.c_int
        self.lib.oracle_leaf_count.argtypes = [ctypes.c_void_p]
        self.lib.oracle_leaf_count.restype = ctypes.c_uint64

        c_int_p = ctypes.POINTER(ctypes.c_int)
        c_dbl_p = ctypes.POINTER(ctypes.c_double)
        self.lib.oracle_info_parent_seq.argtypes = [ctypes.c_void_p, ctypes.c_int]
        self.lib.oracle_info_parent_seq.restype = c_int_p
        self.lib.oracle_seq_info.argtypes = [ctypes.c_void_p, ctypes.c_int]
        self.lib.oracle_seq_info.restype = c_int_p
        self.lib.oracle_pay_seq0.argtypes = [ctypes.c_void_p]
        self.lib.oracle_pay_seq0.restype = c_int_p
        self.lib.oracle_pay_seq1.argtypes = [ctypes.c_void_p]
        self.lib.oracle_pay_seq1.restype = c_int_p
        self.lib.oracle_pay_val.argtypes = [ctypes.c_void_p]
        self.lib.oracle_pay_val.restype = c_dbl_p

        self.lib.oracle_br.argtypes = [
            ctypes.c_void_p, ctypes.c_int, c_dbl_p, ctypes.c_int, ctypes.c_int
        ]
        self.lib.oracle_br.restype = ctypes.c_double
        self.lib.oracle_last_br_added.argtypes = [ctypes.c_void_p]
        self.lib.oracle_last_br_added.restype = ctypes.c_int
        self.lib.oracle_last_br_nodes.argtypes = [ctypes.c_void_p]
        self.lib.oracle_last_br_nodes.restype = ctypes.c_uint64
        self.lib.oracle_info_hist.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        self.lib.oracle_info_hist.restype = ctypes.c_uint64
        self.lib.oracle_seq_action.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        self.lib.oracle_seq_action.restype = ctypes.c_int

        self.ptr = self.lib.oracle_create_mode(1 if abrupt else 0)

    def close(self):
        if self.ptr:
            self.lib.oracle_destroy(self.ptr)
            self.ptr = None

    def build(self):
        self.lib.oracle_build(self.ptr)

    def get_lp_data(self):
        n_i0 = self.lib.oracle_num_infosets(self.ptr, 0)
        n_i1 = self.lib.oracle_num_infosets(self.ptr, 1)
        n_s0 = self.lib.oracle_num_seqs(self.ptr, 0)
        n_s1 = self.lib.oracle_num_seqs(self.ptr, 1)
        n_pay = self.lib.oracle_num_payoffs(self.ptr)

        p0 = np.ctypeslib.as_array(self.lib.oracle_info_parent_seq(self.ptr, 0), shape=(n_i0,)).copy()
        p1 = np.ctypeslib.as_array(self.lib.oracle_info_parent_seq(self.ptr, 1), shape=(n_i1,)).copy()
        si0 = np.ctypeslib.as_array(self.lib.oracle_seq_info(self.ptr, 0), shape=(n_s0,)).copy()
        si1 = np.ctypeslib.as_array(self.lib.oracle_seq_info(self.ptr, 1), shape=(n_s1,)).copy()

        if n_pay > 0:
            ps0 = np.ctypeslib.as_array(self.lib.oracle_pay_seq0(self.ptr), shape=(n_pay,)).copy()
            ps1 = np.ctypeslib.as_array(self.lib.oracle_pay_seq1(self.ptr), shape=(n_pay,)).copy()
            pv = np.ctypeslib.as_array(self.lib.oracle_pay_val(self.ptr), shape=(n_pay,)).copy()
        else:
            ps0 = np.zeros(0, dtype=np.int32)
            ps1 = np.zeros(0, dtype=np.int32)
            pv = np.zeros(0, dtype=np.float64)

        return (n_i0, n_i1, n_s0, n_s1, p0, p1, si0, si1, ps0, ps1, pv)

    def br(self, br_p: int, r_opp: np.ndarray, add: bool = True, sym_d4: bool = False) -> Tuple[float, int, int]:
        arr = np.ascontiguousarray(r_opp, dtype=np.float64)
        val = self.lib.oracle_br(
            self.ptr,
            int(br_p),
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            1 if add else 0,
            1 if sym_d4 else 0,
        )
        added = self.lib.oracle_last_br_added(self.ptr)
        nodes = self.lib.oracle_last_br_nodes(self.ptr)
        return float(val), int(added), int(nodes)

    def export_nonzero_strategy(self, p: int, r: np.ndarray, tol: float = 1e-12):
        n_i = self.lib.oracle_num_infosets(self.ptr, p)
        n_s = self.lib.oracle_num_seqs(self.ptr, p)
        p_arr = np.ctypeslib.as_array(self.lib.oracle_info_parent_seq(self.ptr, p), shape=(n_i,)).copy()
        si_arr = np.ctypeslib.as_array(self.lib.oracle_seq_info(self.ptr, p), shape=(n_s,)).copy()
        # Group child seqs by infoset
        children = [[] for _ in range(n_i)]
        for s in range(1, n_s):
            children[si_arr[s]].append(s)
        strat = {}
        for i in range(n_i):
            rp = float(r[p_arr[i]])
            if rp <= tol:
                continue
            acts = []
            for s in children[i]:
                rc = float(r[s])
                if rc > tol:
                    cell = int(self.lib.oracle_seq_action(self.ptr, p, s))
                    acts.append((cell, rc / rp))
            if acts:
                tot = sum(w for _, w in acts)
                hist = int(self.lib.oracle_info_hist(self.ptr, p, i))
                strat[hist] = [(c, w / tot) for c, w in acts]
        return strat


def build_treeplex_matrix(n_infos: int, n_seqs: int, info_parent_seq: np.ndarray, seq_info: np.ndarray) -> csc_matrix:
    """Build E (shape (n_infos + 1, n_seqs)) such that E @ r = e (with e = [1, 0, ..., 0]).
    Row 0: r[0] = 1
    Row i+1 (for infoset i): sum_{s: seq_info[s]==i} r[s] - r[info_parent_seq[i]] = 0
    """
    rows = [0]
    cols = [0]
    vals = [1.0]

    # -r[parent_seq] for each infoset i
    rows.extend(range(1, n_infos + 1))
    cols.extend(info_parent_seq.tolist())
    vals.extend([-1.0] * n_infos)

    # +r[s] for each seq s >= 1
    if n_seqs > 1:
        rows.extend((seq_info[1:] + 1).tolist())
        cols.extend(range(1, n_seqs))
        vals.extend([1.0] * (n_seqs - 1))

    return coo_matrix((vals, (rows, cols)), shape=(n_infos + 1, n_seqs)).tocsc()


def solve_restricted_lp(lp_data) -> Tuple[float, np.ndarray, np.ndarray]:
    """Solve primal sequence-form LP for Player 0 (which also returns Player 1 dual!).

    Primal (Player 0 maximizes v_0):
      max   v_0
      s.t.  E0 @ r0 = e0,  r0 >= 0
            E1^T @ v1 - A^T @ r0 <= 0   (i.e. A^T r0 >= E1^T v1; wait: let's check sign!)

    Let's verify sign carefully!
    Player 0 maximizes min_{r1: E1 r1 = e1, r1 >= 0} r0^T A r1.
    Inner LP (Player 1 minimizes r0^T A r1 s.t. E1 r1 = e1, r1 >= 0):
      Dual of inner LP:
        max_{v1}  e1^T v1   (= v1[0])
        s.t.      E1^T v1 <= A^T r0   <=>   E1^T v1 - A^T r0 <= 0.
    Combining outer max_{r0} with inner dual max_{v1}:
      maximize   v1[0]
      s.t.       E0 r0 = e0,  r0 >= 0
                 E1^T v1 - A^T r0 <= 0,  v1 free.
    And the dual multipliers (marginals) of the inequality constraints (E1^T v1 - A^T r0 <= 0)
    are precisely r1 >= 0 (Player 1's optimal realization plan)!
    """
    n_i0, n_i1, n_s0, n_s1, p0, p1, si0, si1, ps0, ps1, pv = lp_data

    E0 = build_treeplex_matrix(n_i0, n_s0, p0, si0)  # (n_i0 + 1, n_s0)
    E1 = build_treeplex_matrix(n_i1, n_s1, p1, si1)  # (n_i1 + 1, n_s1)
    A = coo_matrix((pv, (ps0, ps1)), shape=(n_s0, n_s1)).tocsc()

    # Decision vector x = [r0 (n_s0), v1 (n_i1 + 1)]
    n_v1 = n_i1 + 1
    n_vars = n_s0 + n_v1

    # Objective: minimize -v1[0]
    c = np.zeros(n_vars, dtype=np.float64)
    c[n_s0] = -1.0

    # Equality: [E0, 0] x = e0
    from scipy.sparse import hstack, csc_matrix as csc
    A_eq = hstack([E0, csc((n_i0 + 1, n_v1))], format="csc")
    b_eq = np.zeros(n_i0 + 1, dtype=np.float64)
    b_eq[0] = 1.0

    # Inequality: [-A^T, E1^T] x <= 0
    A_ub = hstack([-A.T, E1.T], format="csc")
    b_ub = np.zeros(n_s1, dtype=np.float64)

    bounds = [(0.0, None)] * n_s0 + [(None, None)] * n_v1

    res = linprog(
        c,
        A_ub=A_ub,
        b_ub=b_ub,
        A_eq=A_eq,
        b_eq=b_eq,
        bounds=bounds,
        method="highs",
        options={"primal_feasibility_tolerance": 1e-10, "dual_feasibility_tolerance": 1e-10},
    )
    if not res.success:
        raise RuntimeError(f"HiGHS LP failed: {res.message}")

    v_lp = float(-res.fun)
    r0 = np.maximum(0.0, res.x[:n_s0])
    # Dual of A_ub x <= b_ub in scipy linprog (minimization) has marginals <= 0; negate for r1 >= 0
    r1 = np.maximum(0.0, -res.ineqlin.marginals)
    return v_lp, r0, r1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-iters", type=int, default=2000)
    parser.add_argument("--tol", type=float, default=1e-9)
    parser.add_argument("--sym-d4", action="store_true", help="Add all 8 D4 symmetries of each BR")
    parser.add_argument("--policy", choices=["both", "swp"], default="swp")
    parser.add_argument("--save", type=str, default="pttt_ne_solution.json")
    args = parser.parse_args()

    here = Path(__file__).parent
    oracle = PtttOracle(here / "libpttt_oracle.dylib")

    t0 = time.time()
    best_lb = -1.0
    best_ub = 1.0
    r0 = np.array([1.0])
    r1 = np.array([1.0])
    v_lp = 0.0

    # Track per-player BR upper/lower bounds
    cur_ub = 1.0   # P0 BR against r1 (upper bound on V*)
    cur_lb = -1.0  # - (P1 BR against r0) (lower bound on V*)
    next_p = 0

    for it in range(1, args.max_iters + 1):
        t_build0 = time.time()
        oracle.build()
        t_build = time.time() - t_build0

        lp_data = oracle.get_lp_data()
        n_i0, n_i1, n_s0, n_s1 = lp_data[:4]
        n_pay = len(lp_data[8])

        t_lp0 = time.time()
        v_lp, r0, r1 = solve_restricted_lp(lp_data)
        t_lp = time.time() - t_lp0

        t_br0 = time.time()
        added0 = added1 = 0
        nodes0 = nodes1 = 0
        if args.policy == "both":
            val0, added0, nodes0 = oracle.br(0, r1, add=True, sym_d4=args.sym_d4)
            val1, added1, nodes1 = oracle.br(1, r0, add=True, sym_d4=args.sym_d4)
            cur_ub = val0
            cur_lb = -val1
        else:
            # DO-swp: always check both if gap looks small, otherwise pick worse player
            if it == 1:
                val0, added0, nodes0 = oracle.br(0, r1, add=True, sym_d4=args.sym_d4)
                val1, added1, nodes1 = oracle.br(1, r0, add=True, sym_d4=args.sym_d4)
                cur_ub = val0
                cur_lb = -val1
            else:
                gap0 = cur_ub - v_lp
                gap1 = v_lp - cur_lb
                p_sel = 0 if gap0 > gap1 + 1e-12 else (1 if gap1 > gap0 + 1e-12 else next_p)
                next_p = 1 - p_sel
                if p_sel == 0:
                    val0, added0, nodes0 = oracle.br(0, r1, add=True, sym_d4=args.sym_d4)
                    cur_ub = val0
                    if added0 == 0:
                        val1, added1, nodes1 = oracle.br(1, r0, add=True, sym_d4=args.sym_d4)
                        cur_lb = -val1
                else:
                    val1, added1, nodes1 = oracle.br(1, r0, add=True, sym_d4=args.sym_d4)
                    cur_lb = -val1
                    if added1 == 0:
                        val0, added0, nodes0 = oracle.br(0, r1, add=True, sym_d4=args.sym_d4)
                        cur_ub = val0
        t_br = time.time() - t_br0

        best_lb = max(best_lb, cur_lb)
        best_ub = min(best_ub, cur_ub)
        gap = best_ub - best_lb
        elapsed = time.time() - t0

        if it <= 15 or it % 10 == 0 or (added0 == 0 and added1 == 0) or gap <= args.tol:
            print(
                f"it={it:4d} t={elapsed:6.1f}s | V_lp={v_lp:.9f} "
                f"LB={best_lb:.9f} UB={best_ub:.9f} gap={gap:.2e} | "
                f"seqs=({n_s0},{n_s1}) pay={n_pay} | "
                f"add=({added0},{added1}) br_nodes=({nodes0},{nodes1}) | "
                f"dt(bld={t_build:.2f},lp={t_lp:.2f},br={t_br:.2f})",
                flush=True,
            )

        if (added0 == 0 and added1 == 0) or gap <= args.tol:
            # Final double-check both BRs without modifying
            f_ub, _, _ = oracle.br(0, r1, add=False, sym_d4=False)
            f_val1, _, _ = oracle.br(1, r0, add=False, sym_d4=False)
            f_lb = -f_val1
            print(
                f"\nCONVERGED at it={it} in {elapsed:.2f}s!\n"
                f"  Exact-check LB = {f_lb:.12f}\n"
                f"  LP Value    V* = {v_lp:.12f}\n"
                f"  Exact-check UB = {f_ub:.12f}\n"
                f"  Exploitability = {(f_ub - f_lb)/2:.3e}",
                flush=True,
            )
            if f_ub - f_lb <= max(args.tol, 1e-8):
                break
            else:
                # Re-add if gap wasn't truly closed
                oracle.br(0, r1, add=True, sym_d4=args.sym_d4)
                oracle.br(1, r0, add=True, sym_d4=args.sym_d4)

    # Export non-zero strategies
    s0 = oracle.export_nonzero_strategy(0, r0)
    s1 = oracle.export_nonzero_strategy(1, r1)
    out = {
        "v_lp": v_lp,
        "lb": best_lb,
        "ub": best_ub,
        "p0_support_infosets": len(s0),
        "p1_support_infosets": len(s1),
        "p0": {str(k): v for k, v in s0.items()},
        "p1": {str(k): v for k, v in s1.items()},
    }
    out_path = here / args.save
    out_path.write_text(json.dumps(out))
    print(f"Saved solution to {out_path} (P0 infosets={len(s0)}, P1 infosets={len(s1)})")
    oracle.close()


if __name__ == "__main__":
    main()
