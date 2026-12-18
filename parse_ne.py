"""Parse 3x3 Phantom Tic-Tac-Toe exact NE certificates (Classical & Abrupt) and play them.

Supports both OpenSpiel variants:
  - variant=0: Classical (`phantom_ttt`, retry on collision)
  - variant=1: Abrupt (`phantom_ttt(gameversion=abrupt)`, lose turn on collision)

Each `.strategy` file is a hash-consed DAG of owner decision profiles with exact
integer edge weights. Expanding from `root_ref` indexes every reachable private
probe history to its exact rational action distribution.
"""
from __future__ import annotations

import random
import sys
from dataclasses import dataclass, field
from fractions import Fraction
from math import lcm
from pathlib import Path
from typing import Dict, List, Tuple

ROWS, COLS = 3, 3
CELLS = ROWS * COLS
P0, P1 = 0, 1
HIST_BITS = 5

WIN_MASKS = (0x007, 0x038, 0x1C0, 0x049, 0x092, 0x124, 0x111, 0x054)
WON = [any((m & wm) == wm for wm in WIN_MASKS) for m in range(1 << CELLS)]


def won(stones: int) -> bool:
    return WON[stones]


@dataclass
class Edge:
    cell_local: int
    failure: int
    success: int
    weight: int


@dataclass
class Profile:
    actions: List[Edge] = field(default_factory=list)


def hist_append(h: int, cell: int, success: bool) -> int:
    return (h << HIST_BITS) | (((cell + 1) << 1) | int(success))


class NEStrategy:
    """Expanded exact-rational strategy keyed by the owner's private probe history."""

    def __init__(self, path: Path):
        tokens: List[int] = []
        with open(path) as f:
            for line in f:
                for tok in line.split():
                    tokens.append(int(tok))
        it = iter(tokens)
        rows = next(it)
        cols = next(it)
        self.variant = next(it)  # 0 = classical, 1 = abrupt
        self.owner = next(it)
        root_ref = next(it)
        self.total = next(it)
        count = next(it)
        orientations = next(it)
        assert rows == ROWS and cols == COLS and self.variant in (0, 1)
        self.perm = [[next(it) for _ in range(CELLS)] for _ in range(orientations)]
        self.profiles: List[Profile] = []
        for _ in range(count):
            n = next(it)
            prof = Profile()
            for _ in range(n):
                prof.actions.append(Edge(next(it), next(it), next(it), next(it)))
            self.profiles.append(prof)

        self.hist_actions: Dict[int, List[Tuple[int, int, int, int]]] = {}

        def expand(ref: int, history: int):
            pid, orient = divmod(ref, orientations)
            prof = self.profiles[pid]
            if not prof.actions:
                return
            actions = []
            for e in prof.actions:
                cell = self.perm[orient][e.cell_local]
                actions.append((cell, e.weight, e.failure, e.success))
            self.hist_actions[history] = actions
            for cell, _w, nf, ns in actions:
                expand(nf, hist_append(history, cell, False))
                expand(ns, hist_append(history, cell, True))

        expand(root_ref, 0)

    @property
    def variant_name(self) -> str:
        return "abrupt" if self.variant == 1 else "classical"

    def root_actions(self) -> List[Tuple[int, Fraction]]:
        return self.distribution(0)

    def distribution(self, history: int) -> List[Tuple[int, Fraction]]:
        acts = self.hist_actions.get(history)
        if not acts:
            return []
        wsum = sum(w for _c, w, _nf, _ns in acts)
        return [(c, Fraction(w, wsum)) for c, w, _nf, _ns in acts]


def sample_action(dist: List[Tuple[int, Fraction]], rng: random.Random) -> int:
    if not dist:
        raise StopIteration
    L = 1
    for _c, p in dist:
        L = lcm(L, p.denominator)
    weights = [p.numerator * (L // p.denominator) for _c, p in dist]
    total = sum(weights)
    r = rng.randint(1, total)
    acc = 0
    for (c, _p), w in zip(dist, weights):
        acc += w
        if r <= acc:
            return c
    return dist[-1][0]


def play_one(
    p0_strat: NEStrategy,
    p1_strat: NEStrategy,
    rng: random.Random,
    verbose: bool = False,
) -> int:
    """Play one game in Classical or Abrupt 3x3 Phantom TTT. Returns +1 (P0), -1 (P1), or 0 (draw)."""
    assert p0_strat.variant == p1_strat.variant, "Mismatched certificate variants"
    abrupt = p0_strat.variant == 1
    stones = [0, 0]
    hists = [0, 0]
    strats = [p0_strat, p1_strat]
    turn = P0
    for step in range(60):
        dist = strats[turn].distribution(hists[turn])
        cell = sample_action(dist, rng)
        occupied = stones[P0] | stones[P1]
        success = not (occupied & (1 << cell))
        hists[turn] = hist_append(hists[turn], cell, success)
        if verbose:
            label = chr(ord("a") + cell % COLS) + str(cell // COLS + 1)
            tlabel = "X" if turn == P0 else "O"
            print(f"  step {step:2d}: {tlabel} probe {label} (cell={cell}) success={success}")
        if success:
            stones[turn] |= 1 << cell
            if won(stones[turn]):
                return 1 if turn == P0 else -1
            if (stones[P0] | stones[P1]) == 0x1FF:
                return 0
            turn = 1 - turn
        elif abrupt:
            turn = 1 - turn
    raise RuntimeError("game did not terminate")


def verify_against_openspiel(p0_strat: NEStrategy, p1_strat: NEStrategy, n_games: int = 20000):
    """Cross-verify both NE certificates directly inside OpenSpiel."""
    import pyspiel

    assert p0_strat.variant == p1_strat.variant, "Mismatched certificate variants"
    abrupt = p0_strat.variant == 1
    game_str = "phantom_ttt(gameversion=abrupt)" if abrupt else "phantom_ttt"
    exact_str = (
        "1034185983276122051726211867711023/1879768145168489058015376824114480 = +0.55017"
        if abrupt
        else "2/3 = +0.66667"
    )
    game = pyspiel.load_game(game_str)
    rng = random.Random(2026)
    strats = [p0_strat, p1_strat]
    ret_sum = 0.0
    wins, draws, losses = 0, 0, 0
    for _ in range(n_games):
        state = game.new_initial_state()
        hists = [0, 0]
        occupied = 0
        while not state.is_terminal():
            p = state.current_player()
            dist = strats[p].distribution(hists[p])
            cell = sample_action(dist, rng)
            assert cell in state.legal_actions(), f"Illegal cell {cell} for player {p}"
            succ = not (occupied & (1 << cell))
            if succ:
                occupied |= 1 << cell
            prev_p = p
            state.apply_action(cell)
            if not abrupt:
                assert succ == (state.is_terminal() or state.current_player() != prev_p)
            hists[prev_p] = hist_append(hists[prev_p], cell, succ)
        r0 = state.returns()[0]
        ret_sum += r0
        if r0 > 0:
            wins += 1
        elif r0 < 0:
            losses += 1
        else:
            draws += 1
    mean_v = ret_sum / n_games
    print(
        f"OpenSpiel `{game_str}` self-play N={n_games}: "
        f"mean return = {mean_v:+.5f} (exact {exact_str}) | "
        f"W/D/L = {wins}/{draws}/{losses}"
    )


def run_suite(label: str, p0_path: Path, p1_path: Path, n_games: int = 20000):
    p0_strat = NEStrategy(p0_path)
    p1_strat = NEStrategy(p1_path)
    print(f"=== {label} ({p0_strat.variant_name}) ===")
    print(
        f"P0: owner={p0_strat.owner} total_bits={p0_strat.total.bit_length()} "
        f"profiles={len(p0_strat.profiles)} expanded_hist={len(p0_strat.hist_actions)}"
    )
    print(
        f"P1: owner={p1_strat.owner} total_bits={p1_strat.total.bit_length()} "
        f"profiles={len(p1_strat.profiles)} expanded_hist={len(p1_strat.hist_actions)}"
    )
    print("P0 (X) root opening marginal:")
    for cell, prob in sorted(p0_strat.root_actions(), key=lambda x: (-x[1], x[0])):
        r, c = divmod(cell, COLS)
        print(f"  {chr(ord('a') + c)}{r + 1} (cell={cell}): {float(prob) * 100:6.2f}%")

    print("P1 (O) root opening marginal:")
    for cell, prob in sorted(p1_strat.root_actions(), key=lambda x: (-x[1], x[0])):
        r, c = divmod(cell, COLS)
        print(f"  {chr(ord('a') + c)}{r + 1} (cell={cell}): {float(prob) * 100:6.2f}%")

    rng = random.Random(123)
    res_counts = {1: 0, 0: 0, -1: 0}
    for _ in range(n_games):
        res_counts[play_one(p0_strat, p1_strat, rng)] += 1
    mean_v = (res_counts[1] - res_counts[-1]) / n_games
    print(
        f"Standalone self-play N={n_games}: mean return = {mean_v:+.5f} | "
        f"W/D/L = {res_counts[1]}/{res_counts[0]}/{res_counts[-1]}"
    )

    try:
        verify_against_openspiel(p0_strat, p1_strat, n_games=n_games)
    except ImportError:
        print("(pyspiel not installed in current Python; skipping OpenSpiel cross-check)")
    print()


if __name__ == "__main__":
    here = Path(__file__).parent
    mode = sys.argv[1] if len(sys.argv) > 1 else "both"
    if mode in ("classical", "both") and (here / "p0-lower.strategy").exists():
        run_suite("Classical 3x3 PTTT", here / "p0-lower.strategy", here / "p1-upper.strategy")
    if mode in ("abrupt", "both") and (here / "abrupt-p0-lower.strategy").exists():
        run_suite("Abrupt 3x3 PTTT", here / "abrupt-p0-lower.strategy", here / "abrupt-p1-upper.strategy")
