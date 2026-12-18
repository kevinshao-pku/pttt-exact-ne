# Exact Nash Equilibrium Certificates for 3×3 Phantom Tic-Tac-Toe (Classical & Abrupt)

Machine-verifiable, **zero-floating-point** exact rational Nash Equilibrium (NE) strategy certificates for both standard OpenSpiel variants of 3×3 Phantom Tic-Tac-Toe (`obstype=reveal-nothing`):

| Variant | OpenSpiel Game String | Collision Rule | Exact Value $V^*_{[-1,+1]}$ | Exact Value $V^*_{[0,1]}$ | Decimal ($[-1,+1]$) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Classical** | `phantom_ttt` | Retry on collision | `2/3` | `5/6` | `+0.666666666666667` |
| **Abrupt** | `phantom_ttt(gameversion=abrupt)` | Lose turn on collision | `1034185983276122051726211867711023/1879768145168489058015376824114480` | `2913954128444611109741588691825503/3759536290336978116030753648228960` | `+0.550166777713655` |

## Independent Zero-Float Verification

The standalone verifier [`verify.cpp`](verify.cpp) has zero external dependencies (standard C++20, exact `unsigned __int128` arithmetic, zero floating-point operations). For each certificate, it computes an exact best response over the full imperfect-information game tree and independently replays the best response on the actual 3×3 board (`replay ok`).

```bash
clang++ -O3 -std=c++20 verify.cpp -o verify

# Verify Classical 3x3 PTTT (proves lower_bound == upper_bound == 2/3)
./verify p0-lower.strategy p1-upper.strategy

# Verify Abrupt 3x3 PTTT (proves lower_bound == upper_bound == 1034185983276122051726211867711023/1879768145168489058015376824114480)
./verify abrupt-p0-lower.strategy abrupt-p1-upper.strategy
```

## Certificate Summary

| File | Variant | Owner | Profiles | Expanded Nodes | `total` Bit-Length | Size |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| `p0-lower.strategy` | Classical (`0`) | P0 (X) | 135 | 451 | 5 bits (`24`) | 1.6 KB |
| `p1-upper.strategy` | Classical (`0`) | P1 (O) | 699 | 3,033 | 35 bits | 9.7 KB |
| `abrupt-p0-lower.strategy` | Abrupt (`1`) | P0 (X) | 4,365 | 68,971 | 116 bits | 123.6 KB |
| `abrupt-p1-upper.strategy` | Abrupt (`1`) | P1 (O) | 5,965 | 98,291 | 117 bits | 150.2 KB |

## Root Opening Distributions

- **Classical PTTT**:
  - **P0 (X)**: 100% corners (`a1` 7/24, `c3` 7/24, `c1` 1/4, `a3` 1/6).
  - **P1 (O)**: corners ~66.66%, center `b2` 15.77%, edges ~17.56%.
- **Abrupt PTTT** ($D_4$-symmetric):
  - **P0 (X)**: center `b2` 26.73%, corners 14.98% each (59.94% total), edges 3.33% each (13.33% total).
  - **P1 (O)**: edges 14.58% each (58.31% total), corners 8.77% each (35.09% total), center `b2` 6.60%.

## Python Usage & OpenSpiel Cross-Check

```bash
python3 parse_ne.py both
```

[`parse_ne.py`](parse_ne.py) parses both certificate pairs into exact `fractions.Fraction` policies keyed by private probe history and cross-verifies them directly inside OpenSpiel (`phantom_ttt` and `phantom_ttt(gameversion=abrupt)`).

## Solving Pipeline (Reproducibility)

- **Classical**: Sequence-form Double Oracle (`solve_doefg.py` + `pttt_oracle.cpp`, 481 iters, ~15s) + SymPy exact $\mathbb{Q}$ RREF (`export_exact_cert.py`, ~0.5s).
- **Abrupt**: $D_4$-quotient Sequence-form Double Oracle (`solve_abrupt_d4.py` + `pttt_oracle.cpp`, 371 iters, ~5 min) + SymPy exact $\mathbb{Q}$ RREF (`export_abrupt_cert.py`, ~1.1s).
