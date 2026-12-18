// Exact Sequence-Form Double-Oracle Engine (C++20) for Classical 3x3 Phantom Tic-Tac-Toe.
// Designed to be called from Python (solve_doefg.py) via ctypes alongside HiGHS LP.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

using History = std::uint64_t;
using Mask = std::uint16_t;
using Id = std::uint32_t;

constexpr int Cells = 9;
constexpr Mask AllCells = (1U << Cells) - 1;
constexpr int HistBits = 5;
constexpr std::array<int, Cells> ProbeOrder = {4, 0, 2, 6, 8, 1, 3, 5, 7};
constexpr std::array<Mask, 8> WinMasks = {
    0x007, 0x038, 0x1C0, // rows
    0x049, 0x092, 0x124, // cols
    0x111, 0x054         // diagonals
};

inline Mask bit(int c) { return Mask(1U << c); }

inline History append_hist(History h, int cell, bool success) {
    return (h << HistBits) | History(((cell + 1) << 1) | (success ? 1 : 0));
}

inline std::uint64_t mix64(std::uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

struct BoardTables {
    std::array<bool, 512> won{};
    BoardTables() {
        for (int m = 0; m < 512; ++m) {
            bool w = false;
            for (Mask wm : WinMasks) {
                if ((m & wm) == wm) { w = true; break; }
            }
            won[m] = w;
        }
    }
};

const BoardTables& board() {
    static const BoardTables bt;
    return bt;
}

// Deterministic heuristic default action (only depends on player's own private state).
inline int default_action(Mask own, Mask seen) {
    Mask legal = AllCells & ~seen;
    // 1. Immediate winning probe if any
    for (int c : ProbeOrder) {
        if ((legal & bit(c)) && board().won[own | bit(c)]) {
            return c;
        }
    }
    // 2. First unprobed cell in ProbeOrder
    for (int c : ProbeOrder) {
        if (legal & bit(c)) {
            return c;
        }
    }
    return -1;
}

// D4 symmetry permutations of 3x3 cells (0..8)
constexpr std::array<std::array<int, 9>, 8> D4 = {{
    {0, 1, 2, 3, 4, 5, 6, 7, 8}, // id
    {6, 3, 0, 7, 4, 1, 8, 5, 2}, // rot90
    {8, 7, 6, 5, 4, 3, 2, 1, 0}, // rot180
    {2, 5, 8, 1, 4, 7, 0, 3, 6}, // rot270
    {2, 1, 0, 5, 4, 3, 8, 7, 6}, // flipH
    {0, 3, 6, 1, 4, 7, 2, 5, 8}, // flipD1
    {6, 7, 8, 3, 4, 5, 0, 1, 2}, // flipV
    {8, 5, 2, 7, 4, 1, 6, 3, 0}  // flipD2
}};

constexpr std::array<int, 8> D4Inv = {0, 3, 2, 1, 4, 5, 6, 7};

inline Mask transform_mask(Mask m, int sym) {
    if (sym == 0) return m;
    Mask out = 0;
    for (int c = 0; c < Cells; ++c) {
        if (m & bit(c)) out |= bit(D4[sym][c]);
    }
    return out;
}

inline History transform_hist(History h, int sym) {
    if (sym == 0) return h;
    std::array<std::uint8_t, 12> evs{};
    int n = 0;
    while (h) {
        evs[n++] = std::uint8_t(h & 31U);
        h >>= HistBits;
    }
    History out = 0;
    for (int i = n - 1; i >= 0; --i) {
        int cell = (evs[i] >> 1) - 1;
        bool succ = (evs[i] & 1) != 0;
        out = append_hist(out, D4[sym][cell], succ);
    }
    return out;
}

// D4-equivariant default action mask: maps h to canonical representative, picks default_action,
// and maps back across all symmetries achieving the canonical representative.
inline Mask default_action_d4_mask(History h, Mask own, Mask seen) {
    History best_h = h;
    for (int s = 1; s < 8; ++s) {
        History cand = transform_hist(h, s);
        if (cand < best_h) best_h = cand;
    }
    Mask out = 0;
    for (int s = 0; s < 8; ++s) {
        if (transform_hist(h, s) == best_h) {
            int da_c = default_action(transform_mask(own, s), transform_mask(seen, s));
            if (da_c >= 0) out |= bit(D4[D4Inv[s]][da_c]);
        }
    }
    return out;
}

struct Infoset {
    History hist;
    int parent_seq;
    std::vector<int> actions;
    std::vector<int> child_seqs;
};

struct PayoffEntry {
    int seq0;
    int seq1;
    double val; // payoff for Player 0 in {-1, 0, +1}
};

struct OracleEngine {
    bool abrupt = false;
    // Allowed action bitmasks per player & history
    std::array<std::unordered_map<History, Mask>, 2> allowed;

    // Built restricted game structures (rebuilt on build_restricted_game())
    std::array<std::vector<Infoset>, 2> infosets;
    std::array<std::unordered_map<History, int>, 2> hist_to_info;
    std::array<int, 2> num_seqs = {1, 1}; // seq 0 is empty sequence
    std::array<std::vector<int>, 2> seq_parent_info; // seq -> infoset id (-1 for empty)
    std::array<std::vector<int>, 2> seq_action;      // seq -> cell (-1 for empty)

    // Payoff entries (seq0, seq1, val)
    std::vector<PayoffEntry> payoffs;
    std::unordered_map<std::uint64_t, std::size_t> payoff_idx;
    std::uint64_t leaf_count = 0;

    // Flat arrays for LP export
    std::array<std::vector<int>, 2> lp_info_parent_seq;
    std::array<std::vector<int>, 2> lp_seq_info;
    std::vector<int> lp_pay_seq0;
    std::vector<int> lp_pay_seq1;
    std::vector<double> lp_pay_val;

    // Stats from last BR call
    double last_br_val = 0.0;
    int last_br_added = 0;
    std::uint64_t last_br_nodes = 0;

    explicit OracleEngine(bool is_abrupt = false) : abrupt(is_abrupt) {
        reset();
    }

    void reset() {
        allowed[0].clear();
        allowed[1].clear();
        // Seed root with default action (center = 4) for both players
        allowed[0][0] = bit(4);
        allowed[1][0] = bit(4);
    }

    int get_or_create_infoset(int p, History h, int parent_seq) {
        auto it = hist_to_info[p].find(h);
        if (it != hist_to_info[p].end()) {
            return it->second;
        }
        int id = int(infosets[p].size());
        hist_to_info[p].emplace(h, id);
        infosets[p].push_back(Infoset{h, parent_seq, {}, {}});
        return id;
    }

    int get_or_create_seq(int p, int info_id, int cell) {
        auto& info = infosets[p][info_id];
        for (std::size_t i = 0; i < info.actions.size(); ++i) {
            if (info.actions[i] == cell) return info.child_seqs[i];
        }
        int sid = num_seqs[p]++;
        info.actions.push_back(cell);
        info.child_seqs.push_back(sid);
        seq_parent_info[p].push_back(info_id);
        seq_action[p].push_back(cell);
        return sid;
    }

    void dfs_build(Mask own0, Mask own1, Mask seen0, Mask seen1,
                   History h0, History h1, int turn, int seq0, int seq1) {
        Mask own_p = (turn == 0) ? own0 : own1;
        Mask own_o = (turn == 0) ? own1 : own0;
        Mask seen_p = (turn == 0) ? seen0 : seen1;
        History h_p = (turn == 0) ? h0 : h1;
        int seq_p = (turn == 0) ? seq0 : seq1;

        Mask legal = AllCells & ~seen_p;
        auto it = allowed[turn].find(h_p);
        Mask mask = (it != allowed[turn].end()) ? (it->second & legal) : 0;
        if (mask == 0) {
            mask = abrupt ? (default_action_d4_mask(h_p, own_p, seen_p) & legal)
                          : bit(default_action(own_p, seen_p));
            allowed[turn][h_p] |= mask;
        }

        int info_id = get_or_create_infoset(turn, h_p, seq_p);

        for (int c = 0; c < Cells; ++c) {
            if (!(mask & bit(c))) continue;
            int next_seq = get_or_create_seq(turn, info_id, c);
            bool collision = (own_o & bit(c)) != 0;
            if (collision) {
                Mask nseen = seen_p | bit(c);
                History nh = append_hist(h_p, c, false);
                int next_turn = abrupt ? (1 - turn) : turn;
                if (turn == 0) {
                    dfs_build(own0, own1, nseen, seen1, nh, h1, next_turn, next_seq, seq1);
                } else {
                    dfs_build(own0, own1, seen0, nseen, h0, nh, next_turn, seq0, next_seq);
                }
            } else {
                Mask nown = own_p | bit(c);
                Mask nseen = seen_p | bit(c);
                History nh = append_hist(h_p, c, true);
                int s0 = (turn == 0) ? next_seq : seq0;
                int s1 = (turn == 1) ? next_seq : seq1;
                if (board().won[nown]) {
                    double val = (turn == 0) ? 1.0 : -1.0;
                    record_payoff(s0, s1, val);
                } else if ((nown | own_o) == AllCells) {
                    // Draw: payoff 0.0 (no need to store zeros, just count leaf)
                    leaf_count++;
                } else {
                    if (turn == 0) {
                        dfs_build(nown, own1, nseen, seen1, nh, h1, 1, s0, s1);
                    } else {
                        dfs_build(own0, nown, seen0, nseen, h0, nh, 0, s0, s1);
                    }
                }
            }
        }
    }

    void record_payoff(int s0, int s1, double val) {
        leaf_count++;
        std::uint64_t key = (std::uint64_t(s0) << 32) | std::uint64_t(s1);
        auto it = payoff_idx.find(key);
        if (it == payoff_idx.end()) {
            payoff_idx.emplace(key, payoffs.size());
            payoffs.push_back(PayoffEntry{s0, s1, val});
        } else {
            payoffs[it->second].val += val;
        }
    }

    void build_restricted_game() {
        for (int p = 0; p < 2; ++p) {
            infosets[p].clear();
            hist_to_info[p].clear();
            num_seqs[p] = 1;
            seq_parent_info[p].assign(1, -1);
            seq_action[p].assign(1, -1);
        }
        payoffs.clear();
        payoff_idx.clear();
        leaf_count = 0;

        dfs_build(0, 0, 0, 0, 0, 0, 0, 0, 0);

        for (int p = 0; p < 2; ++p) {
            lp_info_parent_seq[p].resize(infosets[p].size());
            for (std::size_t i = 0; i < infosets[p].size(); ++i) {
                lp_info_parent_seq[p][i] = infosets[p][i].parent_seq;
            }
            lp_seq_info[p] = seq_parent_info[p];
        }
        lp_pay_seq0.resize(payoffs.size());
        lp_pay_seq1.resize(payoffs.size());
        lp_pay_val.resize(payoffs.size());
        for (std::size_t i = 0; i < payoffs.size(); ++i) {
            lp_pay_seq0[i] = payoffs[i].seq0;
            lp_pay_seq1[i] = payoffs[i].seq1;
            lp_pay_val[i] = payoffs[i].val;
        }
    }

    // ---- Exact Best-Response Oracle ----
    // Given opponent's realization plan r_opp (length num_seqs[opp]),
    // compute exact BR for br_player in the FULL game (where opp falls back to default_action
    // outside the restricted game).
    // Returns expected payoff for br_player in [-1, +1].
    struct OppNode {
        History hist;
        Mask own;
        Mask seen;
        double prob; // realization probability of this opponent node
    };

    struct MemoKey {
        Mask own;
        Mask seen;
        std::uint64_t hash;
        std::vector<Id> worlds;
        bool operator==(const MemoKey& o) const {
            return own == o.own && seen == o.seen && hash == o.hash && worlds == o.worlds;
        }
    };

    struct MemoVal {
        double val;
        int best_action;
    };

    struct BRContext {
        const OracleEngine& eng;
        int br_p;
        int opp_p;
        // Opponent behavioral actions for infosets with positive realization mass
        struct OppAct { int cell; double prob; };
        std::unordered_map<History, std::vector<OppAct>> opp_strat;

        // Dynamic opponent nodes (hist -> node id)
        std::vector<OppNode> opp_nodes;
        std::unordered_map<History, Id> opp_node_map;

        // Transition cache: (opp_node_id, br_own) -> list of resulting opp_node_ids after opp's turn
        std::unordered_map<std::uint64_t, std::vector<Id>> adv_cache;

        // Memoization table for BR DP
        struct BucketEntry {
            Mask own;
            Mask seen;
            std::uint64_t hash;
            std::uint32_t offset;
            std::uint32_t size;
            double val;
            int action;
        };
        std::vector<Id> world_pool;
        std::vector<BucketEntry> entries;
        std::vector<Id> buckets; // 1-indexed into entries

        std::uint64_t dp_nodes = 0;
        std::unordered_map<History, int> br_policy;

        BRContext(const OracleEngine& e, int bp, const double* r_opp)
            : eng(e), br_p(bp), opp_p(1 - bp) {
            // Build opponent behavioral strategy from realization plan r_opp
            for (const auto& info : eng.infosets[opp_p]) {
                double rp = r_opp[info.parent_seq];
                if (rp <= 1e-13) continue;
                std::vector<OppAct> acts;
                double sum = 0.0;
                for (std::size_t i = 0; i < info.actions.size(); ++i) {
                    double rc = r_opp[info.child_seqs[i]];
                    if (rc > 1e-13) {
                        acts.push_back(OppAct{info.actions[i], rc / rp});
                        sum += rc / rp;
                    }
                }
                if (!acts.empty() && sum > 0.0) {
                    for (auto& a : acts) a.prob /= sum;
                    opp_strat.emplace(info.hist, std::move(acts));
                }
            }
            buckets.assign(1U << 16, 0);
            get_opp_node(0, 0, 0, 1.0);
        }

        Id get_opp_node(History h, Mask own, Mask seen, double prob) {
            auto it = opp_node_map.find(h);
            if (it != opp_node_map.end()) return it->second;
            Id id = Id(opp_nodes.size());
            opp_node_map.emplace(h, id);
            opp_nodes.push_back(OppNode{h, own, seen, prob});
            return id;
        }

        static std::uint64_t hash_worlds(Mask own, Mask seen, const std::vector<Id>& w) {
            std::uint64_t h = mix64(std::uint64_t(own) | (std::uint64_t(seen) << 16));
            for (Id id : w) h = mix64(h ^ id);
            return h;
        }

        void rehash(std::size_t new_sz) {
            std::vector<Id> nb(new_sz, 0);
            std::size_t mask = new_sz - 1;
            for (std::size_t i = 0; i < entries.size(); ++i) {
                std::size_t slot = entries[i].hash & mask;
                while (nb[slot]) slot = (slot + 1) & mask;
                nb[slot] = Id(i + 1);
            }
            buckets.swap(nb);
        }

        bool memo_get(Mask own, Mask seen, const std::vector<Id>& w, std::uint64_t h,
                      double& val, int& act) const {
            std::size_t mask = buckets.size() - 1;
            std::size_t slot = h & mask;
            while (buckets[slot]) {
                const auto& e = entries[buckets[slot] - 1];
                if (e.hash == h && e.own == own && e.seen == seen && e.size == w.size()) {
                    if (std::memcmp(world_pool.data() + e.offset, w.data(), w.size() * sizeof(Id)) == 0) {
                        val = e.val;
                        act = e.action;
                        return true;
                    }
                }
                slot = (slot + 1) & mask;
            }
            return false;
        }

        void memo_put(Mask own, Mask seen, const std::vector<Id>& w, std::uint64_t h,
                      double val, int act) {
            if ((entries.size() + 1) * 10 > buckets.size() * 7) {
                rehash(buckets.size() * 2);
            }
            std::uint32_t off = std::uint32_t(world_pool.size());
            world_pool.insert(world_pool.end(), w.begin(), w.end());
            Id eid = Id(entries.size());
            entries.push_back(BucketEntry{own, seen, h, off, std::uint32_t(w.size()), val, act});
            std::size_t mask = buckets.size() - 1;
            std::size_t slot = h & mask;
            while (buckets[slot]) slot = (slot + 1) & mask;
            buckets[slot] = eid + 1;
        }

        // Advance opponent from opp_node `oid` given br_player's stones `br_own`.
        // Returns surviving non-terminal opp_nodes (and accumulates opp_wins_prob into `opp_loss`).
        // Note: payoff for br_p: +1 if br_p wins, 0 if draw, -1 if opp_p wins.
        struct AdvRes {
            std::vector<Id> next_worlds;
            double opp_win_mass = 0.0; // contributes -opp_win_mass to br_p
        };
        std::unordered_map<std::uint64_t, AdvRes> adv_res_cache;

        const AdvRes& advance(Mask br_own, Id oid) {
            std::uint64_t key = (std::uint64_t(oid) << 10) | std::uint64_t(br_own);
            auto it = adv_res_cache.find(key);
            if (it != adv_res_cache.end()) return it->second;

            AdvRes res;
            // Copy needed fields since opp_nodes may reallocate during recursion
            History h = opp_nodes[oid].hist;
            Mask o_own = opp_nodes[oid].own;
            Mask o_seen = opp_nodes[oid].seen;
            double o_prob = opp_nodes[oid].prob;

            auto sit = opp_strat.find(h);
            if (sit != opp_strat.end()) {
                for (const auto& act : sit->second) {
                    double child_prob = o_prob * act.prob;
                    bool coll = (br_own & bit(act.cell)) != 0;
                    if (coll) {
                        Id cid = get_opp_node(append_hist(h, act.cell, false),
                                              o_own, o_seen | bit(act.cell), child_prob);
                        if (eng.abrupt) {
                            res.next_worlds.push_back(cid);
                        } else {
                            const AdvRes& sub = advance(br_own, cid);
                            res.opp_win_mass += sub.opp_win_mass;
                            res.next_worlds.insert(res.next_worlds.end(),
                                                   sub.next_worlds.begin(), sub.next_worlds.end());
                        }
                    } else {
                        Mask nown = o_own | bit(act.cell);
                        if (board().won[nown]) {
                            res.opp_win_mass += child_prob;
                        } else if ((nown | br_own) == AllCells) {
                            // Draw: contributes 0
                        } else {
                            Id cid = get_opp_node(append_hist(h, act.cell, true),
                                                  nown, o_seen | bit(act.cell), child_prob);
                            res.next_worlds.push_back(cid);
                        }
                    }
                }
            } else {
                // Fallback to deterministic default_action
                int cell = default_action(o_own, o_seen);
                bool coll = (br_own & bit(cell)) != 0;
                if (coll) {
                    Id cid = get_opp_node(append_hist(h, cell, false),
                                          o_own, o_seen | bit(cell), o_prob);
                    if (eng.abrupt) {
                        res.next_worlds.push_back(cid);
                    } else {
                        const AdvRes& sub = advance(br_own, cid);
                        res.opp_win_mass += sub.opp_win_mass;
                        res.next_worlds.insert(res.next_worlds.end(),
                                               sub.next_worlds.begin(), sub.next_worlds.end());
                    }
                } else {
                    Mask nown = o_own | bit(cell);
                    if (board().won[nown]) {
                        res.opp_win_mass += o_prob;
                    } else if ((nown | br_own) == AllCells) {
                        // Draw: contributes 0
                    } else {
                        Id cid = get_opp_node(append_hist(h, cell, true),
                                              nown, o_seen | bit(cell), o_prob);
                        res.next_worlds.push_back(cid);
                    }
                }
            }
            std::sort(res.next_worlds.begin(), res.next_worlds.end());
            auto [ins_it, _] = adv_res_cache.emplace(key, std::move(res));
            return ins_it->second;
        }

        double expand(Mask br_own, int cell, const std::vector<Id>& worlds,
                      std::vector<Id>& coll_worlds, std::vector<Id>& succ_worlds) {
            double imm = 0.0;
            Mask placed = br_own | bit(cell);
            bool br_wins_now = board().won[placed];
            for (Id oid : worlds) {
                Mask o_own = opp_nodes[oid].own;
                double o_prob = opp_nodes[oid].prob;
                if (o_own & bit(cell)) {
                    if (eng.abrupt) {
                        const AdvRes& adv = advance(br_own, oid);
                        imm -= adv.opp_win_mass;
                        coll_worlds.insert(coll_worlds.end(),
                                           adv.next_worlds.begin(), adv.next_worlds.end());
                    } else {
                        coll_worlds.push_back(oid);
                    }
                } else if (br_wins_now) {
                    imm += o_prob;
                } else if ((placed | o_own) == AllCells) {
                    // Draw: imm += 0
                } else {
                    const AdvRes& adv = advance(placed, oid);
                    imm -= adv.opp_win_mass;
                    succ_worlds.insert(succ_worlds.end(),
                                       adv.next_worlds.begin(), adv.next_worlds.end());
                }
            }
            std::sort(coll_worlds.begin(), coll_worlds.end());
            std::sort(succ_worlds.begin(), succ_worlds.end());
            return imm;
        }

        double total_mass(const std::vector<Id>& w) const {
            double s = 0.0;
            for (Id oid : w) s += opp_nodes[oid].prob;
            return s;
        }

        double value(Mask br_own, Mask br_seen, const std::vector<Id>& worlds) {
            if (worlds.empty()) return 0.0;
            std::uint64_t h = hash_worlds(br_own, br_seen, worlds);
            double best = 0.0;
            int best_act = -1;
            if (memo_get(br_own, br_seen, worlds, h, best, best_act)) {
                return best;
            }
            dp_nodes++;

            Mask legal = AllCells & ~br_seen;
            if (!eng.abrupt) {
                // Classical-only safe pruning: certain collisions cost no turn, and
                // free-roll winning probes weakly dominate all other moves.
                Mask certain = AllCells;
                for (Id oid : worlds) certain &= opp_nodes[oid].own;
                legal &= ~certain;
                for (int c : ProbeOrder) {
                    if ((legal & bit(c)) && board().won[br_own | bit(c)]) {
                        legal = bit(c);
                        break;
                    }
                }
            }

            double tot_m = total_mass(worlds);
            best = -1e100;
            best_act = -1;
            for (int c : ProbeOrder) {
                if (!(legal & bit(c))) continue;
                std::vector<Id> cw, sw;
                double imm = expand(br_own, c, worlds, cw, sw);
                double cm = total_mass(cw);
                double sm = total_mass(sw);
                // Upper bound: every remaining unresolved world can yield at most +1
                if (best_act >= 0 && imm + cm + sm <= best + 1e-13) continue;
                double sc = imm + value(br_own, br_seen | bit(c), cw);
                if (best_act >= 0 && sc + sm <= best + 1e-13) continue;
                sc += value(br_own | bit(c), br_seen | bit(c), sw);
                if (best_act < 0 || sc > best) {
                    best = sc;
                    best_act = c;
                }
                if (best >= tot_m - 1e-13) break;
            }
            memo_put(br_own, br_seen, worlds, h, best, best_act);
            return best;
        }

        void extract(History h, Mask br_own, Mask br_seen, const std::vector<Id>& worlds) {
            if (worlds.empty() || br_policy.count(h)) return;
            double v = 0.0;
            int act = -1;
            if (!memo_get(br_own, br_seen, worlds, hash_worlds(br_own, br_seen, worlds), v, act)) {
                throw std::runtime_error("BR extract: missing memo entry");
            }
            br_policy.emplace(h, act);
            std::vector<Id> cw, sw;
            expand(br_own, act, worlds, cw, sw);
            extract(append_hist(h, act, false), br_own, br_seen | bit(act), cw);
            extract(append_hist(h, act, true), br_own | bit(act), br_seen | bit(act), sw);
        }

        double run() {
            double init_imm = 0.0;
            std::vector<Id> init_worlds;
            if (br_p == 0) {
                init_worlds = {0};
            } else {
                const AdvRes& adv = advance(0, 0);
                init_imm = -adv.opp_win_mass;
                init_worlds = adv.next_worlds;
            }
            double val = init_imm + value(0, 0, init_worlds);
            extract(0, 0, 0, init_worlds);
            return val;
        }
    };

    // Compute exact BR for br_p against r_opp, optionally adding BR actions (with optional D4 symmetrization)
    double compute_and_add_br(int br_p, const double* r_opp, int add_to_game, int symmetrize_d4) {
        BRContext ctx(*this, br_p, r_opp);
        double val = ctx.run();
        last_br_val = val;
        last_br_nodes = ctx.dp_nodes;
        int added = 0;
        if (add_to_game) {
            int max_sym = symmetrize_d4 ? 8 : 1;
            for (const auto& [h, act] : ctx.br_policy) {
                for (int s = 0; s < max_sym; ++s) {
                    History hs = transform_hist(h, s);
                    int as = D4[s][act];
                    Mask& m = allowed[br_p][hs];
                    if (!(m & bit(as))) {
                        m |= bit(as);
                        added++;
                    }
                }
            }
        }
        last_br_added = added;
        return val;
    }
};

} // namespace

extern "C" {

void* oracle_create() {
    return new OracleEngine(false);
}

void* oracle_create_mode(int abrupt) {
    return new OracleEngine(abrupt != 0);
}

void oracle_destroy(void* ptr) {
    delete static_cast<OracleEngine*>(ptr);
}

void oracle_reset(void* ptr) {
    static_cast<OracleEngine*>(ptr)->reset();
}

void oracle_build(void* ptr) {
    static_cast<OracleEngine*>(ptr)->build_restricted_game();
}

int oracle_num_infosets(void* ptr, int p) {
    return int(static_cast<OracleEngine*>(ptr)->infosets[p].size());
}

int oracle_num_seqs(void* ptr, int p) {
    return static_cast<OracleEngine*>(ptr)->num_seqs[p];
}

int oracle_num_payoffs(void* ptr) {
    return int(static_cast<OracleEngine*>(ptr)->payoffs.size());
}

std::uint64_t oracle_leaf_count(void* ptr) {
    return static_cast<OracleEngine*>(ptr)->leaf_count;
}

const int* oracle_info_parent_seq(void* ptr, int p) {
    return static_cast<OracleEngine*>(ptr)->lp_info_parent_seq[p].data();
}

const int* oracle_seq_info(void* ptr, int p) {
    return static_cast<OracleEngine*>(ptr)->lp_seq_info[p].data();
}

const int* oracle_pay_seq0(void* ptr) {
    return static_cast<OracleEngine*>(ptr)->lp_pay_seq0.data();
}

const int* oracle_pay_seq1(void* ptr) {
    return static_cast<OracleEngine*>(ptr)->lp_pay_seq1.data();
}

const double* oracle_pay_val(void* ptr) {
    return static_cast<OracleEngine*>(ptr)->lp_pay_val.data();
}

double oracle_br(void* ptr, int br_p, const double* r_opp, int add_to_game, int symmetrize_d4) {
    return static_cast<OracleEngine*>(ptr)->compute_and_add_br(br_p, r_opp, add_to_game, symmetrize_d4);
}

int oracle_last_br_added(void* ptr) {
    return static_cast<OracleEngine*>(ptr)->last_br_added;
}

std::uint64_t oracle_last_br_nodes(void* ptr) {
    return static_cast<OracleEngine*>(ptr)->last_br_nodes;
}

// Export infoset histories and action lists for saving final strategy
std::uint64_t oracle_info_hist(void* ptr, int p, int info_id) {
    return static_cast<OracleEngine*>(ptr)->infosets[p][info_id].hist;
}

int oracle_seq_action(void* ptr, int p, int seq_id) {
    return static_cast<OracleEngine*>(ptr)->seq_action[p][seq_id];
}

} // extern "C"
