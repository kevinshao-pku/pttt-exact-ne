// Independent exact-integer verifier for 3x3 Phantom Tic-Tac-Toe NE certificates
// (supports both variant=0 Classical and variant=1 Abrupt).
// Zero floating-point arithmetic: all masses and scores are exact unsigned __int128 integers.
// Payoff convention:
//   - Internal score per leaf for responder: 2 = responder wins, 1 = draw, 0 = owner wins.
//   - Reports exact rational bounds in both [-1, +1] (standard zero-sum) and [0, 1] (win + 0.5*draw).

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

using History = std::uint64_t;
using Mask = std::uint16_t;
using Id = std::uint32_t;
using Mass = unsigned __int128;
using Worlds = std::vector<Id>;

constexpr int Rows = 3;
constexpr int Columns = 3;
constexpr int Cells = Rows * Columns;
constexpr int Players = 2;
constexpr int Player0 = 0;
constexpr int HistoryEventBits = 5;
constexpr Mask All = (1U << Cells) - 1;
constexpr std::array<int, Cells> ProbeOrder = {4, 0, 2, 6, 8, 1, 3, 5, 7};
constexpr std::array<Mask, 8> WinMasks = {
    0x007, 0x038, 0x1C0, // rows
    0x049, 0x092, 0x124, // cols
    0x111, 0x054         // diagonals
};

inline Mask bit(int cell) { return Mask(1U << cell); }

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

Mass add(Mass a, Mass b) {
    require(b <= std::numeric_limits<Mass>::max() - a, "mass overflow");
    return a + b;
}

std::uint64_t mix(std::uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

History append(History h, int cell, bool success) {
    return (h << HistoryEventBits) | History(((cell + 1) << 1) | (success ? 1 : 0));
}

struct Board {
    std::array<bool, std::size_t(All) + 1> won{};
    Board() {
        for (unsigned m = 0; m <= All; ++m) {
            bool w = false;
            for (Mask wm : WinMasks) {
                if ((m & wm) == wm) { w = true; break; }
            }
            won[m] = w;
        }
    }
};

struct Action {
    int cell;
    Mass mass;
    std::array<Id, 2> next{};
};

struct Node {
    History history = 0;
    Mask own = 0;
    Mask seen = 0;
    Mass mass = 0;
    std::vector<Action> actions;
};

struct Graph {
    int variant = 0; // 0 = classical, 1 = abrupt
    int owner = 0;
    Mass total = 0;
    std::vector<Node> nodes;
    std::unordered_map<History, Id> ids;

    explicit Graph(const std::string& path) {
        std::ifstream in(path);
        require(bool(in), "cannot open certificate");

        auto integer = [&]() {
            std::string token;
            in >> token;
            require(!token.empty(), "missing integer");
            Mass value = 0;
            for (char c : token) {
                require(c >= '0' && c <= '9', "invalid integer");
                require(value <= (std::numeric_limits<Mass>::max() - (c - '0')) / 10, "integer overflow");
                value = value * 10 + (c - '0');
            }
            return value;
        };

        int rows, columns;
        Id root;
        in >> rows >> columns >> variant >> owner >> root;
        require(rows == Rows && columns == Columns, "board is not 3x3");
        require(variant == 0 || variant == 1, "invalid variant (expected 0=classical or 1=abrupt)");
        require(owner == 0 || owner == 1, "invalid owner");
        total = integer();
        std::size_t count;
        int orientations;
        in >> count >> orientations;
        require(orientations >= 1 && orientations <= 8, "invalid orientations");
        std::vector<std::array<int, Cells>> perms(orientations);
        for (auto& perm : perms) {
            for (int& cell : perm) in >> cell;
        }

        struct Edge {
            int cell;
            Id failure;
            Id success;
            Mass weight;
        };
        std::vector<std::vector<Edge>> profiles(count);
        for (auto& profile : profiles) {
            std::size_t actions;
            in >> actions;
            for (std::size_t i = 0; i < actions; ++i) {
                Edge edge;
                in >> edge.cell >> edge.failure >> edge.success;
                edge.weight = integer();
                require(edge.weight > 0, "non-positive edge weight");
                profile.push_back(edge);
            }
        }

        auto expand = [&](auto&& self, Id reference, History history,
                          Mask own, Mask seen, Mass incoming) -> Id {
            Id id = Id(nodes.size());
            ids.emplace(history, id);
            nodes.push_back(Node{history, own, seen, incoming, {}});
            Id pid = reference / Id(orientations);
            int orient = int(reference % Id(orientations));
            require(pid < profiles.size(), "profile out of range");
            const auto& profile = profiles[pid];
            if (profile.empty()) return id;

            Mass denominator = 0;
            for (const Edge& edge : profile) denominator = add(denominator, edge.weight);
            require(incoming % denominator == 0, "nonintegral action mass");
            Mass unit = incoming / denominator;
            Mask used = seen;
            for (const Edge& edge : profile) {
                int cell = perms[orient][edge.cell];
                require(cell >= 0 && cell < Cells, "cell out of range");
                require(!(used & bit(cell)), "action repeats a probe");
                used |= bit(cell);
                Mass mass = unit * edge.weight;
                auto child = [&](Id next, bool success) {
                    return self(self, next, append(history, cell, success),
                                Mask(own | (success ? bit(cell) : 0)),
                                Mask(seen | bit(cell)), mass);
                };
                Id failure = child(edge.failure, false);
                Id success = child(edge.success, true);
                nodes[id].actions.push_back(Action{cell, mass, {failure, success}});
            }
            return id;
        };
        expand(expand, root, 0, 0, 0, total);
    }
};

class Memo {
    struct Entry {
        Mass value;
        Id offset;
        Id hash;
        std::uint16_t size;
        Mask own;
        Mask seen;
        std::uint8_t action;
    };
    static constexpr unsigned Shift = 18;
    static constexpr unsigned Chunk = 1U << Shift;
    static constexpr unsigned Low = Chunk - 1;
    std::vector<std::unique_ptr<Entry[]>> entries;
    std::vector<std::unique_ptr<Id[]>> worlds;
    std::vector<Id> buckets;
    Id used = 0;
    Id world_used = Chunk;

    Entry& entry(Id id) { return entries[id >> Shift][id & Low]; }

    bool equal(const Entry& e, Mask own, Mask seen, std::span<const Id> ids) const {
        if (e.own != own || e.seen != seen || e.size != ids.size()) return false;
        const Id* p = worlds[e.offset >> Shift].get() + (e.offset & Low);
        return std::equal(ids.begin(), ids.end(), p);
    }

    void rehash(std::size_t size) {
        std::vector<Id> replacement(size);
        for (Id i = 0; i < used; ++i) {
            std::size_t slot = entry(i).hash & (size - 1);
            while (replacement[slot]) slot = (slot + 1) & (size - 1);
            replacement[slot] = i + 1;
        }
        buckets.swap(replacement);
    }

public:
    static Id hash(Mask own, Mask seen, std::span<const Id> ids) {
        auto result = mix(std::uint64_t(own) | (std::uint64_t(seen) << Cells));
        for (Id id : ids) result = mix(result ^ id);
        return Id(result ^ (result >> 32));
    }

    bool get(Mask own, Mask seen, std::span<const Id> ids, Id hash,
             Mass& value, int& action) {
        if (buckets.empty()) return false;
        std::size_t slot = hash & (buckets.size() - 1);
        while (buckets[slot]) {
            const Entry& e = entry(buckets[slot] - 1);
            if (e.hash == hash && equal(e, own, seen, ids)) {
                value = e.value;
                action = e.action;
                return true;
            }
            slot = (slot + 1) & (buckets.size() - 1);
        }
        return false;
    }

    void put(Mask own, Mask seen, std::span<const Id> ids, Id hash,
             Mass value, int action) {
        if (buckets.empty()) rehash(1024);
        if ((std::size_t(used) + 1) * 10 > buckets.size() * 8) rehash(buckets.size() * 2);
        if ((used & Low) == 0) entries.emplace_back(new Entry[Chunk]);
        if (world_used + ids.size() > Chunk) {
            worlds.emplace_back(new Id[Chunk]);
            world_used = 0;
        }
        Id offset = (Id(worlds.size() - 1) << Shift) | world_used;
        std::copy(ids.begin(), ids.end(), worlds.back().get() + world_used);
        world_used += ids.size();
        entry(used) = Entry{value, offset, hash, std::uint16_t(ids.size()), own, seen, std::uint8_t(action)};
        std::size_t slot = hash & (buckets.size() - 1);
        while (buckets[slot]) slot = (slot + 1) & (buckets.size() - 1);
        buckets[slot] = ++used;
    }
};

class BestResponder {
    const Graph& graph;
    const Board& board;
    int me;
    Memo memo;
    struct AdvRes {
        std::uint64_t key = ~std::uint64_t(0);
        Worlds worlds;
        Mass draw_mass = 0; // contributes +1 * draw_mass to responder's {0,1,2} score
    };
    std::vector<AdvRes> transitions = std::vector<AdvRes>(1U << 18);
    std::unordered_map<History, int> policy;

    Mass mass(const Worlds& worlds) const {
        Mass result = 0;
        for (Id id : worlds) result = add(result, graph.nodes[id].mass);
        return result;
    }

    static void canonical(Worlds& worlds) {
        std::sort(worlds.begin(), worlds.end());
        require(std::adjacent_find(worlds.begin(), worlds.end()) == worlds.end(),
                "duplicate hidden history");
    }

    std::pair<Worlds, Mass> advance(Mask own, Id id) {
        std::uint64_t key = (std::uint64_t(id) << Cells) | own;
        AdvRes& cached = transitions[mix(key) & (transitions.size() - 1)];
        if (cached.key == key) return {cached.worlds, cached.draw_mass};

        const Node& node = graph.nodes[id];
        require(!node.actions.empty(), "missing reachable decision in certificate");
        Worlds result;
        Mass draws = 0;
        for (const Action& action : node.actions) {
            bool success = !(own & bit(action.cell));
            Id child = action.next[success];
            if (!success) {
                if (graph.variant == 0) {
                    auto [sub_w, sub_d] = advance(own, child);
                    result.insert(result.end(), sub_w.begin(), sub_w.end());
                    draws = add(draws, sub_d);
                } else {
                    // Abrupt: owner loses turn immediately on collision
                    result.push_back(child);
                }
            } else {
                Mask child_own = graph.nodes[child].own;
                if (board.won[child_own]) {
                    // Owner wins: contributes 0 to responder
                } else if ((child_own | own) == All) {
                    // Draw: contributes 1 * action.mass to responder
                    draws = add(draws, action.mass);
                } else {
                    result.push_back(child);
                }
            }
        }
        canonical(result);
        cached.key = key;
        cached.worlds = result;
        cached.draw_mass = draws;
        return {result, draws};
    }

    Mass expand(Mask own, int action, const Worlds& worlds,
                Worlds& collision, Worlds& success) {
        Mass score = 0; // in {0, 1, 2} * mass
        Mask placed = own | bit(action);
        bool i_win = board.won[placed];
        for (Id id : worlds) {
            Mask o_own = graph.nodes[id].own;
            Mass m = graph.nodes[id].mass;
            if (o_own & bit(action)) {
                if (graph.variant == 0) {
                    collision.push_back(id);
                } else {
                    // Abrupt: responder loses turn immediately on collision
                    auto [next_w, next_d] = advance(own, id);
                    score = add(score, next_d);
                    collision.insert(collision.end(), next_w.begin(), next_w.end());
                }
            } else if (i_win) {
                score = add(score, add(m, m)); // +2 * m
            } else if ((placed | o_own) == All) {
                score = add(score, m); // +1 * m (draw)
            } else {
                auto [next_w, next_d] = advance(placed, id);
                score = add(score, next_d); // +1 * draw_mass
                success.insert(success.end(), next_w.begin(), next_w.end());
            }
        }
        canonical(collision);
        canonical(success);
        return score;
    }

    Mass value(Mask own, Mask seen, const Worlds& worlds) {
        if (worlds.empty()) return 0;
        Id h = Memo::hash(own, seen, worlds);
        Mass best;
        int action;
        if (memo.get(own, seen, worlds, h, best, action)) return best;
        ++nodes;

        Mask legal = All & ~seen;
        if (graph.variant == 0) {
            Mask certain = All;
            for (Id id : worlds) certain &= graph.nodes[id].own;
            legal &= ~certain;

            // Free-roll winning probe pruning (Classical only)
            for (int cell : ProbeOrder) {
                if ((legal & bit(cell)) && board.won[own | bit(cell)]) {
                    legal = bit(cell);
                    break;
                }
            }
        }

        Mass total_m = mass(worlds);
        Mass max_possible = add(total_m, total_m);
        best = 0;
        action = -1;
        for (int cell : ProbeOrder) {
            if (!(legal & bit(cell))) continue;
            Worlds coll, succ;
            Mass sc = expand(own, cell, worlds, coll, succ);
            Mass cm2 = mass(coll); cm2 = add(cm2, cm2);
            Mass sm2 = mass(succ); sm2 = add(sm2, sm2);
            if (action >= 0 && add(add(sc, cm2), sm2) <= best) continue;
            sc = add(sc, value(own, seen | bit(cell), coll));
            if (action >= 0 && add(sc, sm2) <= best) continue;
            sc = add(sc, value(own | bit(cell), seen | bit(cell), succ));
            if (action < 0 || sc > best) {
                best = sc;
                action = cell;
            }
            if (best == max_possible) break;
        }
        require(action >= 0 && best <= max_possible, "invalid response value");
        memo.put(own, seen, worlds, h, best, action);
        return best;
    }

    void extract(History history, Mask own, Mask seen, const Worlds& worlds) {
        if (worlds.empty() || policy.contains(history)) return;
        Mass sc;
        int action;
        require(memo.get(own, seen, worlds, Memo::hash(own, seen, worlds), sc, action),
                "missing response node");
        policy.emplace(history, action);
        Worlds coll, succ;
        expand(own, action, worlds, coll, succ);
        extract(append(history, action, false), own, seen | bit(action), coll);
        extract(append(history, action, true), own | bit(action), seen | bit(action), succ);
    }

    // Independent board-level replay without using cached DP values.
    Mass replay(Mask p0, Mask p1, Id owner_node, History resp_hist, int turn) const {
        const Node& node = graph.nodes[owner_node];
        if (turn == graph.owner) {
            require(!node.actions.empty(), "missing replay decision");
            Mass result = 0;
            for (const Action& action : node.actions) {
                bool success = !((p0 | p1) & bit(action.cell));
                Mask np0 = p0, np1 = p1;
                if (success) (turn == Player0 ? np0 : np1) |= bit(action.cell);
                Mask stones = (turn == Player0) ? np0 : np1;
                if (success && board.won[stones]) {
                    // Owner wins: 0 for responder
                } else if (success && (np0 | np1) == All) {
                    result = add(result, action.mass); // Draw: +1 * mass
                } else {
                    result = add(result, replay(np0, np1, action.next[success],
                                                resp_hist, (success || graph.variant == 1) ? me : turn));
                }
            }
            return result;
        }
        auto it = policy.find(resp_hist);
        require(it != policy.end(), "missing response action");
        int action = it->second;
        bool success = !((p0 | p1) & bit(action));
        if (success) (me == Player0 ? p0 : p1) |= bit(action);
        Mask stones = (me == Player0) ? p0 : p1;
        if (success && board.won[stones]) {
            return add(node.mass, node.mass); // Responder wins: +2 * mass
        }
        if (success && (p0 | p1) == All) {
            return node.mass; // Draw: +1 * mass
        }
        return replay(p0, p1, owner_node, append(resp_hist, action, success),
                      (success || graph.variant == 1) ? graph.owner : me);
    }

public:
    std::uint64_t nodes = 0;
    BestResponder(const Graph& g, const Board& b) : graph(g), board(b), me(1 - g.owner) {}

    Mass solve() {
        Mass init_draws = 0;
        Worlds worlds;
        if (graph.owner == Player0) {
            auto [w, d] = advance(0, 0);
            worlds = std::move(w);
            init_draws = d;
        } else {
            worlds = {0};
        }
        Mass score = add(init_draws, value(0, 0, worlds));
        extract(0, 0, 0, worlds);
        require(replay(0, 0, 0, 0, 0) == score, "response replay mismatch");
        std::cout << "  best_response_nodes " << nodes
                  << "\n  response_infosets " << policy.size()
                  << "\n  replay ok\n";
        return score;
    }
};

std::string decimal(Mass value) {
    std::string s;
    do { s.push_back(char('0' + value % 10)); value /= 10; } while (value);
    std::reverse(s.begin(), s.end());
    return s;
}

std::string signed_fraction(bool neg, Mass num, Mass den) {
    Mass a = num, b = den;
    while (b) { Mass r = a % b; a = b; b = r; }
    return std::string(neg && num > 0 ? "-" : "") + decimal(num / a) + "/" + decimal(den / a);
}

int main(int argc, char** argv) {
    try {
        require(argc == 2 || argc == 3, "usage: verify CERTIFICATE [OTHER_CERTIFICATE]");
        Board board;
        std::array<std::string, 2> bounds_m1p1;
        std::array<std::string, 2> bounds_01;
        int expected_variant = -1;
        for (int i = 1; i < argc; ++i) {
            Graph graph(argv[i]);
            if (expected_variant >= 0) {
                require(graph.variant == expected_variant, "mismatched certificate variants");
            } else {
                expected_variant = graph.variant;
            }
            require(bounds_m1p1[graph.owner].empty(), "duplicate certificate owner");
            std::cout << "Verifying " << argv[i]
                      << " (variant=" << (graph.variant == 0 ? "classical" : "abrupt")
                      << ", owner=P" << graph.owner
                      << ", nodes=" << graph.nodes.size()
                      << ", total=" << decimal(graph.total) << ")\n";
            BestResponder br(graph, board);
            Mass resp_score = br.solve(); // in [0, 2*total]
            Mass two_total = add(graph.total, graph.total);
            // P0 score in [0, 2*total]
            Mass p0_score = (graph.owner == Player0) ? (two_total - resp_score) : resp_score;
            bounds_01[graph.owner] = signed_fraction(false, p0_score, two_total);
            bool neg = p0_score < graph.total;
            Mass diff = neg ? (graph.total - p0_score) : (p0_score - graph.total);
            bounds_m1p1[graph.owner] = signed_fraction(neg, diff, graph.total);

            std::cout << (graph.owner == Player0 ? "  lower_bound[-1,+1] " : "  upper_bound[-1,+1] ")
                      << bounds_m1p1[graph.owner]
                      << "  (in [0,1]: " << bounds_01[graph.owner] << ")\n";
        }
        if (!bounds_m1p1[0].empty() && bounds_m1p1[0] == bounds_m1p1[1]) {
            std::cout << "\nEXACT_VALUE[-1,+1] = " << bounds_m1p1[0]
                      << "  (EXACT_VALUE[0,1] = " << bounds_01[0] << ")\n";
        }
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << '\n';
        return 1;
    }
}
