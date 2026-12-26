// Independent CPU opponent. All histories are exact under https://tromp.github.io/go.html.
// Speed matters here because one real decision costs 128 full random continuations.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

using Bits = unsigned __int128;
using Random = std::mt19937_64;

static int count(Bits b) {
    return __builtin_popcountll(uint64_t(b)) + __builtin_popcountll(uint64_t(b >> 64));
}

static int first(Bits b) {
    return uint64_t(b) ? __builtin_ctzll(uint64_t(b)) : 64 + __builtin_ctzll(uint64_t(b >> 64));
}

// Rejection removes the modulo bias without relying on a platform's shuffle implementation.
static int draw(Random& gen, uint64_t n) {
    uint64_t x;
    do { x = gen(); } while (x < (-n) % n);
    return int(x % n);
}

struct Stones {
    Bits black = 0, white = 0;
    bool operator==(const Stones& t) const { return black == t.black && white == t.white; }
};

struct Game {
    const int n, pass, komi;
    const Bits full;
    Bits left = 0, right;
    std::vector<Stones> boards = {Stones{}};
    int passes = 0;

    Game(int size, int compensation)
      : n(size), pass(n*n), komi(compensation), full((Bits(1)<<pass)-1) {
        for (int i=0; i<pass; i+=n) left |= Bits(1)<<i;
        right = left << (n-1);
        boards.reserve(512);
    }
    bool black() const { return boards.size() % 2 == 1; }
    Bits empty() const { return full ^ (boards.back().black | boards.back().white); }
    Bits neighbors(Bits b) const {
        return ((b & ~left)>>1) | ((b & ~right)<<1) | (b>>n) | ((b<<n)&full);
    }
    // Flood to a fixed point. The caller restricts growth to stones of one color or empty points.
    Bits group(Bits seed, Bits field) const {
        Bits g = seed;
        for (;;) {
            Bits more = neighbors(g) & field & ~g;
            if (!more) return g;
            g |= more;
        }
    }
    bool successor(int a, Stones& out) const {
        if (passes >= 2 || a < 0 || a > pass) return false;
        out = boards.back();
        if (a == pass) return true;
        Bits point = Bits(1)<<a, spaces = empty();
        if (!(spaces & point)) return false;
        spaces ^= point;
        Bits& mine = black() ? out.black : out.white;
        Bits& theirs = black() ? out.white : out.black;
        mine |= point;
        // Remove all newly surrounded opponents before checking the placed group.
        for (Bits adj=neighbors(point)&theirs; adj;) {
            Bits connected = group(adj & -adj, theirs);
            // connected may include distant stones. Only remove inspected neighbors.
            adj &= ~connected;
            if (!(neighbors(connected)&spaces)) {
                theirs ^= connected;
                spaces |= connected;
            }
        }
        if (!(neighbors(point)&spaces)) {
            Bits connected = group(point, mine);
            if (!(neighbors(connected)&spaces)) mine ^= connected;
        }
        return std::find(boards.rbegin(), boards.rend(), out) == boards.rend();
    }
    bool play(int a) {
        Stones next;
        if (!successor(a, next)) return false;
        boards.push_back(next);
        passes = (a==pass) ? passes+1 : 0;
        return true;
    }
    int margin() const {
        const auto& s = boards.back();
        int score = count(s.black) - count(s.white) - komi;
        for (Bits open=empty(); open;) {
            Bits region = group(open & -open, open), edges = neighbors(region);
            score += count(region) * (int(bool(edges & s.black))-int(bool(edges & s.white)));
            open ^= region;
        }
        return score;
    }
    int rollout(Random& gen) {
        while (passes < 2) {
            // Uniform proposals among vacant points and pass. Remove only rejected points.
            Bits choices = empty();
            for (;;) {
                int k = draw(gen, count(choices)+1);
                if (!k) { play(pass); break; }
                Bits suffix = choices;
                while (--k) suffix &= suffix-1;
                if (play(first(suffix))) break;
                choices ^= suffix & -suffix;
            }
        }
        int m = margin();
        return int(m>0)-int(m<0);
    }
};

// UCT from https://github.com/google-deepmind/open_spiel/blob/4956843d7375e29a4c986425c66f897d7ac15340/open_spiel/python/algorithms/mcts.py#L117-L143
// Sum outcomes at each edge from the mover's point of view. All unvisited actions go first.
struct Edge {
    int move, child = -1, visits = 0, sum = 0;
};
struct Node {
    std::vector<Edge> edges;
    int visits = 0;

    Node(const Game& game, Random& gen) {
        Stones next;
        for (int a=0; a<=game.pass; ++a)
            if (game.successor(a, next)) edges.push_back({a});
        for (int i=int(edges.size()); i>1; --i)
            std::swap(edges[i-1], edges[draw(gen, i)]);
    }
    Edge& select() {
        if (visits < int(edges.size())) return edges[visits++];
        const double factor = 2*std::log(double(visits++));
        auto ucb = [factor](const Edge& e) {
            return double(e.sum)/e.visits + std::sqrt(factor/e.visits);
        };
        return *std::max_element(edges.begin(), edges.end(),
            [&ucb](const Edge& a, const Edge& b){ return ucb(a)<ucb(b); });
    }
};

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif

extern "C" EXPORT int analyze(int size, int komi, const int* moves, int length,
                              uint64_t seed, int trials, int* result) {
    if ((size!=7 && size!=9) || length<0 || trials<0) return -9999;
    Game game(size, komi);
    for (int i=0; i<length; ++i) if (!game.play(moves[i])) return -9999;
    if (!trials) {
        Stones temp;
        for (int a=0; a<=game.pass; ++a) result[a] = game.successor(a,temp);
        return game.margin();
    }
    if (game.passes>=2) return -9999;
    Random gen(seed);
    std::vector<Node> tree;
    tree.reserve(trials+1); // At most one new node per iteration, preserving path pointers.
    tree.emplace_back(game, gen);
    const int previous = game.passes;
    std::vector<Edge*> path;
    for (int i=0; i<trials; ++i) {
        game.boards.resize(length+1);
        game.passes = previous;
        path.clear();
        int node = 0;
        while (game.passes<2) {
            Edge& edge = tree[node].select();
            if (!game.play(edge.move)) return -9999;
            path.push_back(&edge);
            if (edge.child<0) {
                if (game.passes<2) {
                    edge.child = int(tree.size());
                    tree.emplace_back(game, gen);
                }
                break;
            }
            node = edge.child;
        }
        int z = game.rollout(gen);
        if (length % 2) z = -z;
        for (auto e : path) { ++e->visits; e->sum += z; z = -z; }
    }
    int choice = -1, highest = -1;
    for (const Edge& e : tree.front().edges) {
        result[e.move] = e.visits;
        if (e.visits > highest) { highest = e.visits; choice = e.move; }
    }
    return choice;
}
