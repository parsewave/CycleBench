#pragma once
#include "processor.h"
#include <algorithm>
#include <deque>
#include <vector>
#include <map>

namespace tex {
struct Reply {
    int time, tag, lane;
};

// The TLB and its directory use the same binary tree pseudo-LRU rule.
// The value associated with a key is immutable and lives in Config.
template<int N> struct Directory {
    int key[N]{};
    bool valid[N]{}, tree[N]{};
    int find(int k) const {
        for (int i = 0; i < N; ++i) if (valid[i] && key[i] == k) return i;
        return -1;
    }
    void touch(int way) {
        for (int i = way + N; i > 1; i >>= 1) tree[i >> 1] = !(i & 1);
    }
    void install(int k) {
        int way = find(k);
        if (way < 0) {
            for (int i = 0; i < N; ++i) if (!valid[i]) { way = i; break; }
            if (way < 0) {
                int i = 1;
                while (i < N) i = i * 2 + tree[i];
                way = i - N;
            }
        }
        valid[way] = true;
        key[way] = k;
        touch(way);
    }
};

class Sampler {
    struct Entry {
        Sample sample{};
        int pass = 0, lane = 0, left = 0, ready = 0;
        int times[4]{};
        bool active = false;
    };
    struct Request {
        int time = 0, slot = 0;
        Block block{};
        int stream() const { return slot / 6; }
        int index = 0;
        int key() const { return slot * 4 + index; }
        int mip() const { return (block.tile >> 8) & 7; }
    };
    enum Access { Texture, Page, DirectoryRead };
    struct Transaction {
        int time = 0, addr = 0;
        Access type = Texture;
        int id = 0;
    };
    struct Bank {
        std::deque<Transaction> queue;
        Transaction current;
        bool active = false;
        int available = 0;
    };
    struct Way {
        int addr = -1, age = 3;
    };
    struct Miss {
        int addr = -1, mip = 0;
        bool prefetch = false;
        std::vector<int> waiting;
    };
    struct History {
        bool valid = false;
        int x = 0, y = 0, dx = 0, dy = 0, confidence = 0;
    };
    const Config& cfg;
    Entry table[12];
    std::deque<int> input[2];
    std::deque<std::pair<int, int>> recirc;
    int splitStart = -16, splitEnd = -16, nextGrant = 0;
    int ingress = 0, credits = 0, burst = 0, drain = 0;
    std::deque<Request> blocks;
    int blend = 0, accumulatorFree = 0;
    Directory<16> tlb;
    Directory<8> directory;
    int translateFree = 0, released = -1;
    Request walk[4];
    bool walking[4]{};
    // The block FIFO and its skid buffer can absorb six demands.
    static constexpr unsigned demandCapacity = 4 + 2;
    std::deque<Request> demand[2], prefetch;
    History history[16];
    int probe = 0, parentProbe = -1;
    Way sets[64][4];
    Miss miss[8];
    int cacheFree = 0, cacheTurn = 0, fanout = 0;
    std::deque<int> fills;
    Bank bank[4];
    std::multimap<int, Transaction> requests, responses;
    int busFree = 0, busTurn = 0, walkBurst = 0;
    void expand(int d);
    void translate(int d);
    void observe(Request req);
    void cache(int d);
    void memory(int d);
    void finish(int id, int t);
    void accumulate(int d);
    void schedule(int time, int addr, Access type, int id) {
        requests.emplace(time, Transaction{time, addr, type, id});
    }
    void enqueue(Request req);
public:
    bool pressure[2]{};
    explicit Sampler(const Config& config) : cfg(config) {}
    std::deque<Reply> returns[2];
    bool accept(int id) const { return input[id].size() < 5; }
    void issue(int d, const Sample& s);
    void tick(int d);
};
}
