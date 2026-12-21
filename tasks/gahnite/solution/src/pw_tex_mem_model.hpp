#pragma once
#include "timing.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <deque>
#include <vector>
#include <stdexcept>

namespace texmem {
using u32 = uint32_t;
using u64 = uint64_t;
using Line = std::array<u32, 4>;
using Params = texture::Timing;

struct Request {
    int address = 0, id = 0;
    bool walk = false, speculative = false, epoch = false;
    int bank() const { return (address ^ (address >> 4)) & 3; }
};
struct Input {
    bool fill_valid = false, walk_valid = false, promote = false;
    Request fill, walk;
    unsigned upgrade = 0;
    bool fill_ready = true, walk_ready = true;
};
struct Output {
    bool takes_fill = false, takes_walk = false;
    bool fill = false, walk = false;
    int id = 0, directory = 0;
    Line words{};
};
struct Bank {
    std::deque<Request> queue;
    Request current;
    bool busy = false;
    int eligible = 0;
};
struct Lifetime {
    bool active = false, promoted = false, early = false, epoch = false, done = false, old = false;
};
class Model {
    const Params p;

public:
    explicit Model(const Params &settings) : p(settings) {}
    int now = 0, held = -1, last = -1, next_bus = 0, streak = 0, rr = 0;
    bool was_walk = false;
    std::array<Bank, 4> banks{};
    std::array<Lifetime, 8> ids{};
    std::array<int, 8192> pages{};
    bool demand(Request r) const { return !r.walk && (!r.speculative || ids[r.id].promoted); }
    Output step(int cycle, const Input &in);
};

inline Output Model::step(int cycle, const Input &in) {
    now = cycle;
    Output out;
    int a = in.fill.bank(), b = in.walk.bank();
    out.takes_walk = banks[b].queue.size() < 4;
    out.takes_fill = banks[a].queue.size() < 4 && (!in.walk_valid || a != b);
    // Rotate within a class, then select the class using the demand streak.
    std::vector<int> walks, demands, speculative;
    for (int k = 0; k < 4; k++) {
        int j = (k + rr) % 4;
        auto &bank = banks[j];
        if (bank.busy && bank.eligible <= now) {
            auto r = bank.current;
            (r.walk ? walks : demand(r) ? demands : speculative).push_back(j);
        }
        if (!bank.busy && bank.eligible <= now && !bank.queue.empty()) {
            bank.current = bank.queue.front();
            bank.queue.pop_front();
            bank.busy = true;
            bank.eligible = now + p.MEM_BANK_LAT;
        }
    }
    if (out.takes_fill && in.fill_valid) banks[a].queue.push_back(in.fill);
    if (out.takes_walk && in.walk_valid) banks[b].queue.push_back(in.walk);
    int selected = held;
    if (held < 0) {
        bool priority = !walks.empty() && (demands.empty() || streak < p.WALK_BURST_CAP);
        const auto &tier = priority ? walks : demands.empty() ? speculative : demands;
        if (!tier.empty()) {
            int j = tier.front();
            Request r = banks[j].current;
            if (now >= next_bus || (j == last && r.walk == was_walk)) {
                selected = j;
                if (tier.size() > 1) {
                    rr = (j + 1) % 4;
                }
                if (demand(r)) streak = 0;
                if (r.walk && !demands.empty()) streak = std::min(streak + 1, 3);
            }
        }
    }
    // A fill owns both beats. Only the second exports a complete line.
    int finished = -1;
    if (selected >= 0) {
        Request r = banks[selected].current;
        out.walk = r.walk;
        out.fill = !r.walk && held >= 0;
        out.id = r.id;
        out.directory = (r.id & 1) ? pages[r.address & 8191] : (r.address & 127) << 6;
        for (int k = 0; k < 4; k++)
            out.words[k] = u32(4 * r.address + k) * 0x04010201u + 0x13572468u;
        held = selected;
        if ((out.walk && in.walk_ready) || (out.fill && in.fill_ready)) {
            if (out.fill) finished = r.id;
            held = -1;
            banks[selected].busy = false;
            banks[selected].eligible = now + p.MEM_BANK_BUSY + 1;
            next_bus = now + p.MEM_SPLIT_GAP + 1;
            last = selected;
            was_walk = r.walk;
        }
    }

    // Reconcile early promotion, concurrent arrival and stale generation.
    // A final beat closes the generation even if promoted this edge.
    bool arrival = in.fill_valid && out.takes_fill;
    if (in.promote && !(arrival && int(in.upgrade >> 1) == in.fill.id)) {
        int id = in.upgrade >> 1;
        bool epoch = in.upgrade & 1;
        auto &item = ids[id];
        if (item.active)
            item.promoted |= epoch == item.epoch;
        else if (!item.done || item.old != epoch) {
            item.promoted = true;
            item.early = epoch;
        }
    }
    if (out.takes_fill && in.fill_valid) {
        auto &item = ids[in.fill.id];
        item.active = true;
        item.epoch = in.fill.epoch;
        item.promoted = (item.promoted && item.epoch == item.early) ||
                        (in.promote && int(in.upgrade) == 2 * in.fill.id + int(item.epoch));
    }
    if (finished >= 0) {
        auto &item = ids[finished];
        item.active = item.promoted = false;
        item.done = true;
        item.old = item.epoch;
    }
    return out;
}
} // namespace texmem
