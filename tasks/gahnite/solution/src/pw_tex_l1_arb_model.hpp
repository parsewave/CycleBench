#pragma once
#include "timing.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <deque>
#include <vector>
#include <stdexcept>

namespace texcache {
using u32 = uint32_t;
using u64 = uint64_t;
using Line = std::array<u32, 4>;
using Params = texture::Timing;

struct Request {
    int address = 0, mip = 0, route = 0;
};
struct Fill {
    int id = 0;
    Line data{};
};
struct Miss {
    int address = -1, mip = 0;
    bool speculative = false, epoch = false;
    std::vector<int> waiters;
};
struct Entry {
    int address = -1, age = 0;
    Line data{};
};
struct Input {
    bool valid[2]{}, stalled[2]{}, predict = false, returning = false;
    Request demand[2], pf;
    Fill fill;
    bool request_ready = true, upgrade_ready = true, response_ready = true;
};
struct Output {
    bool ready[2]{}, pf_ready = false, fill_ready = false;
    int request = -1, upgrade = -1, response = -1;
    Line data{};
};
class Model {
    const Params p;

public:
    explicit Model(const Params &settings) : p(settings) {}
    std::deque<Request> queues[2], probes;
    std::deque<Fill> fills;
    std::array<Miss, 8> misses;
    std::array<std::array<Entry, 4>, 64> sets;
    enum Phase { Idle, Delay, Hit, Install };
    Phase phase = Idle;
    int now = 0, due = 0, probe_at = 0, turn = 0, route = 0, slot = 0, index = 0;
    Line returning{};
    static int set(int a) {
        int direct = ((a >> 3) & 32) | ((a << 1) & 24) | ((a >> 2) & 4) | (a & 3);
        int color = ((a >> 9) & 56) | ((a >> 14) & 6) | ((a >> 9) & 1);
        return direct ^ color;
    }
    int resident(int address) const {
        for (int i = 0; i < 4; i++)
            if (sets[set(address)][i].address == address) return i;
        return -1;
    }
    int pending(int address) const {
        for (int i = 0; i < 8; i++)
            if (misses[i].address == address) return i;
        return -1;
    }
    void install();
    Output step(int cycle, const Input &in);
};

inline void Model::install() {
    auto packet = fills.front();
    fills.pop_front();
    slot = packet.id;
    auto &miss = misses[slot];
    auto &ways = sets[set(miss.address)];
    int victim = -1;
    for (int w = 0; w < 4; ++w)
        if (ways[w].address < 0) {
            victim = w;
            break;
        }
    while (victim < 0) {
        for (int w = 0; w < 4; ++w)
            if (ways[w].age == 3) {
                victim = w;
                break;
            }
        if (victim < 0) {
            for (auto &way : ways)
                ++way.age;
        }
    }
    bool coarse = miss.mip >= p.MIP_PIN_LVL;
    int age = coarse ? p.SRRIP_COARSE_INS : p.SRRIP_FINE_INS;
    if (miss.speculative) age = coarse ? p.SRRIP_FINE_INS : 3;
    returning = packet.data;
    ways[victim] = {miss.address, age, returning};
    phase = Install;
    due = now + p.L1_FILL_LAT - 1;
    index = 0;
}

inline Output Model::step(int cycle, const Input &in) {
    now = cycle;
    Output out;
    for (int s = 0; s < 2; s++)
        out.ready[s] = queues[s].size() < 4;
    out.pf_ready = probes.size() < 4;
    out.fill_ready = fills.size() < 4;
    // A fill owns the single port until the final waiter is served.
    if (phase == Idle && !fills.empty()) install();
    if (phase == Idle) {
        int free = 0, vacancy = -1;
        for (int j = 7; j >= 0; --j)
            if (misses[j].address < 0) {
                free++;
                vacancy = j;
            }
        // Filter for eligibility first, then compare pressure, scarce-slot
        // merges and coarse mip, in that order. Rotate only on ties.
        int rank[2] = {-1, -1};
        for (int s = 0; s < 2; ++s)
            if (!queues[s].empty()) {
                auto q = queues[s].front();
                int id = pending(q.address);
                if (resident(q.address) < 0) {
                    if (id < 0 && (!free || !in.request_ready)) continue;
                    if (id >= 0 && (misses[id].waiters.size() >= 4 ||
                                    (misses[id].speculative && !in.upgrade_ready)))
                        continue;
                }
                rank[s] = 4 * in.stalled[s] + 2 * (id >= 0 && free <= 2) + (q.mip >= p.MIP_PIN_LVL);
            }
        bool allocate = false, prefetch = false;
        Request chosen;
        if (std::max(rank[0], rank[1]) >= 0) {
            int s = rank[0] == rank[1] ? turn : int(rank[1] > rank[0]);
            if (rank[0] == rank[1]) turn ^= 1;
            chosen = queues[s].front();
            queues[s].pop_front();
            int way = resident(chosen.address), id = pending(chosen.address);
            if (way >= 0) {
                auto &e = sets[set(chosen.address)][way];
                e.age = p.SRRIP_HIT_DEC == 2 ? 0 : std::max(e.age - 1, 0);
                returning = e.data;
                route = chosen.route;
                phase = Hit;
                due = now + p.L1_HIT_LAT - 1;
            } else if (id >= 0) {
                auto &m = misses[id];
                if (m.speculative) out.upgrade = 2 * id + m.epoch;
                m.speculative = false;
                m.waiters.push_back(chosen.route);
                phase = Delay;
                due = now + p.MSHR_MERGE_LAT - 1;
            } else
                allocate = true;
        } else if (queues[0].empty() && queues[1].empty() && !probes.empty() && now >= probe_at) {
            chosen = probes.front();
            bool drop = free < 2 || resident(chosen.address) >= 0 || pending(chosen.address) >= 0;
            if (drop || in.request_ready) {
                probes.pop_front();
                probe_at = now + p.PF_PROBE_GAP;
                allocate = prefetch = !drop;
            }
        }
        if (allocate) {
            auto &m = misses[vacancy];
            m.address = chosen.address;
            m.mip = chosen.mip;
            m.speculative = prefetch;
            if (!prefetch) m.waiters.push_back(chosen.route);
            out.request = (m.address << 5) | (vacancy << 2) | (m.epoch << 1) | prefetch;
            phase = Delay;
            due = now + p.MSHR_ALLOC_LAT - 1;
        }
    }
    // Service can end on this very edge for a one-cycle operation.
    if (phase != Idle && due <= now) {
        out.data = returning;
        if (phase == Hit) out.response = route;
        if (phase == Install && !misses[slot].waiters.empty())
            out.response = misses[slot].waiters.at(index);
        if (out.response < 0 || in.response_ready) {
            bool again = false;
            if (phase == Install) {
                auto &m = misses[slot];
                if (++index < int(m.waiters.size())) {
                    due = now + p.MSHR_RET_STAGGER;
                    again = true;
                } else {
                    m.address = -1;
                    m.epoch = !m.epoch;
                    m.waiters.clear();
                }
            }
            if (!again) phase = Idle;
        } else
            due++;
    }
    for (int s = 0; s < 2; s++)
        if (in.valid[s] && out.ready[s]) queues[s].push_back(in.demand[s]);
    if (in.predict && out.pf_ready) probes.push_back(in.pf);
    if (in.returning && out.fill_ready) fills.push_back(in.fill);
    return out;
}
} // namespace texcache
