#pragma once
#include <array>
#include <cstdint>
#include <deque>
#include <vector>
#include "pw_tex_shader_model.hpp"
#include "pw_tex_l1_arb_model.hpp"
#include "pw_tex_filter_pipe_model.hpp"
#include "pw_tex_mem_model.hpp"

namespace texture {
using u64 = std::uint64_t;
using u32 = std::uint32_t;

struct Response {
    int route = 0;
    texcache::Line data{};
};

// Both endpoints see the old two-entry skid buffer. A simultaneous pop
// cannot create space for a push into an already full link.
template <class T> struct Link {
    std::deque<T> q;
    bool valid() const { return !q.empty(); }
    bool ready() const { return q.size() < 2; }
    T front() const { return q.empty() ? T{} : q.front(); }
    void update(bool push, T value, bool pop) {
        bool accepted = push && ready();
        if (pop && valid()) q.pop_front();
        if (accepted) q.push_back(value);
    }
};

struct StreamState {
    u32 ops = 0;
    u32 hash = 2166136261u;
    u32 last = 0;
    void retire(int tag, u32 value) {
        ++ops;
        for (unsigned char b :
             {(unsigned char)tag, (unsigned char)value, (unsigned char)(value >> 8),
              (unsigned char)(value >> 16), (unsigned char)(value >> 24)})
            hash = (hash ^ b) * 0x1000193u;
    }
};

struct Checkpoint {
    u32 stream = 0;
    u32 index = 0;
    u32 cycles = 0;
    u32 digest = 0;
};

constexpr u32 run_limit = 262144;
constexpr u32 interval = 128;
constexpr u32 capacity = 1024;
enum Status : u32 { Busy = 1, Done = 2, Limit = 4, Error = 8 };

// Persistent MMIO state survives a soft reset. Holes in configuration
// space have no effect. Page-map defaults are provided by the memory.
struct Image {
    std::array<std::array<u32, 1024>, 2> imem{};
    texfilter::Config surface;
    std::array<int, 8192> pages{};
    Image() { clear_config(); }
    void clear_config() {
        surface = {};
        for (int v = 0; v < 8192; ++v)
            pages[v] = v ^ ((v >> 4) & 15);
    }
    void configure(u32 index, u32 word) {
        if (index < 48) surface.write(index, word);
        if (index >= 8192) pages.at(index - 8192) = word & 8191;
    }
};

struct Result {
    StreamState streams[2];
    std::vector<Checkpoint> checkpoints;
    u32 status = 0;

    // Retire both streams on the terminating edge, even if storage fills
    // between them. The digest includes the operation creating the mark.
    void retire(u32 cycle, const texcore::Output (&core)[2]) {
        bool checkpoints_overflow = false;
        for (u32 i = 0; i < 2; ++i) {
            if (!core[i].retiring) continue;
            auto &s = streams[i];
            s.retire(core[i].tag, core[i].value);
            if (s.ops % interval) continue;
            if (checkpoints.size() == capacity) {
                checkpoints_overflow = true;
                continue;
            }
            checkpoints.push_back({i, s.ops / interval - 1, cycle - s.last, s.hash});
            s.last = cycle;
        }
        const bool fault = checkpoints_overflow || core[0].error || core[1].error;
        bool halted = core[0].halted && core[1].halted;
        if (fault || halted || cycle == run_limit) {
            status = Done | (status & Error);
            if (fault)
                status |= Error;
            else if (!halted)
                status |= Limit;
        }
    }
};

class Model {
    texcore::Model core[2];
    texfilter::Model filter;
    texcache::Model cache;
    texmem::Model memory;
    Link<u64> tiq[2], reply[2];
    Link<int> demand[2], probe, request, upgrade, walk, leaf;
    Link<Response> blocks, fills;
    u32 cycle = 0;

public:
    explicit Model(const Image &image, const Timing &timing = {})
        : core{texcore::Model(timing), texcore::Model(timing)}, filter(timing), cache(timing),
          memory(timing) {
        for (int i = 0; i < 2; ++i)
            core[i].program = image.imem[i];
        filter.cfg = image.surface;
        memory.pages = image.pages;
    }

    // START has already loaded PC 0. The first call visits device edge 1.
    // Components share only latched pressure and the old link contents.
    void tick(Result &result) {
        ++cycle;
        texcore::Output c[2];
        texfilter::Input f;
        texcache::Input l;
        texmem::Input m;
        for (int i = 0; i < 2; ++i) {
            texcore::Input u;
            u.ready = tiq[i].ready();
            u.response = reply[i].valid();
            u.reply = reply[i].front();
            c[i] = core[i].step(cycle, u);
            f.stalled[i] = l.stalled[i] = c[i].stalled;
            f.valid[i] = tiq[i].valid();
            f.request[i] = tiq[i].front();
            f.ready[i] = reply[i].ready();
            f.room[i] = demand[i].ready();
            l.valid[i] = demand[i].valid();
            // Demand encodes physical block, mip and a tag/part route.
            int b = demand[i].front();
            l.demand[i] = {b >> 8, (b >> 5) & 7, (b & 31) + i * 32};
        }
        f.block_valid = blocks.valid();
        f.data = blocks.front().data;
        f.route = blocks.front().route;
        f.walk_valid = leaf.valid();
        f.reply = leaf.front();
        f.pf_ready = probe.ready();
        f.walk_ready = walk.ready();
        auto fo = filter.step(cycle, f);
        l.predict = probe.valid();
        l.pf = {probe.front() >> 3, probe.front() & 7, 0};
        l.returning = fills.valid();
        l.fill = {fills.front().route, fills.front().data};
        l.response_ready = blocks.ready();
        l.request_ready = request.ready();
        l.upgrade_ready = upgrade.ready();
        auto lo = cache.step(cycle, l);
        m.fill_valid = request.valid();
        int a = request.front();
        // Fill request fields are address, miss ID, generation and PF.
        m.fill = {a >> 5, (a >> 2) & 7, false, bool(a & 1), bool(a & 2)};
        m.promote = upgrade.valid();
        m.upgrade = upgrade.front();
        m.walk_valid = walk.valid();
        // The three-bit return ID carries the walk slot and leaf bit.
        m.walk = {walk.front() & 131071, walk.front() >> 17, true};
        m.fill_ready = fills.ready();
        m.walk_ready = leaf.ready();
        auto mo = memory.step(cycle, m);

        // Commit all thirteen link handshakes only after every decision.
        for (int i = 0; i < 2; ++i) {
            tiq[i].update(c[i].sending, c[i].packet, fo.accepted == i);
            reply[i].update(fo.reply.stream == i, fo.reply.payload, true);
            demand[i].update(fo.stream == i, fo.block, lo.ready[i]);
        }
        blocks.update(lo.response >= 0, {lo.response, lo.data}, true);
        probe.update(fo.prefetch >= 0, fo.prefetch, lo.pf_ready);
        walk.update(fo.walk >= 0, fo.walk, mo.takes_walk);
        leaf.update(mo.walk, (mo.id << 13) | mo.directory, true);
        request.update(lo.request >= 0, lo.request, mo.takes_fill);
        upgrade.update(lo.upgrade >= 0, lo.upgrade, true);
        fills.update(mo.fill, {mo.id, mo.words}, lo.fill_ready);
        result.retire(cycle, c);
    }
};
} // namespace texture
