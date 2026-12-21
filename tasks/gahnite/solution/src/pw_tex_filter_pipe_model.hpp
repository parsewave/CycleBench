#pragma once
#include "timing.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <deque>
#include <vector>
#include <stdexcept>

namespace texfilter {
using u32 = uint32_t;
using u64 = uint64_t;
using Line = std::array<u32, 4>;
using Params = texture::Timing;

struct Sample {
    u64 word = 0;
    int stream = 0;
    int tag() const { return word >> 47; }
    bool quad() const { return word >> 46 & 1; }
    int mode() const { return word >> 44 & 3; }
    int surface() const { return word >> 42 & 3; }
    int mip() const { return std::min(7, int((word >> 39 & 7) + (word >> 4 & 7))); }
    int fraction() const { return word & 15; }
    int passes() const {
        if (mode() == 3) return word >> 11 & 15;
        if (mode() == 2 && fraction() && mip() < 7) return 2;
        return 1;
    }
    int id() const { return stream * 6 + tag(); }
};
struct Block {
    int surface = 0, mip = 0, x = 0, y = 0;
    int tile() const { return surface * 2048 + mip * 256 + (y / 4) * 16 + x / 4; }
    int physical(int page) const { return page * 16 + (y & 3) * 4 + (x & 3); }
    int packed() const { return (surface << 15) | (mip << 12) | (y << 6) | x; }
};
struct Config {
    bool virt[4]{}, clamp[4]{};
    u32 bitmap[4][8]{};
    bool zero(Block b) const { return bitmap[b.surface][b.y / 8] >> ((b.tile()) & 31) & 1; }
    int coord(int s, int x, int n) const {
        return clamp[s] ? std::clamp(x, 0, n - 1) : ((x % n) + n) % n;
    }
    void write(int a, u32 v) {
        if (a < 4) {
            virt[a] = v & 1;
            clamp[a] = v & 2;
        } else if (a >= 16 && a < 48)
            bitmap[(a - 16) / 8][a % 8] = v;
    }
};
struct Footprint {
    int n = 0, cost = 0;
    std::array<Block, 4> blocks{};
    int required[4]{};
    struct Tap {
        int part = 0, byte = 0, weight = 0;
    };
    Tap texel[4][4]{};
    int pixel(int k, const Line *data) const {
        int v = 0;
        for (auto t : texel[k])
            v += t.weight * ((data[t.part][t.byte / 4] >> (8 * (t.byte % 4))) & 255);
        return v;
    }
    Footprint() = default;
    Footprint(const Config &cfg, const Params &p, Sample s, int pass);
};

inline Footprint::Footprint(const Config &cfg, const Params &p, Sample s, int pass) {
    int m = s.mip() + (s.mode() == 2 ? pass : 0), surface = s.surface(), dim = 256 >> m;
    int u = (s.word >> 27 & 4095) >> m, v = (s.word >> 15 & 4095) >> m;
    int x = u >> 4, y = v >> 4;
    if (s.mode() == 3) {
        auto sign = [](int d) { return d == 3 ? -1 : d; };
        x += pass * sign(s.word >> 9 & 3);
        y += pass * sign(s.word >> 7 & 3);
    }
    // Enumerate the actual addressed texels and retain first block visits.
    int span = int(s.quad()) + (s.mode() != 0);
    int column[3]{}, row[3]{};
    for (int k = 0; k < 3; k++) {
        column[k] = cfg.coord(surface, x + k, dim);
        row[k] = cfg.coord(surface, y + k, dim);
    }
    auto part = [&](int i, int j) {
        Block b{surface, m, column[i] / 4, row[j] / 4};
        for (int k = 0; k < n; k++)
            if (blocks[k].packed() == b.packed()) return k;
        blocks.at(n) = b;
        return n++;
    };
    for (int j = 0; j <= span; j++)
        for (int i = 0; i <= span; i++)
            part(i, j);
    cost = n == 4 ? p.CORNER_SPLIT_PEN : n == 2 ? p.EDGE_SPLIT_PEN : 0;
    if (blocks[0].tile() != blocks[n - 1].tile()) cost += p.MACRO_SPLIT_PEN;
    for (int k = 0; k < (s.quad() ? 4 : 1); k++) {
        for (int t = 0; t < 4; t++) {
            int i = k % 2 + (s.mode() ? t % 2 : 0), j = k / 2 + (s.mode() ? t / 2 : 0);
            int b = part(i, j);
            required[k] |= 1 << b;
            int wx = t % 2 ? u % 16 : 16 - u % 16, wy = t / 2 ? v % 16 : 16 - v % 16;
            texel[k][t] = {b, row[j] % 4 * 4 + column[i] % 4, wx * wy};
        }
    }
}

template <int Entries> struct Table {
    // Internal tree nodes point toward victims. Touch points each ancestor
    // away from the selected way. Inserts run after the demand lookup.
    int key[Entries]{}, data[Entries]{}, tree = 0, size = 0;
    int find(int value) const {
        for (int k = 0; k < size; k++)
            if (key[k] == value) return k;
        return -1;
    }
    void touch(int entry) {
        int node = Entries + entry;
        while (node > 1) {
            int path = node & 1;
            node /= 2;
            if (path)
                tree &= ~(1 << (node - 1));
            else
                tree |= 1 << (node - 1);
        }
    }
    void insert(int address, int value) {
        int w = find(address);
        if (w < 0) {
            if (size < Entries)
                w = size++;
            else {
                int node = 1;
                while (node < Entries)
                    node = node * 2 + ((tree >> (node - 1)) & 1);
                w = node - Entries;
            }
        }
        key[w] = address;
        data[w] = value;
        touch(w);
    }
};

struct Slot {
    Sample sample;
    Footprint region;
    int pass = 0, have = 0, turn_at = -1, lane = 0;
    bool blending = false;
    Line data[4]{};
    int sums[4]{};
    int remaining() const { return sample.passes() - pass; }
    void fold() {
        for (int k = 0; k < (sample.quad() ? 4 : 1); k++)
            sums[k] += region.pixel(k, data);
        pass++;
    }
    u64 result() const {
        int taps = sample.passes();
        int raw = region.pixel(lane, data), total = raw + sums[lane];
        if (sample.mode() == 2 && taps == 2)
            total = (sums[lane] * (16 - sample.fraction()) + raw * sample.fraction()) / 16;
        int pixel = sample.mode() == 3 ? total * (256 / taps) / 256 : total;
        u32 value = sample.quad() ? u32(pixel) : ((u32(taps) << 28) | (sample.mip() << 25) | total);
        return u64((sample.tag() << 3) | (sample.quad() << 2) | lane) << 32 | value;
    }
};
struct Lookup {
    int id = -1, part = 0;
    Block block;
    bool valid() const { return id >= 0; }
};
struct Walk {
    enum Phase { Free, Directory, WaitDirectory, Leaf, WaitLeaf, Complete };
    Phase phase = Free;
    Lookup q;
    int page = 0, at = 0;
};
struct History {
    bool valid = false;
    int x = 0, y = 0, dx = 0, dy = 0, conf = 0;
};
struct Pixel {
    int stream = -1;
    u64 payload = 0;
};
struct Input {
    bool valid[2]{}, stalled[2]{}, room[2]{true, true}, ready[2]{true, true};
    u64 request[2]{};
    bool block_valid = false, walk_valid = false, pf_ready = true, walk_ready = true;
    int route = 0, reply = 0;
    Line data{};
};
struct Output {
    int accepted = -1, stream = -1, block = 0, prefetch = -1, walk = -1;
    Pixel reply;
};
class Model {
    const Params p;

public:
    Config cfg;
    int now = 0, credits = 0, streak = 0, rr = 0, blend_rr = 0;
    std::array<Slot, 12> slots{};
    std::deque<int> loop, expander, drain;
    int delay = 0, part = 0;
    std::deque<Lookup> meta, probe, skip;
    std::array<Walk, 4> walks{};
    int held = -1, locked = -1, frozen = 0;
    Table<16> tlb;
    Table<8> directory;
    std::array<History, 16> history{};
    Block parent;
    bool staged = false;
    int extra = 0;
    Pixel accumulating;
    std::deque<Pixel> blend;
    explicit Model(const Params &settings)
        : p(settings), expander(p.TAP_EXPAND_LAT, -1), meta(p.ZERO_META_LAT), probe(p.TLB_HIT_LAT),
          skip(p.ZERO_SKIP_LAT), blend(p.FILTER_BLEND_LAT) {}
    void deliver(Lookup q, Line line);
    void pixel(const Input &in, Output &out);
    void train(Lookup q, const Input &in, Output &out);
    bool translate(const Input &in, Output &out);
    Output step(int cycle, const Input &in);
};

inline void Model::deliver(Lookup q, Line line) {
    auto &s = slots.at(q.id);
    if (s.have & (1 << q.part)) throw std::logic_error("duplicate block");
    s.have |= 1 << q.part;
    s.data[q.part] = line;
    if (s.remaining() > 1 && s.have == (1 << s.region.n) - 1) s.turn_at = now + p.RECIRC_TURN_LAT;
}
inline void Model::pixel(const Input &in, Output &out) {
    out.reply = blend.front();
    if (out.reply.stream >= 0 && !in.ready[out.reply.stream]) return;
    blend.pop_front();
    Pixel token;
    if (extra) {
        if (!--extra) token = accumulating;
    } else {
        int ready[2] = {-1, -1};
        for (int j = 0; j < 12; j++) {
            auto &s = slots[j];
            if (ready[j / 6] < 0 && s.blending && !(s.region.required[s.lane] & ~s.have))
                ready[j / 6] = j;
        }
        int j = ready[blend_rr] >= 0 ? ready[blend_rr] : ready[1 - blend_rr];
        if (j >= 0) {
            auto &s = slots[j];
            if (ready[0] >= 0 && ready[1] >= 0) blend_rr ^= 1;
            accumulating = {j / 6, s.result()};
            extra = s.sample.mode() == 3 ? (s.sample.passes() - 1) * p.ANISO_ACCUM_LAT : 0;
            if (!extra) token = accumulating;
            if (!s.sample.quad() || s.lane == 3)
                s.blending = false;
            else
                ++s.lane;
        }
    }
    blend.push_back(token);
}
inline void Model::train(Lookup q, const Input &in, Output &out) {
    // A staged parent occupies the output but does not suppress training.
    auto emit = [&](Block b) {
        if (!in.pf_ready || cfg.zero(b)) return;
        int page = b.tile();
        if (cfg.virt[b.surface]) {
            int w = tlb.find(page);
            if (w < 0) return;
            page = tlb.data[w];
        }
        out.prefetch = b.physical(page) * 8 + b.mip;
    };
    const bool sending_parent = staged;
    if (staged) {
        emit(parent);
        staged = false;
    }
    if (!q.valid()) return;
    auto b = q.block;
    auto &h = history[8 * (q.id / 6) + 2 * b.surface + b.mip % 2];
    int dx = b.x - h.x, dy = b.y - h.y;
    h.x = b.x;
    h.y = b.y;
    if (!h.valid) {
        h.valid = true;
        return;
    }
    if (!dx && !dy) return;
    if (h.dx != dx || h.dy != dy) {
        if (h.conf)
            --h.conf;
        else {
            h.dx = dx;
            h.dy = dy;
            h.conf = 1;
        }
        return;
    }
    h.conf = std::min(h.conf + 1, 3);
    if (h.conf < p.PF_CONF_THRESH || sending_parent) return;
    int dim = std::max(1, 64 >> b.mip);
    int x = cfg.coord(b.surface, b.x + dx, dim), y = cfg.coord(b.surface, b.y + dy, dim);
    if (x == b.x && y == b.y) return;
    emit({b.surface, b.mip, x, y});
    if (p.PF_DEGREE == 2 && b.mip < 7) {
        staged = true;
        parent = {b.surface, b.mip + 1, x / 2, y / 2};
    }
}

// Choose at most one demand for the cache but allow a different block
// to reserve a walker and an independent zero return in the same step.
inline bool Model::translate(const Input &in, Output &out) {
    // z leaves metadata, a leaves the virtual lookup pipe.
    auto a = probe.front(), z = meta.front();
    bool clear = z.valid() && cfg.zero(z.block);
    bool virt = z.valid() && !clear && cfg.virt[z.block.surface];
    int free = -1, resume = -1, send = -1;
    for (int j = 0; j < 4; j++) {
        auto &w = walks[j];
        if (free < 0 && w.phase == Walk::Free) free = j;
        if (resume < 0 && w.phase == Walk::Complete) resume = j;
        if (send < 0 && (w.phase == Walk::Directory || w.phase == Walk::Leaf) && now >= w.at)
            send = j;
    }
    if (held >= 0) send = held;
    if (send >= 0) {
        auto &w = walks[send];
        bool leaf = w.phase == Walk::Leaf;
        int tile = w.q.block.tile();
        out.walk = (send << 18) | (leaf << 17) |
                   (leaf ? (65536 | w.page | (tile & 63)) : (98304 | (tile >> 6)));
        held = in.walk_ready ? -1 : send;
        if (in.walk_ready) w.phase = leaf ? Walk::WaitLeaf : Walk::WaitDirectory;
    }
    // Source 0..3 resumes a walk, 4 reads the TLB, 5 goes direct.
    int way = tlb.find(a.block.tile());
    // A held demand retains both the route and page across TLB eviction.
    int choice = locked;
    if (choice < 0) {
        if (resume >= 0)
            choice = resume;
        else if (a.valid() && way >= 0)
            choice = 4;
        else if (!a.valid() && z.valid() && !clear && !virt)
            choice = 5;
    }
    Lookup transfer;
    bool fire = false;
    if (choice >= 0) {
        Lookup q = choice < 4 ? walks[choice].q : choice == 4 ? a : z;
        int page = locked >= 0   ? frozen
                   : choice < 4  ? walks[choice].page
                   : choice == 4 ? tlb.data[way]
                                 : z.block.tile();
        if (choice == 4 && locked < 0) {
            tlb.touch(way);
        }
        out.stream = q.id / 6;
        out.block = (q.block.physical(page) << 8) | (q.block.mip << 5) | ((q.id % 6) << 2) | q.part;
        fire = in.room[out.stream];
        locked = fire ? -1 : choice;
        frozen = page;
        if (fire) {
            transfer = q;
            if (choice < 4) walks[choice].phase = Walk::Free;
        }
    }
    train(transfer, in, out);
    bool alloc = a.valid() && way < 0 && free >= 0 && choice != 4;
    if (alloc) {
        auto &w = walks[free];
        int hit = directory.find(a.block.tile() / 64);
        w.q = a;
        w.at = now + p.PWC_HIT_LAT;
        if (hit >= 0) {
            directory.touch(hit);
            w.page = directory.data[hit];
            w.phase = Walk::Leaf;
        } else {
            w.phase = Walk::Directory;
            w.at += p.PWC_MISS_PEN;
        }
    }
    if (in.walk_valid) {
        auto &w = walks.at(in.reply >> 14);
        w.page = in.reply & 8191;
        if (in.reply & 8192) {
            if (w.phase != Walk::WaitLeaf) throw std::logic_error("unexpected leaf reply");
            tlb.insert(w.q.block.tile(), w.page);
            w.phase = Walk::Complete;
        } else {
            if (w.phase != Walk::WaitDirectory)
                throw std::logic_error("unexpected directory reply");
            directory.insert(w.q.block.tile() / 64, w.page);
            w.phase = Walk::Leaf;
            w.at = now + p.PWC_HIT_LAT;
        }
    }
    bool advance = !a.valid() || alloc || (choice == 4 && fire);
    if (advance) {
        probe.pop_front();
        probe.push_back(virt ? z : Lookup{});
    }
    if (skip.front().valid()) {
        deliver(skip.front(), Line{});
    }
    skip.pop_front();
    skip.push_back(clear ? z : Lookup{});
    if (in.block_valid)
        deliver({(in.route >> 5) * 6 + ((in.route >> 2) & 7), in.route & 3, {}}, in.data);
    return !z.valid() || clear || (virt && advance) || (choice == 5 && fire);
}

inline Output Model::step(int cycle, const Input &in) {
    now = cycle;
    Output out;
    // Snapshot the turn queue and drain capacity before shifting anything.
    // Visit stages downstream first so new work cannot fall through.
    int turn = -1;
    for (int j = 0; j < 12; j++)
        if (slots[j].turn_at >= 0 && slots[j].turn_at <= now) {
            turn = j;
            break;
        }
    if (loop.size() == 6) turn = -1;
    pixel(in, out);
    bool space = drain.size() < 2;
    if (translate(in, out)) {
        Lookup q;
        if (!drain.empty()) {
            int id = drain.front();
            auto &region = slots[id].region;
            q = {id, part, region.blocks[part]};
            if (++part == region.n) {
                drain.pop_front();
                part = 0;
            }
        }
        meta.pop_front();
        meta.push_back(q);
    }
    int head = expander.front();
    bool advance = head < 0;
    if (head >= 0) {
        if (delay > 0)
            --delay;
        else if (space) {
            advance = true;
            drain.push_back(head);
            auto &s = slots[head];
            s.have = s.lane = 0;
            s.blending = s.remaining() == 1;
        }
    }
    if (advance) {
        // Compare only fresh heads that can reserve a loop credit.
        int score[2] = {-1, -1};
        for (int j = 0; j < 2; j++)
            if (in.valid[j]) {
                Sample d{in.request[j], j};
                if (d.passes() == 1 || credits < 6)
                    score[j] = 2 * in.stalled[j] + (d.mip() >= p.MIP_PIN_LVL);
            }
        int chosen = score[0] == score[1] ? rr : int(score[1] > score[0]);
        bool fresh = score[chosen] >= 0;
        bool urgent = int(loop.size()) >= p.RECIRC_HIGH_WM;
        bool capped = streak >= p.RECIRC_BURST_CAP;
        int id = -1;
        if (!loop.empty() && (!fresh || urgent || !capped)) {
            id = loop.front();
            loop.pop_front();
            slots[id].fold();
            if (slots[id].remaining() == 1) --credits;
            streak = std::min(streak + 1, 7);
        } else if (fresh) {
            out.accepted = chosen;
            if (score[0] == score[1]) rr ^= 1;
            streak = 0;
            Sample sample{in.request[chosen], chosen};
            id = sample.id();
            slots.at(id) = Slot{};
            slots[id].sample = sample;
            if (sample.passes() > 1) ++credits;
        }
        if (id >= 0) {
            auto &s = slots[id];
            s.region = Footprint(cfg, p, s.sample, s.pass);
        }
        expander.pop_front();
        expander.push_back(id);
        delay = expander.front() < 0 ? 0 : slots[expander.front()].region.cost;
    }
    if (turn >= 0) {
        loop.push_back(turn);
        slots[turn].turn_at = -1;
    }
    return out;
}
} // namespace texfilter
