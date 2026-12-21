#pragma once
#include "timing.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <tuple>

namespace vp {
using Word = uint32_t;
using Wide = unsigned __int128;
constexpr unsigned Interval = 128;
constexpr unsigned RunLimit = 300000;
constexpr int ClockNs = 10;
constexpr int LineBytes = 16;
constexpr int AllBytes = 0xffff;

enum Opcode {
    ADD,
    SUB,
    AND,
    OR,
    XOR,
    SLT,
    SHADD,
    ROTXOR,
    MUL16,
    SRLV,
    DIVU,
    REMU,
    ADDI,
    LDW,
    LDH,
    LRW,
    LUI,
    STW,
    STH,
    FENCE,
    SCW,
    BEQ,
    BNE,
    BLTU,
    JMP,
    CALL,
    RET
};

struct Image {
    using Code = std::array<Word, 1024>;
    std::array<Code, 3> code;
    std::array<Word, 16384> data{};
    Word target = 0, cap = RunLimit;
    Image() {
        for (auto &text : code)
            text.fill(~0u);
    }
};

struct Record {
    Word core, index, duration, digest;
};
struct Results {
    std::array<Record, 96> records{};
    std::array<Word, 3> total{};
    Word count = 0, crc = 0;
    bool done = false, timeout = false, fault = false;
    void append(int core, Word now, Word digest) {
        auto &r = records[count++];
        r = {Word(core), 0, now - total[core], digest};
        total[core] = now;
    }
    void order() {
        std::stable_sort(records.begin(), records.begin() + count,
                         [](const auto &a, const auto &b) { return a.core < b.core; });
        Word next[3]{};
        for (Word i = 0; i < count; ++i)
            records[i].index = next[records[i].core]++;
    }
};

// Reflected CRC over little-endian words, used for both snapshots.
struct Crc {
    Word state = ~0u;
    void put(Word x) {
        state ^= x;
        for (int i = 0; i < 32; ++i)
            state = (state >> 1) ^ ((state & 1) ? 0xedb88320u : 0);
    }
    Word value() const { return ~state; }
};

// Small age-ordered hardware queues. Admission uses occupancy before this
// edge, even if a pop on the edge will free a slot.
template <class T, unsigned Capacity> struct Queue {
    T entries[Capacity]{};
    unsigned count = 0;
    unsigned size() const { return count; }
    T *begin() { return entries; }
    T *end() { return entries + count; }
    const T *begin() const { return entries; }
    const T *end() const { return entries + count; }
    const T &operator[](unsigned j) const { return entries[j]; }
    T &operator[](unsigned j) { return entries[j]; }
    bool empty() const { return count == 0; }
    bool room() const { return count < Capacity; }
    T front() const { return count ? entries[0] : T{}; }
    void erase(unsigned i) {
        for (++i; i < count; ++i)
            entries[i - 1] = entries[i];
        --count;
    }
    void push_back(T x) { entries[count++] = x; }
    void clock(bool take, bool present, T next) {
        bool write = room() && present;
        if (take && count) erase(0);
        if (write) push_back(next);
    }
};

inline Wide merge(Wide line, unsigned lanes, Wide data) {
    if (lanes == AllBytes) return data;
    for (int b = 0; b < LineBytes; ++b)
        if (lanes >> b & 1) {
            Wide mask = Wide(255) << (8 * b);
            line = (line & ~mask) | (data & mask);
        }
    return line;
}

// A read latches its result for the next edge. The caller arbitrates
// the port before issuing exactly one operation.
template <unsigned Lines> struct Ram {
    std::array<Wide, Lines> lines{};
    Wide output = 0;
    void access(int j, bool write = false, unsigned lanes = AllBytes, Wide data = 0) {
        if (write)
            lines[j] = merge(lines[j], lanes, data);
        else
            output = lines[j];
    }
};

struct Access {
    int op = 0, addr = 0;
    Word data = 0;
    int line() const { return addr / LineBytes; }
    bool post() const { return op == STW || op == STH; }
    bool write() const { return post() || op == SCW; }
    bool load() const { return op == LDW || op == LDH; }
    unsigned lanes() const { return (op == STH ? 3 : 15) << (addr % LineBytes); }
    Wide bus() const { return Wide(data) << (addr % LineBytes * 8); }
};
struct CacheReply {
    bool accepted = false, valid = false, failed = false, drained = false;
    Word data = 0;
};
struct Division {
    bool valid = false, remainder = false;
    Word x = 0, y = 0;
};
struct Quotient {
    bool valid = false;
    Word data = 0;
};

// Typed coherence messages. The fabric only routes whole messages.
enum MessageType {
    GetS = 1,
    GetM,
    ReserveRead,
    Mark,
    Upgrade,
    Commit,
    Prefetch,
    PutM,
    Inv = 16,
    FwdS,
    FwdM,
    BackInv,
    DataS = 24,
    DataE,
    DataM,
    ScAck,
    PutAck,
    InvAck,
    FwdData
};
struct Packet {
    int op = 0, line = 0, src = 0, origin = 0;
    bool flag = false; // dirty, SC success or prefetched, according to type
    Wide data = 0;
};
struct MemoryRequest {
    bool write = false;
    int line = 0, src = 0, id = 0;
    Wide data = 0;
    int bank() const { return line & 3; }
    int row() const { return line >> 6; }
};

// One arbiter per destination. Receive FIFO space represents unspent
// credits. Injection takes place only after all four arbiters have run.
struct Fabric {
    static constexpr int Home = 3, Request = 0, Probe = 1, Response = 2;
    static constexpr int Channels = 3, Lanes = 4 * Channels;
    using Fifo = Queue<Packet, 2>;
    Fifo tx[4][Lanes], rx[4][Channels];
    struct Offer {
        bool valid = false;
        int dst = 0;
        Packet packet{};
    };
    Offer offers[Lanes]{};
    int cursor[4]{};
    bool take[4][Channels]{};

    bool ready(int src, int vc, int dst) const {
        return src != dst && tx[dst][src * Channels + vc].room();
    }
    void send(int src, int vc, int dst, bool valid, Packet p) {
        offers[src * Channels + vc] = {valid && ready(src, vc, dst), dst, p};
    }
    void clock() {
        for (int d = 0; d < 4; ++d) {
            int selected = -1;
            Packet data{};
            for (int i = 0; i < Lanes; ++i) {
                int j = (cursor[d] + i) % Lanes;
                auto &q = tx[d][j];
                if (q.empty() || !rx[d][j % Channels].room()) continue;
                selected = j % Channels;
                data = q.front();
                q.erase(0);
                cursor[d] = (j + 1) % Lanes;
                break;
            }
            for (int vc = 0; vc < Channels; ++vc)
                rx[d][vc].clock(take[d][vc], vc == selected, data);
        }
        for (int j = 0; j < Lanes; ++j) {
            auto &o = offers[j];
            if (o.valid) tx[o.dst][j].push_back(o.packet);
            o.valid = false;
        }
    }
};
} // namespace vp
