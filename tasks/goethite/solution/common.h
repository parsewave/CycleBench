#pragma once
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <deque>
#include <optional>
#include <vector>

namespace conv {
using U = std::uint32_t;
using Byte = unsigned char;
using Line = std::array<U,8>;
constexpr U memoryBytes = 1u << 24, cycleCap = 2000000;
constexpr U backing = 0x2000 / 32, external = 0x10000 / 32;
constexpr U interval = 128, beats = 32 / 8; // Eight bytes per external beat.

// Latencies include the admission clock where work begins on that clock.
// Thresholds are compared with the state indicated at their use site.
struct Timing {
    U macSleep = 16, macWake = 3;
    U coolRate = 2, warmAt = 192, hotAt = 320, coolAt = 128;
    // The last phase of each thermal period is inhibited.
    U warmPeriod = 4, hotPeriod = 2;
    U refillBelow = 224, alignCycles = 1, palettePorts = 2, unpackBytes = 2, runWidth = 2;
    U captureLock = 1;
    U cacheSleep = 20, cacheWake = 4;
    U cacheHit = 2, sweepCycles = 1, demandRank = 2, gatherRank = 3;
    U sramService = 6;
    U urgentLow = 6, urgentHigh = 18, limitAt = 21, admitPeriod = 2;
    U scrubPeriod = 128, cleanLock = 2, dirtyLock = 4, maxDefer = 8;
    U vectorAge = 32, eagerWords = 2, passCycles = 1, reluCycles = 2, quantCycles = 3;
    U bankSleep = 24, bankWake = 8;
    U pageHit = 4, pageOpen = 7, pageMiss = 10, maxHits = 4;
    U toWrite = 3, toRead = 4, batchHigh = 4, batchLow = 1, splitCycles = 1;
};

inline U little(const Byte* p) {
    return U(p[0]) | U(p[1])<<8 | U(p[2])<<16 | U(p[3])<<24;
}
inline void encode(Byte* p, U value) {
    for (U j=0; j<4; ++j) p[j] = Byte(value >> (j*8));
}

struct Memory {
    std::vector<Byte> bytes = std::vector<Byte>(memoryBytes);
    Line read(U line) const {
        Line data;
        for (U j=0; j<8; ++j) data[j] = little(&bytes[32*line+4*j]);
        return data;
    }
    void write(U line, U mask, const Line& data) {
        for (U j=0; j<8; ++j)
            if ((mask>>j)&1) encode(&bytes[32*line+4*j], data[j]);
    }
};

// All input addresses after descriptor admission are line indices. Outputs
// from the arithmetic units remain word indices until combined into a line.
struct TileDesc {
    U act, wt, idx, out, h, w, k, group, rowStride, outStride, post;
    bool packed, gather, reuse, bypass, direct;
    U taps() const { return h*w*k; }
};
struct DmaDesc { U src, dst, width, rows, srcStride, dstStride; };
struct Work {
    std::deque<TileDesc> tiles[2];
    std::deque<DmaDesc> transfers;
    bool append(U engine, const Byte* data) {
        auto word = [&](U i) { return little(data+4*i); };
        if (engine==2) {
            if (transfers.size()==32) return false;
            transfers.push_back({word(0)/32, word(1)/32, word(2)&65535, word(2)>>16,
                                 word(3)&65535, word(3)>>16});
        } else {
            if (tiles[engine].size()==64) return false;
            U shape=word(4), strides=word(5), f=word(6);
            tiles[engine].push_back({word(0)/32, word(1)/32, word(2)/32, word(3)/4,
                shape>>24, (shape>>16)&255, (shape>>8)&255, shape&255,
                strides&65535, strides>>16, f>>5,
                bool(f&1), bool(f&2), bool(f&4), bool(f&8), bool(f&16)});
        }
        return true;
    }
};

struct Totals {
    using Record = std::array<U,4>;
    U status=0, cycle=0, count[3]{}, crc[3]{}, last[3]{};
    std::vector<Record> records;

    // Folding in retirement order also gives the crossing prefix of a vector.
    void retire(U engine, U word, U amount) {
        U x = ~crc[engine] ^ word;
        for (U bit=0; bit<32; ++bit) x = (x>>1) ^ ((x&1) ? 0xedb88320u : 0);
        crc[engine] = ~x;
        auto& n=count[engine];
        bool crossing = n%interval + amount >= interval;
        n += amount;
        if (crossing) {
            records.push_back({engine,n/interval,cycle-last[engine],crc[engine]});
            last[engine]=cycle;
        }
    }
    std::array<U,12> header() const {
        return {status,cycle,count[0],count[1],count[2],crc[0],crc[1],crc[2],U(records.size()),0,0,0};
    }
};

struct Arbitration {
    int cursor=0, held=-1;
    int pick(U requests, int n) const {
        if (held>=0) {
            assert((requests>>held)&1);
            return held;
        }
        for (int j=0; j<n; ++j) {
            int i=(cursor+j)%n;
            if ((requests>>i)&1) return i;
        }
        return -1;
    }
    void grant(int i, int n, bool ready=true) {
        if (i<0) return;
        held=ready ? -1 : i;
        cursor=(i+1)%n;
    }
};

struct Retention {
    U idle=0, wake=0;
    bool asleep=false;
    bool ready() const { return !asleep && !wake; }
    void update(bool busy, bool demand, bool enabled, U threshold, U recovery) {
        if (wake) --wake;
        else if (asleep) {
            if (demand) {
                idle=0;
                asleep=false;
                wake=recovery-1;
            }
        } else if (busy) idle=0;
        else if (enabled && ++idle>=threshold) asleep=true;
    }
};

// A read remembers its final consumer. Only cache fills and DMA bypass
// the tile reorder buffers. No address bits encode a scheduling decision.
enum class Port { Stride, Gather, Index, Dense, Packed, Fill, Dma };
struct Read {
    U line=0, engine=0;
    Port port=Port::Stride;
    U slot=0, length=1;
};
struct Response { Read read; Line data; };
struct Store { U line, mask; Line data; };
struct Tap {
    U engine, pixel, k, group, mode, address, sum;
    bool first, last, zero;
    U slot() const { return engine*16 + pixel%16; }
};
} // namespace conv
