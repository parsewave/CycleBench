#pragma once
#include "bus.h"

namespace vp {
struct Cache {
    struct Line {
        bool valid = false, dirty = false;
        U tag = 0;
        LineData data{};
    };
    struct Set {
        Line way[4];
        int half = 0, leaf[2]{};
        int lookup(U tag) const {
            for (int i = 0; i < 4; ++i)
                if (way[i].valid && way[i].tag == tag) return i;
            return -1;
        }
        void touch(int h) { half = 1 - h/2; leaf[h/2] = 1 - h%2; }
        int victim() const {
            for (int i = 0; i < 4; ++i) if (!way[i].valid) return i;
            return 2*half + leaf[half];
        }
    } sets[8];

    Request pending[2]{};
    Response response[2];
    enum Engine { Idle, RequestLine, Collect } state = Idle;
    U dest = 0, way = 0, count = 0;
    int turn = 0, run = 0;
    struct Buffer {
        U line = 0, beat = 4;
        LineData data{};
        bool busy() const { return beat < 4; }
    } wb;

    bool quiet() const {
        return state == Idle && !wb.busy() && !pending[0].valid && !pending[1].valid;
    }
    void drive(Offers& bus) const {
        if (state == RequestLine) bus.refill = dest;
        if (wb.busy()) bus.eviction = Offers::Beat{wb.line, wb.data[wb.beat]};
    }

    // Only real contests consume a share. A miss remains pending through
    // installation and rechecks the tag, just like a secondary miss.
    void allocate(const int choice[2], const Timing& t) {
        int p = choice[0] < 0;
        if (choice[0] >= 0 && choice[1] >= 0) {
            p = turn;
            if (++run == (turn ? t.Share1 : t.Share0)) { turn ^= 1; run = 0; }
        }
        dest = pending[p].word() >> 2;
        way = choice[p];
        auto& old = sets[dest & 7].way[way];
        if (old.dirty) wb = {old.tag*8 + (dest & 7), 0, old.data};
        old.valid = old.dirty = false;
        state = RequestLine;
        count = 0;
    }

    void advance(const Request input[2], const Returns& bus, const Timing& t) {
        Request r[2];
        int hit[2] = {-1, -1}, choice[2] = {-1, -1};
        // Both readers see the pre-store data. Use port order for PLRU
        // before selecting a victim, including a peer hit in the same set.
        for (int p = 0; p < 2; ++p) {
            r[p] = pending[p].valid ? pending[p] : input[p];
            response[p].reset();
            if (!r[p].valid || (pending[p].valid && state != Idle)) continue;
            U w = r[p].word();
            auto& set = sets[(w >> 2) & 7];
            hit[p] = set.lookup(w >> 5);
            if (hit[p] >= 0) {
                response[p] = set.way[hit[p]].data[w & 3];
                set.touch(hit[p]);
            }
        }
        for (int p = 0; p < 2; ++p) {
            U w = r[p].word(), line = w >> 2;
            auto& set = sets[line & 7];
            if (hit[p] >= 0) {
                pending[p] = {};
                if (r[p].write) {
                    auto& block = set.way[hit[p]];
                    U& word = block.data[w & 3];
                    word = merge(word, r[p].data, r[p].mask);
                    block.dirty = true;
                }
            } else if (!pending[p].valid) pending[p] = input[p];
            else if (state == Idle) {
                int v = set.victim();
                if (!wb.busy() || (!set.way[v].dirty && line != wb.line)) choice[p] = v;
            }
        }
        if (bus.tookBeat) ++wb.beat;
        if (state == Collect && bus.data[2]) {
            auto& line = sets[dest & 7].way[way];
            line.data[count++] = *bus.data[2];
            if (count == 4) {
                line.valid = true;
                line.tag = dest >> 3;
                state = Idle;
            }
        } else if (state == RequestLine && bus.accepted[2]) state = Collect;
        else if (choice[0] >= 0 || choice[1] >= 0) allocate(choice, t);
    }
};
}
