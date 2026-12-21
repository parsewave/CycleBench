#pragma once
#include "machine.h"
#include <deque>
#include <vector>
namespace texture {

struct Request {
    Sample sample;
    int stream, issue;
    int *done, *first;
};

template<int N> struct TranslationCache {
    int tag[N], filled=0;
    bool tree[N]{};
    bool contains(int key, bool touch=true) {
        for (int i=0; i<filled; ++i) if (tag[i]==key) {
            if (touch) update(i);
            return true;
        }
        return false;
    }
    void update(int i) {
        for (int j=N+i; j>1; j>>=1) tree[j>>1]=!(j&1);
    }
    void fill(int key) {
        if (contains(key)) return;
        int i=1;
        while (i<N) i=i*2+tree[i];
        i=(filled<N) ? filled++ : i-N;
        tag[i]=key;
        update(i);
    }
};

class Sampler {
    const Config& cfg;
    struct Slot {
        Request req;
        int pass=0, lane=0, start=0;
        int nextLane=0;
        int data[4]{};
        bool valid=false, active=false;
    };
    struct Fetch {
        int id, part, time;
        Block block;
        int mip=0;
    };
    struct Memory {
        int addr, time, type;
        Fetch fetch;
    };
    struct Miss {
        int addr=-1, mip=0;
        std::vector<Fetch> clients;
    };
    struct Bank { int next=0; std::deque<Memory> queue; };
    struct Way { int addr=-1, age=0; };
    struct History {
        int x=0,y=0,dx=0,dy=0,confidence=0;
        bool valid=false;
    };
    Slot slots[12];
    std::deque<int> input[2];
    std::deque<Fetch> expand, demand[2], prefetch;
    std::deque<Memory> fills, returns;
    TranslationCache<16> tlb;
    TranslationCache<8> dirs;
    int walkers=0;
    Bank banks[4];
    Miss miss[8];
    Way cache[64][4];
    History history[16];
    int accumulation=0, ingress=0, cacheTurn=0, blend=0;
    int credits=6, recirculated=0;
    // Both arbiters see the registered scoreboard signal, with
    // different pipeline offsets relative to the projected probe time.
    unsigned pressure[2]{}, backlog[2]{};
    bool ingressPressure(int stream) const { return (pressure[stream]>>8)&1; }
    bool cachePressure(int stream) const { return ((pressure[stream]&backlog[stream])>>9)&1; }
    int turn=0, burst=0;
    int walkFree=0, ahead=-1, bypassFree=0, frontFree=0;
    int tagFree=0, busFree=0, fanFree=0, nextProbe=0;
    void dispatch(int);
    void translate(int);
    void cacheStep(int);
    void observe(const Fetch&, int);
    void memoryStep(int);
    void finish(int);
    void complete(const Fetch&,int);
    void enqueue(Memory);
    void access(const Fetch&,int);
    int cacheSet(int addr) const;
public:
    explicit Sampler(const Config& c) : cfg(c) {}
    void setPressure(int stream, bool stalled, bool queued) {
        pressure[stream]=(pressure[stream]<<1) | stalled;
        backlog[stream]=(backlog[stream]<<1) | queued;
    }
    // Two entries at issue and two more in the request link.
    bool canQueue(int stream) const { return input[stream].size()<4; }
    void tick(int);
    void accept(const Request&);
};
}
