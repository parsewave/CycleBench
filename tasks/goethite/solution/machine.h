#pragma once
#include "tile.h"
#include "output.h"
#include "fabric.h"

namespace conv {
struct Machine {
    const Timing timing;
    Memory& memory;
    Work work;
    Totals totals;
    Tile tile[2];
    Thermal thermal;
    Accumulator acc;
    VectorUnit vec;
    Mover mover;
    Cache cache;
    Backing sram;
    Fabric fabric;
    Arbitration local[2];
    std::optional<Response> localReply[2];
    std::vector<Response> replies;

    Machine(Memory& m, Work w, Timing t) : timing(t), memory(m), work(std::move(w)) {}

    void localAccess(Tile::Offer (&ports)[2], Mover::Offer& dma) {
        for (U b=0; b<2; ++b) {
            if (localReply[b]) replies.push_back(*localReply[b]);
            localReply[b].reset();
            U req=0;
            for (U e=0; e<2; ++e) {
                auto& p=ports[e];
                if (p.valid() && p.read.line<backing && p.read.line%2==b) req|=1u<<e;
                if (tile[e].directWrite() && tile[e].last->address/8%2==b) req|=4u<<e;
            }
            if (dma.local && dma.dst%2==b) req|=16;
            int win=local[b].pick(req,5);
            local[b].grant(win,5);
            if (win<0) continue;
            if (win<2) {
                auto& p=ports[win];
                p.accepted=true;
                localReply[b]=Response{p.read,memory.read(p.read.line)};
            } else if (win<4) {
                auto& t=tile[win-2];
                encode(&memory.bytes[4*t.last->address],t.result());
                ports[win-2].wrote=true;
            } else {
                memory.write(dma.dst,255,mover.fifo.front());
                dma.commit=true;
            }
        }
    }

    bool sharedAccess(Tile::Offer (&ports)[2], Mover::Offer& dma) {
        // The fifth read input is the mover on the external bus. The
        // fifth input on the independent backing port is a vector store.
        const Read* sources[5]{};
        const Read* cached[2]{};
        for (U e=0; e<2; ++e) {
            auto& p=ports[e];
            if (p.valid() && p.read.line>=backing) {
                if (tile[e].d.bypass) sources[e]=&p.read;
                else cached[e]=&p.read;
            }
            auto& misses=cache.banks[e].misses;
            if (!misses.empty()) sources[2+e]=&misses.front();
        }
        Read move{dma.src,2,Port::Dma,0,dma.reads};
        if (dma.reads) sources[4]=&move;
        auto store=vec.skid.empty() ? nullptr : &vec.skid.front();
        int slot=sram.advance(timing,memory,sources,store,acc.urgent,replies);
        auto grant=fabric.advance(timing,memory,sources,store,dma,mover,acc.urgent,replies);
        dma.accepted=grant.reader==4;
        dma.started=grant.writer==1;
        auto accepted=[&](int i) { return grant.reader==i || slot==i; };

        std::optional<Line> fills[2];
        for (auto& r:replies) if (r.read.port==Port::Fill) fills[r.read.engine]=r.data;
        auto& a=cache.banks[0].response;
        auto& b=cache.banks[1].response;
        bool collision=a && b && a->read.engine==b->read.engine && a->read.port==b->read.port;
        for (U i=0; i<2; ++i) {
            auto& bank=cache.banks[i];
            bool ready=i==0 || !collision;
            if (bank.response && ready) replies.push_back(*bank.response);
            const Read* candidate=nullptr;
            for (U j=0; j<2 && !candidate; ++j) {
                auto p=cached[(bank.priority+j)%2];
                if (p && p->line%2==i) candidate=p;
            }
            if (bank.advance(i,cache.sets[bank.request.line%64],timing,candidate,
                             ready,accepted(2+i),fills[i]))
                ports[candidate->engine].accepted=true;
            ports[i].accepted|=accepted(i);
        }
        return slot==4 || grant.writer==0;
    }

    void clock() {
        ++totals.cycle;
        replies.clear();
        Tile::Offer ports[2]{tile[0].offer(0,timing),tile[1].offer(1,timing)};
        auto dma=mover.offer(acc.urgent);
        localAccess(ports,dma);
        bool sent=sharedAccess(ports,dma);

        bool drain[2]{};
        std::optional<Tap> heads[2];
        for (U e=0; e<2; ++e) {
            auto& q=work.tiles[e];
            drain[e]=tile[e].state==Tile::Idle && !acc.upstream[e] && (q.empty() || q.front().direct);
            if (!tile[e].skid.empty()) heads[e]=tile[e].skid.front();
        }
        auto post=vec.advance(timing,acc,drain,thermal.vector(totals.cycle,timing),sent);
        U lanes=0;
        for (U e=0; e<2; ++e) {
            auto& skid=tile[e].skid;
            auto size=skid.size();
            for (auto& p:post.committed[e]) totals.retire(e,p.word,p.k);
            lanes+=tile[e].advance(e,timing,ports[e],thermal.mac(totals.cycle,timing),
                                   !acc.inflight[e],work.tiles[e],totals);
            if (skid.size()>size && skid.back().last) {
                ++acc.upstream[e];
                ++acc.inflight[e];
            }
            acc.inflight[e]-=post.committed[e].size();
        }
        thermal.advance(timing,lanes,post.active);
        acc.advance(timing,heads,post.popped);
        for (U e=0; e<2; ++e) if (heads[e]) tile[e].skid.pop_front();
        mover.advance(dma,work.transfers,totals);

        // A returned line is visible to an operand consumer next clock.
        for (auto& r:replies) {
            if (r.read.port==Port::Dma) {
                --mover.owed;
                mover.fifo.push_back(r.data);
            } else if (r.read.port!=Port::Fill) tile[r.read.engine].receive(r);
        }
    }

    bool drained() const {
        if (!work.transfers.empty() || mover.wr.rows || mover.checkpoint || !vec.skid.empty() ||
            !acc.backlog.empty() || !fabric.idle() || sram.remaining) return false;
        for (auto& w:acc.writeback) if (w) return false;
        for (U e=0; e<2; ++e) {
            if (tile[e].state!=Tile::Idle || !work.tiles[e].empty() || !tile[e].skid.empty() ||
                localReply[e] || acc.inflight[e] || !vec.chain[e].pixels.empty() ||
                !cache.banks[e].idle()) return false;
        }
        return true;
    }
    Totals run(U limit) {
        do {
            clock();
            if (drained()) {
                totals.status=1;
                return std::move(totals);
            }
        } while (totals.cycle<limit);
        totals.status=2;
        return std::move(totals);
    }
};
} // namespace conv
