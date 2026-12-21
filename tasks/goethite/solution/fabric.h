#pragma once
#include "memory.h"

namespace conv {
struct Fabric {
    struct Burst {
        Read request;
        bool write=false;
        U mask=0, missing=0;
        std::array<Line,4> data{};
    };
    struct Transfer {
        enum State { Waiting, Active, Complete } state;
        Read request;
        bool write;
        U mask;
        Line data;
        U bank() const { return request.line%4; }
    };
    struct Bank {
        Retention power;
        bool open=false;
        U page=0, hits=0, delay=0;
        bool hit(U line) const { return open && page==line/512; }
        void launch(const Timing& t, Transfer& item) {
            item.state=Transfer::Active;
            U line=item.request.line;
            if (hit(line)) {
                hits=std::min(t.maxHits,hits+1);
                delay=t.pageHit-beats;
            } else {
                hits=0;
                delay=(open ? t.pageMiss : t.pageOpen)-beats;
                page=line/512;
                open=true;
            }
        }
    } banks[4];
    std::deque<Burst> queue;
    std::deque<Transfer> split;
    Arbitration readers, writers;
    bool writeFirst=false, writing=false;
    U setup=0, turn=0, beat=0, heldBank=0;

    bool idle() const {
        if (!queue.empty() || !split.empty() || turn || setup) return false;
        for (auto& b:banks) if (b.power.wake) return false;
        return true;
    }

    struct Admission { int reader=-1, writer=-1; };
    Admission admit(const Read* (&sources)[5], const Store* store, const Mover::Offer& dma,
                    bool urgent, bool collecting) {
        U requests=0;
        for (U j=0; j<5; ++j) if (sources[j] && sources[j]->line>=external) requests|=1u<<j;
        int r=readers.pick(requests,5);
        int w=writers.pick(U(store && store->line>=external) | (dma.writes ? 2u : 0u),2);
        bool read=r>=0 && queue.size()<8;
        bool write=w>=0 && queue.size()<8 && !(w==1 && collecting);
        if (queue.size()==7 && read && write) {
            write=urgent || writeFirst;
            read=!write;
            if (!urgent) writeFirst=!writeFirst;
        }
        readers.grant(r,5,read);
        writers.grant(w,2,write);
        return {read ? r : -1, write ? w : -1};
    }

    // Snapshot the pending work before any admissions, bank launches or
    // returns. Neither freed tags nor a just-finished beat forward to issue.
    struct Schedule {
        bool pending[4]{}, busy[4]{}, conflict[4]{};
        Transfer* launch[4]{};
        Transfer* bus=nullptr;
        Burst* collecting=nullptr;
        bool flip=false, outstanding=false;
        int selected=-1;
    };
    Schedule schedule(const Timing& t, bool urgent) {
        Schedule s;
        U writes=0;
        for (auto& h:queue) {
            auto& r=h.request;
            writes+=h.write;
            if (h.missing) s.collecting=&h;
            for (U j=0; j<r.length; ++j) s.pending[(r.line+j)%4]=true;
            if (!h.missing && h.write==writing && !banks[r.line%4].hit(r.line))
                s.conflict[r.line%4]=true;
        }
        U reads=queue.size()-writes;
        s.flip=writing ? reads && (!writes || (!urgent && writes<=t.batchLow))
                       : writes && (!reads || urgent || writes>=t.batchHigh);
        for (auto& item:split) {
            if (item.state==Transfer::Complete) continue;
            s.outstanding=true;
            U b=item.bank();
            if (item.state==Transfer::Waiting) s.pending[b]=true;
            else {
                s.busy[b]=true;
                if (!s.bus && !banks[b].delay && (!beat || heldBank==b)) s.bus=&item;
            }
        }
        if (setup) return s;
        for (auto& item:split) {
            U b=item.bank();
            if (item.state==Transfer::Waiting && !s.busy[b] && !s.launch[b] && banks[b].power.ready())
                s.launch[b]=&item;
        }
        if (turn || s.flip) return s;
        // Within each class retain FIFO age. A capped hit yields when
        // another ready header needs a different page of that bank.
        for (U j=0; j<queue.size(); ++j) {
            auto& h=queue[j];
            U line=h.request.line, b=line%4;
            if (h.write!=writing || h.missing || s.busy[b] || s.launch[b] || !banks[b].power.ready()
                || h.request.length+split.size()>8) continue;
            if (banks[b].hit(line)) {
                if (s.conflict[b] && banks[b].hits>=t.maxHits) continue;
                s.selected=j;
                break;
            }
            if (s.selected<0) s.selected=j;
        }
        return s;
    }

    void transfer(Memory& memory, Transfer& item) {
        heldBank=item.bank();
        U line=item.request.line;
        if (item.write) memory.write(line,item.mask & (3u<<(2*beat)),item.data);
        else {
            for (U k=2*beat; k<2*beat+2; ++k)
                item.data[k]=little(&memory.bytes[32*line+4*k]);
        }
        if (++beat==beats) {
            beat=0;
            item.state=Transfer::Complete;
        }
    }

    Admission advance(const Timing& t, Memory& memory, const Read* (&sources)[5],
                      const Store* store, Mover::Offer& dma, const Mover& mover,
                      bool urgent, std::vector<Response>& replies) {
        auto s=schedule(t,urgent);
        Admission a=admit(sources,store,dma,urgent,s.collecting!=nullptr);
        bool returning=!split.empty() && split.front().state==Transfer::Complete;
        if (turn) --turn;
        else if (s.flip && !s.outstanding) {
            turn=(writing ? t.toRead : t.toWrite)-1;
            writing=!writing;
        }
        for (U b=0; b<4; ++b) {
            auto& bank=banks[b];
            bool demand=s.pending[b] || s.busy[b];
            bank.power.update(demand,demand,true,t.bankSleep,t.bankWake);
            if (bank.power.asleep) bank.open=false;
            if (bank.delay) --bank.delay;
            if (s.launch[b]) bank.launch(t,*s.launch[b]);
        }
        if (s.bus) transfer(memory,*s.bus);
        if (returning) {
            auto& h=split.front();
            if (!h.write) replies.push_back({h.request,h.data});
            split.pop_front();
        }
        if (s.collecting && dma.stream) {
            auto& h=*s.collecting;
            h.data[h.request.length-h.missing]=mover.fifo.front();
            --h.missing;
            dma.commit=true;
        }
        if (setup) --setup;
        if (s.selected>=0) {
            auto& h=queue[s.selected];
            auto r=h.request;
            if (r.line%4+r.length>4) setup=t.splitCycles;
            for (U j=0; j<r.length; ++j,++r.line)
                split.push_back({Transfer::Waiting,r,h.write,h.mask,h.data[j]});
            queue.erase(queue.begin()+s.selected);
        }
        if (a.reader>=0) queue.push_back({*sources[a.reader]});
        if (a.writer==0) {
            Burst h{{store->line},true,store->mask};
            h.data[0]=store->data;
            queue.push_back(h);
        } else if (a.writer==1) {
            queue.push_back({{dma.dst,2,Port::Dma,0,dma.writes},true,255,dma.writes});
        }
        return a;
    }
};
} // namespace conv
