#pragma once
#include "types.h"

namespace vp {
struct MemoryLink {
    Queue<MemoryRequest, 2> outgoing, incoming;
    Queue<MemoryRequest, 8> returns;
    bool drainWrites = false;
    // The directory and controller sample the same pre-edge queues.
    bool takeReturn = false, offer = false;
    MemoryRequest request{};
};

struct Controller {
    struct Bank {
        int row = -1, debt = 0;
        Word available = 0;
    } banks[4];
    struct Queued : MemoryRequest {
        bool marked = false;
        Queued() = default;
        explicit Queued(MemoryRequest r) : MemoryRequest(r) {}
    };
    Queue<Queued, 6> q;
    int cursor = 0, refreshBank = 0;
    Word activations[4]{}, columnDone = 0, reverseAt = 0;
    MemoryRequest column;
    bool occupied = false;
    std::array<Wide, 4096> data{};

    explicit Controller(const Image &img) {
        for (int i = 0; i < 16384; ++i)
            data[i / 4] |= Wide(img.data[i]) << (32 * (i % 4));
    }
    Word digest() const {
        Crc crc;
        for (auto line : data)
            for (int j = 0; j < 4; ++j)
                crc.put(line >> (32 * j));
        return crc.value();
    }

    bool hit(const Queued &r) const { return banks[r.bank()].row == r.row(); }
    bool blocked(unsigned i) const {
        for (unsigned j = 0; j < i; ++j)
            if (q[j].line == q[i].line) return true;
        return false;
    }

    // Select at most one command. Preserve earlier requests to the same
    // line, and protect a higher-priority open row awaiting the data bus.
    std::pair<int, int> schedule(Word now, bool draining) {
        enum Priority { Urgent, Drain, MarkedHit, MarkedMiss, Hit, Refresh, Miss, None };
        constexpr int NoCommand = -2, RefreshCommand = -1;
        auto tier = [&](const Queued &r) {
            if (draining && r.write) return Drain;
            if (r.marked) return hit(r) ? MarkedHit : MarkedMiss;
            return hit(r) ? Hit : Miss;
        };
        bool form = std::none_of(q.begin(), q.end(), [](auto &r) { return r.marked; });
        int quota[4]{}, load[4]{};
        bool hits[4]{};
        Priority protect[4] = {None, None, None, None};
        for (unsigned i = 0; i < q.size(); ++i) {
            auto &r = q[i];
            int b = r.bank();
            if (form) r.marked = quota[b]++ < timing::BatchCap;
            if (r.marked && r.src != 3) ++load[r.src];
            if (hit(r)) {
                hits[b] = true;
                if (!blocked(i)) protect[b] = std::min(protect[b], tier(r));
            }
        }

        // Stable in queue order after class, batch load and circular bank rank.
        std::tuple<Priority, int, int> best{None, 0, 0};
        std::pair<int, int> selected{0, NoCommand};
        auto offer = [&](int b, int index, Priority p, int remaining) {
            auto rank = std::make_tuple(p, remaining, (b + 4 - cursor) % 4);
            if (now >= banks[b].available && rank < best) {
                best = rank;
                selected = {b, index};
            }
        };
        for (int b = 0; b < 4; ++b) {
            if (banks[b].debt >= timing::RefreshUrgent)
                offer(b, RefreshCommand, Urgent, 0);
            else if (banks[b].debt && !hits[b])
                offer(b, RefreshCommand, Refresh, 0);
        }
        for (unsigned i = 0; i < q.size(); ++i) {
            if (blocked(i)) continue;
            auto &r = q[i];
            int b = r.bank();
            if (hit(r)) {
                if (occupied || (now < reverseAt && column.write != r.write)) continue;
            } else if (banks[b].row >= 0 ? protect[b] <= tier(r) : activations[0] > now)
                continue;
            offer(b, i, tier(r), load[r.src]);
        }
        return selected;
    }

    void clock(Word now, MemoryLink &link) {
        bool accept = q.room();
        bool returnSpace = link.incoming.room();
        bool complete = occupied && now >= columnDone;
        link.incoming.clock(link.takeReturn, !link.returns.empty(), link.returns.front());
        if (complete && link.returns.room()) occupied = false;
        link.returns.clock(returnSpace, complete, column);

        auto [b, i] = schedule(now, link.drainWrites);
        auto &bank = banks[b];
        if (i != -2) cursor = (b + 1) % 4;
        if (i == -1) {
            bank.available = now + timing::RefreshCycles + (bank.row >= 0 ? timing::Precharge : 0);
            bank.row = -1;
            --bank.debt;
        } else if (i >= 0) {
            auto r = q[i];
            if (hit(r)) {
                column = r;
                occupied = true;
                q.erase(i);
                columnDone = bank.available =
                    now + (r.write ? timing::WriteCycles : timing::ReadCycles);
                reverseAt = columnDone + (r.write ? timing::WriteToRead : timing::ReadToWrite);
                if (r.write)
                    data[r.line] = r.data;
                else
                    column.data = data[r.line];
            } else if (bank.row >= 0) {
                bank.row = -1;
                bank.available = now + timing::Precharge;
            } else {
                bank.row = r.row();
                bank.available = now + timing::Activate;
                std::rotate(activations, activations + 1, activations + 4);
                activations[3] = now + timing::ActWindow;
            }
        }
        if (now % timing::RefreshPeriod == 0) {
            int &debt = banks[refreshBank].debt;
            debt = std::min(4, debt + 1);
            refreshBank = (refreshBank + 1) % 4;
        }
        if (accept && !link.outgoing.empty()) q.push_back(Queued(link.outgoing.front()));
        link.outgoing.clock(accept, link.offer, link.request);
    }
};
} // namespace vp
