#pragma once
#include "cache.h"
#include "channel.h"
#include "processor.h"

namespace vp {
struct System {
    Processor core[2];
    Channel memory;
    Cache cache;
    struct Port {
        enum Source { None, Cached, Direct, Unmapped } source = None;
        bool posted = false;

        // A cache store also elicits a response. Consume that pulse before
        // remembering any new transfer accepted on this edge.
        Response route(const Request& r, bool accepted, Response cacheData, Response directData) {
            Response result;
            if (source == Cached && !posted) result = cacheData;
            if (source == Direct) result = directData;
            if (source == Unmapped) result = 0;
            if (cacheData) posted = false;
            if (result) source = None;
            if (accepted) {
                if (!r.write) source = r.path() == 1 ? Cached : r.path() == 2 ? Direct : Unmapped;
                else if (r.path() == 1) posted = true;
            }
            return result;
        }
    } port[2];

    U now = 0;
    bool done = false, timeout = false;
    std::vector<Record> records;

    explicit System(const Timing& t) : memory(t) {}

    bool drained() const {
        for (int p = 0; p < 2; ++p) {
            if (!core[p].monitor.halted || !core[p].stores.empty() ||
                port[p].source != Port::None || port[p].posted) return false;
        }
        return cache.quiet() && memory.quiet();
    }

    void tick() {
        ++now;
        const auto& t = memory.p;
        Processor::Attempt attempt[2];
        Request cached[2]{};
        Offers bus{};
        cache.drive(bus);
        for (int p = 0; p < 2; ++p) {
            attempt[p] = core[p].prepare(t);
            const auto& r = attempt[p].offer;
            if (r.path() == 1) cached[p] = r;
            if (r.path() == 2) bus.direct[p] = r;
        }

        // All offers are present before arbitration. Both cores sample
        // last cycle's cache response before the cache changes state.
        Returns reply = memory.advance(now, bus);
        for (int p = 0; p < 2; ++p) {
            const auto& r = attempt[p].offer;
            bool ready = r.path() == 1 ? !cache.pending[p].valid :
                         r.path() == 2 ? reply.accepted[p] : true;
            bool accepted = r.valid && ready;
            Response data = port[p].route(r, accepted, cache.response[p], reply.data[p]);
            core[p].advance(attempt[p], accepted, data, p, now, records);
        }
        cache.advance(cached, reply, t);
        bool finished = drained();
        timeout = core[0].monitor.overflow || core[1].monitor.overflow ||
                  (now == maxCycles && !finished);
        done = finished || timeout;
    }
};
}
