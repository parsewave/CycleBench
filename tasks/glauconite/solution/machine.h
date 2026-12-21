#pragma once
#include "processor.h"
#include "private_cache.h"
#include "directory.h"

namespace vp {
struct Machine {
    const Image &img;
    Core cpu[3];
    Divider divider;
    PrivateCache cache[3];
    Ram<64> l1[3];
    Fabric net;
    Directory home;
    Ram<256> l2;
    MemoryLink link;
    Controller dram;
    Word now = 0;

    explicit Machine(const Image &image) : img(image), dram(image) {}

    bool clock(Results &out, bool flush) {
        ++now;
        auto result = divider.service();
        bool privateDrained = true;
        for (int c = 0; c < 3; ++c) {
            auto reply = cache[c].clock(c, cpu[c].requests, net, l1[c], flush);
            privateDrained &= reply.drained;
            cpu[c].clock(c, now, img, reply, divider.owner == c ? result : Quotient{}, divider.latch[c],
                         out);
        }
        bool drained = home.clock(net, link, l2, privateDrained);
        dram.clock(now, link);
        net.clock();
        return drained;
    }

    void execute(Results &out) {
        out = {};
        while (now < img.cap) {
            clock(out, false);
            if (out.fault) return;
            if (cpu[0].done && cpu[1].done && cpu[2].done) {
                out.done = true;
                break;
            }
        }
        out.order();
        out.timeout = !out.done;
        if (out.timeout) return;

        // Totals are frozen. Complete the same cache and DRAM protocol
        // during extraction, including writes still queued at retirement.
        Word deadline = now + RunLimit;
        while (!clock(out, true)) {
            if (now > deadline) {
                out.fault = true;
                return;
            }
        }
        out.crc = dram.digest();
    }
};
} // namespace vp
