#pragma once
#include "bus.h"

namespace vp {
struct Mitigation {
    struct Hot { int row = 0, count = 0; };
    struct Victim { int bank, row; bool paired; };
    struct Flags { bool request = false, critical = false, paired = false; };
    std::array<int, 4> raa{};
    std::array<std::array<Hot, 4>, 4> table{};
    std::vector<Victim> victims;

    std::array<Flags, 4> observe(const Timing& t) const {
        std::array<Flags, 4> flags{};
        for (int b = 0; b < 4; ++b)
            flags[b] = {raa[b] >= t.RaaImt, raa[b] >= t.RaaMmt, false};
        for (auto v : victims) {
            auto& f = flags[v.bank];
            f.request = true;
            if (v.paired) f.critical = f.paired = true;
        }
        return flags;
    }

    void nominate(int bank, int row, const Timing& t) {
        bool paired = false;
        for (auto h : table[bank]) {
            int separation = (h.row - row + 512) % 512;
            if ((separation == 2 || separation == 510) && h.count >= t.SideThresh)
                paired = true;
        }
        for (auto& v : victims) if (v.bank == bank && v.row == row) {
            v.paired |= paired;
            return;
        }
        Victim newcomer{bank, row, paired};
        if (victims.size() < 4) victims.push_back(newcomer);
        else if (paired) {
            auto slot = std::find_if(victims.begin(), victims.end(),
                                     [](Victim v){ return !v.paired; });
            if (slot != victims.end()) *slot = newcomer;
        }
    }

    void activate(int bank, int row, const Timing& t) {
        raa[bank] = std::min(t.RaaMmt, raa[bank] + 1);
        auto& hot = table[bank];
        auto slot = std::find_if(hot.begin(), hot.end(),
                                 [row](Hot h){ return h.count && h.row == row; });
        if (slot == hot.end()) {
            // Misra-Gries with immediate reuse of the first zero count.
            auto vacant = [](Hot h){ return !h.count; };
            if (std::none_of(hot.begin(), hot.end(), vacant))
                for (auto& h : hot) --h.count;
            slot = std::find_if(hot.begin(), hot.end(), vacant);
            if (slot == hot.end()) return;
            slot->row = row;
        }
        slot->count = std::min(127, slot->count + 1);
        if (slot->count % t.AggThresh == 0) nominate(bank, row, t);
    }

    void relieve(int bank, int amount) { raa[bank] = std::max(0, raa[bank] - amount); }

    void acknowledge(int bank, const Timing& t) {
        relieve(bank, t.RaaDecRfm);
        auto v = std::find_if(victims.begin(), victims.end(),
                              [bank](Victim entry){ return entry.bank == bank; });
        if (v == victims.end()) return;
        for (auto& h : table[bank]) if (h.row == v->row) h.count /= 2;
        victims.erase(v);
    }
};
}
