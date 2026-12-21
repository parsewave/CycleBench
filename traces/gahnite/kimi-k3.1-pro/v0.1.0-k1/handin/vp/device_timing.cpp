#include "device_vp.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <set>

using Word = std::uint32_t;

void DeviceVP::timing(std::array<StreamState,2>& states) {
    unsigned tap_skip_mask = 258u;
    struct Runtime {
        Word front = 3, prev_retire = 0, elapsed = 0, hash = 0x811c9dc5;
        std::array<Word,16> scalar_ready{}, scalar_waw_ready{}, scalar_retire{};
        std::array<bool,16> scalar_from_lod{}, scalar_from_alu{}, scalar_from_sample{}, scalar_sample_cold{}, scalar_from_mul{}, scalar_mul_from_lod{}, scalar_alu_from_lod{};
        std::array<Word,8> quad_ready{}, quad_retire{}, quad_reduce_ready{}, quad_vector_op{}, quad_accum_ready{}, quad_source_ready{};
        std::array<bool,8> quad_from_vector{}, quad_acc_input{}, quad_from_pack{}, quad_startup_forward{};
        Word mul_ready = 0, lod_ready = 0, vector_ready = 0, reduce_ready = 0, sample_issue_next = 0, last_d = 0, last_aniso_completion = 0, last_sample_completion = 0;
        std::vector<Word> sample_slots;
        std::set<unsigned> seen_surfaces, seen_aniso_surfaces;
        std::set<Word> seen_blocks, scalar_writebacks;
        std::vector<Word> rob;
        unsigned last_surface = 0;
        struct History { Word last = 0, stride = 0, uv = 0; int confidence = 0; bool valid = false; } history[8]{};
        std::set<Word> seen_vtiles, seen_directories;
        bool sample_any = false, fence_any = false, sample_recycled = false, last_lod_conflict = false, last_lod_waw_conflict = false, last_lod_mul_conflict = false, last_lod_fast_forward = false, last_lod_chained = false, last_lod_deferred = false, previous_lod_deferred = false, lod_antidep8 = false;
        unsigned sample_count = 0, previous_op = 63, last_op = 63, last_lod_rd = 0, last_rd = 0, previous_rd = 0, third_op = 63, last_lod_taps = 0, last_aniso_taps = 0;
        int last_lod_sa = -1, last_lod_sb = -1, previous_lod_sa = -1, previous_lod_sb = -1;
        Word index = 0;
        bool done = false;
    } rt[2];
    std::array<Word,2> last_cycle{};
    struct TreeTable {
        unsigned size;
        std::vector<Word> keys, tree;
        std::vector<bool> valid;
        explicit TreeTable(unsigned n) : size(n), keys(n), tree(n), valid(n) {}
        void touch(unsigned way) {
            unsigned levels = size == 16 ? 4 : 3;
            for (unsigned level = 0; level < levels; ++level) {
                unsigned node = (1u<<level)-1 + (way >> (levels-level));
                unsigned direction = (way >> (levels-level-1)) & 1;
                tree[node] = 1-direction;
            }
        }
        bool access(Word key) {
            for (unsigned way = 0; way < size; ++way) if (valid[way] && keys[way] == key) { touch(way); return true; }
            unsigned way = 0, levels = size == 16 ? 4 : 3;
            for (unsigned level = 0; level < levels; ++level) {
                unsigned node = (1u<<level)-1 + way;
                unsigned direction = tree[node] & 1;
                way = (way<<1)|direction;
            }
            for (unsigned candidate = 0; candidate < size; ++candidate) if (!valid[candidate]) { way = candidate; break; }
            valid[way] = true; keys[way] = key; touch(way); return false;
        }
    };
    TreeTable shared_tlb(16), shared_directories(8);
    std::vector<Word> shared_sample_slots;
    auto has_samples = [](const StreamState& st) {
        for (const auto& o : st.trace) if ((o.insn>>26) == 20 || (o.insn>>26) == 21) return true;
        return false;
    };
    bool dual_samples = has_samples(states[0]) && has_samples(states[1]);
    int first_surface[2] = {-1,-1};
    for (unsigned stream = 0; stream < 2; ++stream) for (const auto& o : states[stream].trace) {
        if ((o.insn>>26) == 20 || (o.insn>>26) == 21) { first_surface[stream] = (o.insn>>16)&3; break; }
    }
    while (!(rt[0].done && rt[1].done)) {
        unsigned sn = rt[0].done ? 1 : rt[1].done ? 0 : (rt[0].front <= rt[1].front ? 0 : 1);
        auto& r = rt[sn];
        if (r.index >= states[sn].trace.size()) { r.done = true; continue; }
        const Operation& o = states[sn].trace[r.index++];
        Word op = o.insn >> 26, rd = (o.insn >> 22) & 15;
        Word d = r.front;
        if (r.rob.size() >= 16) d = std::max(d,r.rob[r.rob.size()-16]+1);
        if (o.source_a > 0) d = std::max(d,((op == 20 || op == 21) && r.scalar_from_sample[o.source_a] && !r.scalar_sample_cold[o.source_a]) ? r.scalar_retire[o.source_a] : r.scalar_ready[o.source_a]);
        if (o.source_b > 0) d = std::max(d,((op == 20 || op == 21) && r.scalar_from_sample[o.source_b] && !r.scalar_sample_cold[o.source_b]) ? r.scalar_retire[o.source_b] : r.scalar_ready[o.source_b]);
        if (o.source_qa >= 0) d = std::max(d,op == 19 ? r.quad_reduce_ready[o.source_qa] : (op == 17 || op == 18) && o.source_qa == int(rd&7) && r.quad_from_pack[o.source_qa] ? r.quad_accum_ready[o.source_qa] : r.quad_from_pack[o.source_qa] && op >= 16 && op <= 18 ? r.quad_source_ready[o.source_qa] : r.quad_ready[o.source_qa]);
        if (o.source_qb >= 0) d = std::max(d,op == 19 ? r.quad_reduce_ready[o.source_qb] : (op == 17 || op == 18) && o.source_qb == int(rd&7) && r.quad_from_pack[o.source_qb] ? r.quad_accum_ready[o.source_qb] : r.quad_from_pack[o.source_qb] && op >= 16 && op <= 18 ? r.quad_source_ready[o.source_qb] : r.quad_ready[o.source_qb]);
        if (op <= 10 || op == 19) {
            if (rd) d = std::max(d,r.scalar_waw_ready[rd]);
        }
        if (op >= 15 && op <= 18) {
            if ((op == 17 || op == 18) && (o.source_qa == int(rd&7) || o.source_qb == int(rd&7)) && r.quad_from_pack[rd&7]) d = std::max(d,r.quad_accum_ready[rd&7]);
            else if (op >= 16 && op <= 18 && r.quad_from_pack[rd&7]) d = std::max(d,r.quad_source_ready[rd&7]);
            else d = std::max(d,r.quad_ready[rd&7]);
        }
        if (!r.last_lod_chained && r.previous_op == 10 && r.last_op == 10 && op == 9 &&
            (o.source_a == int(r.last_lod_rd) || o.source_b == int(r.last_lod_rd) || rd == r.last_lod_rd ||
             (rd && r.scalar_from_alu[rd] && o.source_a != int(rd) && o.source_b != int(rd) && !r.previous_lod_deferred && rd != r.previous_rd && o.source_a != int(r.previous_rd) && o.source_b != int(r.previous_rd) && int(rd) != r.previous_lod_sa && int(rd) != r.previous_lod_sb))) ++d;
        if (r.index == 2) {
            if (op == 15 && (r.last_op == 17 || r.last_op == 18)) --d;
            else if (op == 15 && r.last_op == 16 && r.quad_acc_input[rd&7]) d += 2;
        }
        Word retire = d+2, next = d+1, completion = 0;
        bool current_lod_warm = false, current_sample_cold = false, lod_conflict = false, lod_mul_conflict = false, lod_waw_conflict = false;
        switch (op) {
        case 9:
            if (r.last_op == 10 && !(o.source_a == int(rd) || o.source_b == int(rd)) && ((r.last_lod_conflict && (o.source_a == int(rd) || o.source_b == int(rd))) || r.last_lod_mul_conflict || r.last_lod_waw_conflict)) d = std::max(d,r.prev_retire);
            if (!r.last_lod_chained && r.previous_op > 8 && o.source_a > 0 && int(rd) != o.source_a && r.scalar_from_lod[o.source_a]) d = std::max(d,r.scalar_ready[o.source_a]+1);
            if (!r.last_lod_chained && r.previous_op > 8 && o.source_b > 0 && int(rd) != o.source_b && r.scalar_from_lod[o.source_b]) d = std::max(d,r.scalar_ready[o.source_b]+1);
            if (rd && r.scalar_from_alu[rd]) d = std::max(d,r.scalar_waw_ready[rd]+2);
            d = std::max(d,r.mul_ready); retire = d + ((r.last_op == 9 && r.previous_op == 10 && r.last_rd == rd && r.last_lod_taps != 8) ? 1 : 2); next = d+1; r.mul_ready = d+1;
            if (rd) { r.scalar_ready[rd] = retire+2; r.scalar_writebacks.insert(retire+2); }
            break;
        case 10: {
            if (rd && r.scalar_from_alu[rd]) d = std::max(d,r.scalar_waw_ready[rd] + (r.previous_op == 10 && r.last_lod_rd != rd ? 2 : 1));
            bool cold = r.lod_ready == 0;
            current_lod_warm = !cold;
            d = std::max(d,r.lod_ready);
            retire = d + 1;
            lod_mul_conflict = rd && r.scalar_writebacks.count(retire+2);
            lod_conflict = rd && r.last_op <= 8 && r.last_rd && retire <= r.prev_retire + (r.last_rd == rd ? 1 : 0);
            if (lod_conflict && (ops_[sn] & 127) == 0 && (d == r.last_d + 1 || (r.last_op == 8 && d == r.last_d + 2 && r.last_rd != rd)) && !checkpoints_.empty()) {
                Checkpoint& previous = checkpoints_.back();
                if (previous.id == ((sn << 16) | (ops_[sn]/128-1))) { ++previous.elapsed; ++previous.absolute; ++r.elapsed; }
            }
            lod_waw_conflict = lod_conflict && r.last_rd == rd;
            next = d+1; r.lod_ready = d + 3;
            if (rd) r.scalar_ready[rd] = r.scalar_waw_ready[rd] = retire + (cold && r.last_op <= 8 && r.last_rd == rd ? 3 : 2);
            break;
        }
        case 15:
            r.quad_startup_forward[rd&7] = r.index == 2 && (r.last_op == 17 || r.last_op == 18) && !r.quad_from_vector[rd&7];
            if (r.quad_from_vector[rd&7]) d = std::max(d,r.quad_ready[rd&7] + (r.quad_acc_input[rd&7] ? (r.quad_vector_op[rd&7] == 16 ? 1 : 0) : (r.quad_vector_op[rd&7] == 16 ? 2 : 3)));
            retire = d; next = d+1;
            r.quad_reduce_ready[rd&7] = d+2;
            r.quad_ready[rd&7] = retire+2;
            r.quad_from_vector[rd&7] = false;
            r.quad_from_pack[rd&7] = true;
            break;
        case 16: case 17: case 18:
            if (r.quad_from_vector[rd&7] || ((o.source_qa == int(rd&7) || o.source_qb == int(rd&7)) && !r.quad_from_pack[rd&7])) d = std::max(d,r.quad_ready[rd&7]+((op != 16 && r.quad_from_vector[rd&7]) ? 3 : 2));
            d = std::max(d,r.vector_ready);
            if (r.reduce_ready > 2) d = std::max(d,r.reduce_ready-2);
            if (r.index == 2 && (op == 17 || op == 18)) {
                if (r.last_op == 15 && o.source_qa == int(rd&7)) --d;
                else ++d;
            }
            retire = d + ((op == 16 && r.index != 2 && r.vector_ready == 0 && r.last_op == 15 && (o.source_qa == int(r.last_rd&7) || o.source_qb == int(r.last_rd&7))) ? 2 : 4); next = d+1; r.vector_ready = d + 5;
            r.quad_ready[rd&7] = retire;
            r.quad_from_vector[rd&7] = true;
            r.quad_from_pack[rd&7] = false;
            r.quad_startup_forward[rd&7] = false;
            r.quad_vector_op[rd&7] = op;
            r.quad_acc_input[rd&7] = o.source_qa == int(rd&7) || o.source_qb == int(rd&7);
            break;
        case 19:
            if (o.source_qa >= 0 && r.quad_from_vector[o.source_qa]) d = std::max(d,r.quad_ready[o.source_qa]+1);
            d = std::max(d,r.reduce_ready);
            d = std::max(d,r.vector_ready);
            retire = d+5; next = d+1; r.reduce_ready = d+7;
            if (rd) r.scalar_ready[rd] = retire+2;
            break;
        case 20: case 21: {
            bool quad = op == 21;
            Word without_waw = d;
            d = std::max(d,quad ? r.quad_retire[rd&7] : (rd ? r.scalar_retire[rd&15] : 0));
            d = std::max(d,r.sample_issue_next);
            r.sample_slots.erase(std::remove_if(r.sample_slots.begin(),r.sample_slots.end(),[&](Word c) { return c <= d; }),r.sample_slots.end());
            if (r.sample_slots.size() >= 6) {
                r.sample_recycled = true;
                d = std::max(d,*std::min_element(r.sample_slots.begin(),r.sample_slots.end()));
                r.sample_slots.erase(std::remove_if(r.sample_slots.begin(),r.sample_slots.end(),[&](Word c) { return c <= d; }),r.sample_slots.end());
            }
            shared_sample_slots.erase(std::remove_if(shared_sample_slots.begin(),shared_sample_slots.end(),[&](Word c) { return c <= d; }),shared_sample_slots.end());
            if (shared_sample_slots.size() >= 10) {
                d = std::max(d,*std::min_element(shared_sample_slots.begin(),shared_sample_slots.end()));
                shared_sample_slots.erase(std::remove_if(shared_sample_slots.begin(),shared_sample_slots.end(),[&](Word c) { return c <= d; }),shared_sample_slots.end());
            }
            unsigned surface = (o.insn >> 16) & 3;
            unsigned mode = (o.insn >> 11) & 3, taps = (o.gradient >> 11) & 15;
            if (mode == 3 && taps == 0) taps = 1;
            bool miss = false, zero = !o.blocks.empty(), prefetched = false, wrapped = false;
            unsigned zero_blocks = 0;
            auto& history = r.history[surface*2+(o.mip&1)];
            Word primary = o.logical_blocks.empty() ? 0 : o.logical_blocks[0];
            if (history.valid && !o.blocks.empty()) {
                Word stride = primary-history.last;
                wrapped = o.uv < history.uv && stride != 0;
                if (wrapped) { history.confidence = std::max(3,history.confidence); history.last = primary; }
                else if (stride != 0) {
                    if (stride == history.stride) ++history.confidence;
                    else { history.stride = stride; history.confidence = 1; }
                    history.last = primary;
                }
                history.uv = o.uv;
            } else if (!o.blocks.empty()) {
                history.valid = true; history.last = primary; history.uv = o.uv; history.confidence = 0;
            }
            for (Word block : o.blocks) {
                if (block & 0x80000000u) ++zero_blocks;
                else zero = false;
                if (!(block & 0x80000000u) && !r.seen_blocks.count(block & 0x7fffffffu)) miss = true;
                r.seen_blocks.insert(block & 0x7fffffffu);
            }
            if (((miss && history.confidence >= 3) || wrapped) && !zero) { miss = false; prefetched = true; }
            if (!r.sample_any && !zero) miss = true;
            if (zero && mode == 0 && !o.blocks.empty()) d = without_waw;
            unsigned nb = std::max<size_t>(1,o.blocks.size()), nt = std::max<size_t>(1,o.vtiles.size());
            unsigned log_blocks = 0; while ((1u << (log_blocks+1)) <= nb) ++log_blocks;
            unsigned hit_extra = 2*(nb-1) + log_blocks + 2*(nt-1);
            unsigned zero_discount = std::min(hit_extra,zero_blocks + (zero ? 1u : 0u));
            hit_extra -= zero_discount;
            unsigned miss_extra = nb == 1 ? 0 : 5*(nb-1) + 6*(nb/4) + 2*(nt-1);
            miss_extra -= std::min(miss_extra,3*zero_blocks);
            Word latency;
            if (mode == 3) {
                static constexpr Word scalar_aniso[9] = {0,19,32,45,61,74,87,100,116};
                static constexpr Word quad_aniso[9] = {0,21,40,60,84,103,122,142,166};
                static constexpr Word scalar_cold[9] = {0,31,44,57,86,99,112,125,154};
                static constexpr Word quad_cold[9] = {0,33,52,82,109,128,147,169,204};
                if (!r.sample_any && o.gradient == 0 && taps == 1) latency = miss ? 30 : (quad ? 21 : 19);
                else {
                    latency = miss ? (quad ? quad_cold[taps] : scalar_cold[taps])
                                   : (quad ? quad_aniso[taps] : scalar_aniso[taps]);
                    unsigned base_blocks = (taps+2)/3;
                    if (miss && r.sample_count <= 1 && nb <= base_blocks && ((o.uv >> 4)&1)) latency += surfaces_[surface].virt ? 19 : -9;
                    if (nb > base_blocks) {
                        unsigned extra_blocks = nb-base_blocks;
                        unsigned log_base = 0; while ((1u << (log_base+1)) <= base_blocks) ++log_base;
                        latency += 2*extra_blocks + (log_blocks > log_base ? log_blocks-log_base : 0) + 2*(nt-1);
                        unsigned cold_base = surfaces_[surface].virt ? base_blocks : (taps+1)/2;
                        if (miss && nb > cold_base) {
                            unsigned cold_extra = nb-cold_base;
                            latency += 5*cold_extra + 6*(nb/4-cold_base/4);
                            if (((o.uv >> 4)&1) == 0) latency += 11;
                            else if (surfaces_[surface].virt) latency += 28;
                        }
                    }
                }
            } else latency = miss ? 30 + miss_extra : 19 + hit_extra;
            if (!r.sample_any && zero) latency += mode == 0 ? 12 : -2;
            if (!r.sample_any && mode == 3 && o.gradient != 0 && r.index <= 3) ++latency;
            if (!r.sample_any && mode == 2 && o.gradient != 0 && r.index <= 3) latency += 2;
            if (miss && r.sample_any && mode != 3) latency += 2;
            if (surfaces_[surface].virt) {
                latency += mode == 3 ? taps : 1;
                if (!r.sample_any) latency += 30 + (mode != 3 && nb > 1 ? 26*(nb-1)+2 : 0);
            }
            bool new_vtile = false, new_directory = false;
            for (Word vtile : o.vtiles) {
                if (surfaces_[surface].virt) {
                    if (!shared_tlb.access(vtile)) {
                        new_vtile = true;
                        if (!shared_directories.access(vtile >> 6)) new_directory = true;
                    }
                } else if (r.seen_vtiles.insert(vtile).second) new_vtile = true;
            }
            if (r.sample_any && surfaces_[surface].virt && new_vtile) latency += prefetched ? 27 : 17;
            if (r.sample_any && surfaces_[surface].virt && new_vtile && new_directory && mode != 3) latency += 13;
            if (r.sample_any && !surfaces_[surface].virt && new_vtile && prefetched) {
                latency += 3;
                for (Word vtile : o.vtiles) if ((vtile&15) == 15) ++latency;
            }
            if (wrapped && r.seen_blocks.size() > 4) latency += 13;
            if (quad && mode != 3) latency += 2;
            if (dual_samples && sn == 1 && !r.sample_any) latency += 2;
            if (dual_samples && mode == 0 && !r.sample_slots.empty() && r.sample_count >= 4) ++latency;
            if (dual_samples && sn == 1 && !r.sample_any && first_surface[0] != first_surface[1]) latency += 13;
            if (mode == 3) {
                static constexpr Word pressure5[9] = {0,0,1,2,2,13,14,15,15};
                static constexpr Word steady5[9] = {0,0,1,2,6,7,10,7,19};
                unsigned outstanding = r.sample_slots.size();
                bool initial_pressure = r.sample_count < 6 || (r.sample_count == 6 && outstanding == 5);
                if (initial_pressure) {
                    if (outstanding == 5) latency += pressure5[taps];
                    else if (taps >= 5 && outstanding == 4) latency += 7;
                    else if (taps >= 5 && outstanding == 3) latency += 3;
                } else if (outstanding >= 3) latency += steady5[taps];
            }
            unsigned pressure_period = mode == 3 ? 65 : nb >= 4 ? 17 : 120;
            current_sample_cold = r.sample_slots.size() >= 3 && r.sample_count < pressure_period;
            r.sample_any = true; ++r.sample_count; if (mode == 3) r.last_aniso_taps = taps; r.seen_surfaces.insert(surface); r.last_surface = surface;
            completion = d + latency;
            if (!quad && r.sample_count == 2 && !miss && r.last_sample_completion && d > r.last_sample_completion + 16) completion = d + 6 + (surfaces_[surface].virt ? 1 : 0);
            r.last_sample_completion = completion;
            if (mode == 3 && !r.fence_any && r.sample_count < 6 && r.last_aniso_completion) completion = std::max(completion,r.last_aniso_completion + 2*taps - 1);
            if (mode == 3) r.last_aniso_completion = completion;
            if (!zero || mode != 0 || o.blocks.empty()) {
                r.sample_slots.push_back(completion);
                shared_sample_slots.push_back(completion);
            }
            retire = completion; next = d+1; r.sample_issue_next = d + (mode == 3 ? std::max(2u,2*taps-1) : 2u);
            if (quad) {
                r.quad_ready[rd&7] = completion-1;
                r.quad_from_vector[rd&7] = false;
                r.quad_from_pack[rd&7] = false;
            } else if (rd) r.scalar_ready[rd] = completion+2;
            break;
        }
        case 22:
            for (Word c : r.sample_slots) d = std::max(d,c);
            retire = d; next = d+1;
            if (!r.fence_any && r.sample_any) ++next;
            r.fence_any = true;
            break;
        default:
            if (op == 7 && r.previous_op == 10 && r.last_op != 10 && r.last_rd != 0 && r.last_lod_taps == 8 && (o.source_a == int(r.last_lod_rd) || o.source_b == int(r.last_lod_rd))) ++d;
            if (op == 8 && r.last_op == 10 && r.last_lod_waw_conflict) d = std::max(d,r.prev_retire);
            if (op <= 8) {
                bool lod_source = (o.source_a > 0 && r.scalar_from_lod[o.source_a] && r.scalar_ready[o.source_a]+1 >= d) || (o.source_b > 0 && r.scalar_from_lod[o.source_b] && r.scalar_ready[o.source_b]+1 >= d);
                if (lod_source && ((r.last_op == 9 && r.previous_op != 9) || (r.last_op == 10 && r.previous_op == 9))) ++d;
                bool mul_source = (o.source_a > 0 && r.scalar_from_mul[o.source_a] && !r.scalar_mul_from_lod[o.source_a] && r.scalar_ready[o.source_a]+1 >= d) || (o.source_b > 0 && r.scalar_from_mul[o.source_b] && !r.scalar_mul_from_lod[o.source_b] && r.scalar_ready[o.source_b]+1 >= d);
                if ((r.last_op == 9 && r.previous_op == 10 && mul_source && o.source_a != int(rd) && o.source_b != int(rd)) || (r.last_op == 10 && r.last_lod_conflict && mul_source)) ++d;
            }
            if (rd && op <= 8 && r.scalar_from_lod[rd] && ((r.last_op == 10 && r.previous_op != 10 && (!r.last_lod_conflict || (r.last_lod_waw_conflict && r.last_rd == rd))) || (r.previous_op == 10 && r.last_op != 10 && ((op == 6 && r.third_op != 10) || (op == 7 && r.last_rd == 0))) || op == 8)) d = std::max(d,r.scalar_waw_ready[rd]+1);
            retire = (r.last_op == 10 && r.last_lod_fast_forward) ? d+1 : std::max(retire,d+2); next = std::max(next,d+1);
            if (rd && op <= 8) r.scalar_ready[rd] = retire-1;
            break;
        }
        retire = std::max(retire,r.prev_retire+1);
        if (op == 9 && rd && r.last_op == 9 && r.previous_op == 10 && r.last_rd == rd && retire > r.prev_retire+1) --retire;
        if (op == 10) r.lod_antidep8 = r.last_op == 10 && r.previous_op == 10 && (o.value >> 28) == 8 && (int(rd) == r.previous_lod_sa || int(rd) == r.previous_lod_sb);
        if (op == 10 && r.lod_antidep8) ++retire;
        if (op == 0 && r.scalar_from_mul[rd] && r.previous_op == 2 && r.last_op == 10 && r.last_lod_conflict && r.last_lod_taps == 8 && (ops_[sn] & 127) == 127) ++retire;
        if (op == 8 && !rd && r.last_op == 10 && r.lod_antidep8 && (ops_[sn] & 127) == 127) ++retire;
        if (op == 8 && rd && r.last_op == 8 && r.last_rd == 0 && r.previous_op == 10 && r.lod_antidep8) ++retire;
        if (lod_mul_conflict) r.lod_ready = std::max(r.lod_ready,retire+2);
        bool deferred_lod_conflict = lod_conflict && d + 1 == r.prev_retire && rd && r.scalar_from_alu[rd] && r.previous_rd == rd && r.last_rd != rd &&
            !(r.previous_op == 0 && r.last_op == 6) && o.source_a != int(r.last_lod_rd) && o.source_b != int(r.last_lod_rd) &&
            !(o.source_a > 0 && r.scalar_from_lod[o.source_a]) && !(o.source_b > 0 && r.scalar_from_lod[o.source_b]);
        if (lod_conflict) {
            if (deferred_lod_conflict) {
                ++next;
                ++r.lod_ready;
                ++r.scalar_ready[rd];
                ++r.scalar_waw_ready[rd];
            } else {
                if (!(r.previous_op == 10 && r.last_op == 2 && (o.value >> 28) == 8 && r.scalar_from_alu[rd] && (ops_[sn] & 127) == 127)) ++retire;
                if (lod_waw_conflict) { ++next; ++r.lod_ready; }
            }
        }
        if (op == 9 && rd) r.scalar_ready[rd] = r.scalar_waw_ready[rd] = retire+2;
        if (op <= 8 && rd) r.scalar_waw_ready[rd] = retire-1;
        r.prev_retire = retire;
        r.third_op = r.previous_op; r.previous_op = r.last_op; r.previous_rd = r.last_rd; r.last_op = op; r.last_rd = rd; r.last_lod_conflict = lod_conflict; r.last_lod_waw_conflict = lod_waw_conflict; r.last_lod_mul_conflict = lod_mul_conflict && !(tap_skip_mask & (1u << (o.value >> 28))) && !(rd && (o.source_a == int(rd) || o.source_b == int(rd))); r.last_lod_chained = op == 10 && r.last_op == 10 && (o.source_a == int(r.last_rd) || o.source_b == int(r.last_rd)); r.last_lod_fast_forward = op == 10 && !lod_conflict && r.previous_op != 10 && rd && o.source_a != int(rd) && o.source_b == int(rd) && (o.value >> 28) != 8; r.last_d = d;
        if (op == 10) {
            r.last_lod_rd = rd;
            r.last_lod_taps = o.value >> 28;
            r.previous_lod_deferred = r.last_lod_deferred;
            r.last_lod_deferred = deferred_lod_conflict;
            r.previous_lod_sa = r.last_lod_sa;
            r.previous_lod_sb = r.last_lod_sb;
            r.last_lod_sa = o.source_a;
            r.last_lod_sb = o.source_b;
        }
        r.rob.push_back(retire);
        if ((op >= 11 && op <= 13 && (o.value & 1024)) || op == 14) next = d+2;
        r.front = next;
        if (op == 20) {
            r.scalar_retire[rd] = completion;
            if (rd) { r.scalar_from_sample[rd] = true; r.scalar_sample_cold[rd] = current_sample_cold; }
        }
        if (op <= 10 || op == 19) {
            r.scalar_retire[rd] = retire;
            if (rd) {
                bool lod_source = (o.source_a > 0 && r.scalar_from_lod[o.source_a]) || (o.source_b > 0 && r.scalar_from_lod[o.source_b]);
                r.scalar_mul_from_lod[rd] = op == 9 && lod_source;
                r.scalar_alu_from_lod[rd] = op <= 8 && lod_source;
                r.scalar_from_mul[rd] = op == 9;
                r.scalar_from_lod[rd] = current_lod_warm;
                r.scalar_from_alu[rd] = op <= 8;
                r.scalar_from_sample[rd] = false; r.scalar_sample_cold[rd] = false;
                if (op == 19) r.scalar_waw_ready[rd] = r.scalar_ready[rd];
            }
        }
        if (op >= 15 && op <= 18) r.quad_retire[rd&7] = retire;
        if (op == 21) r.quad_retire[rd&7] = completion;
        if (op == 15) { r.quad_ready[rd&7] = d+2; r.quad_source_ready[rd&7] = retire+2 + (r.previous_op == 16 && r.quad_acc_input[rd&7] ? 1 : 0) - (r.quad_startup_forward[rd&7] ? 1 : 0); r.quad_accum_ready[rd&7] = retire + (retire-d <= 1 ? 4 : 2); }
        if (op >= 16 && op <= 18) { r.quad_ready[rd&7] = retire; r.quad_source_ready[rd&7] = retire; }
        if (op >= 16 && op <= 18) r.quad_reduce_ready[rd&7] = retire;
        if (op == 21) { r.quad_reduce_ready[rd&7] = completion-1; r.quad_source_ready[rd&7] = completion-1; }
        if (op == 19 && rd) r.scalar_ready[rd] = retire+2;
        if (r.index == 1) {
            if (op == 10) { retire = 4; if (rd) r.scalar_ready[rd] = retire+2; }
            else if (op == 15 || op == 22) retire = 3;
            else if (op == 17 || op == 18) retire = 9;
            else if (op == 16) retire = 7;
            else if (op == 19) retire = 8;

            r.prev_retire = retire;
        }
        this->retire(sn,o,retire,last_cycle[sn],r.hash,r.elapsed);
        if (retire >= execution_limit_) { status_ |= 4; break; }
    }
    std::stable_sort(checkpoints_.begin(),checkpoints_.end(),[](const Checkpoint& a, const Checkpoint& b) {
        return a.absolute != b.absolute ? a.absolute < b.absolute : (a.id >> 16) < (b.id >> 16);
    });
    status_ = (status_ & 8) | ((status_ & 4)) | 2;
}

