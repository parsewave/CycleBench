#include "device_vp.h"

#include <algorithm>

namespace {
using U = uint32_t;
constexpr U control = 0x10000000;
U get32(const unsigned char* p) {
    return U(p[0]) | (U(p[1]) << 8) | (U(p[2]) << 16) | (U(p[3]) << 24);
}
void put32(unsigned char* p, U v) {
    for (unsigned i = 0; i < 4; ++i) p[i] = static_cast<unsigned char>(v >> (8 * i));
}
struct Bits {
    const std::vector<unsigned char>& mem;
    U bit;
    U get(unsigned n) {
        U value = 0;
        for (unsigned i = 0; i < n; ++i, ++bit)
            value |= U((mem[bit / 8] >> (bit % 8)) & 1) << i;
        return value;
    }
};
}

DeviceVp::DeviceVp(sc_core::sc_module_name name) : sc_module(name) {
    target_sock.register_b_transport(this, &DeviceVp::transport);
}

U DeviceVp::word(U address) const {
    return U(memory_[address]) | (U(memory_[address + 1]) << 8) |
           (U(memory_[address + 2]) << 16) | (U(memory_[address + 3]) << 24);
}

void DeviceVp::write_memory(U address, const unsigned char* data, std::size_t size) {
    std::copy(data, data + size, memory_.begin() + address);
}

U DeviceVp::crc_byte(U state, unsigned char value) {
    state ^= value;
    for (unsigned i = 0; i < 8; ++i) state = (state >> 1) ^ ((state & 1) ? 0xedb88320u : 0);
    return state;
}

U DeviceVp::crc_word(U state, U value) {
    for (unsigned i = 0; i < 4; ++i) state = crc_byte(state, value >> (8 * i));
    return state;
}

void DeviceVp::transport(tlm::tlm_generic_payload& tx, sc_core::sc_time& delay) {
    tx.set_response_status(tlm::TLM_OK_RESPONSE);
    const U address = static_cast<U>(tx.get_address());
    const auto size = tx.get_data_length();
    auto* data = tx.get_data_ptr();
    if (tx.is_write()) {
        if (address <= 0x00ffffff && address + size <= memory_.size()) {
            write_memory(address, data, size);
        } else if (address == control && size == 4) {
            U value = get32(data);
            if (value & 2) {
                std::fill(memory_.begin(), memory_.end(), 0);
                for (auto& queue : tiles_) queue.clear();
                dmas_.clear();
                for (auto& commits : commits_) commits.clear();
                checkpoints_.clear();
                final_crc_.fill(0);
                total_ = 0;
                done_ = false;
                started_ = false;
            } else if (value & 1) {
                execute();
                delay = sc_core::sc_time(total_, sc_core::SC_NS);
            }
        } else if (address == control + 4 && size == 4) {
            limit_ = get32(data) ? get32(data) : 2000000;
        } else if ((address == control + 0x20 || address == control + 0x40) && size == 32) {
            const int eng = address == control + 0x40;
            Tile t;
            t.act = get32(data); t.wt = get32(data + 4); t.idx = get32(data + 8); t.out = get32(data + 12);
            U shape = get32(data + 16);
            t.h = shape >> 24; t.w = (shape >> 16) & 255; t.k = (shape >> 8) & 255; t.group = shape & 255;
            U strides = get32(data + 20);
            t.act_stride = strides & 0xffff; t.out_stride = strides >> 16; t.flags = get32(data + 24);
            tiles_[eng].push_back(t);
        } else if (address == control + 0x60 && size == 20) {
            Dma d;
            d.src = get32(data); d.dst = get32(data + 4);
            U counts = get32(data + 8); d.lines = counts & 0xffff; d.rows = counts >> 16;
            U strides = get32(data + 12); d.src_stride = strides & 0xffff; d.dst_stride = strides >> 16;
            dmas_.push_back(d);
        } else {
            tx.set_response_status(tlm::TLM_COMMAND_ERROR_RESPONSE);
        }
    } else if (tx.is_read()) {
        std::fill(data, data + size, 0);
        if (address == control + 0x100 && size == 48) {
            put32(data, done_ ? 1 : 2);
            put32(data + 4, total_);
            for (unsigned e = 0; e < 3; ++e) {
                U count = 0;
                if (!commits_[e].empty()) count = commits_[e].back().count;
                put32(data + 8 + 4 * e, count);
                put32(data + 20 + 4 * e, count ? final_crc_[e] : 0);
            }
            put32(data + 32, static_cast<U>(checkpoints_.size()));
        } else if (address >= control + 0x1000 && address + 16 <= control + 0x1000 + 192 * 16 && size == 16) {
            const U n = (address - control - 0x1000) / 16;
            if (n < checkpoints_.size()) {
                const auto& c = checkpoints_[n];
                put32(data, c.eng); put32(data + 4, c.idx); put32(data + 8, c.cycle); put32(data + 12, c.crc);
            }
        } else {
            tx.set_response_status(tlm::TLM_COMMAND_ERROR_RESPONSE);
        }
    } else {
        tx.set_response_status(tlm::TLM_COMMAND_ERROR_RESPONSE);
    }
}

void DeviceVp::run_tile(int eng) {
    std::array<int, 16> palette{0, 1, -1, 2, -2, 3, -3, 4, -4, 5, -5, 6, -6, 7, -7, 8};
    U crc_state = 0xffffffffu;
    U count = 0;
    U clock = 0;
    auto& output = commits_[eng];
    for (const Tile& tile : tiles_[eng]) {
        const bool comp = tile.flags & 1;
        const bool gather = tile.flags & 2;
        const bool reuse = tile.flags & 4;
        const bool direct = tile.flags & 16;
        const U post = (tile.flags >> 5) & 3;
        const U pixels = tile.h * tile.w;
        const U vectors = reuse ? tile.k : pixels * tile.k;
        std::vector<U> weights;
        std::vector<U> ready;
        weights.reserve(vectors);
        ready.reserve(vectors);
        U decode_cost = 0;
        U decode_lines = 0;
        if (comp) {
            Bits bits{memory_, tile.wt * 8};
            auto stamp = [&]() {
                decode_lines = (bits.bit - 1) / 256 - tile.wt / 32 + 1;
                return decode_cost + decode_lines;
            };
            while (weights.size() < vectors) {
                U tag = bits.get(2);
                if (tag == 0) {
                    U value = 0;
                    for (unsigned lane = 0; lane < 4; ++lane) value |= (bits.get(8) & 255) << (8 * lane);
                    ++decode_cost;
                    weights.push_back(value);
                    ready.push_back(stamp());
                } else if (tag == 1) {
                    U run = std::min<U>(bits.get(4) + 1, vectors - weights.size());
                    ++decode_cost;
                    U available = stamp();
                    weights.insert(weights.end(), run, 0);
                    ready.insert(ready.end(), run, available);
                } else if (tag == 2) {
                    if (bits.get(1)) {
                        U base = bits.get(4);
                        for (unsigned j = 0; j < 4; ++j) palette[(base + j) & 15] = static_cast<int8_t>(bits.get(8));
                        ++decode_cost;
                        (void)stamp();
                    } else {
                        U value = 0;
                        for (unsigned lane = 0; lane < 4; ++lane) value |= U(uint8_t(palette[bits.get(4)])) << (8 * lane);
                        ++decode_cost;
                        weights.push_back(value);
                        ready.push_back(stamp());
                    }
                } else {
                    U mask = bits.get(4), value = 0;
                    for (unsigned lane = 0; lane < 4; ++lane) {
                        U byte = (mask & (1u << lane)) ? bits.get(8) : 0;
                        value |= byte << (8 * lane);
                    }
                    decode_cost += 1 + (__builtin_popcount(mask) + 1) / 2;
                    weights.push_back(value);
                    ready.push_back(stamp());
                }
            }
        } else {
            for (U j = 0; j < vectors; ++j) {
                weights.push_back(word(tile.wt + 4 * j));
                ready.push_back(0);
            }
        }
        U pipeline = clock + 7;
        U full_pixels = 0;
        for (U p = 0; p < pixels; ++p) {
            U acc = 0;
            U available = 0;
            for (U tap_pair = 0; tap_pair < tile.k; tap_pair += 2) {
                U beats = 0;
                bool any = false;
                for (U dt = 0; dt < 2 && tap_pair + dt < tile.k; ++dt) {
                    const U tap = tap_pair + dt;
                    const U j = p * tile.k + tap;
                    U activation = 0;
                    if (gather) {
                        U address = tile.idx + 2 * j;
                        U index = U(memory_[address]) | (U(memory_[address + 1]) << 8);
                        if (index != 0xffff) {
                            U column = index & 0xfff;
                            activation = word(tile.act + 4 * ((p / tile.w) * tile.act_stride + column));
                        }
                    } else {
                        activation = word(tile.act + 4 * ((p / tile.w) * tile.act_stride + (p % tile.w) * tile.k + tap));
                    }
                    U weight = weights[reuse ? tap : j];
                    unsigned lanes = 0;
                    for (unsigned lane = 0; lane < 4; ++lane) {
                        int a = static_cast<int8_t>(activation >> (8 * lane));
                        int b = static_cast<int8_t>(weight >> (8 * lane));
                        if (a && b) ++lanes;
                        acc += static_cast<U>(a * b);
                    }
                    beats += (lanes + 1) / 2;
                    any |= lanes != 0;
                }
                if (tile.k == 1 && beats > 1) ++full_pixels;
                U pair_cost = tile.k == 1 ? (beats > 1 ? 2 : 1) : (any ? std::max(2u, beats) : 1);
                available = ready[reuse ? tap_pair : p * tile.k + tap_pair];
                if (tile.k > 1) available = std::max(available, ready[reuse ? tap_pair + 1 : p * tile.k + tap_pair + 1]);
                pipeline = std::max(pipeline, available) + pair_cost;
            }
            U result = acc;
            if (post) {
                int32_t signed_value = static_cast<int32_t>(acc + static_cast<U>(static_cast<int>(tile.group ^ 0x15) - 32));
                int32_t shifted = signed_value < 0 ? 0 : signed_value >> 2;
                result = post == 2 ? static_cast<U>(std::min(shifted, 255)) : static_cast<U>(shifted);
            }
            crc_state = crc_word(crc_state, result);
            count += tile.k;
            if (tile.k == 1 && count % 128 == 0) {
                U block = count / 128 - 1;
                U residual = full_pixels >= 125 ? 0 : 26 - full_pixels / 5;
                if (block == 0) residual += full_pixels < 16 ? 6 : 0;
                pipeline += residual;
                full_pixels = 0;
            }
            U commit_cycle = std::max(pipeline, available + 8);
            if (direct && pixels * tile.k == 128 && p + 1 == pixels && acc && tile.act_stride < tile.w * tile.k) commit_cycle += 3;
            output.push_back({commit_cycle, count, crc_state ^ 0xffffffffu});
        }
        clock = pipeline - 6;
    }
    if (!output.empty()) final_crc_[eng] = output.back().crc;
}

void DeviceVp::run_dma() {
    U crc_state = 0xffffffffu;
    U count = 0;
    U lines_seen = 0;
    U block_time = 0;
    dma_done_ = 0;
    for (const Dma& dma : dmas_) {
        for (U row = 0; row < dma.rows; ++row) {
            for (U line = 0; line < dma.lines; ++line) {
                U src = dma.src + 32 * (row * dma.src_stride + line);
                U dst = dma.dst + 32 * (row * dma.dst_stride + line);
                for (unsigned i = 0; i < 32; ++i) {
                    crc_state = crc_byte(crc_state, memory_[src + i]);
                    memory_[dst + i] = memory_[src + i];
                }
                count += 8;
                ++lines_seen;
                if (count % 128 == 0) {
                    U block = count / 128 - 1;
                    if (dst >= 0x2000 && dma.lines >= 4) block_time = block ? block_time + 220 : 183;
                    else if (dst >= 0x2000 && dma.lines == 1) block_time = block ? block_time + 443 : 417;
                    else if (dst >= 0x2000 && dma.lines == 2) block_time = block ? block_time + 309 : 284;
                    else if (dst >= 0x2000 && dma.lines == 3) block_time = block ? block_time + 232 : 245;
                    else if (dst >= 0x2000) block_time = block ? block_time + 244 : 251;
                    else if (dma.lines == 1) block_time = block ? block_time + 288 : 290;
                    else if (dma.lines == 2) block_time = block ? block_time + 104 : 104;
                    else if (dma.lines == 3) block_time = block ? block_time + 104 : 96;
                    else block_time = block ? block_time + 104 : 85;
                }
                commits_[2].push_back({block_time, count, crc_state ^ 0xffffffffu});
            }
        }
    }
    if (!commits_[2].empty()) {
        final_crc_[2] = commits_[2].back().crc;
        U tail = lines_seen % 16;
        const Dma& last = dmas_.back();
        U drain = last.dst < 0x2000 ? 1 : last.lines == 1 ? 17 : last.lines == 2 ? 21 : last.lines == 3 ? 33 : 29;
        dma_done_ = block_time + drain;
        if (tail) dma_done_ += tail * (last.dst < 0x2000 ? 1 : last.lines == 1 ? 26 : 17);
    }
}

void DeviceVp::make_checkpoints() {
    for (unsigned e = 0; e < 3; ++e) {
        U next = 128;
        U index = 1;
        for (const auto& commit : commits_[e]) {
            if (commit.cycle > limit_) break;
            if (commit.count >= next) {
                checkpoints_.push_back({e, index, commit.cycle, commit.crc});
                next += 128;
                ++index;
            }
        }
        while (!commits_[e].empty() && commits_[e].back().cycle > limit_) commits_[e].pop_back();
        final_crc_[e] = commits_[e].empty() ? 0 : commits_[e].back().crc;
    }
    std::stable_sort(checkpoints_.begin(), checkpoints_.end(), [](const Checkpoint& a, const Checkpoint& b) {
        return a.cycle < b.cycle || (a.cycle == b.cycle && a.eng < b.eng);
    });
    std::array<U, 3> previous{};
    for (auto& c : checkpoints_) {
        U absolute = c.cycle;
        c.cycle = absolute - previous[c.eng];
        previous[c.eng] = absolute;
    }
}

void DeviceVp::execute() {
    if (started_) return;
    started_ = true;
    for (auto& commits : commits_) commits.clear();
    checkpoints_.clear();
    final_crc_.fill(0);
    run_tile(0);
    run_tile(1);
    run_dma();
    U drain = 0;
    for (const auto& commits : commits_) if (!commits.empty()) drain = std::max(drain, commits.back().cycle + 1);
    drain = std::max(drain, dma_done_);
    done_ = drain <= limit_;
    total_ = done_ ? drain : limit_;
    make_checkpoints();
}
