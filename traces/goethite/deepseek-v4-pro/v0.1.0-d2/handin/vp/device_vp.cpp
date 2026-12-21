#include "device_vp.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <deque>
#include <vector>

namespace {
uint32_t read_word(const uint8_t* p) {
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i) v |= uint32_t(p[i]) << (8 * i);
    return v;
}
void write_word(uint8_t* p, uint32_t v) {
    for (int i = 0; i < 4; ++i) p[i] = uint8_t(v >> (8 * i));
}
uint32_t crc_byte(uint32_t state, uint8_t byte) {
    state ^= byte;
    for (int i = 0; i < 8; ++i) state = (state >> 1) ^ ((state & 1u) ? 0xedb88320u : 0u);
    return state;
}
int8_t as_i8(uint8_t v) { return v < 128u ? int8_t(v) : int8_t(v - 256u); }
}  // namespace

namespace {
struct BitReader {
    const std::vector<uint8_t>& mem_;
    uint32_t byte_;
    uint32_t bits_left_;
    uint32_t bit_ = 0;
    BitReader(const std::vector<uint8_t>& mem, uint32_t byte_addr, uint32_t total_bits)
        : mem_(mem), byte_(byte_addr), bits_left_(total_bits) {}
    uint32_t bits(int n) {
        uint32_t out = 0;
        for (int i = 0; i < n; ++i) {
            uint8_t b = mem_[byte_];
            out |= uint32_t((b >> bit_) & 1u) << i;
            if (++bit_ == 8) { bit_ = 0; ++byte_; }
            --bits_left_;
        }
        return out;
    }
};
struct Decoder {
    std::array<int8_t, 16> palette{{0, 1, -1, 2, -2, 3, -3, 4, -4, 5, -5, 6, -6, 7, -7, 8}};
    uint32_t epoch = 0;
    std::vector<std::array<int8_t, 4>> decode(const std::vector<uint8_t>& mem, uint32_t wt, uint32_t vectors) {
        std::vector<std::array<int8_t, 4>> out;
        out.reserve(vectors);
        BitReader br(mem, wt, vectors * 32u);
        uint32_t zero_run = 0;
        auto flush_zero = [&]() {
            for (uint32_t i = 0; i < zero_run && out.size() < vectors; ++i) out.push_back({0, 0, 0, 0});
            zero_run = 0;
        };
        while (out.size() < vectors && br.bits_left_ != 0) {
            switch (br.bits(2)) {
            case 0: {
                flush_zero();
                std::array<int8_t, 4> v;
                for (int i = 0; i < 4; ++i) v[i] = as_i8(uint8_t(br.bits(8)));
                out.push_back(v);
                break;
            }
            case 1: zero_run += br.bits(4) + 1u; break;
            case 2:
                if (br.bits(1) != 0u) {
                    uint32_t base = br.bits(4);
                    for (int i = 0; i < 4; ++i) palette[(base + i) & 15u] = as_i8(uint8_t(br.bits(8)));
                    if (++epoch == 16u) epoch = 0;
                } else {
                    flush_zero();
                    std::array<int8_t, 4> v;
                    for (int i = 0; i < 4; ++i) v[i] = palette[br.bits(4) & 15u];
                    out.push_back(v);
                }
                break;
            case 3: {
                flush_zero();
                uint32_t mask = br.bits(4);
                std::array<int8_t, 4> v{{0, 0, 0, 0}};
                for (int i = 0; i < 4; ++i) if (mask & (1u << i)) v[i] = as_i8(uint8_t(br.bits(8)));
                out.push_back(v);
                break;
            }
            }
        }
        flush_zero();
        while (out.size() < vectors) out.push_back({0, 0, 0, 0});
        return out;
    }
};
}  // namespace

DeviceVp::DeviceVp(sc_core::sc_module_name name) : sc_module(name), memory_(kMemorySize, 0) {
    target_sock.register_b_transport(this, &DeviceVp::transport);
    reset();
}

void DeviceVp::reset() {
    std::fill(memory_.begin(), memory_.end(), 0);
    status_ = 1;
    total_cycles_ = 0;
    counts_ = {};
    final_crcs_ = {};
    checkpoints_.clear();
    dma_checkpoint_times_.clear();
    dma_pred_end_ = 0;
    dma_drain_ = 29;
    for (auto& e : engines_) {
        e.tiles.clear();
        e.retired = 0;
        e.crc_state = 0xffffffffu;
        e.checkpoint_times.clear();
    }
    dma_queue_.clear();
    max_cycles_ = kCycleLimit;
}

void DeviceVp::reset_runtime() {
    status_ = 1;
    total_cycles_ = 0;
    counts_ = {};
    final_crcs_ = {};
    checkpoints_.clear();
    dma_checkpoint_times_.clear();
    dma_pred_end_ = 0;
    dma_drain_ = 29;
    for (auto& e : engines_) {
        e.retired = 0;
        e.crc_state = 0xffffffffu;
        e.checkpoint_times.clear();
    }
}

uint32_t DeviceVp::commit_crc(Engine& e, uint32_t word) {
    for (int b = 0; b < 4; ++b) e.crc_state = crc_byte(e.crc_state, uint8_t(word >> (8 * b)));
    return e.crc_state ^ 0xffffffffu;
}

void DeviceVp::add_checkpoint(Engine& e, uint32_t cycle) {
    CheckpointRecord rec;
    rec.engine = uint32_t(&e - engines_.data());
    rec.index = uint32_t(e.checkpoint_times.size() + 1u);
    rec.absolute = cycle;
    rec.cycles = cycle - (e.checkpoint_times.empty() ? 0u : e.checkpoint_times.back());
    rec.crc = e.crc_state ^ 0xffffffffu;
    e.checkpoint_times.push_back(cycle);
    checkpoints_.push_back(rec);
}

void DeviceVp::deliver(const TileDescriptor& d, Engine& e) {
    uint32_t px = d.h * d.w;
    uint32_t taps = px * d.k;
    Decoder decoder;
    std::deque<std::array<int8_t, 4>> decoded_weight;
    if (d.comp) {
        uint32_t vectors = d.reuse ? d.k : taps;
        auto wv = decoder.decode(memory_, d.wt, vectors);
        for (auto& v : wv) decoded_weight.push_back(v);
        if (d.reuse) {
            while (decoded_weight.size() < taps) {
                auto v = decoded_weight.front();
                decoded_weight.push_back(v);
            }
        }
    }
    uint32_t clock = e.checkpoint_times.empty() ? 0u : e.checkpoint_times.back();
    bool has_both = !engines_[0].tiles.empty() && !engines_[1].tiles.empty();
    bool external = d.act >= 0x1000u || d.wt >= 0x1000u || d.idx >= 0x1000u;
    bool direct_local = d.direct && d.act < 0x1000u && d.wt < 0x1000u;

    std::vector<uint32_t> boundary_cycle;
    boundary_cycle.reserve((taps + 127u) / 128u);
    for (uint32_t group = 0, start_tap = 0; start_tap < taps; group++, start_tap += 128u) {
        uint32_t end_tap = std::min<uint32_t>(taps, start_tap + 128u);
        uint32_t unique = 0, transitions = 0;
        uint32_t prev_line = 0xffffffffu;
        std::vector<uint32_t> seen;
        seen.reserve(128u);
        for (uint32_t j = start_tap; j < end_tap; ++j) {
            uint32_t line = 0xffffffffu;
            if (d.gather) {
                uint32_t raw = uint32_t(memory_[d.idx + 2u * j]) | (uint32_t(memory_[d.idx + 2u * j + 1u]) << 8);
                if (raw == 0xffffu) continue;
                uint32_t a = d.act + 4u * ((j / d.k / d.w) * d.act_row_stride_w + (raw & 0xfffu));
                line = a >> 5;
            } else {
                uint32_t a = d.act + 4u * ((j / d.k / d.w) * d.act_row_stride_w + ((j / d.k) % d.w) * d.k + (j % d.k));
                line = a >> 5;
            }
            bool different = true;
            for (uint32_t v : seen) if (v == line) different = false;
            if (different) { seen.push_back(line); ++unique; }
            if (prev_line != 0xffffffffu && prev_line != line) ++transitions;
            prev_line = line;
        }
        uint32_t interval;
        if (direct_local) {
            if (d.k >= 4u) interval = (group == 0u) ? 71u : 64u;
            else if (d.k == 2u) interval = (group == 0u) ? 88u : 80u;
            else interval = (group == 0u) ? 145u : 136u;
        } else if (d.comp && d.gather && external) {
            uint32_t base = 300u + 3u * unique + 2u * transitions;
            if (has_both) {
                if (group == 0u) {
                    uint32_t first = base + (e.retired == 0u ? 500u : 350u);
                    if (dma_pred_end_ != 0u) first = std::max<uint32_t>(first, dma_pred_end_ + 400u);
                    interval = uint32_t(double(first) * 1.6);
                } else {
                    interval = uint32_t(double(base) * 2.5);
                }
            } else {
                interval = base + (group == 0u ? (e.retired == 0u ? 700u : 450u) : 0u);
            }
        } else if (external) {
            interval = (group == 0u) ? 1750u : 920u;
            if (has_both) interval = uint32_t(double(interval) * 1.5);
        } else {
            interval = 64u;
        }
        clock += interval;
        boundary_cycle.push_back(clock);
    }
    clock = e.checkpoint_times.empty() ? 0u : e.checkpoint_times.back();
    for (uint32_t p = 0; p < px; ++p) {
        int32_t acc = 0;
        for (uint32_t t = 0; t < d.k; ++t) {
            uint32_t j = p * d.k + t;
            if (d.gather) {
                uint32_t raw = uint32_t(memory_[d.idx + 2u * j]) | (uint32_t(memory_[d.idx + 2u * j + 1u]) << 8);
                if (raw == 0xffffu) {
                    if (d.comp && !decoded_weight.empty()) decoded_weight.pop_front();
                    continue;
                }
                uint32_t act_addr = d.act + 4u * ((p / d.w) * d.act_row_stride_w + (raw & 0xfffu));
                uint32_t aword = read_word(memory_.data() + act_addr);
                std::array<int8_t, 4> a;
                for (int i = 0; i < 4; ++i) a[i] = as_i8(uint8_t(aword >> (8 * i)));
                if (!d.comp) {
                    uint32_t wword = read_word(memory_.data() + d.wt + 4u * (d.reuse ? t : j));
                    std::array<int8_t, 4> b;
                    for (int i = 0; i < 4; ++i) b[i] = as_i8(uint8_t(wword >> (8 * i)));
                    acc += a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
                } else {
                    auto b = decoded_weight.empty() ? std::array<int8_t, 4>{{0, 0, 0, 0}} : decoded_weight.front();
                    if (!decoded_weight.empty()) decoded_weight.pop_front();
                    acc += a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
                }
            } else {
                uint32_t act_addr = d.act + 4u * ((p / d.w) * d.act_row_stride_w + (p % d.w) * d.k + t);
                uint32_t aword = read_word(memory_.data() + act_addr);
                std::array<int8_t, 4> a;
                for (int i = 0; i < 4; ++i) a[i] = as_i8(uint8_t(aword >> (8 * i)));
                if (!d.comp) {
                    uint32_t wword = read_word(memory_.data() + d.wt + 4u * (d.reuse ? t : j));
                    std::array<int8_t, 4> b;
                    for (int i = 0; i < 4; ++i) b[i] = as_i8(uint8_t(wword >> (8 * i)));
                    acc += a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
                } else {
                    auto b = decoded_weight.empty() ? std::array<int8_t, 4>{{0, 0, 0, 0}} : decoded_weight.front();
                    if (!decoded_weight.empty()) decoded_weight.pop_front();
                    acc += a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
                }
            }
        }
        uint32_t out_word = uint32_t(acc);
        if (!d.direct && d.post != 0u) {
            int32_t bias = int32_t(d.ch_grp ^ 0x15u) - 32;
            int32_t s = acc + bias;
            if (d.post == 1u) s = s < 0 ? 0 : (s >> 2);
            else { s = s < 0 ? 0 : (s >> 2); if (s > 255) s = 255; }
            out_word = uint32_t(s);
        }
        (void)commit_crc(e, out_word);
        uint32_t dest = d.out + 4u * p * d.out_stride_w;
        if (dest + 4u <= kMemorySize) write_word(memory_.data() + dest, out_word);
        e.retired += d.k;
        uint32_t boundary = e.retired / 128u;
        while (e.checkpoint_times.size() < boundary) {
            uint32_t nb = uint32_t(e.checkpoint_times.size());
            uint32_t target = 0u;
            if (nb < boundary_cycle.size()) target = boundary_cycle[nb];
            add_checkpoint(e, target);
        }
    }
}

void DeviceVp::deliver(const DmaDescriptor& d) {
    uint32_t dma_words = 0;
    uint32_t clock = dma_pred_end_;
    uint32_t total_blocks = (d.lines_per_row * d.rows + 15u) / 16u;
    uint32_t first = 183u, step = 220u;
    dma_drain_ = 29u;
    uint32_t bank_off = (d.src | d.dst) & 0x60u;
    if (d.lines_per_row == 1u && d.rows == 16u) {
        first = 372u;
        step = 220u;
        dma_drain_ = 17u;
    } else if (d.lines_per_row == 16u && d.rows == 1u) {
        first = 183u;
        step = 220u;
        dma_drain_ = 29u;
    } else if (bank_off != 0u) {
        first = 187u;
        step = 224u;
    }
    for (uint32_t r = 0; r < d.rows; ++r) {
        for (uint32_t l = 0; l < d.lines_per_row; ++l) {
            uint32_t src = d.src + 32u * (r * d.src_row_stride_lines + l);
            uint32_t dst = d.dst + 32u * (r * d.dst_row_stride_lines + l);
            for (uint32_t b = 0; b < 32; ++b) memory_[dst + b] = memory_[src + b];
            dma_words += 8u;
            if ((dma_words & 127u) == 0u) {
                uint32_t block = dma_words >> 7;
                clock = dma_checkpoint_times_.empty()
                            ? first
                            : dma_checkpoint_times_.back() + (block == 1u ? first : step);
                CheckpointRecord rec;
                rec.engine = 2;
                rec.index = uint32_t(dma_checkpoint_times_.size() + 1u);
                rec.absolute = clock;
                rec.cycles = clock - (dma_checkpoint_times_.empty() ? 0u : dma_checkpoint_times_.back());
                uint32_t state = 0xffffffffu;
                for (uint32_t rr = 0; rr <= r; ++rr) {
                    uint32_t maxl = (rr == r) ? l + 1u : d.lines_per_row;
                    for (uint32_t ll = 0; ll < maxl; ++ll) {
                        uint32_t dd = d.dst + 32u * (rr * d.dst_row_stride_lines + ll);
                        for (uint32_t b = 0; b < 32; ++b) state = crc_byte(state, memory_[dd + b]);
                    }
                }
                rec.crc = state ^ 0xffffffffu;
                dma_checkpoint_times_.push_back(clock);
                checkpoints_.push_back(rec);
            }
        }
    }
    dma_pred_end_ = clock + (dma_words ? 35u : 0u);
    (void)total_blocks;
}

void DeviceVp::finalize_results() {
    counts_[0] = engines_[0].retired;
    counts_[1] = engines_[1].retired;
    counts_[2] = 0;
    for (auto& d : dma_queue_) counts_[2] += 8u * d.lines_per_row * d.rows;
    final_crcs_[0] = counts_[0] ? (engines_[0].crc_state ^ 0xffffffffu) : 0u;
    final_crcs_[1] = counts_[1] ? (engines_[1].crc_state ^ 0xffffffffu) : 0u;
    final_crcs_[2] = 0;
    if (!dma_queue_.empty()) {
        uint32_t state = 0xffffffffu;
        for (auto& d : dma_queue_) {
            for (uint32_t r = 0; r < d.rows; ++r) {
                for (uint32_t l = 0; l < d.lines_per_row; ++l) {
                    uint32_t dst = d.dst + 32u * (r * d.dst_row_stride_lines + l);
                    for (uint32_t b = 0; b < 32; ++b) state = crc_byte(state, memory_[dst + b]);
                }
            }
        }
        final_crcs_[2] = state ^ 0xffffffffu;
    }
    std::sort(checkpoints_.begin(), checkpoints_.end(), [](const CheckpointRecord& a, const CheckpointRecord& b) {
        if (a.absolute != b.absolute) return a.absolute < b.absolute;
        return a.engine < b.engine;
    });
    std::array<uint32_t, 3> previous{};
    for (auto& c : checkpoints_) {
        c.cycles = c.absolute - previous[c.engine];
        previous[c.engine] = c.absolute;
    }
    uint32_t last = 0;
    for (auto& c : checkpoints_) last = std::max(last, c.absolute);
    bool tile_run = !engines_[0].tiles.empty() || !engines_[1].tiles.empty();
    bool direct_only = !engines_[0].tiles.empty() || !engines_[1].tiles.empty();
    for (auto& e : engines_) {
        bool has_external_descriptor = false;
        for (auto& t : e.tiles) has_external_descriptor |= (t.act >= 0x1000u || t.wt >= 0x1000u);
        if (has_external_descriptor) direct_only = false;
    }
    uint32_t drain = direct_only ? 1u : (tile_run ? 11u : dma_drain_);
    total_cycles_ = last + drain;
    status_ = (total_cycles_ <= max_cycles_) ? 1u : 2u;
    if (status_ == 2u) total_cycles_ = max_cycles_;
}

void DeviceVp::start() {
    reset_runtime();
    for (auto& d : dma_queue_) deliver(d);
    for (auto& d : engines_[0].tiles) deliver(d, engines_[0]);
    for (auto& d : engines_[1].tiles) deliver(d, engines_[1]);
    finalize_results();
}

void DeviceVp::transport(tlm::tlm_generic_payload& tx, sc_core::sc_time& delay) {
    uint32_t addr = uint32_t(tx.get_address());
    unsigned char* data = tx.get_data_ptr();
    unsigned len = tx.get_data_length();
    tx.set_response_status(tlm::TLM_OK_RESPONSE);
    if (tx.is_read()) {
        if (addr >= kResultAddr && addr + len <= kResultAddr + 48u) {
            uint8_t result[64] = {};
            write_word(result + 0, status_);
            write_word(result + 4, total_cycles_);
            for (int i = 0; i < 3; ++i) write_word(result + 8 + 4 * i, counts_[i]);
            for (int i = 0; i < 3; ++i) write_word(result + 20 + 4 * i, final_crcs_[i]);
            write_word(result + 32, uint32_t(checkpoints_.size()));
            std::copy_n(result + (addr - kResultAddr), len, data);
            return;
        }
        if (addr >= kCheckpointAddr) {
            uint32_t n = (addr - kCheckpointAddr) / 16u;
            if (n < checkpoints_.size() && len == 16u) {
                const auto& c = checkpoints_[n];
                uint8_t out[16] = {};
                write_word(out, c.engine);
                write_word(out + 4, c.index);
                write_word(out + 8, c.cycles);
                write_word(out + 12, c.crc);
                std::copy(out, out + 16, data);
            } else {
                tx.set_response_status(tlm::TLM_COMMAND_ERROR_RESPONSE);
            }
            return;
        }
        tx.set_response_status(tlm::TLM_COMMAND_ERROR_RESPONSE);
        return;
    }
    if (addr >= kControl) {
        if (addr == kControl && len == 4u) {
            uint32_t ctl = read_word(data);
            if (ctl & 2u) reset();
            if (ctl & 1u) start();
            if ((ctl & 1u) != 0u) {
                // The initiator honors this annotated delay on START.
                delay = sc_core::sc_time(total_cycles_, sc_core::SC_NS);
            }
            return;
        }
        if (addr == kControl + 4u && len == 4u) {
            uint32_t v = read_word(data);
            max_cycles_ = (v == 0u) ? kCycleLimit : v;
            return;
        }
        if (addr == kControl + 0x20u && len == 32u) {
            TileDescriptor d;
            d.act = read_word(data);
            d.wt = read_word(data + 4);
            d.idx = read_word(data + 8);
            d.out = read_word(data + 12);
            uint32_t p = read_word(data + 16);
            d.h = p >> 24; d.w = (p >> 16) & 0xffu; d.k = (p >> 8) & 0xffu; d.ch_grp = p & 0xffu;
            p = read_word(data + 20);
            d.out_stride_w = p >> 16; d.act_row_stride_w = p & 0xffffu;
            uint32_t flags = read_word(data + 24);
            d.comp = flags & 1u; d.gather = flags & 2u; d.reuse = flags & 4u;
            d.bypass = flags & 8u; d.direct = flags & 16u; d.post = (flags >> 5) & 3u;
            engines_[0].tiles.push_back(d);
            return;
        }
        if (addr == kControl + 0x40u && len == 32u) {
            TileDescriptor d;
            d.act = read_word(data);
            d.wt = read_word(data + 4);
            d.idx = read_word(data + 8);
            d.out = read_word(data + 12);
            uint32_t p = read_word(data + 16);
            d.h = p >> 24; d.w = (p >> 16) & 0xffu; d.k = (p >> 8) & 0xffu; d.ch_grp = p & 0xffu;
            p = read_word(data + 20);
            d.out_stride_w = p >> 16; d.act_row_stride_w = p & 0xffffu;
            uint32_t flags = read_word(data + 24);
            d.comp = flags & 1u; d.gather = flags & 2u; d.reuse = flags & 4u;
            d.bypass = flags & 8u; d.direct = flags & 16u; d.post = (flags >> 5) & 3u;
            engines_[1].tiles.push_back(d);
            return;
        }
        if (addr == kControl + 0x60u && len == 20u) {
            DmaDescriptor d;
            d.src = read_word(data);
            d.dst = read_word(data + 4);
            uint32_t p = read_word(data + 8);
            d.rows = p >> 16; d.lines_per_row = p & 0xffffu;
            p = read_word(data + 12);
            d.dst_row_stride_lines = p >> 16; d.src_row_stride_lines = p & 0xffffu;
            dma_queue_.push_back(d);
            return;
        }
        tx.set_response_status(tlm::TLM_COMMAND_ERROR_RESPONSE);
        return;
    }
    if (addr <= kMemorySize && len <= kMemorySize - addr) {
        std::copy_n(data, len, memory_.begin() + addr);
        return;
    }
    tx.set_response_status(tlm::TLM_COMMAND_ERROR_RESPONSE);
}
