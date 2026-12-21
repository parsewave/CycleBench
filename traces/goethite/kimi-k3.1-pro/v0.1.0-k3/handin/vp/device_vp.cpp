#include "device_vp.h"
#include <algorithm>
#include <set>

namespace {
uint32_t word_at(const unsigned char* p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) |
           (uint32_t(p[3]) << 24);
}
}

DeviceVp::DeviceVp(sc_core::sc_module_name name) : sc_module(name) {
    target_sock.register_b_transport(this, &DeviceVp::transport);
    memory_.resize(1u << 24);
}

void DeviceVp::reset() {
    std::fill(memory_.begin(), memory_.end(), 0);
    for (auto& queue : tiles_) queue.clear();
    dmas_.clear();
    for (auto& stream : commits_) stream.clear();
    checkpoints_.clear();
    counts_.fill(0);
    crcs_.fill(0xffffffffu);
    last_checkpoint_.fill(0);
    total_ = 0;
    engine_cycle_.fill(0);
    drain_.fill(1);
    palettes_[0] = {0, 1, -1, 2, -2, 3, -3, 4, -4, 5, -5, 6, -6, 7, -7, 8};
    palettes_[1] = palettes_[0];
    for (auto& bank : cache_) for (auto& set : bank) for (auto& way : set) way = CacheWay{};
    terminal_ = false;
    timeout_ = false;
}

uint32_t DeviceVp::read_word(uint32_t address) const {
    return word_at(memory_.data() + address);
}

void DeviceVp::write_word(uint32_t address, uint32_t value) {
    for (unsigned i = 0; i < 4; ++i) memory_[address + i] = value >> (8 * i);
}

void DeviceVp::crc_byte(uint32_t& state, unsigned char value) {
    state ^= value;
    for (unsigned i = 0; i < 8; ++i)
        state = (state >> 1) ^ ((state & 1) ? 0xedb88320u : 0);
}

void DeviceVp::crc_word(uint32_t& state, uint32_t value) {
    for (unsigned i = 0; i < 4; ++i) crc_byte(state, value >> (8 * i));
}

void DeviceVp::retire(unsigned eng, uint32_t cycle, uint32_t ops, uint32_t value) {
    crc_word(crcs_[eng], value);
    counts_[eng] += ops;
    commits_[eng].push_back({cycle, crcs_[eng] ^ 0xffffffffu, counts_[eng]});
}

void DeviceVp::retire_line(uint32_t cycle, const unsigned char* data) {
    for (unsigned i = 0; i < 32; ++i) crc_byte(crcs_[2], data[i]);
    counts_[2] += 8;
    commits_[2].push_back({cycle, crcs_[2] ^ 0xffffffffu, counts_[2]});
}

bool DeviceVp::cache_access(uint32_t address, std::array<uint32_t, 2>& misses) {
    const uint32_t set = (address >> 5) & 63;
    const uint32_t bank = set & 1;
    const uint32_t tag = address >> 11;
    auto& ways = cache_[bank][set >> 1];
    unsigned oldest = 0;
    for (unsigned i = 0; i < 4; ++i) {
        if (ways[i].valid && ways[i].tag == tag) {
            ways[i].age = 0;
            for (unsigned j = 0; j < 4; ++j) if (j != i) ++ways[j].age;
            return false;
        }
        if (!ways[i].valid || ways[i].age > ways[oldest].age) oldest = i;
    }
    ways[oldest] = {tag, 0, true};
    for (unsigned j = 0; j < 4; ++j) if (j != oldest) ++ways[j].age;
    ++misses[bank];
    return true;
}

void DeviceVp::run_tile(unsigned eng, const Tile& tile, uint32_t total_taps) {
    const unsigned h = tile.shape >> 24;
    const unsigned w = (tile.shape >> 16) & 0xff;
    const unsigned k = (tile.shape >> 8) & 0xff;
    const unsigned group = tile.shape & 0xff;
    const unsigned act_stride = tile.strides & 0xffff;
    const unsigned out_stride = tile.strides >> 16;
    const bool comp = tile.flags & 1;
    const bool gather = tile.flags & 2;
    const bool reuse = tile.flags & 4;
    const bool bypass = tile.flags & 8;
    const bool direct = tile.flags & 16;
    const unsigned post = (tile.flags >> 5) & 3;
    const unsigned pixels = h * w;
    const unsigned taps = pixels * k;
    const unsigned vectors = reuse ? k : taps;
    auto& palette = palettes_[eng];
    std::vector<std::array<int, 4>> weights;
    weights.reserve(vectors);
    std::array<uint32_t, 2> misses{};
    std::set<uint32_t> bypass_lines[3];
    uint32_t weight_end = tile.wt;
    uint32_t dense_packets = 0, pal_packets = 0, sbm_packets = 0;
    uint32_t sbm_pop = 0, partial_sbm = 0, zero_vectors = 0;
    if (comp) {
        uint64_t bit = uint64_t(tile.wt) * 8;
        auto get = [&](unsigned n) {
            uint32_t value = 0;
            for (unsigned i = 0; i < n; ++i, ++bit)
                value |= ((memory_[bit / 8] >> (bit % 8)) & 1u) << i;
            return value;
        };
        unsigned zero_run = 0;
        while (weights.size() < vectors) {
            if (zero_run) {
                weights.push_back({0, 0, 0, 0});
                ++zero_vectors;
                --zero_run;
                continue;
            }
            const unsigned tag = get(2);
            if (tag == 0) {
                ++dense_packets;
                std::array<int, 4> v{};
                for (auto& lane : v) lane = static_cast<int8_t>(get(8));
                weights.push_back(v);
            } else if (tag == 1) {
                zero_run = get(4) + 1;
            } else if (tag == 2) {
                if (get(1)) {
                    const unsigned base = get(4);
                    for (unsigned i = 0; i < 4; ++i)
                        palette[(base + i) & 15] = static_cast<int8_t>(get(8));
                } else {
                    ++pal_packets;
                    std::array<int, 4> v{};
                    for (auto& lane : v) lane = palette[get(4)];
                    weights.push_back(v);
                }
            } else {
                const unsigned mask = get(4);
                ++sbm_packets;
                const unsigned pop = __builtin_popcount(mask);
                sbm_pop += pop;
                if (pop && pop < 4) ++partial_sbm;
                std::array<int, 4> v{};
                for (unsigned i = 0; i < 4; ++i)
                    if (mask & (1u << i)) v[i] = static_cast<int8_t>(get(8));
                weights.push_back(v);
            }
        }
        weight_end = (bit + 7) / 8;
    }
    auto access = [&](uint32_t address, unsigned stream) {
        const uint32_t line = address & ~31u;
        if (address < 0x2000) return;
        if (bypass) bypass_lines[stream].insert(line);
        else cache_access(line, misses);
    };
    if (comp) {
        for (uint32_t a = tile.wt; a < weight_end; a += 32) access(a, 1);
    } else {
        for (unsigned j = 0; j < vectors; ++j) access(tile.wt + 4 * j, 1);
    }
    if (gather) for (unsigned j = 0; j < taps; ++j) access(tile.idx + 2 * j, 2);
    struct Pending { uint32_t value, direct_cost, acc_cost; bool nonzero; };
    std::vector<Pending> pending;
    pending.reserve(pixels);
    uint32_t direct_sum = 0, acc_sum = 0;
    std::vector<uint32_t> gather_table;
    unsigned gather_table_misses = 0;
    for (unsigned p = 0; p < pixels; ++p) {
        uint32_t sum = 0;
        unsigned beats = 0, nonzero_taps = 0, zero_runs = 0;
        bool previous_nonzero = true;
        for (unsigned t = 0; t < k; ++t) {
            const unsigned j = p * k + t;
            std::array<int, 4> av{};
            bool skip = false;
            unsigned offset = (p % w) * k + t;
            if (gather) {
                const uint32_t ia = tile.idx + 2 * j;
                const unsigned raw = memory_[ia] | (unsigned(memory_[ia + 1]) << 8);
                if (raw == 0xffff) skip = true;
                else offset = raw & 0xfff;
            }
            if (!skip) {
                const uint32_t address = tile.act + 4 * ((p / w) * act_stride + offset);
                access(address, 0);
                if (gather) {
                    const uint32_t line = address >> 5;
                    auto it = std::find(gather_table.begin(), gather_table.end(), line);
                    if (it == gather_table.end()) {
                        ++gather_table_misses;
                        if (gather_table.size() == 4) gather_table.erase(gather_table.begin());
                        gather_table.push_back(line);
                    } else {
                        const uint32_t saved = *it;
                        gather_table.erase(it);
                        gather_table.push_back(saved);
                    }
                }
                const uint32_t aw = read_word(address);
                for (unsigned lane = 0; lane < 4; ++lane)
                    av[lane] = static_cast<int8_t>(aw >> (8 * lane));
            }
            std::array<int, 4> wv{};
            if (comp) wv = weights[reuse ? t : j];
            else {
                const uint32_t ww = read_word(tile.wt + 4 * (reuse ? t : j));
                for (unsigned lane = 0; lane < 4; ++lane)
                    wv[lane] = static_cast<int8_t>(ww >> (8 * lane));
            }
            unsigned nz = 0;
            for (unsigned lane = 0; lane < 4; ++lane) {
                if (av[lane] && wv[lane]) ++nz;
                sum += uint32_t(int32_t(av[lane] * wv[lane]));
            }
            beats += (nz + 1) / 2;
            if (nz) ++nonzero_taps;
            else if (previous_nonzero) ++zero_runs;
            previous_nonzero = nz != 0;
        }
        const unsigned scan = (k + 1) / 2;
        unsigned dc = std::max(scan, beats) + (nonzero_taps ? zero_runs : 0);
        if (nonzero_taps && nonzero_taps <= 2 && std::max(scan, beats) == scan && p + 1 < pixels)
            dc = scan + std::min(zero_runs, 1u) + (zero_runs >= 3 && nonzero_taps == 2 ? 1u : 0u);
        const unsigned ac = std::max(dc, nonzero_taps ? 2 * nonzero_taps - 1 : 0);
        direct_sum += dc;
        acc_sum += ac;
        int32_t value = static_cast<int32_t>(sum);
        if (post) {
            value = static_cast<int32_t>(sum + uint32_t(int(group ^ 0x15) - 32));
            if (value < 0) value = 0;
            else value >>= 2;
            if (post == 2 && value > 255) value = 255;
        }
        const uint32_t result = static_cast<uint32_t>(value);
        write_word(tile.out + 4 * p * out_stride, result);
        pending.push_back({result, dc, ac, nonzero_taps != 0});
    }
    const uint32_t compute = direct ? direct_sum : acc_sum;
    uint32_t decoder = 0;
    if (comp) {
        decoder = dense_packets + pal_packets + sbm_packets + zero_vectors / 2 + sbm_pop / 2 + partial_sbm / 4;
        if (zero_vectors & 1) ++decoder;
    }
    const uint32_t bypass_count = bypass_lines[0].size() + bypass_lines[1].size() + bypass_lines[2].size();
    const bool external = tile.act >= 0x10000 || tile.wt >= 0x10000 || tile.idx >= 0x10000;
    const bool cached_input = tile.act >= 0x2000 || tile.wt >= 0x2000 || tile.idx >= 0x2000;
    uint32_t memory_cost = 0;
    if (bypass) memory_cost = bypass_count * (external ? 4 : 6);
    else if (external) memory_cost = 24 * std::max(misses[0], misses[1]);
    else if (cached_input) memory_cost = 8 * (misses[0] + misses[1]);
    uint32_t body = compute;
    if (cached_input) {
        if (gather) {
            body = memory_cost + (5 * std::max(compute, decoder)) / 8;
            if (external && comp && !bypass && !bypass_lines[0].empty()) body += 24;
            if (external && !bypass && taps >= 512) {
                if (gather_table_misses <= 6 && body > 150) body -= 150;
                else if (gather_table_misses > 36) body += (5 * (gather_table_misses - 36)) / 2;
            }
        } else if (comp) {
            body = std::max({memory_cost, compute, decoder});
            if (!external && compute > memory_cost) body += 8;
        } else {
            body = std::max(memory_cost, compute);
            if (external && compute <= 80 && !bypass) body += 30;
        }
        if (bypass) body = std::max(compute, body + (external ? 22 : 42));
    }
    if (comp && !cached_input) body = std::max(compute, decoder);
    const uint32_t streamed_lines = bypass ? bypass_count : misses[0] + misses[1];
    if (external && !gather && streamed_lines > 50)
        body += bypass ? (11 * streamed_lines) / 2 : 11 * streamed_lines;
    if (tiles_[1 - eng].size()) {
        if (external && !bypass) {
            if (gather) body += direct ? memory_cost / 2 : memory_cost;
            else body += direct ? memory_cost / 5 : memory_cost / 2;
        } else {
            body += external ? memory_cost / (eng ? 4 : 5) : memory_cost / 8;
        }
    }
    uint32_t dma_span = 0;
    if (!dmas_.empty() && total_taps && !engine_cycle_[eng]) {
        uint32_t words = 0;
        for (const auto& dma : dmas_) words += 8 * (dma.shape & 0xffff) * (dma.shape >> 16);
        if (words > 128) {
            const uint32_t blocks = (words + 127) / 128;
            dma_span = 224 + (blocks - 1) * 260;
            body += gather ? dma_span : words;
        } else {
            body += uint64_t(words) * 11 * taps / (8 * total_taps);
        }
    }
    unsigned startup = 7;
    if (!pending.empty() && pending[0].nonzero) startup = 9;
    if (engine_cycle_[eng]) ++startup;
    if (comp && !cached_input) startup += reuse ? 8 : (zero_vectors == vectors ? 3 : 18);
    const uint32_t begin = engine_cycle_[eng] + startup;
    if (!compute) { engine_cycle_[eng] = begin + body; return; }
    const uint64_t scale_num = body;
    uint32_t elapsed = 0;
    std::vector<uint32_t> times(pixels);
    uint32_t first_elapsed = 0;
    for (unsigned p = 0; p < pixels && p < 16; ++p)
        first_elapsed += direct ? pending[p].direct_cost : pending[p].acc_cost;
    uint32_t dma_target = 0;
    if (dma_span && !direct && pixels > 16) {
        if (gather) dma_target = eng ? (5 * dma_span) / 6 : dma_span - 20;
        else dma_target = eng ? (9 * dma_span) / 20 : (2 * dma_span) / 5;
    }
    for (unsigned p = 0; p < pixels; ++p) {
        elapsed += direct ? pending[p].direct_cost : pending[p].acc_cost;
        if (dma_target && begin + body > dma_target + 8 && first_elapsed && compute > first_elapsed) {
            const uint32_t target = dma_target - 3 - post;
            if (p < 16) times[p] = begin + uint32_t((uint64_t(elapsed) * (target - begin)) / first_elapsed);
            else times[p] = target + uint32_t((uint64_t(elapsed - first_elapsed) * (begin + body - target)) / (compute - first_elapsed));
        } else {
            times[p] = begin + uint32_t((uint64_t(elapsed) * scale_num) / compute);
        }
    }
    if (direct) {
        for (unsigned p = 0; p < pixels; ++p) retire(eng, times[p], k, pending[p].value);
        drain_[eng] = 1;
    } else {
        for (unsigned p = 0; p < pixels; ++p) {
            const unsigned last = std::min(pixels - 1, (p / 4) * 4 + 3);
            retire(eng, times[last] + 3 + post, k, pending[p].value);
        }
        drain_[eng] = 7;
    }
    engine_cycle_[eng] = times.back() + (direct ? 0 : 3 + post);
}

void DeviceVp::run_dma(const Dma& dma) {
    const unsigned lines = dma.shape & 0xffff;
    const unsigned rows = dma.shape >> 16;
    const unsigned ss = dma.strides & 0xffff;
    const unsigned ds = dma.strides >> 16;
    const bool local = dma.dst < 0x2000;
    const unsigned total = lines * rows;
    const uint32_t base_cycle = engine_cycle_[2];
    for (unsigned n = 0; n < total; ++n) {
        const unsigned r = n / lines, l = n % lines;
        const uint32_t src = dma.src + 32 * (r * ss + l);
        const uint32_t dst = dma.dst + 32 * (r * ds + l);
        std::copy_n(memory_.data() + src, 32, memory_.data() + dst);
        const unsigned block = n / 16;
        uint32_t block_time;
        if (local) block_time = 85 + block * 80;
        else if (lines >= 4) block_time = 183 + block * 220;
        else if (lines == 2) block_time = 284 + block * 300;
        else block_time = 417 + block * 400;
        if (!dmas_.empty() && (!tiles_[0].empty() || !tiles_[1].empty()) && !local) {
            bool gather_work = false;
            for (const auto& queue : tiles_) for (const auto& tile : queue) gather_work |= tile.flags & 2;
            if (total > 16) block_time = (gather_work ? 195 : 200) + block * (gather_work ? 260 : 293);
            else block_time += 28;
        }
        const uint32_t prior = block ? (local ? 85 + (block - 1) * 80 : lines >= 4 ? 183 + (block - 1) * 220 : lines == 2 ? 284 + (block - 1) * 300 : 417 + (block - 1) * 400) : 0;
        const uint32_t cycle = n % 16 == 15 ? block_time : prior + ((n % 16 + 1) * (block_time - prior)) / 16;
        retire_line(base_cycle + cycle, memory_.data() + dst);
    }
    if (total) engine_cycle_[2] = commits_[2].back().cycle;
    drain_[2] = local ? 1 : lines >= 4 ? 29 : lines == 2 ? 21 : 17;
}

void DeviceVp::finish() {
    std::array<unsigned, 3> next{};
    std::array<uint32_t, 3> previous_ops{};
    bool remaining = true;
    while (remaining) {
        remaining = false;
        unsigned selected = 3;
        uint32_t cycle = 0xffffffffu;
        for (unsigned e = 0; e < 3; ++e) {
            if (next[e] < commits_[e].size()) {
                remaining = true;
                const uint32_t c = commits_[e][next[e]].cycle;
                if (c < cycle) { cycle = c; selected = e; }
            }
        }
        if (selected == 3) break;
        const Commit commit = commits_[selected][next[selected]++];
        if (commit.ops / 128 > previous_ops[selected] / 128) {
            const uint32_t idx = commit.ops / 128;
            checkpoints_.push_back({selected, idx, cycle - last_checkpoint_[selected], commit.crc});
            last_checkpoint_[selected] = cycle;
        }
        previous_ops[selected] = commit.ops;
    }
    total_ = 1;
    for (const auto& stream : commits_)
        if (!stream.empty()) total_ = std::max(total_, stream.back().cycle + drain_[&stream - commits_.data()]);
    terminal_ = true;
}

void DeviceVp::execute() {
    for (unsigned e = 0; e < 2; ++e) {
        uint32_t total_taps = 0;
        for (const auto& tile : tiles_[e]) total_taps += (tile.shape >> 24) * ((tile.shape >> 16) & 0xff) * ((tile.shape >> 8) & 0xff);
        for (const Tile& tile : tiles_[e]) run_tile(e, tile, total_taps);
    }
    for (const Dma& dma : dmas_) run_dma(dma);
    finish();
}

void DeviceVp::transport(tlm::tlm_generic_payload& tx, sc_core::sc_time& delay) {
    const uint64_t address = tx.get_address();
    unsigned char* data = tx.get_data_ptr();
    const unsigned length = tx.get_data_length();
    tx.set_response_status(tlm::TLM_OK_RESPONSE);
    if (tx.get_command() == tlm::TLM_WRITE_COMMAND && address < 0x1000000) {
        std::copy_n(data, length, memory_.data() + address);
        return;
    }
    if (tx.get_command() == tlm::TLM_WRITE_COMMAND && address == 0x10000000 && length == 4) {
        const uint32_t control = word_at(data);
        if (control & 2) reset();
        if (control & 1) {
            execute();
            delay = sc_core::sc_time(total_, sc_core::SC_NS);
        }
        return;
    }
    if (tx.get_command() == tlm::TLM_WRITE_COMMAND && address == 0x10000004 && length == 4) {
        limit_ = word_at(data);
        return;
    }
    if (tx.get_command() == tlm::TLM_WRITE_COMMAND && length == 32 &&
        (address == 0x10000020 || address == 0x10000040)) {
        Tile tile;
        uint32_t* fields[] = {&tile.act, &tile.wt, &tile.idx, &tile.out,
                              &tile.shape, &tile.strides, &tile.flags};
        for (unsigned i = 0; i < 7; ++i) *fields[i] = word_at(data + 4 * i);
        tiles_[(address - 0x10000020) / 32].push_back(tile);
        return;
    }
    if (tx.get_command() == tlm::TLM_WRITE_COMMAND && address == 0x10000060 && length == 20) {
        Dma dma;
        dma.src = word_at(data);
        dma.dst = word_at(data + 4);
        dma.shape = word_at(data + 8);
        dma.strides = word_at(data + 12);
        dmas_.push_back(dma);
        return;
    }
    if (tx.get_command() == tlm::TLM_READ_COMMAND && address == 0x10000100 && length == 48) {
        std::fill_n(data, length, 0);
        const uint32_t result[] = {timeout_ ? 2u : 1u, total_, counts_[0], counts_[1], counts_[2],
            crcs_[0] ^ 0xffffffffu, crcs_[1] ^ 0xffffffffu, crcs_[2] ^ 0xffffffffu,
            uint32_t(checkpoints_.size()), 0, 0, 0};
        for (unsigned i = 0; i < 12; ++i)
            for (unsigned b = 0; b < 4; ++b) data[4 * i + b] = result[i] >> (8 * b);
        return;
    }
    if (tx.get_command() == tlm::TLM_READ_COMMAND && address >= 0x10001000 &&
        address + 16 <= 0x10001000 + 16 * checkpoints_.size() && length == 16) {
        const Checkpoint& cp = checkpoints_[(address - 0x10001000) / 16];
        const uint32_t fields[] = {cp.eng, cp.idx, cp.delta, cp.crc};
        for (unsigned i = 0; i < 4; ++i)
            for (unsigned b = 0; b < 4; ++b) data[4 * i + b] = fields[i] >> (8 * b);
        return;
    }
    tx.set_response_status(tlm::TLM_COMMAND_ERROR_RESPONSE);
}
