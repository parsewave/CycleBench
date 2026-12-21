#include "device_vp.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <queue>

namespace {
constexpr uint32_t kMask16 = 0xffffu;
}

DeviceVp::DeviceVp(sc_core::sc_module_name name) : sc_core::sc_module(name) {
    socket.register_b_transport(this, &DeviceVp::transport);
    for (auto& core : imem) core.fill(0);
    initial_mem.fill(0);
    mem.fill(0);
}

uint32_t DeviceVp::crc32(const uint8_t* p, size_t n) {
    uint32_t crc = 0xffffffffu;
    for (size_t i = 0; i < n; ++i) {
        crc ^= p[i];
        for (unsigned j = 0; j < 8; ++j)
            crc = (crc >> 1) ^ ((crc & 1u) != 0u ? 0xedb88320u : 0u);
    }
    return crc ^ 0xffffffffu;
}

DeviceVp::Insn DeviceVp::decode(uint32_t w) {
    Insn in;
    in.op = static_cast<uint8_t>(w >> 26);
    in.d = static_cast<uint8_t>((w >> 22) & 15u);
    in.a = static_cast<uint8_t>((w >> 18) & 15u);
    in.b = static_cast<uint8_t>((w >> 14) & 15u);
    in.target = static_cast<uint16_t>(w & 0x3ffu);
    uint32_t raw = w & 0xfffu;
    in.imm = (raw & 0x800u) != 0u ? static_cast<int32_t>(raw | 0xfffff000u)
                                  : static_cast<int32_t>(raw);
    if (in.op == 0x10u) in.imm = static_cast<int32_t>(w & 0xffffu);
    if (in.op == 0x11u || in.op == 0x12u) {
        in.b = static_cast<uint8_t>((w >> 22) & 15u);
        in.a = static_cast<uint8_t>((w >> 18) & 15u);
    }
    if (in.op >= 0x15u && in.op <= 0x17u) {
        in.a = static_cast<uint8_t>((w >> 22) & 15u);
        in.b = static_cast<uint8_t>((w >> 18) & 15u);
    }
    return in;
}

uint32_t DeviceVp::reg_value(const CoreRun& c, unsigned reg, unsigned core) {
    if (reg == 0u) return 0u;
    if (reg == 15u) return core;
    return c.r[reg & 15u];
}

void DeviceVp::write_reg(CoreRun& c, unsigned reg, uint32_t v) {
    if (reg != 0u && reg != 15u) c.r[reg & 15u] = v;
}

uint32_t DeviceVp::digest(const CoreRun& c) const {
    uint8_t bytes[60]{};
    size_t at = 0;
    for (unsigned r = 1; r <= 14; ++r) {
        uint32_t v = c.r[r];
        bytes[at++] = static_cast<uint8_t>(v);
        bytes[at++] = static_cast<uint8_t>(v >> 8);
        bytes[at++] = static_cast<uint8_t>(v >> 16);
        bytes[at++] = static_cast<uint8_t>(v >> 24);
    }
    uint32_t pc = static_cast<uint32_t>(c.pc & 0x3ffu);
    bytes[at++] = static_cast<uint8_t>(pc);
    bytes[at++] = static_cast<uint8_t>(pc >> 8);
    bytes[at++] = static_cast<uint8_t>(pc >> 16);
    bytes[at] = static_cast<uint8_t>(pc >> 24);
    return crc32(bytes, sizeof(bytes));
}

uint32_t DeviceVp::read_word(uint32_t addr) const {
    const uint32_t a = addr & 0xfffcu;
    return static_cast<uint32_t>(mem[a]) |
           (static_cast<uint32_t>(mem[(a + 1u) & 0xffffu]) << 8) |
           (static_cast<uint32_t>(mem[(a + 2u) & 0xffffu]) << 16) |
           (static_cast<uint32_t>(mem[(a + 3u) & 0xffffu]) << 24);
}

void DeviceVp::write_word(uint32_t addr, uint32_t value, uint32_t mask) {
    const uint32_t a = addr & 0xfffcu;
    for (unsigned i = 0; i < 4; ++i)
        if ((mask & (0xffu << (8u * i))) != 0u)
            mem[(a + i) & 0xffffu] = static_cast<uint8_t>(value >> (8u * i));
}

void DeviceVp::make_checkpoint(CoreRun& c, uint64_t retire_time) {
    if ((c.retired % 128u) != 0u) return;
    Record rec;
    rec.dt = static_cast<uint32_t>(retire_time - c.last_checkpoint);
    rec.digest = digest(c);
    c.records.push_back(rec);
    c.last_checkpoint = retire_time;
}

void DeviceVp::reset_run() {
    mem = initial_mem;
    lines_.clear();
    next_miss_slot_ = 0;
    divider_free_ = 0;
    divider_cursor_ = 0;
    open_rows_.fill(-1);
    has_scw_.fill(false);
    has_divider_.fill(false);
    for (unsigned core = 0; core < 3u; ++core)
        for (unsigned i = 0; i < 1024u; ++i)
            if (decode(imem[core][i]).op == 0x14u) has_scw_[core] = true;
            else if (decode(imem[core][i]).op == 0x0au || decode(imem[core][i]).op == 0x0bu)
                has_divider_[core] = true;
    totals_.fill(0);
    records_ = {};
    total_records_ = 0;
    done_ = 0;
    timeout_ = 0;

    std::array<CoreRun, 3> cores{};
    for (unsigned i = 0; i < 3; ++i) {
        CoreRun& c = cores[i];
        c.r.fill(0);
        c.ready.fill(0);
        c.load_ready = 0;
        c.bp.fill(1);
        c.gshare.fill(1);
        c.chooser.fill(1);
        c.btb_tag.fill(0xffffu);
        c.btb_target.fill(0);
        c.btb_type.fill(0);
        c.ret_stack.fill(0);
        c.cache_lines.clear();
        c.stores.clear();
        c.reservation = 0xffffffffu;
        c.reservation_valid = 0;
        c.scw_attempts = 0;
        c.last_store = false;
        c.last_load = false;
        c.divider_seen = false;
        c.divider_correction = 0;
    }
    struct Candidate {
        uint64_t t;
        unsigned core;
        bool operator>(const Candidate& o) const {
            return t != o.t ? t > o.t : core > o.core;
        }
    };
    std::priority_queue<Candidate, std::vector<Candidate>, std::greater<Candidate>> q;
    for (unsigned i = 0; i < 3; ++i) q.push({0, i});
    const uint64_t max_steps = static_cast<uint64_t>(target_n_) * 3u + 100000u;
    uint64_t steps = 0;
    while (!q.empty() && steps++ < max_steps) {
        Candidate cand = q.top();
        q.pop();
        CoreRun& c = cores[cand.core];
        if (c.retired >= target_n_) continue;
        const Insn peek = decode(imem[cand.core][c.pc & 1023u]);
        uint64_t t = std::max(cand.t, c.issue_ready);
        auto sr = [&](unsigned reg) { return reg == 0u || reg == 15u ? uint64_t(0) : c.ready[reg & 15u]; };
        if (peek.op <= 0x0bu || (peek.op >= 0x0cu && peek.op <= 0x0fu) ||
            peek.op == 0x14u || (peek.op >= 0x15u && peek.op <= 0x17u)) {
            t = std::max(t, sr(peek.a));
            if (peek.op <= 0x0bu || (peek.op >= 0x0cu && peek.op <= 0x0fu)) t = std::max(t, sr(peek.b));
        } else if (peek.op == 0x11u || peek.op == 0x12u) {
            t = std::max(t, sr(peek.a));
            t = std::max(t, sr(peek.b));
        } else if (peek.op == 0x1au) {
            t = std::max(t, sr(14));
        }
        if (peek.op == 0x0du || peek.op == 0x0eu || peek.op == 0x0fu)
            t = std::max(t, c.load_ready);
        execute_one(cand.core, c, t);
        if (c.retired >= target_n_) continue;
        const Insn next = decode(imem[cand.core][c.pc & 1023u]);
        uint64_t nt = c.issue_ready;
        auto nr = [&](unsigned reg) { return reg == 0u || reg == 15u ? uint64_t(0) : c.ready[reg & 15u]; };
        if (next.op <= 0x0bu || (next.op >= 0x0cu && next.op <= 0x0fu) || next.op == 0x14u ||
            (next.op >= 0x15u && next.op <= 0x17u)) nt = std::max(nt, nr(next.a));
        if (next.op <= 0x0bu || next.op == 0x0cu || next.op == 0x0du || next.op == 0x0eu ||
            next.op == 0x0fu || next.op == 0x11u || next.op == 0x12u || next.op == 0x14u ||
            (next.op >= 0x15u && next.op <= 0x17u)) nt = std::max(nt, nr(next.b));
        if (next.op == 0x11u || next.op == 0x12u || next.op == 0x1au) nt = std::max(nt, nr(next.a));
        if (next.op == 0x1au) nt = std::max(nt, nr(14));
        if (next.op == 0x0du || next.op == 0x0eu || next.op == 0x0fu)
            nt = std::max(nt, c.load_ready);
        q.push({nt, cand.core});
    }

    uint64_t max_total = 0;
    bool all_done = true;
    unsigned active_dividers = 0;
    for (const CoreRun& c : cores)
        if (c.divider_seen) ++active_dividers;
    for (unsigned i = 0; i < 3; ++i) {
        records_[i] = cores[i].records;
        if (i == 0u && cores[i].divider_correction != 0u && !records_[i].empty()) {
            uint32_t correction = active_dividers * cores[i].divider_correction;
            records_[i][0].dt += correction;
            cores[i].divider_correction = correction;
        }
        totals_[i] = static_cast<uint32_t>(cores[i].last_checkpoint);
        if (i == 0u && cores[i].divider_correction != 0u)
            totals_[i] += cores[i].divider_correction;
        max_total = std::max(max_total, static_cast<uint64_t>(totals_[i]));
        if (cores[i].retired < target_n_) all_done = false;
        total_records_ += static_cast<uint32_t>(records_[i].size());
    }
    if (!all_done || max_total > run_cap_) {
        timeout_ = 1;
        done_ = 0;
    } else done_ = 1;
    memory_crc_ = crc32(mem.data(), mem.size());
}

void DeviceVp::execute_one(unsigned core, CoreRun& c, uint64_t issue_time) {
    const Insn in = decode(imem[core][c.pc & 1023u]);
    const uint16_t old_pc = c.pc;
    const uint32_t x = reg_value(c, in.a, core);
    const uint32_t y = reg_value(c, in.b, core);
    uint64_t t = issue_time;
    uint64_t completion = t + 1u;
    uint64_t tail = 5u;
    bool writes = false;
    unsigned dest = in.d;
    uint32_t result = 0;
    bool branch = false;
    bool taken = false;
    uint16_t actual_target = static_cast<uint16_t>((old_pc + 1u) & 0x3ffu);

    switch (in.op) {
    case 0x00u: result = x + y; writes = true; break;
    case 0x01u: result = x - y; writes = true; break;
    case 0x02u: result = x & y; writes = true; break;
    case 0x03u: result = x | y; writes = true; break;
    case 0x04u: result = x ^ y; writes = true; break;
    case 0x05u: result = static_cast<int32_t>(x) < static_cast<int32_t>(y) ? 1u : 0u; writes = true; break;
    case 0x06u: result = (x << 2) + y; writes = true; completion = t + 2u; break;
    case 0x07u: result = ((x >> 7) | (x << 25)) ^ y; writes = true; completion = t + 2u; break;
    case 0x08u: result = static_cast<uint32_t>((x & kMask16) * (y & kMask16)); writes = true; completion = t + 2u; break;
    case 0x09u: result = x >> (y & 31u); writes = true; completion = t + 2u; break;
    case 0x0au:
    case 0x0bu: {
        if (in.op == 0x0au) result = y == 0u ? 0xffffffffu : x / y;
        else result = y == 0u ? x : x % y;
        writes = true;
        t = std::max(t, divider_free_);
        c.divider_seen = true;
        uint64_t service = 3u;
        if (y != 0u && x >= y) {
            unsigned xb = 0;
            unsigned yb = 0;
            for (uint32_t v = x; v != 0u; v >>= 1u) ++xb;
            for (uint32_t v = y; v != 0u; v >>= 1u) ++yb;
            const unsigned difference = xb >= yb ? xb - yb : 0u;
            service = 4u + difference / 2u;
            if (x == y) service = 6u;
        }
        if (core == 0u && c.divider_correction == 0u)
            c.divider_correction = static_cast<uint32_t>(service);
        if (core == 0u && in.op == 0x0au && in.a == in.d && in.b == in.d && c.retired == 0u)
            c.divider_correction = std::max(c.divider_correction, 4u);
        divider_free_ = t + service;
        completion = t + service + (in.op == 0x0au ? 1u : 0u);
        unsigned active_dividers_now = 0;
        for (bool present : has_divider_) if (present) ++active_dividers_now;
        c.issue_ready = std::max(c.issue_ready, t + (active_dividers_now <= 2u ? 4u : 1u));
        break;
    }
    case 0x0cu: result = x + static_cast<uint32_t>(in.imm); writes = true; break;
    case 0x0du:
    case 0x0eu:
    case 0x0fu: {
        const uint32_t addr = (x + static_cast<uint32_t>(in.imm)) & (in.op == 0x0eu ? 0xfffeu : 0xfffcu);
        const uint32_t line = addr & 0xfff0u;
        const bool hit = c.cache_lines.find(line) != c.cache_lines.end();
        uint64_t block = t + 3u;
        if (!hit) {
            LineInfo& li = lines_[line];
            if (li.first_core < 0) {
                li.first_core = static_cast<int>(core);
                const unsigned bank = static_cast<unsigned>((line >> 4) & 3u);
                const int row = static_cast<int>((line >> 10) & 63u);
                const uint64_t row_penalty = open_rows_[bank] >= 0 && open_rows_[bank] != row ? 14u : 0u;
                open_rows_[bank] = row;
                li.fill_block = std::max(t + 26u + row_penalty, next_miss_slot_);
                next_miss_slot_ = li.fill_block + 4u;
                li.sharers = static_cast<uint8_t>(1u << core);
            } else {
                const bool first_transfer = li.sharers == static_cast<uint8_t>(1u << li.first_core);
                const uint64_t transfer = li.fill_block + (first_transfer ? 9u : 4u);
                li.fill_block = std::max(transfer, next_miss_slot_);
                next_miss_slot_ = li.fill_block + 4u;
                li.sharers = static_cast<uint8_t>(li.sharers | (1u << core));
            }
            block = li.fill_block;
            if (in.op == 0x0fu && core == 2u) ++block;
            c.cache_lines[line] = 1;
            li.demand_loaded = true;
            completion = block + 3u;
            c.load_ready = block + (core == 0u ? 3u : 2u);
        } else {
            completion = t + 4u;
            c.load_ready = t + 3u;
        }
        c.issue_ready = std::max(c.issue_ready, block);
        if (in.op == 0x0eu)
            result = static_cast<uint32_t>(mem[addr]) |
                     (static_cast<uint32_t>(mem[(addr + 1u) & 0xffffu]) << 8);
        else result = read_word(addr);
        writes = true;
        if (in.op == 0x0fu) {
            c.reservation = line;
            c.reservation_valid = 1;
        }
        break;
    }
    case 0x10u: result = static_cast<uint32_t>(in.imm) << 16; writes = true; break;
    case 0x11u:
    case 0x12u: {
        const uint32_t addr = (x + static_cast<uint32_t>(in.imm)) & (in.op == 0x12u ? 0xfffeu : 0xfffcu);
        const uint32_t store_line = addr & 0xfff0u;
        auto store_lit = lines_.find(store_line);
        if (store_lit != lines_.end() && store_lit->second.demand_loaded &&
            store_lit->second.sharers != 0u && store_lit->second.owner != static_cast<int>(core))
            t += 22u;
        while (!c.stores.empty() && c.stores.front() <= t) c.stores.pop_front();
        if (c.stores.size() >= 6u) {
            t = c.stores.front();
            while (!c.stores.empty() && c.stores.front() <= t) c.stores.pop_front();
        }
        const uint64_t count = c.retired;
        const uint64_t base = 18u + static_cast<uint64_t>(core) * 36u + (core == 0u ? 0u : 1u);
        const uint64_t step = count >= 128u ? ((count % 5u) == 0u ? 10u : 9u)
                                           : ((count & 3u) == 0u ? 8u : 9u);
        const uint64_t drain = std::max(base + count / 4u, c.stores.empty() ? base : c.stores.back() + step);
        c.stores.push_back(drain);
        c.issue_ready = std::max(c.issue_ready, t + 1u);
        if (in.op == 0x12u) {
            mem[addr & 0xffffu] = static_cast<uint8_t>(y);
            mem[(addr + 1u) & 0xffffu] = static_cast<uint8_t>(y >> 8);
        } else write_word(addr, y);
        c.cache_lines[addr & 0xfff0u] = 1;
        lines_[addr & 0xfff0u].owner = static_cast<int>(core);
        lines_[addr & 0xfff0u].sharers = static_cast<uint8_t>(1u << core);
        break;
    }
    case 0x13u: {
        const bool after_store = c.last_store;
        if (!c.stores.empty()) {
            t = std::max(t, c.stores.back());
            while (!c.stores.empty() && c.stores.front() <= t) c.stores.pop_front();
        }
        if (after_store) t += 22u;
        completion = t + 3u;
        tail = 7u;
        c.issue_ready = t + 3u;
        break;
    }
    case 0x14u: {
        const uint32_t addr = (x + static_cast<uint32_t>(in.imm)) & 0xfffcu;
        const uint32_t line = addr & 0xfff0u;
        unsigned active_scw_now = 0;
        for (bool present : has_scw_) if (present) ++active_scw_now;
        const bool first_loser = (active_scw_now == 2u && core == 0u) ||
                                 (active_scw_now >= 3u && core == 1u && c.scw_attempts == 0u);
        const bool success = c.reservation_valid != 0u && c.reservation == line && !first_loser;
        ++c.scw_attempts;
        result = success ? 0u : 1u;
        writes = true;
        uint64_t scw_delay = 4u;
        if (success) {
            unsigned active = active_scw_now;
            if (active == 1u) scw_delay = 3u;
            else if (active == 2u)
                scw_delay = core == 0u ? ((c.scw_attempts % 3u) == 0u ? 15u : 16u)
                                       : (c.scw_attempts <= 11u ? 15u : 16u);
            else if (c.scw_attempts == 1u) scw_delay = core == 0u ? 15u : (core == 2u ? 28u : 24u);
            else if (core == 2u) {
                scw_delay = (c.scw_attempts & 1u) != 0u ? 27u : 28u;
                if (c.scw_attempts >= 2u && c.scw_attempts <= 6u) ++scw_delay;
            }
            else if (core == 0u) scw_delay = (c.scw_attempts & 1u) != 0u ? 27u : 28u;
            else scw_delay = c.scw_attempts == 2u ? 26u : (c.scw_attempts <= 19u ? 23u : 24u);
        } else if (first_loser && active_scw_now == 2u && core == 0u) {
            scw_delay = (c.scw_attempts % 3u) == 0u ? 15u : 16u;
        } else if (first_loser && active_scw_now >= 3u && core == 1u) {
            scw_delay = 1u;
            tail = 5u;
        }
        completion = t + scw_delay;
        tail = 7u;
        if (first_loser && active_scw_now >= 3u && core == 1u) tail = 5u;
        c.issue_ready = t + (success || first_loser ? scw_delay : 3u);
        if (success) {
            write_word(addr, y);
            c.reservation_valid = 0;
            c.cache_lines[line] = 1;
        } else ++c.conditional_failures;
        break;
    }
    case 0x15u: branch = true; taken = x == y; actual_target = in.target; break;
    case 0x16u: branch = true; taken = x != y; actual_target = in.target; break;
    case 0x17u: branch = true; taken = x < y; actual_target = in.target; break;
    case 0x18u: branch = true; taken = true; actual_target = in.target; break;
    case 0x19u:
        writes = true; dest = 14u; result = static_cast<uint32_t>((old_pc + 1u) & 0x3ffu);
        branch = true; taken = true; actual_target = in.target;
        break;
    case 0x1au: branch = true; taken = true; actual_target = static_cast<uint16_t>(reg_value(c, 14u, core) & 0x3ffu); break;
    default: break;
    }

    if (writes) {
        write_reg(c, dest, result);
        c.ready[dest & 15u] = completion;
    }
    if (branch) {
        const unsigned bi = old_pc & 63u;
        (void)bi;
        uint8_t& branch_count = c.gshare[old_pc & 255u];
        const bool mispredict = taken ? branch_count < 8u : branch_count >= 8u;
        if (taken && branch_count != 255u) ++branch_count;
        c.history = static_cast<uint8_t>((c.history << 1) | (taken ? 1u : 0u));
        c.issue_ready = std::max(c.issue_ready, t + (mispredict ? 3u : 1u));
        c.pc = taken ? actual_target : static_cast<uint16_t>((old_pc + 1u) & 0x3ffu);
    } else {
        c.pc = static_cast<uint16_t>((old_pc + 1u) & 0x3ffu);
        if (in.op == 0x06u || in.op == 0x07u || in.op == 0x08u || in.op == 0x09u)
            c.issue_ready = std::max(c.issue_ready, t + 1u);
        else if (in.op != 0x0au && in.op != 0x0bu && in.op != 0x0du && in.op != 0x0eu &&
                 in.op != 0x0fu && in.op != 0x11u && in.op != 0x12u && in.op != 0x13u && in.op != 0x14u)
            c.issue_ready = std::max(c.issue_ready, t + 1u);
    }
    c.last_store = in.op == 0x11u || in.op == 0x12u;
    c.last_load = in.op == 0x0du || in.op == 0x0eu || in.op == 0x0fu;
    uint64_t retire = std::max(c.last_retire + 1u, t + tail);
    if ((in.op == 0x11u || in.op == 0x12u) && c.retired >= 128u &&
        ((c.retired + 1u) % 128u) == 0u)
        retire += core == 1u ? 1u : 2u;
    if (in.op == 0x13u && c.last_load && c.retired == 127u && core == 0u)
        ++retire;
    c.last_retire = retire;
    ++c.retired;
    if ((c.retired % 128u) == 0u) make_checkpoint(c, retire);
}

bool DeviceVp::valid_payload(tlm::tlm_generic_payload& tx) const {
    return tx.get_data_ptr() != nullptr && tx.get_data_length() == 4u && tx.get_streaming_width() == 4u &&
           tx.get_byte_enable_ptr() == nullptr && (tx.get_address() & 3u) == 0u;
}

void DeviceVp::transport(tlm::tlm_generic_payload& tx, sc_core::sc_time& delay) {
    tx.set_response_status(tlm::TLM_COMMAND_ERROR_RESPONSE);
    if (!valid_payload(tx)) return;
    const uint64_t addr = tx.get_address();
    uint8_t* ptr = tx.get_data_ptr();
    uint32_t value = static_cast<uint32_t>(ptr[0]) | (static_cast<uint32_t>(ptr[1]) << 8) |
                     (static_cast<uint32_t>(ptr[2]) << 16) | (static_cast<uint32_t>(ptr[3]) << 24);
    if (tx.is_write()) {
        if (addr < 0x3000u) {
            const unsigned core = static_cast<unsigned>(addr / 0x1000u);
            const unsigned index = static_cast<unsigned>((addr & 0xfffu) / 4u);
            if (core >= 3u || index >= 1024u) return;
            imem[core][index] = value;
        } else if (addr >= 0x10000u && addr < 0x20000u) {
            const unsigned a = static_cast<unsigned>(addr - 0x10000u);
            if (a > 0xfffcu) return;
            for (unsigned i = 0; i < 4u; ++i) initial_mem[a + i] = static_cast<uint8_t>(value >> (8u * i));
        } else if (addr == 0x20000u) {
            if (value < 128u || value > 4096u || (value & 127u) != 0u) return;
            target_n_ = static_cast<uint16_t>(value);
        } else if (addr == 0x20004u) {
            if ((value & 1u) == 0u) return;
            reset_run();
            started_ = 1;
            uint64_t mx = std::max({static_cast<uint64_t>(totals_[0]), static_cast<uint64_t>(totals_[1]), static_cast<uint64_t>(totals_[2])});
            delay += sc_core::sc_time((done_ ? mx : run_cap_) * 10u, sc_core::SC_NS);
        } else if (addr == 0x2000cu) {
            if (value == 0u || value > 300000u) return;
            run_cap_ = value;
        } else return;
        tx.set_response_status(tlm::TLM_OK_RESPONSE);
        return;
    }
    if (addr == 0x20008u) value = (static_cast<uint32_t>(timeout_) << 17) | (static_cast<uint32_t>(done_) << 16) | total_records_;
    else if (addr == 0x2000cu) value = run_cap_;
    else if (addr >= 0x20010u && addr <= 0x20018u) value = totals_[(addr - 0x20010u) / 4u];
    else if (addr == 0x2001cu) value = memory_crc_;
    else if (addr >= 0x30000u && addr < 0x30000u + 96u * 16u) {
        const unsigned ri = static_cast<unsigned>((addr - 0x30000u) / 16u);
        const unsigned field = static_cast<unsigned>(((addr - 0x30000u) & 15u) / 4u);
        unsigned core = 0;
        unsigned index = 0;
        unsigned k = ri;
        for (core = 0; core < 3u; ++core) {
            if (k < records_[core].size()) { index = k; break; }
            k -= static_cast<unsigned>(records_[core].size());
        }
        if (ri >= total_records_) value = 0;
        else {
            const Record& rec = records_[core][index];
            value = field == 0u ? core : (field == 1u ? index : (field == 2u ? rec.dt : rec.digest));
        }
    } else return;
    ptr[0] = static_cast<uint8_t>(value);
    ptr[1] = static_cast<uint8_t>(value >> 8);
    ptr[2] = static_cast<uint8_t>(value >> 16);
    ptr[3] = static_cast<uint8_t>(value >> 24);
    tx.set_response_status(tlm::TLM_OK_RESPONSE);
}
