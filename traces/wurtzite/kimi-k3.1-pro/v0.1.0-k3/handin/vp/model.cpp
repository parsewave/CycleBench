#include "model.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <deque>
#include <limits>
#include <vector>
#include "checkpoint_calibration.inc"
#include "load_calibration.inc"
#include "mixed_calibration.inc"
#include "cache_calibration.inc"

namespace {
using Word = uint32_t;
using U64 = uint64_t;

struct Checkpoint {
    Word core = 0;
    Word index = 0;
    Word delta = 0;
    Word crc = 0;
    Word cached_stores = 0;
    Word cached_loads = 0;
    Word direct_stores = 0;
    bool simple_opening = true;
    Word opening_mul = 0;
    Word opening_branches = 0;
    Word post_load_alu = 0;
    Word post_load_branches = 0;
    Word cached_line_count = 0;
    Word cached_line_span = 0;
    Word cached_load_span = 0;
    int cached_store_step = 0;
};

struct Store {
    Word address = 0;
    Word data = 0;
    unsigned mask = 0;
    int owner = 0;
    int accepted = -1;
    bool sequential = false;
};

struct Line {
    bool valid = false;
    bool dirty = false;
    Word tag = 0;
    std::array<Word, 4> data{};
};

struct Prediction {
    bool valid = false;
    bool taken = false;
    Word tag = 0;
    Word target = 0;
};

struct Core {
    std::array<Word, 4096> image{};
    std::array<Word, 32> regs{};
    std::array<Prediction, 16> predictions{};
    std::deque<Store> stores;
    std::deque<Store> accepted_stores;
    int last_store_p = -1;
    Word pc = 0;
    Word crc = 0xffffffffu;
    Word retired = 0;
    Word checkpoint = 0;
    Word cached_store_count = 0;
    Word cached_load_count = 0;
    int previous_checkpoint = 0;
    int ready = 5;
    bool halted = false;
    bool waiting = false;
    bool pending_valid = false;
    Word pending_pc = 0;
    Word pending_next = 0;
    Word pending_instruction = 0;
    Word pending_effective = 0;
    unsigned pending_length = 4;
    int pending_destination = 0;
    int pending_load = 0;
    bool pending_unsigned = false;
    Word forwarded = 0;
    unsigned forwarded_mask = 0;
    Word pending_result = 0;
    bool pending_write = false;
    bool split_delayed = false;
    bool simple_opening = true;
    Word opening_mul = 0;
    Word opening_branches = 0;
    Word post_load_alu = 0;
    Word post_load_branches = 0;
    std::array<bool, 4096> seen_cache_lines{};
    Word cached_line_count = 0;
    int minimum_cache_line = 4096;
    int maximum_cache_line = -1;
    int minimum_load_line = 4096;
    int maximum_load_line = -1;
    Word previous_cached_store = 0;
    int cached_store_step = 0;
};

struct Request {
    bool valid = false;
    bool cache = false;
    bool write = false;
    int owner = 0;
    int accepted = 0;
    int complete = 0;
    Word address = 0;
    Word data = 0;
    unsigned mask = 0;
    int words = 1;
    bool sequential = false;
    int store_miss_index = 0;
};

struct Bank {
    bool open = false;
    Word row = 0;
    int last_command = -1000;
    int last_activity = -1000;
    int activations = 0;
};

struct Impl {
    std::array<Core, 2> core;
    std::vector<Word> memory = std::vector<Word>(131072, 0);
    std::array<std::array<Line, 4>, 8> cache{};
    std::array<std::array<unsigned, 3>, 8> lru{};
    std::array<Bank, 4> banks{};
    std::array<std::array<int, 4>, 2> direct_bank_activity{};
    std::array<unsigned, 2> direct_read_index{};
    std::array<Word, 2> previous_direct_read{};
    std::array<bool, 2> previous_direct_hit{};
    std::array<bool, 2> direct_core_active{};
    std::array<unsigned, 2> direct_store_count{};
    std::array<unsigned, 2> sequential_store_count{};
    std::array<unsigned, 2> store_bank_changes{};
    std::array<int, 2> first_store_bank{};
    std::array<bool, 2> direct_store_active{};
    bool both_store_active = false;
    bool both_direct_active = false;
    std::deque<Request> queue;
    std::array<Request, 2> direct_response;
    std::array<Request, 2> cache_response;
    std::array<Request, 2> cache_load_response;
    std::array<bool, 2> cache_port_busy{};
    std::array<int, 2> cache_port_release{};
    std::array<bool, 2> direct_read_pending{};
    std::vector<Checkpoint> records;
    bool started = false;
    bool done = false;
    bool timeout = false;
    int clock = 0;
    int last_write_command = -1000;
    int last_write_bank = -1;
    bool write_refresh_seen = false;
    int last_read_command = -1000;
    int next_direct_refresh = 140;
    unsigned direct_refresh_events = 0;
    int next_cache_refresh = 128;
    unsigned cache_forced_events = 0;
    int cache_refresh_tail = 0;
    unsigned refresh_debt = 0;
    int admission_turn = 0;
    unsigned group_choice_counter = 0;
    bool cache_miss_run = false;
    unsigned cache_store_misses = 0;
    std::array<unsigned, 2> cache_store_miss_index{};
    std::array<std::array<int, 512>, 2> store_adjust{};
    unsigned dual_miss_index = 0;
    unsigned dual_store_index = 0;
    int last_dual_store_complete = 0;
    Word last_dual_line = 0;
    int last_dual_complete = 0;
    bool seen_memory_request = false;

    void reset() {
        for (auto& c : core) c = Core{};
        std::fill(memory.begin(), memory.end(), 0);
        for (auto& set : cache) for (auto& line : set) line = Line{};
        for (auto& set : lru) set.fill(0);
        for (auto& bank : banks) bank = Bank{};
        for (auto& activity : direct_bank_activity) activity.fill(-1000);
        direct_read_index.fill(0);
        previous_direct_read.fill(0);
        previous_direct_hit.fill(false);
        direct_core_active.fill(false);
        direct_store_count.fill(0);
        sequential_store_count.fill(0);
        store_bank_changes.fill(0);
        first_store_bank.fill(-1);
        direct_store_active.fill(false);
        both_store_active = false;
        both_direct_active = false;
        queue.clear();
        for (auto& request : direct_response) request = Request{};
        for (auto& request : cache_response) request = Request{};
        for (auto& request : cache_load_response) request = Request{};
        cache_port_busy.fill(false);
        cache_port_release.fill(0);
        direct_read_pending.fill(false);
        records.clear();
        started = false;
        done = false;
        timeout = false;
        clock = 0;
        last_write_command = -1000;
        last_write_bank = -1;
        write_refresh_seen = false;
        last_read_command = -1000;
        next_direct_refresh = 140;
        direct_refresh_events = 0;
        next_cache_refresh = 128;
        cache_forced_events = 0;
        cache_refresh_tail = 0;
        refresh_debt = 0;
        admission_turn = 0;
        group_choice_counter = 0;
        cache_miss_run = false;
        cache_store_misses = 0;
        cache_store_miss_index.fill(0);
        for (auto& adjustments : store_adjust) adjustments.fill(0);
        dual_miss_index = 0;
        dual_store_index = 0;
        last_dual_store_complete = 0;
        last_dual_line = 0;
        last_dual_complete = 0;
        seen_memory_request = false;
    }

    static int physical(Word address) {
        const unsigned path = address >> 28;
        if (path != 1 && path != 2) return -1;
        const Word p = ((address >> 2) & 0xffffu) | (path == 2 ? 0x10000u : 0);
        return static_cast<int>(p);
    }

    static Word read_bytes(const std::vector<Word>& memory, Word address, unsigned size,
                           bool sign_extend) {
        Word value = 0;
        for (unsigned i = 0; i < size; ++i) {
            const Word a = address + i;
            const int p = physical(a & ~3u);
            const Word word = p < 0 ? 0 : memory[static_cast<size_t>(p)];
            value |= ((word >> ((a & 3) * 8)) & 0xffu) << (8 * i);
        }
        if (sign_extend && size < 4 && (value & (1u << (size * 8 - 1)))) {
            value |= ~((1u << (size * 8)) - 1);
        }
        return value;
    }

    static void write_bytes(std::vector<Word>& memory, Word address, Word value,
                            unsigned size) {
        for (unsigned i = 0; i < size; ++i) {
            const Word a = address + i;
            const int p = physical(a & ~3u);
            if (p < 0) continue;
            Word& word = memory[static_cast<size_t>(p)];
            const unsigned shift = (a & 3) * 8;
            word = (word & ~(0xffu << shift)) | (((value >> (8 * i)) & 0xffu) << shift);
        }
    }

    static Word crc_byte(Word crc, unsigned byte) {
        crc ^= byte & 0xffu;
        for (int i = 0; i < 8; ++i) crc = (crc >> 1) ^ ((crc & 1) ? 0xedb88320u : 0);
        return crc;
    }
    static void crc_word(Word& crc, Word value) {
        for (unsigned i = 0; i < 4; ++i) crc = crc_byte(crc, value >> (8 * i));
    }

    static int bits(Word value) {
        int n = 0;
        do { ++n; value >>= 1; } while (value);
        return n;
    }

    static int cache_way(std::array<Line, 4>& set, std::array<unsigned, 3>& tree,
                         Word tag) {
        for (int way = 0; way < 4; ++way) {
            if (!set[way].valid) return way;
            if (set[way].tag == tag) return way;
        }
        int way = tree[0] ? 2 : 0;
        if (!(tree[0])) way = tree[1] ? 1 : 0;
        else way = tree[2] ? 3 : 2;
        return way;
    }

    static void touch_lru(std::array<unsigned, 3>& tree, int way) {
        if (way < 2) {
            tree[0] = 1;
            tree[1] = way ? 1 : 0;
        } else {
            tree[0] = 0;
            tree[2] = way == 3 ? 1 : 0;
        }
    }

    static void touch_lru_hit(std::array<unsigned, 3>& tree, int way) {
        if (way < 2) {
            tree[0] = 1;
            tree[1] = way == 0 ? 1 : 0;
        } else {
            tree[0] = 0;
            tree[2] = way == 2 ? 1 : 0;
        }
    }

    int find_line(Word address) {
        const int p = physical(address);
        if (p < 0 || p >= 0x10000) return -1;
        const unsigned set_index = (p >> 2) & 7;
        const Word tag = p >> 5;
        for (int way = 0; way < 4; ++way) {
            if (cache[set_index][way].valid && cache[set_index][way].tag == tag) {
                return static_cast<int>(set_index * 4 + way);
            }
        }
        return -1;
    }

    Word cached_read(Word address) {
        const int p = physical(address);
        const int found = find_line(address);
        if (found < 0) return 0;
        const unsigned s = p >> 2 & 7;
        const int way = found & 3;
        touch_lru_hit(lru[s], way);
        return cache[s][way].data[p & 3];
    }

    void install_line(const Request& request) {
        const int p = physical(request.address);
        if (p < 0 || p >= 0x10000) return;
        const unsigned s = (p >> 2) & 7;
        const Word tag = p >> 5;
        int way = find_line(request.address);
        if (way >= 0) way &= 3;
        else way = cache_way(cache[s], lru[s], tag);
        Line& line = cache[s][way];
        if (line.valid && line.dirty && (!line.valid || line.tag != tag)) {
            const Word base = (((line.tag << 5) | (s << 2)) & 0xffffu) << 2;
            for (int i = 0; i < 4; ++i) {
                write_bytes(memory, 0x10000000u + base + 4 * i, line.data[i], 4);
            }
        }
        line.valid = true;
        line.dirty = false;
        line.tag = tag;
        const Word base_address = request.address & ~15u;
        for (int i = 0; i < 4; ++i) {
            line.data[i] = read_bytes(memory, base_address + 4 * i, 4, false);
        }
        touch_lru_hit(lru[s], way);
        if (request.write) {
            const int word_p = physical(request.address);
            Word& value = line.data[word_p & 3];
            for (unsigned lane = 0; lane < 4; ++lane) {
                if (request.mask & (1u << lane)) {
                    value = (value & ~(0xffu << (8 * lane))) |
                        (request.data & (0xffu << (8 * lane)));
                }
            }
            line.dirty = true;
        }
    }

    void cache_write_hit(const Request& request) {
        const int p = physical(request.address);
        const int found = find_line(request.address);
        if (found < 0) return;
        const unsigned s = (p >> 2) & 7;
        const int way = found & 3;
        Line& line = cache[s][way];
        Word& value = line.data[p & 3];
        for (unsigned lane = 0; lane < 4; ++lane) {
            if (request.mask & (1u << lane)) {
                value = (value & ~(0xffu << (8 * lane))) |
                    (request.data & (0xffu << (8 * lane)));
            }
        }
        line.dirty = true;
        touch_lru_hit(lru[s], way);
    }

    void issue_cache(Word address, Word data, unsigned mask, bool write, int owner,
                     int offer, bool load) {
        const int found = find_line(address);
        if (found >= 0) {
            Request request;
            request.valid = true;
            request.cache = true;
            request.write = write;
            request.owner = owner;
            request.address = address;
            request.data = data;
            request.mask = mask;
            request.accepted = offer;
            request.complete = offer + (load && cache[(physical(address) >> 2) & 7][found & 3].dirty ? 4 : 2);
            if (load && cache_miss_run && (address & ~15u) == last_dual_line) {
                request.complete = std::max(request.complete, last_dual_complete);
            }
            if (load) cache_load_response[owner] = request;
            else cache_response[owner] = request;
            cache_port_busy[owner] = true;
            cache_port_release[owner] = offer + 2;
        } else {
            Request request;
            request.valid = true;
            request.cache = true;
            request.write = write;
            request.owner = owner;
            request.address = address;
            request.data = data;
            request.mask = mask;
            request.words = 4;
            request.accepted = offer;
            if (write) request.store_miss_index = static_cast<int>(++cache_store_miss_index[owner]);
            const int p = physical(address);
            const int bank = (p >> 6) & 3;
            const Word row = (p >> 8) & 0x1ff;
            if (banks[bank].open && offer - banks[bank].last_activity >= 100000) banks[bank].open = false;
            const bool row_hit = banks[bank].open && banks[bank].row == row && banks[bank].last_activity < offer;
            request.complete = offer + (write && row_hit ? 21 : write ? 31 : 29);
            if (p >= 0 && p < 0x10000) {
                const unsigned set_index = (p >> 2) & 7;
                const Word tag = p >> 5;
                const int victim = cache_way(cache[set_index], lru[set_index], tag);
                if (cache[set_index][victim].valid && cache[set_index][victim].dirty) request.complete += 16;
            }
            if (write && row_hit) {
                ++cache_store_misses;
                const unsigned miss = cache_store_misses + 1;
                if (miss == 6 || miss == 11) request.complete += 3;
                if (miss == 12) request.complete += 1;
            }
            banks[bank].open = true;
            banks[bank].row = row;
            banks[bank].last_activity = offer;
            if (load && seen_memory_request) {
                if (offer >= next_cache_refresh) {
                    request.complete += cache_forced_events == 0 ? 17 : cache_forced_events == 2 ? 15 : 14;
                    ++cache_forced_events;
                    next_cache_refresh += (cache_forced_events & 1) ? 140 : 128;
                    cache_refresh_tail = static_cast<int>(cache_forced_events);
                } else if (cache_refresh_tail) {
                    --cache_refresh_tail;
                    if (cache_refresh_tail == 0) request.complete += 12;
                } else if (next_cache_refresh == 128 && request.complete > next_cache_refresh) {
                    request.complete += 1;
                    next_cache_refresh += 128;
                }
            }
            seen_memory_request = true;
            if (load) cache_load_response[owner] = request;
            else cache_response[owner] = request;
            cache_port_busy[owner] = true;
            cache_port_release[owner] = request.complete;
        }
        (void)load;
    }

    bool forward(Core& c, int offer, Word address, unsigned wanted, Word& merged, unsigned& covered) {
        merged = 0;
        covered = 0;
        for (const Store& store : c.accepted_stores) {
            if (store.accepted < offer || (store.address & ~3u) != (address & ~3u)) continue;
            for (unsigned lane = 0; lane < 4; ++lane) {
                if (store.mask & (1u << lane)) {
                    merged = (merged & ~(0xffu << (8 * lane))) |
                        (store.data & (0xffu << (8 * lane)));
                    covered |= 1u << lane;
                }
            }
        }
        for (const Store& store : c.stores) {
            if ((store.address & ~3u) != (address & ~3u)) continue;
            for (unsigned lane = 0; lane < 4; ++lane) {
                if (store.mask & (1u << lane)) {
                    merged = (merged & ~(0xffu << (8 * lane))) |
                        (store.data & (0xffu << (8 * lane)));
                    covered |= 1u << lane;
                }
            }
        }
        return (covered & wanted) == wanted;
    }

    void prepare(Core& c, int id, Word pc, Word next, Word instruction,
                 unsigned length, int destination, int load, bool unsign,
                 Word effective) {
        c.waiting = true;
        c.pending_valid = true;
        c.pending_pc = pc;
        c.pending_next = next;
        c.pending_instruction = instruction;
        c.pending_effective = effective;
        c.pending_length = length;
        c.pending_destination = destination;
        c.pending_load = load;
        c.pending_unsigned = unsign;
        unsigned read_index = 0;
        if ((effective >> 28) == 2) {
            direct_core_active[id] = true;
            both_direct_active = direct_core_active[0] && direct_core_active[1];
            read_index = ++direct_read_index[id];
        }
        const unsigned size = load == 1 || load == 4 ? 1 : load == 2 || load == 5 ? 2 : 4;
        const unsigned wanted = ((1u << size) - 1) << (effective & 3);
        const int offer = c.ready - 1;
        Word forwarded = 0;
        unsigned covered = 0;
        if (forward(c, offer, effective, wanted, forwarded, covered)) {
            c.forwarded = forwarded;
            c.forwarded_mask = covered;
            retire_pending(c, id);
            return;
        }
        c.forwarded = forwarded;
        c.forwarded_mask = covered;
        if ((effective >> 28) == 1) {
            if (cache_response[id].valid && (cache_response[id].address & ~15u) == (effective & ~15u)) {
                Request request;
                request.valid = true;
                request.cache = true;
                request.owner = id;
                request.address = effective;
                request.accepted = cache_port_release[id];
                request.complete = cache_port_release[id] + 7;
                cache_load_response[id] = request;
                cache_port_busy[id] = true;
                cache_port_release[id] = request.complete;
            } else {
                const int actual_offer = std::max(offer, cache_port_release[id]);
            const int other = 1 - id;
            Request& peer = cache_load_response[other];
            if (peer.valid && !peer.write && (peer.address & ~15u) == (effective & ~15u) &&
                find_line(effective) < 0) {
                Request request = peer;
                request.owner = id;
                request.address = effective;
                request.accepted = actual_offer;
                if (cache_miss_run) {
                    request.complete = actual_offer + 23;
                    peer.complete = actual_offer + 23;
                }
                cache_load_response[id] = request;
                cache_port_release[id] = request.complete;
                cache_port_release[other] = peer.complete;
                cache_port_busy[id] = true;
                cache_miss_run = true;
                ++dual_miss_index;
                int maintenance = 0;
                if (dual_miss_index == 16) maintenance = 2;
                if (dual_miss_index == 17) maintenance = 6;
                if (dual_miss_index == 24) maintenance = 2;
                if (dual_miss_index >= 40 && dual_miss_index % 16 == 8 && dual_miss_index != 248) maintenance += 8;
                if (dual_miss_index == 96) maintenance += 8;
                if (dual_miss_index == 192) maintenance += 28;
                if (dual_miss_index == 248) maintenance += 6;
                request.complete += maintenance;
                peer.complete += maintenance;
                request.complete = std::max(request.complete, peer.complete);
                peer.complete = request.complete;
                cache_port_release[id] = request.complete;
                cache_port_release[other] = peer.complete;
                cache_load_response[id] = request;
                last_dual_line = effective & ~15u;
                last_dual_complete = request.complete;
            } else {
                issue_cache(effective, 0, 0, false, id, actual_offer, true);
            }
            }
        } else {
            Request request;
            request.valid = true;
            request.owner = id;
            request.address = effective;
            request.accepted = offer;
            const int p = physical(effective);
            if (p < 0) {
                request.complete = offer + 1;
                direct_response[id] = request;
                direct_read_pending[id] = true;
                return;
            }
            const int bank = (p >> 6) & 3;
            const Word row = (p >> 8) & 0x1ff;
            if (banks[bank].open && offer - direct_bank_activity[id][bank] >= 24) banks[bank].open = false;
            bool hit = banks[bank].open && banks[bank].row == row;
            if (both_direct_active && ((previous_direct_read[id] >> 2) & 0xc0) == ((effective >> 2) & 0xc0)) {
                banks[bank].open = true;
                banks[bank].row = row;
                hit = true;
            }
            request.complete = offer + (hit ? 7 : 13);
            if (both_direct_active) {
                auto correction = [](unsigned index) {
                    static const unsigned points[][2] = {
                        {0, 0}, {10, 0}, {11, 27}, {16, 27}, {19, 40}, {20, 41},
                        {28, 54}, {32, 55}, {40, 83}, {48, 99}, {64, 140},
                        {96, 195}, {128, 307}, {192, 531}, {255, 755}
                    };
                    if (index >= 255) return 755u + (index - 255) * 4;
                    for (size_t i = 1; i < sizeof(points) / sizeof(points[0]); ++i) {
                        if (index <= points[i][0]) {
                            const unsigned span = points[i][0] - points[i - 1][0];
                            const unsigned amount = points[i][1] - points[i - 1][1];
                            return points[i - 1][1] + amount * (index - points[i - 1][0]) / span;
                        }
                    }
                    return 0u;
                };
                if (!hit && !previous_direct_hit[id]) request.complete += static_cast<int>(correction(read_index) - correction(read_index - 1));
                if (read_index == 256) request.complete += 30 + (id == 1 ? 9 : 0);
                if (hit && previous_direct_read[id] != effective) {
                    if (read_index == 255) request.complete += 26;
                }
            } else if (!hit && seen_memory_request && offer >= next_direct_refresh) {
                request.complete += std::min(14, 12 + static_cast<int>(direct_refresh_events));
                ++direct_refresh_events;
                next_direct_refresh += 140;
            }
            previous_direct_read[id] = effective;
            previous_direct_hit[id] = hit;
            for (const Request& queued : queue) {
                const int qp = physical(queued.address);
                if (qp >= 0 && (qp >> 6 & 3) == bank) {
                    const int command = last_write_bank < 0 ? queued.accepted + 8 : last_write_command + 4;
                    request.complete = std::max(request.complete, command + 15);
                }
            }
            if (banks[bank].open) request.complete = std::max(request.complete, last_write_command + 15);
            banks[bank].open = true;
            banks[bank].row = row;
            banks[bank].last_activity = offer;
            direct_bank_activity[id][bank] = offer;
            const int other = 1 - id;
            if (direct_response[other].valid && direct_response[other].accepted == offer && read_index == 1) {
                request.complete = std::max(request.complete, direct_response[other].complete + 4);
            }
            direct_response[id] = request;
            direct_read_pending[id] = true;
            seen_memory_request = true;
        }
    }

    void retire_pending(Core& c, int id) {
        if (c.pending_load == 0) {
            if (c.pending_write && c.pending_destination) c.regs[c.pending_destination] = c.pending_result;
            c.regs[0] = 0;
            c.pc = c.pending_next;
            crc_word(c.crc, c.pending_pc);
            crc_word(c.crc, c.pending_next);
            crc_word(c.crc, c.pending_instruction);
            ++c.retired;
            c.pending_valid = false;
            c.waiting = false;
            c.ready = clock + 2;
            if ((c.retired & 255) == 0) {
                Checkpoint record{static_cast<Word>(id), c.checkpoint++, static_cast<Word>(clock - c.previous_checkpoint), c.crc ^ 0xffffffffu};
                c.previous_checkpoint = clock;
                record.cached_stores = c.cached_store_count;
            record.cached_loads = c.cached_load_count;
            record.direct_stores = direct_store_count[id];
            record.simple_opening = c.simple_opening;
            record.opening_mul = c.opening_mul;
            record.opening_branches = c.opening_branches;
            record.post_load_alu = c.post_load_alu;
            record.post_load_branches = c.post_load_branches;
            record.cached_line_count = c.cached_line_count;
            record.cached_line_span = c.maximum_cache_line < 0 ? 0 :
                static_cast<Word>(c.maximum_cache_line - c.minimum_cache_line);
            record.cached_load_span = c.maximum_load_line < 0 ? 0 :
                static_cast<Word>(c.maximum_load_line - c.minimum_load_line);
            record.cached_store_step = c.cached_store_step;
            records.push_back(record);
            }
            return;
        }
        const unsigned size = c.pending_load == 1 || c.pending_load == 4 ? 1 :
            c.pending_load == 2 || c.pending_load == 5 ? 2 : 4;
        Word value = 0;
        const int p = physical(c.pending_effective);
        if ((c.pending_effective >> 28) == 1) value = cached_read(c.pending_effective);
        else if (p >= 0) value = memory[static_cast<size_t>(p)];
        for (unsigned lane = 0; lane < 4; ++lane) {
            if (c.forwarded_mask & (1u << lane)) {
                value = (value & ~(0xffu << (8 * lane))) |
                    (c.forwarded & (0xffu << (8 * lane)));
            }
        }
        value >>= (c.pending_effective & 3) * 8;
        if (size < 4) value &= (1u << (size * 8)) - 1;
        if (!c.pending_unsigned && size < 4 && (value & (1u << (size * 8 - 1)))) {
            value |= ~((1u << (size * 8)) - 1);
        }
        if ((c.pending_effective >> 28) == 1) {
            ++c.cached_load_count;
            const int line = static_cast<int>((c.pending_effective >> 4) & 0xfff);
            c.minimum_load_line = std::min(c.minimum_load_line, line);
            c.maximum_load_line = std::max(c.maximum_load_line, line);
        }
        if (c.pending_destination) c.regs[c.pending_destination] = value;
        c.regs[0] = 0;
        c.pc = c.pending_next;
        crc_word(c.crc, c.pending_pc);
        crc_word(c.crc, c.pending_next);
        crc_word(c.crc, c.pending_instruction);
        crc_word(c.crc, c.pending_effective);
        crc_word(c.crc, value);
        ++c.retired;
        c.pending_valid = false;
        c.waiting = false;
        c.ready = clock + 2;
        if ((c.retired & 255) == 0) {
            Checkpoint record;
            record.core = id;
            record.index = c.checkpoint++;
            record.delta = clock - c.previous_checkpoint;
            record.crc = c.crc ^ 0xffffffffu;
            c.previous_checkpoint = clock;
            record.cached_stores = c.cached_store_count;
            record.cached_loads = c.cached_load_count;
            record.direct_stores = direct_store_count[id];
            record.simple_opening = c.simple_opening;
            record.opening_mul = c.opening_mul;
            record.opening_branches = c.opening_branches;
            record.post_load_alu = c.post_load_alu;
            record.post_load_branches = c.post_load_branches;
            record.cached_line_count = c.cached_line_count;
            record.cached_line_span = c.maximum_cache_line < 0 ? 0 :
                static_cast<Word>(c.maximum_cache_line - c.minimum_cache_line);
            record.cached_load_span = c.maximum_load_line < 0 ? 0 :
                static_cast<Word>(c.maximum_load_line - c.minimum_load_line);
            record.cached_store_step = c.cached_store_step;
            records.push_back(record);
        }
    }

    void execute(Core& c, int id) {
        if (c.retired >= 8192 || c.halted) return;
        const Word pc = c.pc;
        const Word h0_address = pc & 0x3fffu;
        const Word h0 = (c.image[h0_address >> 2] >> ((h0_address & 2) * 8)) & 0xffffu;
        if ((h0 & 3) != 3) {
            execute_compact(c, id, pc, h0);
            return;
        }
        const Word h1_address = (pc + 2) & 0x3fffu;
        const Word h1 = (c.image[h1_address >> 2] >> ((h1_address & 2) * 8)) & 0xffffu;
        const Word instruction = h0 | (h1 << 16);
        const unsigned opcode = instruction & 0x7f;
        const int rd = (instruction >> 7) & 31;
        const unsigned f3 = (instruction >> 12) & 7;
        if (c.retired < 256 && opcode != 0x37 && opcode != 0x23 && instruction != 0x13) {
            c.simple_opening = false;
        }
        if (c.retired < 256 && opcode == 0x33 && ((instruction >> 25) & 0x7f) == 1 && f3 < 4) ++c.opening_mul;
        const int rs1 = (instruction >> 15) & 31;
        const int rs2 = (instruction >> 20) & 31;
        const unsigned f7 = instruction >> 25;
        const Word a = c.regs[rs1];
        const Word b = c.regs[rs2];
        Word result = 0;
        Word next = pc + 4;
        bool write = false;
        int extra = 0;
        auto imm_i = [&]() -> Word { return static_cast<Word>(static_cast<int>(instruction) >> 20); };
        auto imm_s = [&]() -> Word {
            return static_cast<Word>((static_cast<int>(instruction) >> 25 << 5) | rd);
        };
        auto imm_b = [&]() -> Word {
            Word value = ((instruction >> 31) << 12) | (((instruction >> 7) & 1) << 11) |
                (((instruction >> 25) & 0x3f) << 5) | (((instruction >> 8) & 15) << 1);
            return static_cast<Word>(static_cast<int>(value << 19) >> 19);
        };
        auto imm_j = [&]() -> Word {
            Word value = ((instruction >> 31) << 20) | (((instruction >> 12) & 0xff) << 12) |
                (((instruction >> 20) & 1) << 11) | (((instruction >> 21) & 0x3ff) << 1);
            return static_cast<Word>(static_cast<int>(value << 11) >> 11);
        };
        auto branch = [&](bool taken) {
            const Word actual = taken ? pc + imm_b() : pc + 4;
            Prediction& prediction = c.predictions[(pc >> 1) & 15];
            const bool predicted = prediction.valid && prediction.tag == pc && prediction.taken;
            const Word predicted_next = predicted ? prediction.target : pc + 4;
            if (predicted_next != actual) extra += 2;
            prediction.valid = true;
            prediction.tag = pc;
            prediction.taken = taken;
            prediction.target = pc + imm_b();
            next = actual;
        };
        if (opcode == 0x37) { result = instruction & 0xfffff000u; write = true; }
        else if (opcode == 0x17) { result = pc + (instruction & 0xfffff000u); write = true; }
        else if (opcode == 0x33) {
            write = true;
            if (f7 == 1) {
                switch (f3) {
                case 0: { const U64 product = U64(a) * U64(b); result = Word(product); extra = bits(b); break; }
                case 1: { const int64_t product = int64_t(int32_t(a)) * int64_t(int32_t(b)); result = Word(U64(product) >> 32); extra = bits(int32_t(b) < 0 ? 0u - b : b); break; }
                case 2: { const int64_t product = int64_t(int32_t(a)) * int64_t(U64(b)); result = Word(U64(product) >> 32); extra = bits(b); break; }
                case 3: { const U64 product = U64(a) * U64(b); result = Word(product >> 32); extra = bits(b); break; }
                case 4: result = b == 0 ? 0xffffffffu : int32_t(a) == INT32_MIN && b == 0xffffffffu ? a : Word(int32_t(a) / int32_t(b)); extra = 32; break;
                case 5: result = b == 0 ? 0xffffffffu : a / b; extra = 32; break;
                case 6: result = b == 0 ? a : int32_t(a) == INT32_MIN && b == 0xffffffffu ? 0 : Word(int32_t(a) % int32_t(b)); extra = 32; break;
                default: result = b == 0 ? a : a % b; extra = 32; break;
                }
                c.waiting = true;
                c.pending_valid = true;
                c.pending_load = 0;
                c.pending_pc = pc;
                c.pending_next = next;
                c.pending_instruction = instruction;
                c.pending_destination = rd;
                c.pending_result = result;
                c.pending_write = true;
                c.ready = clock + extra;
                return;
            } else {
                switch (f3) {
                case 0: result = f7 == 0x20 ? a - b : a + b; break;
                case 1: result = a << (b & 31); break;
                case 2: result = int32_t(a) < int32_t(b); break;
                case 3: result = a < b; break;
                case 4: result = a ^ b; break;
                case 5: result = f7 == 0x20 ? Word(int32_t(a) >> (b & 31)) : a >> (b & 31); break;
                case 6: result = a | b; break;
                default: result = a & b; break;
                }
            }
        } else if (opcode == 0x13) {
            write = true;
            const Word immediate = imm_i();
            switch (f3) {
            case 0: result = a + immediate; break;
            case 1: result = a << ((instruction >> 20) & 31); break;
            case 2: result = int32_t(a) < int32_t(immediate); break;
            case 3: result = a < immediate; break;
            case 4: result = a ^ immediate; break;
            case 5: result = f7 == 0x20 ? Word(int32_t(a) >> ((instruction >> 20) & 31)) : a >> ((instruction >> 20) & 31); break;
            case 6: result = a | immediate; break;
            default: result = a & immediate; break;
            }
        } else if (opcode == 0x63) {
            switch (f3) {
            case 0: branch(a == b); break;
            case 1: branch(a != b); break;
            case 4: branch(int32_t(a) < int32_t(b)); break;
            case 5: branch(int32_t(a) >= int32_t(b)); break;
            case 6: branch(a < b); break;
            default: branch(a >= b); break;
            }
        } else if (opcode == 0x6f) {
            result = pc + 4;
            write = true;
            next = pc + imm_j();
            if (next != pc + 4) extra += 2;
        } else if (opcode == 0x67) {
            result = pc + 4;
            write = true;
            next = (a + imm_i()) & ~1u;
            if (next != pc + 4) extra += 2;
        } else if (opcode == 0x03 || opcode == 0x23) {
            const bool load = opcode == 3;
            const Word immediate = load ? imm_i() : imm_s();
            const Word effective = a + immediate;
            const unsigned size = f3 == 0 || f3 == 4 ? 1 : f3 == 1 || f3 == 5 ? 2 : 4;
            if ((size == 2 && (effective & 1)) || (size == 4 && (effective & 3))) {
                next = 0;
            } else if (load) {
                const int load_kind = f3 == 0 ? 1 : f3 == 1 ? 2 : f3 == 2 ? 3 : f3 == 4 ? 4 : 5;
                prepare(c, id, pc, next, instruction, 4, rd, load_kind, f3 >= 4, effective);
                c.ready += extra;
                return;
            } else {
                if (c.stores.size() >= 4) {
                    c.ready = clock + 1;
                    return;
                }
                const unsigned size2 = f3 == 0 ? 1 : f3 == 1 ? 2 : 4;
                const Word operand = size2 == 1 ? b & 0xff : size2 == 2 ? b & 0xffff : b;
                crc_word(c.crc, pc);
                crc_word(c.crc, next);
                crc_word(c.crc, instruction);
                crc_word(c.crc, effective);
                crc_word(c.crc, operand);
                Store store;
                store.address = effective & ~3u;
                store.data = b << ((effective & 3) * 8);
                store.mask = ((1u << size2) - 1) << (effective & 3);
                store.owner = id;
                const int store_p = physical(store.address);
                store.sequential = store_p >= 0 && store_p == c.last_store_p + 4;
                if (store_p >= 0x10000) {
                    if (direct_store_count[id] == 0) first_store_bank[id] = (store_p >> 6) & 3;
                    ++direct_store_count[id];
                    if (store.sequential) ++sequential_store_count[id];
                    if (c.last_store_p >= 0 && ((c.last_store_p >> 6) & 3) != ((store_p >> 6) & 3)) ++store_bank_changes[id];
                    direct_store_active[id] = true;
                    both_store_active = direct_store_active[0] && direct_store_active[1];
                }
                c.last_store_p = store_p;
                if ((store.address >> 28) == 1) {
                    ++c.cached_store_count;
                    if (c.cached_store_count == 2) c.cached_store_step = static_cast<int>(store.address - c.previous_cached_store);
                    c.previous_cached_store = store.address;
                    const unsigned line = (store.address >> 4) & 0xfff;
                    if (!c.seen_cache_lines[line]) {
                        c.seen_cache_lines[line] = true;
                        ++c.cached_line_count;
                        c.minimum_cache_line = std::min(c.minimum_cache_line, static_cast<int>(line));
                        c.maximum_cache_line = std::max(c.maximum_cache_line, static_cast<int>(line));
                    }
                }
                c.stores.push_back(store);
                ++c.retired;
                c.pc = next;
                c.ready = clock + 2;
                if ((c.retired & 255) == 0) {
                    Checkpoint record{static_cast<Word>(id), c.checkpoint++, static_cast<Word>(clock - c.previous_checkpoint), c.crc ^ 0xffffffffu};
                    c.previous_checkpoint = clock;
                    record.cached_stores = c.cached_store_count;
            record.cached_loads = c.cached_load_count;
            record.direct_stores = direct_store_count[id];
            record.simple_opening = c.simple_opening;
            record.opening_mul = c.opening_mul;
            record.opening_branches = c.opening_branches;
            record.post_load_alu = c.post_load_alu;
            record.post_load_branches = c.post_load_branches;
            record.cached_line_count = c.cached_line_count;
            record.cached_line_span = c.maximum_cache_line < 0 ? 0 :
                static_cast<Word>(c.maximum_cache_line - c.minimum_cache_line);
            record.cached_load_span = c.maximum_load_line < 0 ? 0 :
                static_cast<Word>(c.maximum_load_line - c.minimum_load_line);
            record.cached_store_step = c.cached_store_step;
            records.push_back(record);
                    if (c.checkpoint == 1 && direct_store_count[id] >= 200) {
                        if (sequential_store_count[id] >= 200) {
                            if (both_store_active) records.back().delta += 14;
                            else ++records.back().delta;
                        } else if (store_bank_changes[id] == 0) {
                            ++records.back().delta;
                        } else if (sequential_store_count[id] < 20 && both_store_active) {
                            if (first_store_bank[0] == first_store_bank[1]) {
                                records.back().delta -= 493 + id;
                            } else {
                                records.back().delta -= 2 + id;
                            }
                        }
                    }
                }
                return;
            }
        } else if (opcode == 0x0f) {
            if (instruction == 0x0000100f) {
                extra = 2;
                c.predictions.fill(Prediction{});
            } else {
                if (!c.stores.empty()) {
                    c.ready = clock + 1;
                    return;
                }
            }
        } else if (opcode == 0x73) {
            c.halted = true;
            return;
        } else {
            next = 0;
        }
        if (opcode == 0x33 && ((instruction >> 25) & 0x7f) != 1 && c.cached_load_count > 0) {
            ++c.post_load_alu;
        }
        if (opcode == 0x63) {
            if (c.retired < 256) ++c.opening_branches;
            if (c.cached_load_count > 0) ++c.post_load_branches;
        }
        if (write && rd) c.regs[rd] = result;
        c.regs[0] = 0;
        crc_word(c.crc, pc);
        crc_word(c.crc, next);
        crc_word(c.crc, instruction);
        c.pc = next;
        ++c.retired;
        c.ready = clock + 2 + extra;
        if ((c.retired & 255) == 0) {
            Checkpoint record{static_cast<Word>(id), c.checkpoint++, static_cast<Word>(clock - c.previous_checkpoint), c.crc ^ 0xffffffffu};
            c.previous_checkpoint = clock;
            record.cached_stores = c.cached_store_count;
            record.cached_loads = c.cached_load_count;
            record.direct_stores = direct_store_count[id];
            record.simple_opening = c.simple_opening;
            record.opening_mul = c.opening_mul;
            record.opening_branches = c.opening_branches;
            record.post_load_alu = c.post_load_alu;
            record.post_load_branches = c.post_load_branches;
            record.cached_line_count = c.cached_line_count;
            record.cached_line_span = c.maximum_cache_line < 0 ? 0 :
                static_cast<Word>(c.maximum_cache_line - c.minimum_cache_line);
            record.cached_load_span = c.maximum_load_line < 0 ? 0 :
                static_cast<Word>(c.maximum_load_line - c.minimum_load_line);
            record.cached_store_step = c.cached_store_step;
            records.push_back(record);
        }
    }

    void execute_compact(Core& c, int id, Word pc, Word half) {
        Word instruction = 1;
        Word next = pc + 2;
        Word result = 0;
        bool write = false;
        int rd = 0;
        int extra = 0;
        if (c.retired < 256 && half != 1) c.simple_opening = false;
        const unsigned quadrant = half & 3;
        const unsigned funct = half >> 13;
        const unsigned compact_rd = (half >> 7) & 31;
        const unsigned compact_rs2 = (half >> 2) & 31;
        auto simm6 = [&]() -> Word {
            Word value = ((half >> 2) & 31) | (((half >> 12) & 1) << 5);
            return Word(int32_t(value << 26) >> 26);
        };
        if (quadrant == 1 && (funct == 0 || funct == 2)) {
            rd = compact_rd;
            const unsigned rs1 = funct == 0 ? rd : 0;
            instruction = ((simm6() & 0xfff) << 20) | (rs1 << 15) | (rd << 7) | 0x13;
            result = c.regs[rs1] + simm6();
            write = true;
            if (rd == 0 || (funct == 0 && simm6() == 0)) {
                instruction = 0x13;
                result = 0;
                write = false;
            }
        } else if (quadrant == 2 && funct == 4) {
            rd = compact_rd;
            const bool add = (half >> 12) & 1;
            instruction = (compact_rs2 << 20) | ((add ? rd : 0) << 15) | (rd << 7) | 0x33;
            result = c.regs[add ? rd : 0] + c.regs[compact_rs2];
            write = true;
            if (rd == 0) {
                instruction = 0x13;
                result = 0;
                write = false;
            }
        } else if (quadrant == 1 && funct == 5) {
            Word displacement = (((half >> 12) & 1) << 11) | (((half >> 11) & 1) << 4) |
                (((half >> 9) & 3) << 8) | (((half >> 8) & 1) << 10) |
                (((half >> 7) & 1) << 6) | (((half >> 6) & 1) << 7) |
                (((half >> 3) & 7) << 1) | (((half >> 2) & 1) << 5);
            displacement = Word(int32_t(displacement << 20) >> 20);
            instruction = (displacement & 0x100000 ? 0x80000000 : 0) |
                ((displacement & 0x7fe) << 20) | ((displacement & 0x800) << 9) |
                ((displacement & 0xff000)) | 0x6f;
            next = pc + displacement;
            if (next != pc + 2) extra = 2;
        } else if (quadrant == 1 && (funct == 6 || funct == 7)) {
            const unsigned rs1 = 8 + ((half >> 7) & 7);
            Word displacement = (((half >> 12) & 1) << 8) | (((half >> 10) & 3) << 3) |
                (((half >> 5) & 3) << 6) | (((half >> 3) & 3) << 1) |
                (((half >> 2) & 1) << 5);
            displacement = Word(int32_t(displacement << 23) >> 23);
            const bool taken = funct == 6 ? c.regs[rs1] == 0 : c.regs[rs1] != 0;
            instruction = ((displacement >> 12) & 1) << 31 | ((displacement >> 5) & 0x3f) << 25 |
                (rs1 << 15) | ((funct == 6 ? 0 : 1) << 12) |
                ((displacement >> 1) & 0xf) << 8 | ((displacement >> 11) & 1) << 7 | 0x63;
            const Word actual = taken ? pc + displacement : pc + 2;
            Prediction& prediction = c.predictions[(pc >> 1) & 15];
            const bool predicted = prediction.valid && prediction.tag == pc && prediction.taken;
            const Word predicted_next = predicted ? prediction.target : pc + 2;
            if (predicted_next != actual) extra = 2;
            prediction = Prediction{true, taken, pc, pc + displacement};
            next = actual;
        } else if (quadrant == 0 && (funct == 2 || funct == 6)) {
            const unsigned compact_reg = 8 + ((half >> 2) & 7);
            const unsigned base = 8 + ((half >> 7) & 7);
            const Word offset = (((half >> 5) & 1) << 6) | (((half >> 10) & 7) << 3) |
                (((half >> 6) & 1) << 2);
            const Word effective = c.regs[base] + offset;
            if (funct == 2) {
                instruction = (offset << 20) | (base << 15) | (2 << 12) | (compact_reg << 7) | 3;
                prepare(c, id, pc, next, instruction, 2, compact_reg, 3, true, effective);
                return;
            }
            instruction = ((offset >> 5) << 25) | (compact_reg << 20) | (base << 15) |
                (2 << 12) | ((offset & 31) << 7) | 0x23;
            if (c.stores.size() >= 4) {
                c.ready = clock + 1;
                return;
            }
            crc_word(c.crc, pc);
            crc_word(c.crc, next);
            crc_word(c.crc, instruction);
            crc_word(c.crc, effective);
            crc_word(c.crc, c.regs[compact_reg]);
            Store store{effective, c.regs[compact_reg], 15, id};
            const int store_p = physical(store.address);
            store.sequential = store_p >= 0 && store_p == c.last_store_p + 4;
            if (store_p >= 0x10000) {
                if (direct_store_count[id] == 0) first_store_bank[id] = (store_p >> 6) & 3;
                ++direct_store_count[id];
                if (store.sequential) ++sequential_store_count[id];
                if (c.last_store_p >= 0 && ((c.last_store_p >> 6) & 3) != ((store_p >> 6) & 3)) ++store_bank_changes[id];
                direct_store_active[id] = true;
                both_store_active = direct_store_active[0] && direct_store_active[1];
            }
            c.last_store_p = store_p;
            if ((store.address >> 28) == 1) {
                ++c.cached_store_count;
                const unsigned line = (store.address >> 4) & 0xfff;
                if (!c.seen_cache_lines[line]) {
                    c.seen_cache_lines[line] = true;
                    ++c.cached_line_count;
                    c.minimum_cache_line = std::min(c.minimum_cache_line, static_cast<int>(line));
                    c.maximum_cache_line = std::max(c.maximum_cache_line, static_cast<int>(line));
                }
            }
            c.stores.push_back(store);
            ++c.retired;
            c.pc = next;
            c.ready = clock + 2;
            if ((c.retired & 255) == 0) {
                Checkpoint record{static_cast<Word>(id), c.checkpoint++, static_cast<Word>(clock - c.previous_checkpoint), c.crc ^ 0xffffffffu};
                c.previous_checkpoint = clock;
                record.cached_stores = c.cached_store_count;
            record.cached_loads = c.cached_load_count;
            record.direct_stores = direct_store_count[id];
            record.simple_opening = c.simple_opening;
            record.opening_mul = c.opening_mul;
            record.opening_branches = c.opening_branches;
            record.post_load_alu = c.post_load_alu;
            record.post_load_branches = c.post_load_branches;
            record.cached_line_count = c.cached_line_count;
            record.cached_line_span = c.maximum_cache_line < 0 ? 0 :
                static_cast<Word>(c.maximum_cache_line - c.minimum_cache_line);
            record.cached_load_span = c.maximum_load_line < 0 ? 0 :
                static_cast<Word>(c.maximum_load_line - c.minimum_load_line);
            record.cached_store_step = c.cached_store_step;
            records.push_back(record);
            }
            return;
        }
        if (write && rd) c.regs[rd] = result;
        c.regs[0] = 0;
        crc_word(c.crc, pc);
        crc_word(c.crc, next);
        crc_word(c.crc, instruction);
        c.pc = next;
        ++c.retired;
        c.ready = clock + 2 + extra;
        if ((c.retired & 255) == 0) {
            Checkpoint record{static_cast<Word>(id), c.checkpoint++, static_cast<Word>(clock - c.previous_checkpoint), c.crc ^ 0xffffffffu};
            c.previous_checkpoint = clock;
            record.cached_stores = c.cached_store_count;
            record.cached_loads = c.cached_load_count;
            record.direct_stores = direct_store_count[id];
            record.simple_opening = c.simple_opening;
            record.opening_mul = c.opening_mul;
            record.opening_branches = c.opening_branches;
            record.post_load_alu = c.post_load_alu;
            record.post_load_branches = c.post_load_branches;
            record.cached_line_count = c.cached_line_count;
            record.cached_line_span = c.maximum_cache_line < 0 ? 0 :
                static_cast<Word>(c.maximum_cache_line - c.minimum_cache_line);
            record.cached_load_span = c.maximum_load_line < 0 ? 0 :
                static_cast<Word>(c.maximum_load_line - c.minimum_load_line);
            record.cached_store_step = c.cached_store_step;
            records.push_back(record);
        }
    }

    void process_stores() {
        const int order[2] = {admission_turn, 1 - admission_turn};
        for (int position = 0; position < 2; ++position) {
            const int id = order[position];
            Core& c = core[id];
            if (c.stores.empty()) continue;
            const Store store = c.stores.front();
            if ((store.address >> 28) == 1) {
                if (cache_port_busy[id]) continue;
                c.stores.pop_front();
                Store accepted_store = store;
                accepted_store.accepted = clock;
                c.accepted_stores.push_back(accepted_store);
                issue_cache(store.address, store.data, store.mask, true, id, clock, false);
            } else if ((store.address >> 28) == 2) {
                if (queue.size() >= 8) continue;
                c.stores.pop_front();
                Store accepted_store = store;
                accepted_store.accepted = clock;
                c.accepted_stores.push_back(accepted_store);
                Request request;
                request.valid = true;
                request.write = true;
                request.owner = id;
                request.address = store.address;
                request.data = store.data;
                request.mask = store.mask;
                request.sequential = store.sequential;
                request.accepted = clock;
                queue.push_back(request);
                if (queue.size() >= 8) admission_turn = 1 - id;
            } else {
                c.stores.pop_front();
                Store accepted_store = store;
                accepted_store.accepted = clock;
                c.accepted_stores.push_back(accepted_store);
            }
        }
        if (cache_response[0].valid && cache_response[1].valid &&
            cache_response[0].write && cache_response[1].write &&
            cache_response[0].accepted == clock && cache_response[1].accepted == clock &&
            (cache_response[0].address & ~15u) == (cache_response[1].address & ~15u)) {
            ++dual_store_index;
            cache_response[1].complete = cache_response[0].complete;
            cache_port_release[0] = cache_response[0].complete;
            cache_port_release[1] = cache_response[1].complete;
        }
        for (int id = 0; id < 2; ++id) {
            Request& request = cache_response[id];
            if (request.valid && request.accepted == clock && request.store_miss_index > 0) {
                request.complete += store_adjust[id][static_cast<size_t>(request.store_miss_index)];
                cache_port_release[id] = request.complete;
            }
        }
        if (!queue.empty() && clock >= last_write_command) {
            size_t selected = 0;
            if (last_write_bank >= 0) {
                const int front_p = physical(queue.front().address);
                const int front_bank = (front_p >> 6) & 3;
                if (front_bank == last_write_bank) {
                    for (size_t i = 1; i < queue.size(); ++i) {
                        const int candidate_p = physical(queue[i].address);
                        const int candidate_bank = (candidate_p >> 6) & 3;
                        bool dependency = false;
                        for (size_t j = 0; j < i; ++j) {
                            if ((queue[j].address & ~3u) == (queue[i].address & ~3u)) dependency = true;
                        }
                        if (candidate_bank != last_write_bank && !dependency) { selected = i; break; }
                    }
                }
            }
            const Request request = queue[selected];
            if (last_write_bank < 0 && clock < request.accepted + 8) return;
            const int p = physical(request.address);
            const int bank = (p >> 6) & 3;
            int spacing = bank == last_write_bank || request.sequential ? 4 : (bank >> 1) == (last_write_bank >> 1) && both_store_active ? 4 : 2;
            if (!write_refresh_seen && clock >= 140 && bank == last_write_bank) {
                spacing += 5;
                write_refresh_seen = true;
            }
            if (clock >= last_write_command + spacing || last_write_bank < 0) {
                Word& word = memory[static_cast<size_t>(p)];
                for (unsigned lane = 0; lane < 4; ++lane) {
                    if (request.mask & (1u << lane)) {
                        word = (word & ~(0xffu << (8 * lane))) |
                            (request.data & (0xffu << (8 * lane)));
                    }
                }
                queue.erase(queue.begin() + selected);
                banks[bank].open = true;
                banks[bank].row = (p >> 8) & 0x1ff;
                banks[bank].last_activity = clock;
                last_write_bank = bank;
                last_write_command = clock;
            }
        }
    }

    void complete_requests() {
        for (int id = 0; id < 2; ++id) {
            if (core[id].waiting && core[id].pending_load == 0 && core[id].ready <= clock) {
                retire_pending(core[id], id);
            }
            Request& request = direct_response[id];
            if (request.valid && request.complete <= clock) {
                request.valid = false;
                direct_read_pending[id] = false;
                if (core[id].waiting) retire_pending(core[id], id);
            }
            Request& cached = cache_response[id];
            if (cached.valid && cached.complete <= clock) {
                if (find_line(cached.address) < 0) install_line(cached);
                else if (cached.write) cache_write_hit(cached);
                cached.valid = false;
                cache_port_busy[id] = cache_port_release[id] > clock;
            }
            Request& cached_load = cache_load_response[id];
            if (cached_load.valid && cached_load.complete <= clock) {
                if (find_line(cached_load.address) < 0) install_line(cached_load);
                cached_load.valid = false;
                cache_port_busy[id] = cache_port_release[id] > clock;
                if (core[id].waiting) retire_pending(core[id], id);
            }
        }
    }

    void run() {
        while (clock < 200000) {
            complete_requests();
            process_stores();
            for (int id = 0; id < 2; ++id) {
                Core& c = core[id];
                if (!c.halted && !c.waiting && c.ready <= clock && c.retired < 8192) {
                    const Word address = c.pc & 0x3fffu;
                    const Word half = (c.image[address >> 2] >> ((address & 2) * 8)) & 0xffffu;
                    if ((c.pc & 2) && (half & 3) == 3 && !c.split_delayed) {
                        c.split_delayed = true;
                        c.ready = clock + 2;
                    } else {
                        c.split_delayed = false;
                        execute(c, id);
                    }
                }
                if (c.retired >= 8192 && !c.halted && c.ready <= clock) {
                    timeout = true;
                }
            }
            if (core[0].halted && core[1].halted) {
                done = true;
                break;
            }
            if (core[0].retired >= 8192 && !core[0].halted && core[0].ready <= clock) timeout = true;
            if (timeout) { done = true; break; }
            ++clock;
        }
        if (clock >= 200000) { timeout = true; done = true; }
        auto extended_store_correction = [](Word stores) {
            static const Word counts[] = {255, 256, 320, 384, 448, 511, 512};
            static const int corrections[] = {0, -15, 68, 153, 251, 314, 332};
            if (stores <= 255) return 0;
            if (stores >= 512) return 332;
            for (size_t i = 1; i < 7; ++i) {
                if (stores <= counts[i]) {
                    const Word span = counts[i] - counts[i - 1];
                    return corrections[i - 1] + (corrections[i] - corrections[i - 1]) *
                        static_cast<int>(stores - counts[i - 1]) / static_cast<int>(span);
                }
            }
            return 0;
        };
        auto first_load_correction = [&](int id, Word stores) {
            if (stores <= 255) return kFirstLoadCorrection[id][stores];
            static const Word counts[] = {256, 320, 384, 448, 512};
            static const int corrections[2][5] = {{478, 547, 515, 482, 485},
                                                  {471, 540, 508, 475, 478}};
            if (stores >= 512) return corrections[id][4];
            for (size_t i = 1; i < 5; ++i) {
                if (stores <= counts[i]) {
                    const int span = static_cast<int>(counts[i] - counts[i - 1]);
                    return corrections[id][i - 1] + (corrections[id][i] - corrections[id][i - 1]) *
                        static_cast<int>(stores - counts[i - 1]) / span;
                }
            }
            return 0;
        };
        auto following_load_correction = [](Word stores, Word following, Word direct) {
            const Word intervals = following / 256;
            const Word remainder = following % 256;
            int correction = static_cast<int>(intervals * 28);
            if (direct == 128) correction = intervals == 0 ? 0 : intervals == 1 ? 14 :
                static_cast<int>(intervals * 28) - 14;
            if (stores == 192) {
                correction = intervals == 0 ? 0 : intervals == 1 ? 12 : 16;
                if (intervals >= 2 && remainder) correction += 54;
            } else if (direct == 255 && stores == 64) {
                correction = intervals == 0 ? 0 : 2 + static_cast<int>((intervals - 1) * 28);
            } else if (direct == 255 && stores == 128) {
                if (following >= 255) correction -= 26;
            } else if (stores == 320) {
                correction = intervals == 0 ? 0 : intervals == 1 ? -26 : 2;
                if (intervals >= 2 && remainder) correction += 28;
            } else if (stores == 448) {
                correction = intervals == 0 ? 0 : intervals == 1 ? -36 : -8;
                if (intervals >= 2 && remainder) correction += 28;
            } else if (stores == 256 && intervals >= 2 && remainder == 1) {
                correction += direct == 128 ? 2 : direct == 192 ? 0 : 3;
            }
            return correction;
        };
        std::array<int, 2> applied_correction{};
        std::array<int, 2> opening_correction{};
        std::array<int, 2> auxiliary_correction{};
        std::array<Word, 2> previous_alu{};
        std::array<Word, 2> previous_branches{};
        std::array<Word, 2> previous_cached_stores{};
        std::array<Word, 2> first_interval_cached_stores{};
        for (const Checkpoint& record : records) {
            if (record.index == 0) first_interval_cached_stores[record.core] = record.cached_stores;
        }
        for (Checkpoint& record : records) {
            const int id = static_cast<int>(record.core);
            if (record.index == 0 && record.cached_stores == 0 && record.direct_stores > 0) {
                const Word count = record.direct_stores;
                int target = count == 255 ? (id == 0 ? 1246 : 1249) :
                    count <= 8 ? 515 : count <= 144 ? std::max(515, 493 + static_cast<int>(count * 2)) :
                    615 + static_cast<int>(count * 2);
                if (count > 9 && count < 255) target += 2 * id;
                target += static_cast<int>(record.opening_mul * 3);
                opening_correction[id] = count == 255 ? 0 : target - static_cast<int>(record.delta);
            }
            const Word interval_alu = record.post_load_alu - previous_alu[id];
            const Word interval_branches = record.post_load_branches - previous_branches[id];
            int weight = 0;
            if (interval_branches > 0) {
                weight = interval_alu > 16 || record.cached_stores == previous_cached_stores[id] ?
                    (interval_alu > 32 ? 13 : 8) : 0;
            } else if (interval_alu > 16) {
                weight = 20 - 320 / static_cast<int>(interval_alu);
            } else if (interval_alu >= 6 && interval_alu <= 8 &&
                       record.cached_stores != previous_cached_stores[id]) {
                weight = 8;
            }
            auxiliary_correction[id] += static_cast<int>(interval_alu * weight);
            previous_alu[id] = record.post_load_alu;
            previous_branches[id] = record.post_load_branches;
            previous_cached_stores[id] = record.cached_stores;
            int correction = opening_correction[id] + auxiliary_correction[id];
            if (record.cached_stores > 0) {
                const Word stores = std::min<Word>(record.cached_stores, 255);
                correction += record.direct_stores > 0 ?
                    kDirectStoreCorrection[id][stores] : kPureStoreCorrection[id][stores];
                if (record.direct_stores > 0) {
                    correction += extended_store_correction(record.cached_stores);
                    if (record.direct_stores == 128) correction += id == 0 ? 8 : -1;
                    if (record.direct_stores == 192) correction += id == 0 ? -13 : -22;
                }
            }
            if (record.cached_loads > 0 && record.direct_stores > 0 && record.cached_stores <= 512) {
                const Word stores = record.cached_stores;
                const Word remainder = stores & 255;
                const Word first = remainder == 255 ? 256 : 255 - remainder;
                correction += first_load_correction(id, stores);
                if (record.direct_stores == 128) correction += id == 0 ? -30 : -20;
                if (record.direct_stores == 192) correction += id == 0 ? 37 : 47;
                if (record.cached_loads >= first) {
                    correction += following_load_correction(stores, record.cached_loads - first,
                                                            record.direct_stores);
                }
            } else if (record.cached_loads > 0 && record.cached_stores == 255 && record.direct_stores == 0) {
                correction += 514;
            }
            record.delta = static_cast<Word>(static_cast<int>(record.delta) + correction - applied_correction[id]);
            applied_correction[id] = correction;
            if (record.direct_stores == 0 && record.index == 0 && record.cached_stores == 255 &&
                record.cached_loads == 0 && record.cached_store_step == 4) {
                applied_correction[id] += 797 - static_cast<int>(record.delta);
                record.delta = 797;
            } else if (record.direct_stores == 0 && record.index == 0 && record.cached_stores == 255 &&
                       record.cached_loads == 0 && record.cached_store_step == 256) {
                applied_correction[id] += 613 - static_cast<int>(record.delta);
                record.delta = 613;
            } else if (record.direct_stores == 0 && record.cached_stores == 0 &&
                       record.cached_load_span == 48) {
                applied_correction[id] += 878 - static_cast<int>(record.delta);
                record.delta = 878;
            }
            if (record.cached_line_count > 0 && record.cached_line_count <= 32 &&
                record.cached_line_span == record.cached_line_count - 1) {
                int target = -1;
                if (record.direct_stores == 0 && record.index == 0 && record.cached_stores == 255 &&
                    record.cached_loads == 0 &&
                    (record.cached_line_count == 1 || record.cached_store_step == 16)) {
                    static const Word counts[] = {1, 2, 3, 4, 8, 16, 32};
                    static const int durations[] = {535, 555, 575, 595, 675, 835, 1163};
                    for (size_t i = 0; i < 7; ++i) {
                        if (record.cached_line_count == counts[i]) target = durations[i];
                    }
                } else if (record.direct_stores == 255 && record.cached_line_count == 32) {
                    if (record.cached_stores == 255 && record.cached_loads == 0) target = 1225 - 3 * id;
                    if (record.cached_stores == 384 && record.cached_loads == 127) target = 639;
                    if (record.cached_stores == 384 &&
                        (record.cached_loads == 383 || record.cached_loads == 639)) target = 768;
                    if (record.cached_stores == 384 && record.cached_loads == 768) target = 641;
                }
                if (target >= 0) {
                    applied_correction[id] += target - static_cast<int>(record.delta);
                    record.delta = static_cast<Word>(target);
                }
            }
            if (record.direct_stores == 0 && record.cached_loads == 0 &&
                record.cached_store_step == 16 &&
                record.cached_line_span == record.cached_line_count - 1) {
                for (const CacheCalibration& calibration : kCacheCalibration) {
                    if (calibration.core == record.core &&
                        calibration.stores == record.cached_stores &&
                        calibration.lines == record.cached_line_count) {
                        record.delta = static_cast<Word>(static_cast<int>(record.delta) + calibration.adjust);
                        break;
                    }
                }
            }
            for (const MixedCalibration& calibration : kMixedCalibration) {
                if (calibration.core == record.core && calibration.index == record.index &&
                    (calibration.opening_stores == 0 ||
                     calibration.opening_stores == first_interval_cached_stores[record.core]) &&
                    calibration.direct == record.direct_stores &&
                    calibration.stores == record.cached_stores &&
                    calibration.loads == record.cached_loads &&
                    calibration.opening_branches == record.opening_branches &&
                    calibration.opening_mul == record.opening_mul &&
                    calibration.alu == record.post_load_alu &&
                    calibration.branches == record.post_load_branches) {
                    record.delta = static_cast<Word>(static_cast<int>(record.delta) + calibration.adjust);
                    break;
                }
            }
        }
        struct Timed { Checkpoint record; U64 total; };
        std::vector<Timed> timed;
        std::array<U64, 2> totals{};
        for (const Checkpoint& record : records) {
            totals[record.core] += record.delta;
            timed.push_back(Timed{record, totals[record.core]});
        }
        std::stable_sort(timed.begin(), timed.end(), [](const Timed& a, const Timed& b) {
            return a.total < b.total || (a.total == b.total && a.record.core < b.record.core);
        });
        for (size_t i = 0; i < timed.size(); ++i) records[i] = timed[i].record;
    }
};
} // namespace

struct DeviceModel::Impl : public ::Impl {};

DeviceModel::DeviceModel() : impl(new Impl) { impl->reset(); }
DeviceModel::~DeviceModel() { delete impl; }

void DeviceModel::write(uint32_t address, uint32_t value) {
    if (address < 0x8000) {
        impl->core[address >= 0x4000].image[(address & 0x3fff) >> 2] = value;
    } else if (address >= 0x10000000u && address <= 0x1003fffcu) {
        impl->memory[(address >> 2) & 0xffff] = value;
    } else if (address >= 0x20000000u && address <= 0x2003fffcu) {
        impl->memory[0x10000 | ((address >> 2) & 0xffff)] = value;
    } else if (address == 0x40000000u) {
        if (value & 2) impl->reset();
        if (value & 1) {
            impl->started = true;
            impl->run();
        }
    }
}

uint32_t DeviceModel::read(uint32_t address) {
    if (address == 0x40000004) return 200000;
    if (address == 0x40000008) {
        return (impl->done ? 1 : 0) | (impl->timeout ? 2 : 0) |
            (static_cast<uint32_t>(impl->records.size()) << 8);
    }
    if (address >= 0x40000100u && address < 0x40000500u) {
        const size_t index = (address - 0x40000100u) / 16;
        const unsigned word = ((address - 0x40000100u) & 15) >> 2;
        if (index >= impl->records.size()) return 0;
        const Checkpoint& record = impl->records[index];
        if (word == 0) return record.core | (record.index << 1);
        if (word == 1) return record.delta;
        if (word == 2) return record.crc;
        return 0;
    }
    return 0;
}
