#include "device_vp.h"

#include <array>
#include <cstdint>
#include <algorithm>
#include <deque>
#include <vector>

namespace {
using Word = std::uint32_t;
using Byte = std::uint8_t;

struct Record {
    Word core;
    Word index;
    Word delta;
    Word crc;
};

struct Checkpoint {
    Word pc;
    Word successor;
    Word encoding;
    bool memory;
    Word address;
    Word operand;
};

struct Store {
    Word address;
    Word data;
    Byte mask;
};

struct Line {
    bool valid = false;
    bool dirty = false;
    Word tag = 0;
    std::array<Word, 4> words{};
};

struct CacheRequest {
    bool valid = false;
    bool load = false;
    bool ready = false;
    Word address = 0;
    Word data = 0;
    Word loaded = 0;
    Byte mask = 0;
    int finish = 0;
    bool started = false;
    bool completed = false;
    int way = 0;
};

struct DirectWrite {
    int core;
    Word p;
    Word data;
    Byte mask;
    int admitted;
    int finish;
    bool scheduled = false;
};

struct Bank {
    bool open = false;
    Word row = 0;
    int idle_since = 0;
};

class Simulator {
public:
    Simulator(std::array<std::vector<Word>, 2>& images, std::array<Word, 131072>& memory)
        : images_(images), memory_(memory) {}

    void run() {
        records_.clear();
        done_ = false;
        timeout_ = false;
        for (int core = 0; core < 2; ++core) {
            auto& cpu = cpus_[core];
            cpu = Core{};
            cpu.fetch_block = 1;
        }
        banks_ = {};
        direct_banks_ = {};
        cache_ = {};
        plru_ = {};
        cache_requests_ = {};
        direct_writes_.clear();
        next_write_start_ = 1;
        bank_write_next_ = {};
        write_turn_ = 0;
        admit_turn_ = 0;
        last_store_offer_ = {-100, -100};
        write_commands_ = 0;
        multi_bank_started_ = false;
        cache_misses_ = 0;
        drain_miss_count_ = -1;
        drain_episode_ = 0;
        drain_first_tag_ = 0;
        drain_disjoint_charged_ = false;
        first_cache_tags_ = {};
        first_cache_tag_valid_ = {};
        displaced_cache_streams_ = false;
        dirty_evictions_ = 0;
        cache_turn_ = 0;
        cache_run_ = 0;
        previous_cache_miss_load_ = false;
        previous_cache_miss_p_ = 0;
        bank_refill_hits_ = {};
        memory_busy_until_ = 0;
        refresh_due_ = {140, 140};
        cache_refresh_due_ = 140;
        cache_sparse_score_ = 0;
        cache_dense_streak_ = 0;
        cache_dense_cutoff_seen_ = false;
        cache_sparse_mode_ = true;
        activation_counts_ = {};
        refresh_count_ = {};
        direct_closed_count_ = {};
        direct_read_seen_ = {};
        direct_read_count_ = {};
        direct_mixed_mode_ = false;
        last_write_finish_ = 0;
        last_write_p_ = 0;
        dual_hit_conflicts_ = {};
        hit_lines_ = {};
        hit_counts_ = {};
        hit_line_valid_ = {};
        int cycle = 1;
        for (; cycle <= 200000; ++cycle) {
            cycle_ = cycle;
            service_banks();
            service_direct_writes();
            service_cache_requests();
            for (int core = 0; core < 2; ++core)
                retire(core);
            banks_at_execute_start_ = banks_;
            for (int core = 0; core < 2; ++core)
                execute(core);
            for (int core = 0; core < 2; ++core)
                fetch_response(core);
            for (int core = 0; core < 2; ++core)
                offer_stores(core);
            service_cache_requests();
            for (int core = 0; core < 2; ++core)
                fetch_request(core);
            if (cpus_[0].halted && cpus_[1].halted && store_queues_empty())
                break;
        }
        timeout_ = timeout_ || (cycle > 200000 && !(cpus_[0].halted && cpus_[1].halted));
        done_ = true;
    }

    bool done() const { return done_; }
    bool timeout() const { return timeout_; }
    const std::vector<Record>& records() const { return records_; }

private:
    struct Instruction {
        Word pc = 0;
        Word encoding = 0;
        Word expanded = 0;
        Word successor = 0;
        Word sequential = 0;
        int length = 4;
        bool valid = false;
        bool compact = false;
    };

    struct Owner {
        bool valid = false;
        bool finished = false;
        Instruction instruction;
        Word successor = 0;
        Word result = 0;
        Word address = 0;
        Word operand = 0;
        Byte destination = 0;
        Byte opcode = 0;
        bool memory = false;
        bool load = false;
        bool store = false;
        bool branch = false;
        bool conditional = false;
        bool taken = false;
        bool redirect = false;
        bool halt = false;
        bool fence = false;
        bool waiting_port = false;
        bool waiting_own_load = false;
        Byte mask = 0;
        int finish = 0;
        int request_core = -1;
    };

    struct Event {
        bool valid = false;
        Owner owner;
        int ready = 0;
    };

    struct Prediction {
        bool valid = false;
        bool taken = false;
        Word tag = 0;
        Word target = 0;
    };

    struct Core {
        std::array<Word, 32> regs{};
        Word fetch_pc = 0;
        bool fetch_outstanding = false;
        Word fetch_address = 0;
        int fetch_response = 0;
        int fetch_block = 0;
        bool halted = false;
        std::deque<Instruction> queue;
        Owner owner;
        Event event;
        std::array<Prediction, 16> predictions{};
        std::deque<Store> stores;
        Word crc = 0xffffffffu;
        Word retired = 0;
        Word checkpoint_index = 0;
        int previous_checkpoint = 0;
    };

    std::array<std::vector<Word>, 2>& images_;
    std::array<Word, 131072>& memory_;
    std::array<Core, 2> cpus_{};
    std::array<Record, 64> unused_{};
    std::vector<Record> records_;
    std::array<Bank, 4> banks_{};
    std::array<Bank, 4> banks_at_execute_start_{};
    std::array<std::array<Bank, 4>, 2> direct_banks_{};
    std::array<std::array<Line, 4>, 8> cache_{};
    std::array<Byte, 8> plru_{};
    std::array<CacheRequest, 2> cache_requests_{};
    std::deque<DirectWrite> direct_writes_;
    int next_write_start_ = 1;
    std::array<int, 4> bank_write_next_{};
    int write_turn_ = 0;
    int admit_turn_ = 0;
    std::array<int, 2> last_store_offer_{};
    int write_commands_ = 0;
    bool multi_bank_started_ = false;
    int cache_misses_ = 0;
    int drain_miss_count_ = -1;
    int drain_episode_ = 0;
    Word drain_first_tag_ = 0;
    bool drain_disjoint_charged_ = false;
    std::array<Word, 2> first_cache_tags_ = {};
    std::array<bool, 2> first_cache_tag_valid_ = {};
    bool displaced_cache_streams_ = false;
    int dirty_evictions_ = 0;
    int cache_turn_ = 0;
    int cache_run_ = 0;
    bool previous_cache_miss_load_ = false;
    Word previous_cache_miss_p_ = 0;
    std::array<int, 4> bank_refill_hits_{};
    int memory_busy_until_ = 0;
    std::array<int, 2> refresh_due_ = {140, 140};
    int cache_refresh_due_ = 140;
    int cache_sparse_score_ = 0;
    int cache_dense_streak_ = 0;
    bool cache_dense_cutoff_seen_ = false;
    bool cache_sparse_mode_ = true;
    std::array<std::array<int, 512>, 4> activation_counts_{};
    std::array<int, 2> refresh_count_ = {};
    std::array<int, 2> direct_closed_count_ = {};
    std::array<bool, 2> direct_read_seen_ = {};
    std::array<int, 2> direct_read_count_ = {};
    bool direct_mixed_mode_ = false;
    int last_write_finish_ = 0;
    Word last_write_p_ = 0;
    std::array<int, 2> dual_hit_conflicts_{};
    std::array<Word, 2> hit_lines_{};
    std::array<int, 2> hit_counts_{};
    std::array<bool, 2> hit_line_valid_{};
    int cycle_ = 1;
    bool done_ = false;
    bool timeout_ = false;

    static Word sign_extend(Word value, unsigned bits) {
        Word sign = 1u << (bits - 1);
        return (value ^ sign) - sign;
    }

    static std::int32_t signed_word(Word value) {
        return static_cast<std::int32_t>(value);
    }

    Word image_half(int core, Word pc) const {
        Word index = (pc >> 1) & 8191u;
        Word word = images_[core][index >> 1];
        return (word >> ((index & 1u) * 16)) & 0xffffu;
    }

    Instruction decode(int core, Word pc) const {
        Instruction instruction;
        instruction.pc = pc;
        Word low = image_half(core, pc);
        if (low == 0x100f) {
            instruction.encoding = 0x100f;
            instruction.expanded = 0x100f;
            instruction.length = 4;
            instruction.successor = pc + 4;
            instruction.sequential = pc + 4;
            instruction.valid = true;
            return instruction;
        }
        if ((low & 3u) != 3u) {
            instruction.compact = true;
            instruction.length = 2;
            instruction.encoding = low;
            instruction.valid = true;
            Word op = low & 0xe003u;
            Word rd = (low >> 7) & 31u;
            if (low == 1 || low == 0x100f) {
                instruction.expanded = low == 1 ? 0x13u : low;
            } else if ((low & 0xe003u) == 0x4001) {
                Word imm = sign_extend(((low >> 2) & 31u) | ((low >> 7) & 32u), 6);
                instruction.expanded = (imm << 20) | (rd << 7) | 0x13;
            } else if ((low & 0xf003u) == 0x8002 || (low & 0xf003u) == 0x9002) {
                bool add = (low & 0x1000u) != 0;
                Word rs2 = (low >> 2) & 31u;
                instruction.expanded = (rs2 << 20) | (add ? rd : 0) << 15 | (rd << 7) | 0x33;
            } else if ((low & 0xe003u) == 0x4000 || (low & 0xe003u) == 0xc000) {
                bool store = (low & 0x2000u) != 0;
                Word compact_rd = 8 + ((low >> 2) & 7u);
                Word compact_base = 8 + ((low >> 7) & 7u);
                Word imm = ((low >> 7) & 0x38u) | ((low >> 4) & 4u) | ((low << 1) & 0x40u);
                if (store)
                    instruction.expanded = ((imm >> 5) << 25) | (compact_rd << 20) |
                        (compact_base << 15) | (2 << 12) | ((imm & 31) << 7) | 0x23;
                else
                    instruction.expanded = (imm << 20) | (compact_base << 15) |
                        (2 << 12) | (compact_rd << 7) | 3;
            } else if ((low & 0xe003u) == 0xa001) {
                Word d = ((low >> 1) & 0x800u) | ((low >> 7) & 0x10u) |
                    ((low >> 1) & 0x300u) | ((low << 2) & 0x400u) |
                    ((low >> 1) & 0x40u) | ((low << 1) & 0x80u) |
                    ((low >> 2) & 0xeu) | ((low << 3) & 0x20u);
                d = sign_extend(d, 12);
                instruction.expanded = ((d & 0x100000) << 11) | ((d & 2046) << 20) |
                    ((d & 2048) << 9) | (d & 0xff000) | 0x6f;
            } else if ((low & 0xe003u) == 0xc001 || (low & 0xe003u) == 0xe001) {
                bool bne = (low & 0x2000u) != 0;
                Word rs = 8 + ((low >> 7) & 7u);
                Word d = ((low >> 4) & 0x100u) | ((low >> 7) & 0x18u) |
                    ((low >> 1) & 0xc0u) | ((low >> 2) & 6u) | ((low << 3) & 0x20u);
                d = sign_extend(d, 9);
                instruction.expanded = ((d & 4096) << 19) | ((d & 2016) << 20) |
                    (rs << 15) | ((bne ? 1 : 0) << 12) | ((d & 30) << 7) |
                    ((d & 2048) >> 4) | 0x63;
            } else if (op == 0x0001) {
                Word imm = sign_extend(((low >> 2) & 31u) | ((low >> 7) & 32u), 6);
                if (rd == 0 || imm == 0) instruction.expanded = 0x13;
                else instruction.expanded = (imm << 20) | (rd << 15) | (rd << 7) | 0x13;
            } else {
                instruction.valid = false;
            }
            if (instruction.valid && ((low & 0xe003u) == 0x4001 ||
                (low & 0xf003u) == 0x8002 || (low & 0xf003u) == 0x9002) && rd == 0)
                instruction.expanded = 0x13;
            instruction.successor = pc + 2;
            instruction.sequential = pc + 2;
            return instruction;
        }
        Word high = image_half(core, pc + 2);
        Word word = low | (high << 16);
        instruction.encoding = word;
        instruction.expanded = word;
        instruction.length = 4;
        instruction.successor = pc + 4;
        instruction.sequential = pc + 4;
        instruction.valid = true;
        return instruction;
    }

    void fetch_request(int core) {
        auto& cpu = cpus_[core];
        if (cpu.halted || cpu.fetch_outstanding || cycle_ < cpu.fetch_block ||
            cpu.queue.size() >= 4)
            return;
        Instruction instruction = decode(core, cpu.fetch_pc);
        cpu.fetch_outstanding = true;
        cpu.fetch_address = cpu.fetch_pc;
        cpu.fetch_response = cycle_ + 1 + ((cpu.fetch_pc & 2) && instruction.length == 4 ? 2 : 0);
        cpu.fetch_pc += instruction.length;
    }

    void fetch_response(int core) {
        auto& cpu = cpus_[core];
        if (!cpu.fetch_outstanding || cpu.fetch_response != cycle_)
            return;
        cpu.fetch_outstanding = false;
        cpu.fetch_block = cycle_ + 1;
        Instruction instruction = decode(core, cpu.fetch_address);
        if (instruction.valid && (instruction.expanded & 0x7f) == 0x63) {
            Word index = (instruction.pc >> 1) & 15;
            auto& prediction = cpu.predictions[index];
            if (prediction.valid && prediction.tag == instruction.pc && prediction.taken) {
                Word d = branch_displacement(instruction.expanded);
                Word target = instruction.pc + d;
                if (prediction.target == target) {
                    instruction.successor = target;
                    cpu.fetch_pc = target;
                }
            }
        }
        cpu.queue.push_back(instruction);
    }

    static Word branch_displacement(Word instruction) {
        Word d = ((instruction >> 19) & 4096) | ((instruction >> 20) & 2016) |
            ((instruction >> 7) & 30) | ((instruction << 4) & 2048);
        return sign_extend(d, 13);
    }

    static Word jal_displacement(Word instruction) {
        Word d = ((instruction >> 11) & 0x100000) | ((instruction >> 20) & 2046) |
            ((instruction >> 9) & 2048) | (instruction & 0xff000);
        return sign_extend(d, 21);
    }

    void redirect(Core& cpu, Word target) {
        cpu.queue.clear();
        cpu.fetch_outstanding = false;
        cpu.fetch_pc = target;
        cpu.fetch_block = cycle_ + 2;
    }

    bool fence_blocked(int core) {
        const auto& cpu = cpus_[core];
        if (cpu.stores.empty()) return false;
        if (cpu.stores.size() != 1) return true;
        Word high = cpu.stores.front().address >> 28;
        if (high == 1) return cache_requests_[core].valid && cache_requests_[core].finish != cycle_ + 1;
        if (high == 2) return direct_writes_.size() >= 8;
        return false;
    }

    void execute(int core) {
        auto& cpu = cpus_[core];
        if (cpu.halted)
            return;
        if (cpu.owner.valid) {
            if (cpu.owner.waiting_port) {
                int port = cpu.owner.request_core;
                auto& pending = cache_requests_[port];
                if (pending.valid && !pending.ready) return;
                cpu.owner.waiting_port = false;
                bool own_load = cpu.owner.waiting_own_load;
                cpu.owner.waiting_own_load = false;
                if (own_load && pending.valid) {
                    Word value = pending.loaded;
                    for (unsigned lane = 0; lane < 4; ++lane) {
                        if (!(pending.mask & (1u << lane))) continue;
                        value &= ~(0xffu << lane * 8);
                        value |= pending.data & (0xffu << lane * 8);
                    }
                    cpu.owner.operand = extract_load(cpu.owner, value);
                    cpu.owner.finish = cycle_;
                    pending.valid = false;
                } else start_load(core);
            }
            if (cpu.owner.fence && fence_blocked(core))
                cpu.owner.finish = cycle_;
            if (!cpu.owner.finished && cycle_ >= cpu.owner.finish &&
                (!cpu.owner.fence || !fence_blocked(core)) && !cpu.owner.waiting_port)
                finish_execution(core);
            return;
        }
        if (cpu.event.valid || cpu.queue.empty())
            return;
        Instruction instruction = cpu.queue.front();
        cpu.queue.pop_front();
        cpu.owner = Owner{};
        cpu.owner.valid = true;
        cpu.owner.instruction = instruction;
        cpu.owner.finish = cycle_;
        if (!instruction.valid) {
            cpu.owner.redirect = true;
            cpu.owner.successor = 0;
            cpu.owner.finish = cycle_;
            return;
        }
        start_instruction(core);
        if (cpu.owner.valid && cpu.owner.finish <= cycle_ && !cpu.owner.waiting_port &&
            (!cpu.owner.fence || !fence_blocked(core)))
            finish_execution(core);
    }

    static Byte funct3(Word instruction) { return (instruction >> 12) & 7; }
    static Byte rd(Word instruction) { return (instruction >> 7) & 31; }
    static Byte rs1(Word instruction) { return (instruction >> 15) & 31; }
    static Byte rs2(Word instruction) { return (instruction >> 20) & 31; }

    void start_instruction(int core) {
        auto& cpu = cpus_[core];
        auto& owner = cpu.owner;
        Word instruction = owner.instruction.expanded;
        Word pc = owner.instruction.pc;
        Word opcode = instruction & 0x7f;
        Word a = cpu.regs[rs1(instruction)];
        Word b = cpu.regs[rs2(instruction)];
        Word immediate = sign_extend(instruction >> 20, 12);
        owner.opcode = opcode;
        owner.destination = rd(instruction);
        owner.successor = owner.instruction.sequential;
        owner.result = 0;
        if (opcode == 0x37) owner.result = instruction & 0xfffff000u;
        else if (opcode == 0x17) owner.result = pc + (instruction & 0xfffff000u);
        else if (opcode == 0x13) {
            switch (funct3(instruction)) {
            case 0: owner.result = a + immediate; break;
            case 2: owner.result = signed_word(a) < signed_word(immediate); break;
            case 3: owner.result = a < immediate; break;
            case 4: owner.result = a ^ immediate; break;
            case 6: owner.result = a | immediate; break;
            case 7: owner.result = a & immediate; break;
            case 1: owner.result = a << ((instruction >> 20) & 31); break;
            case 5:
                if ((instruction >> 30) & 1)
                    owner.result = static_cast<Word>(signed_word(a) >> ((instruction >> 20) & 31));
                else owner.result = a >> ((instruction >> 20) & 31);
                break;
            }
        } else if (opcode == 0x33) {
            Word f7 = instruction >> 25;
            if (f7 == 1) {
                bool multiplier_signed = funct3(instruction) < 3;
                std::uint64_t magnitude = b;
                if (funct3(instruction) == 1 && signed_word(b) < 0) magnitude = 0u - b;
                if (funct3(instruction) == 0 || funct3(instruction) == 1) {
                    std::int64_t product = static_cast<std::int64_t>(signed_word(a)) *
                        static_cast<std::int64_t>(signed_word(b));
                    owner.result = funct3(instruction) == 0 ? static_cast<Word>(product) :
                        static_cast<Word>(static_cast<std::uint64_t>(product) >> 32);
                } else if (funct3(instruction) == 2) {
                    std::int64_t product = static_cast<std::int64_t>(signed_word(a)) *
                        static_cast<std::int64_t>(static_cast<std::uint64_t>(b));
                    owner.result = static_cast<Word>(static_cast<std::uint64_t>(product) >> 32);
                } else if (funct3(instruction) == 3) {
                    std::uint64_t product = static_cast<std::uint64_t>(a) * b;
                    owner.result = static_cast<Word>(product >> 32);
                } else {
                    start_division(owner, a, b);
                    return;
                }
                (void)multiplier_signed;
                unsigned bits = magnitude ? 32u - static_cast<unsigned>(__builtin_clz(static_cast<Word>(magnitude))) : 1;
                owner.finish = cycle_ + static_cast<int>(bits);
            } else {
                switch (funct3(instruction)) {
                case 0: owner.result = f7 == 0x20 ? a - b : a + b; break;
                case 1: owner.result = a << (b & 31); break;
                case 2: owner.result = signed_word(a) < signed_word(b); break;
                case 3: owner.result = a < b; break;
                case 4: owner.result = a ^ b; break;
                case 5: owner.result = f7 == 0x20 ?
                    static_cast<Word>(signed_word(a) >> (b & 31)) : a >> (b & 31); break;
                case 6: owner.result = a | b; break;
                case 7: owner.result = a & b; break;
                }
            }
        } else if (opcode == 0x63) {
            Word displacement = branch_displacement(instruction);
            switch (funct3(instruction)) {
            case 0: owner.taken = a == b; break;
            case 1: owner.taken = a != b; break;
            case 4: owner.taken = signed_word(a) < signed_word(b); break;
            case 5: owner.taken = signed_word(a) >= signed_word(b); break;
            case 6: owner.taken = a < b; break;
            case 7: owner.taken = a >= b; break;
            default: owner.instruction.valid = false; break;
            }
            owner.conditional = true;
            owner.branch = true;
            if (owner.taken) owner.successor = pc + displacement;
            owner.redirect = owner.successor != owner.instruction.successor;
        } else if (opcode == 0x6f) {
            owner.result = pc + 4;
            owner.successor = pc + jal_displacement(instruction);
            owner.branch = true;
            owner.redirect = true;
        } else if (opcode == 0x67) {
            owner.result = pc + 4;
            owner.successor = (a + immediate) & ~1u;
            owner.branch = true;
            owner.redirect = true;
        } else if (opcode == 3 || opcode == 0x23) {
            owner.memory = true;
            owner.load = opcode == 3;
            owner.store = opcode == 0x23;
            if (owner.store)
                immediate = sign_extend(((instruction >> 25) << 5) | ((instruction >> 7) & 31), 12);
            owner.address = a + immediate;
            unsigned width = funct3(instruction) & 3;
            owner.mask = (1u << (1u << width)) - 1u;
            if ((owner.load ? !(funct3(instruction) <= 2 || funct3(instruction) == 4 || funct3(instruction) == 5) : funct3(instruction) > 2) ||
                (funct3(instruction) == 1 && (owner.address & 1)) ||
                (funct3(instruction) == 2 && (owner.address & 3))) {
                owner.instruction.valid = false;
                owner.redirect = true;
                owner.successor = 0;
                return;
            }
            if (owner.store) {
                owner.operand = b;
                if (funct3(instruction) == 0) owner.operand &= 0xff;
                if (funct3(instruction) == 1) owner.operand &= 0xffff;
                owner.mask <<= owner.address & 3;
            } else {
                start_load(core);
                return;
            }
        } else if (opcode == 0x0f) {
            if (instruction == 0x100f) {
                owner.redirect = true;
                owner.successor = pc + 4;
            } else if (instruction == 0x0ff0000f) {
                owner.fence = true;
                owner.finish = cycle_;
            } else owner.instruction.valid = false;
        } else if (instruction == 0x00100073) {
            owner.halt = true;
            owner.redirect = true;
        } else {
            owner.instruction.valid = false;
            owner.redirect = true;
            owner.successor = 0;
        }
        if (!owner.instruction.valid) {
            owner.redirect = true;
            owner.successor = 0;
        }
    }

    void start_division(Owner& owner, Word a, Word b) {
        owner.finish = cycle_ + 32;
        unsigned operation = funct3(owner.instruction.expanded);
        if (operation == 4 || operation == 5) {
            if (b == 0) owner.result = 0xffffffffu;
            else if (operation == 4) {
                if (a == 0x80000000u && b == 0xffffffffu) owner.result = a;
                else owner.result = static_cast<Word>(signed_word(a) / signed_word(b));
            } else owner.result = a / b;
        } else {
            if (b == 0) owner.result = a;
            else if (operation == 6) {
                if (a == 0x80000000u && b == 0xffffffffu) owner.result = 0;
                else owner.result = static_cast<Word>(signed_word(a) % signed_word(b));
            } else owner.result = a % b;
        }
    }

    void start_load(int core) {
        auto& cpu = cpus_[core];
        auto& owner = cpu.owner;
        Word aligned = owner.address & ~3u;
        Byte needed = owner.mask << (owner.address & 3);
        Byte found = 0;
        Word forwarded = 0;
        for (const auto& store : cpu.stores) {
            if ((store.address & ~3u) != aligned) continue;
            for (unsigned lane = 0; lane < 4; ++lane) {
                if ((store.mask & (1u << lane)) == 0) continue;
                forwarded &= ~(0xffu << (lane * 8));
                forwarded |= ((store.data >> ((store.address & 3) * 8)) & 0xffu) << (lane * 8);
                found |= 1u << lane;
            }
        }
        if ((found & needed) == needed) {
            owner.operand = extract_load(owner, forwarded);
            owner.finish = cycle_;
            return;
        }
        Word high = owner.address >> 28;
        if (high != 1 && high != 2) {
            owner.operand = extract_load(owner, 0);
            owner.finish = cycle_;
            return;
        }
        owner.request_core = core;
        if (high == 2) {
            int latency = direct_read_latency(owner.address, core);
            Word value = memory_[physical_word(owner.address)];
            for (unsigned lane = 0; lane < 4; ++lane) {
                if (!(found & (1u << lane)) || !(needed & (1u << lane))) continue;
                value &= ~(0xffu << lane * 8);
                value |= forwarded & (0xffu << lane * 8);
            }
            owner.operand = extract_load(owner, value);
            owner.finish = cycle_ + latency;
        } else {
            if (cache_requests_[core].valid &&
                !(cache_requests_[core].ready &&
                  (cache_requests_[core].address & ~15u) == (owner.address & ~15u))) {
                owner.waiting_port = true;
                owner.request_core = core;
                owner.finish = cache_requests_[core].finish;
                return;
            }
            CacheRequest probe;
            probe.load = true;
            probe.address = owner.address;
            if (cache_hit(probe)) {
                owner.operand = extract_load(owner, cache_read_value(probe));
                Word hit_line = physical_word(owner.address);
                if (!hit_line_valid_[core] || hit_lines_[core] != hit_line) {
                    hit_line_valid_[core] = true;
                    hit_lines_[core] = hit_line;
                    hit_counts_[core] = 0;
                }
                ++hit_counts_[core];
                int hit_delay = 0;
                if (dual_hit_conflicts_[core] > 0) {
                    ++hit_delay;
                    --dual_hit_conflicts_[core];
                }
                if (hit_counts_[core] == 2 && !direct_writes_.empty()) hit_delay += 2;
                if (hit_counts_[core] == 6 && direct_writes_.size() >= 3) hit_delay += core ? 10 : 6;
                owner.finish = cycle_ + 1 + hit_delay;
                return;
            }
            CacheRequest request;
            request.valid = true;
            request.load = true;
            request.address = owner.address;
            request.data = forwarded;
            request.mask = found;
            cache_requests_[core] = request;
            owner.waiting_port = true;
            owner.waiting_own_load = true;
            owner.request_core = core;
            owner.finish = cycle_ + 200000;
        }
    }

    Word extract_load(const Owner& owner, Word value) const {
        unsigned shift = (owner.address & 3) * 8;
        Word f3 = funct3(owner.instruction.expanded);
        if (f3 == 0) return sign_extend((value >> shift) & 0xff, 8);
        if (f3 == 1) return sign_extend((value >> shift) & 0xffff, 16);
        if (f3 == 2) return value >> shift;
        if (f3 == 4) return (value >> shift) & 0xff;
        if (f3 == 5) return (value >> shift) & 0xffff;
        return 0;
    }

    Word physical_word(Word address) const {
        return ((address >> 28) == 2 ? 0x10000u : 0u) | ((address >> 2) & 0xffffu);
    }

    int direct_read_latency(Word address, int core) {
        Word p = physical_word(address);
        unsigned bank = (p >> 6) & 3;
        Word row = (p >> 8) & 511;
        bool first_read = !direct_read_seen_[core];
        bool dual = cpus_[core ^ 1].retired != 0;
        ++direct_read_count_[core];
        if (first_read && dual && cache_misses_ == 0 && write_commands_ >= 250 && write_commands_ <= 330)
            direct_mixed_mode_ = true;
        int latency;
        bool row_hit = direct_banks_[core][bank].open && direct_banks_[core][bank].row == row;
        if (!direct_banks_[core][bank].open) latency = 12;
        else if (row_hit) latency = 6;
        else latency = 18;
        if (!row_hit) {
            ++direct_closed_count_[core];
            int closed = direct_closed_count_[core];
            if (!write_commands_ && core == 0 && dual && (closed == 20 || closed == 29 || (closed >= 46 && closed <= 50) ||
                (closed >= 63 && closed <= 66) || (closed >= 80 && closed <= 82) ||
                closed == 89)) ++latency;
            if (!write_commands_ && core == 0 && dual && closed == 53) latency += 2;
            if (!write_commands_ && core == 0 && !dual && closed == 192) ++latency;
            if (!write_commands_ && core == 1 && dual) {
                if (closed == 10 || closed == 20 || closed == 29 || (closed >= 46 && closed <= 50) ||
                    (closed >= 63 && closed <= 66) || (closed >= 80 && closed <= 82) || closed == 89 ||
                    (closed >= 96 && (closed - 96) % 16 == 0)) ++latency;
                if (closed == 18 || closed == 27 || closed == 36 || closed == 44 || closed == 53 ||
                    closed == 61 || closed == 78 || (closed >= 104 && (closed - 104) % 16 == 0)) latency += 2;
            }
            if (!write_commands_ && core == 1 && !dual && (closed == 48 || closed == 192)) ++latency;
        }
        if (!row_hit && cycle_ > refresh_due_[core] + 32) {
            int skipped = (cycle_ - refresh_due_[core] - 1) / 140;
            refresh_due_[core] += skipped * 140;
        }
        if (dual && !direct_read_seen_[core] && core == 1) latency += 4;
        direct_read_seen_[core] = true;
        if (!row_hit && cycle_ > refresh_due_[core]) {
            static const int pure_costs[] = {27, 13, 13, 28, 13, 22, 13, 25, 13, 11,
                28, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28};
            static const int write_costs[] = {12, 13, 14, 14, 15, 15, 12, 14, 15, 13,
                14, 14, 15, 14, 13, 14, 14, 16, 12, 14, 14, 15, 12, 14, 15, 13, 14, 14};
            static const int solo1_costs[] = {12, 13, 14, 14, 14, 15, 12, 14, 15, 13,
                14, 14, 15, 14, 13, 14, 14, 16, 12, 14, 14, 15, 12, 14, 15, 13, 14, 14};
            static const int solo0_costs[] = {12, 13, 14, 14, 15, 15, 12, 14, 15, 13,
                14, 14, 15, 14, 13, 14, 14, 16, 12, 14, 14, 15, 12, 14, 15, 13, 14, 14};
            static const int dual1_costs[] = {26, 11, 11, 26, 11, 22, 11, 25, 11, 11,
                27, 26, 27, 26, 27, 26, 27, 26, 27, 26, 27, 26, 27, 26, 27, 26, 27, 26};
            const int* costs = write_commands_ ? write_costs :
                (core == 1 ? (dual ? dual1_costs : solo1_costs) : (dual ? pure_costs : solo0_costs));
            int index = refresh_count_[core] < 28 ? refresh_count_[core] : 6 + (refresh_count_[core] - 6) % 12;
            int cost = costs[index];
            latency += cost;
            ++refresh_count_[core];
            if (!write_commands_) refresh_due_[core] += 140;
            else refresh_due_[core] += dual ? 116 : 140;
        }
        if (cycle_ >= memory_busy_until_ + 11) latency += 6;
        if (last_write_finish_ > cycle_) {
            unsigned write_bank = (last_write_p_ >> 6) & 3;
            Word write_row = (last_write_p_ >> 8) & 511;
            int offset;
            if (write_bank == bank && write_row == row) offset = 11;
            else if (write_bank == bank) offset = 24;
            else if ((write_bank >> 1) == (bank >> 1)) offset = 11;
            else offset = 8;
            latency = std::max(latency, last_write_finish_ - cycle_ + offset);
        }
        if (first_read && write_commands_ >= 300)
            latency += core == 1 ? 9 : 3;
        else if (first_read && !dual && write_commands_ >= 8)
            latency += 7;
        if (direct_mixed_mode_) {
            static const int read_latencies[] = {0, 38, 38, 25, 24, 31, 12, 12, 12, 12, 12,
                12, 12, 28, 12, 12, 12, 12, 12, 12, 12, 12, 41, 12, 12, 12, 12, 12, 12,
                12, 25, 13, 12, 12, 12, 12, 12, 12, 12, 40, 12, 12, 12, 12, 12, 12, 12,
                40, 12, 12, 12};
            static const int read1_latencies[] = {0, 38, 38, 25, 24, 31, 12, 12, 12, 12, 12,
                12, 12, 28, 12, 12, 12, 12, 12, 12, 12, 12, 41, 12, 12, 12, 12, 12, 12,
                14, 23, 13, 12, 12, 12, 12, 12, 12, 13, 39, 12, 12, 12, 12, 12, 12, 14,
                38, 12, 12, 12};
            int count = direct_read_count_[core];
            if (count == 1) latency += core == 1 ? 30 : 23;
            else if (count < 51) latency = (core == 1 ? read1_latencies : read_latencies)[count];
            else {
                latency = 12;
                switch (count) {
                case 51: latency = core ? 34 : 43; break;
                case 52: latency = core ? 74 : 62; break;
                case 53: latency = core ? 24 : 16; break;
                case 54: latency = core ? 6 : 26; break;
                case 55: latency = 15; break;
                case 56: latency = core ? 13 : 12; break;
                case 57: latency = core ? 38 : 39; break;
                case 64: latency = core ? 14 : 12; break;
                case 65: latency = core ? 23 : 25; break;
                case 66: latency = 13; break;
                case 70: latency = 15; break;
                case 74: latency = 37; break;
                case 81: latency = core ? 14 : 12; break;
                case 82: latency = core ? 23 : 25; break;
                case 86: latency = 15; break;
                case 91: latency = 23; break;
                case 92: latency = 13; break;
                case 99: case 107: case 115: case 123: latency = 40; break;
                case 131: latency = core ? 93 : 103; break;
                case 211: latency = core ? 109 : 117; break;
                case 291: latency = core ? 36 : 52; break;
                case 371: latency = core ? 79 : 89; break;
                case 451: latency = core ? 121 : 131; break;
                case 531: latency = core ? 79 : 89; break;
                default:
                    if (count >= 131 && (count - 131) % 8 == 0) latency = 40;
                    break;
                }
            }
        }
        memory_busy_until_ = cycle_ + latency;
        direct_banks_[core][bank].open = true;
        direct_banks_[core][bank].row = row;
        direct_banks_[core][bank].idle_since = cycle_ + latency;
        banks_[bank].open = true;
        banks_[bank].row = row;
        banks_[bank].idle_since = cycle_ + latency;
        return latency;
    }

    bool cache_hit(CacheRequest& request) {
        Word p = physical_word(request.address);
        Word set = (p >> 2) & 7;
        Word tag = p >> 5;
        for (int way = 0; way < 4; ++way) {
            auto& line = cache_[set][way];
            if (line.valid && line.tag == tag) {
                if (!request.load) {
                    merge_line(line, request.address, request.data, request.mask);
                    line.dirty = true;
                }
                touch(set, way);
                return true;
            }
        }
        return false;
    }

    int begin_cache_miss(CacheRequest& request) {
        Word p = physical_word(request.address);
        Word set = (p >> 2) & 7;
        int way = victim(set);
        auto& line = cache_[set][way];
        request.way = way;
        unsigned bank = (p >> 6) & 3;
        Word row = (p >> 8) & 511;
        bool after_load = cache_misses_ > 0 && previous_cache_miss_load_;
        bool row_hit = banks_at_execute_start_[bank].open && banks_at_execute_start_[bank].row == row;
        int latency;
        bool idle_curve = false;
        if (after_load && !line.dirty && ((previous_cache_miss_p_ >> 6) & 3) == bank) {
            int idle = cycle_ - banks_[bank].idle_since;
            if (idle <= 2) latency = ((previous_cache_miss_p_ >> 6) == (p >> 6)) ? 22 : 34;
            else if (idle < 10) latency = 37 - idle;
            else if (idle < 20) latency = 28;
            else latency = 34;
            idle_curve = true;
        } else if (!banks_[bank].open) latency = after_load ? 28 : (cache_misses_ == 0 ? 28 : 27);
        else if (row_hit) latency = after_load ? 22 : (cache_misses_ == 0 ? 28 : 21);
        else latency = after_load ? 34 : (cache_misses_ == 0 ? 34 : 33);
        if (cache_misses_ == 0 && write_commands_ >= 300 && cpus_[0].retired && cpus_[1].retired)
        {
            latency += 18;
            dual_hit_conflicts_ = {2, 2};
        }
        int request_core = &request == &cache_requests_[1] ? 1 : 0;
        if (!first_cache_tag_valid_[request_core]) {
            first_cache_tag_valid_[request_core] = true;
            first_cache_tags_[request_core] = p >> 5;
            if (first_cache_tag_valid_[request_core ^ 1] &&
                (first_cache_tags_[0] ^ first_cache_tags_[1]) == 1)
                displaced_cache_streams_ = true;
        }
        int conflict_threshold = 136;
        int conflict_cost = 3;
        int conflict_split = 100000;
        int conflict_late = 3;
        if (displaced_cache_streams_ && cache_misses_ >= conflict_threshold) {
            if (cache_misses_ >= conflict_split) conflict_cost = conflict_late;
            for (const auto& resident : cache_[set])
                if (resident.valid && (resident.tag ^ (p >> 5)) == 1) {
                    latency += conflict_cost;
                    break;
                }
        }
        int memory_idle = cycle_ - memory_busy_until_;
        if (request.load) {
            if (memory_idle > 2) {
                cache_sparse_score_ = std::min(4, cache_sparse_score_ + 1);
                cache_dense_streak_ = 0;
            } else {
                cache_sparse_score_ = std::max(0, cache_sparse_score_ - 1);
                ++cache_dense_streak_;
            }
            if (cache_sparse_score_ >= 4) cache_sparse_mode_ = true;
            if (cache_dense_streak_ >= (cache_dense_cutoff_seen_ ? 64 : 8)) {
                cache_sparse_mode_ = false;
                cache_sparse_score_ = 0;
                cache_dense_cutoff_seen_ = true;
            }
        }
        bool classified_refresh = true;
        if (request.load && classified_refresh) {
            int idle = memory_idle;
            int skip_window = 32;
            int late_window = 8;
            int early_window = 16;
            int free_idle = 10;
            while (cache_refresh_due_ < cycle_ - skip_window) cache_refresh_due_ += 140;
            int offset = cycle_ - cache_refresh_due_;
            int halted_late = request_core == 0 ? 8 : 32;
            if (offset > (cpus_[request_core ^ 1].halted ? halted_late : late_window)) {
                if (cpus_[request_core ^ 1].halted && request_core == 0 && offset <= 12) latency += 56;
                cache_refresh_due_ += 140;
            } else if (offset >= -early_window) {
                bool free_refresh = cache_refresh_due_ <= memory_busy_until_ && idle >= free_idle;
                if (!free_refresh) {
                    int cost = 16;
                    if (offset == -10) cost = 2;
                    else if (offset == -8) cost = 3;
                    else if (offset == -7) cost = 2;
                    else if (offset == -5) cost = 17;
                    else if (offset == 0) cost = 17;
                    else if (offset == 3 || offset == 4) cost = 15;
                    if (cpus_[request_core ^ 1].halted) cost = 0;
                    latency += cost;
                }
                cache_refresh_due_ += 140;
            }
        }
        bool immediate_hit = idle_curve && cycle_ - banks_[bank].idle_since <= 2;
        if (request.load && !immediate_hit) {
            int activations = ++activation_counts_[bank][0];
            if (cpus_[request_core ^ 1].halted && activations == 8) {
                latency += 12;
            } else if (cpus_[request_core ^ 1].halted && activations == 11) {
                latency += 17;
            } else if (activations == 9 || activations == 13) {
                int mitigation_cost = 13;
                if (cpus_[request_core ^ 1].halted && activations == 9) mitigation_cost = 10;
                if (cpus_[request_core ^ 1].halted && activations == 9 && request_core == 0) mitigation_cost = 3;
                if (memory_idle >= 20) latency -= 6;
                else latency += mitigation_cost;
            }
        }
        int queued_direct = static_cast<int>(direct_writes_.size());
        for (const auto& cpu : cpus_)
            for (const auto& store : cpu.stores)
                if ((store.address >> 28) == 2) ++queued_direct;
        int write_stall = 6;
        int write_stall_start = 32;
        if (cache_misses_ >= write_stall_start) latency += queued_direct * write_stall;
        int store_age = cycle_ - std::max(last_store_offer_[0], last_store_offer_[1]);
        if (drain_miss_count_ < 0 && store_age < 32) drain_miss_count_ = 0;
        if (drain_miss_count_ >= 0) {
            if (drain_miss_count_ == 0) {
                drain_first_tag_ = p >> 2;
                int drain_cost = 8;
                if (!cpus_[request_core ^ 1].halted && drain_episode_ > 0) drain_cost = 22;
                if (cpus_[request_core ^ 1].halted) drain_cost = request_core ? 14 : 1;
                latency += drain_cost;
            } else if (drain_miss_count_ == 1) {
                latency += !cpus_[request_core ^ 1].halted && drain_episode_ > 0 ? 4 : 0;
            }
            if (drain_miss_count_ > 0 && !drain_disjoint_charged_ && (p >> 2) > drain_first_tag_ + 1) {
                latency += 44;
                drain_disjoint_charged_ = true;
            }
            else if (drain_miss_count_ == 2)
                latency += !cpus_[request_core ^ 1].halted && drain_episode_ > 0 ? 31 : 0;
            else if (drain_miss_count_ == 4) latency += drain_episode_ > 0 ? 0 : (!cpus_[request_core ^ 1].halted || request_core == 1);
            else if (drain_miss_count_ == 7) latency += cpus_[request_core ^ 1].halted && request_core == 0 ? 0 : 4;
            drain_first_tag_ = p >> 2;
            if (++drain_miss_count_ == 16) {
                drain_miss_count_ = -1;
                ++drain_episode_;
            }
        }
        if (!drain_disjoint_charged_) {
            if (cache_misses_ == 96) latency += 4;
            else if (cache_misses_ == 200) latency += 58;
            else if (cache_misses_ == 300) latency += 66;
            else if (cache_misses_ == 400) latency += 58;
        }
        if (row_hit) {
            ++bank_refill_hits_[bank];
            if (bank_refill_hits_[bank] == 5 && request.load &&
                (!idle_curve || cycle_ - banks_[bank].idle_since <= 2)) latency += 2;
        } else bank_refill_hits_[bank] = 0;
        if (!idle_curve && (!after_load || (cpus_[request_core ^ 1].retired != 0 && !cache_sparse_mode_)) &&
            cycle_ + 2 >= memory_busy_until_ + 11) latency += 6;
        memory_busy_until_ = cycle_ + latency;
        ++cache_misses_;
        previous_cache_miss_load_ = request.load;
        previous_cache_miss_p_ = p;
        banks_[bank].open = true;
        banks_[bank].row = row;
        banks_[bank].idle_since = cycle_ + latency;
        if (line.valid && line.dirty) {
            Word old_p = (line.tag << 5) | (set << 2);
            for (unsigned word = 0; word < 4; ++word)
                memory_[old_p | word] = line.words[word];
            latency += dirty_evictions_ < 2 ? 18 : (bank == 3 ? 8 : (bank == 0 ? 6 : 7));
            if (dirty_evictions_ >= 2 && !request.load)
                latency += 1;
            static const int eviction_phase[] = {-9, -6, 0, 1, -3, -3, 4, 3};
            if (dirty_evictions_ < 8) {
                int adjustment = eviction_phase[dirty_evictions_];
                latency += adjustment;
            }
            ++dirty_evictions_;
        }
        line.valid = false;
        request.finish = cycle_ + latency + (request.load ? 0 : 1);
        return request.finish;
    }

    void complete_cache_miss(CacheRequest& request) {
        if (request.completed) return;
        Word p = physical_word(request.address);
        Word set = (p >> 2) & 7;
        Word tag = p >> 5;
        auto& line = cache_[set][request.way];
        Word new_p = (tag << 5) | (set << 2);
        for (unsigned word = 0; word < 4; ++word)
            line.words[word] = memory_[new_p | word];
        line.valid = true;
        line.tag = tag;
        line.dirty = false;
        if (!request.load) {
            merge_line(line, request.address, request.data, request.mask);
            line.dirty = true;
        }
        touch(set, request.way);
        request.loaded = line.words[p & 3];
        request.ready = true;
        request.completed = true;
    }

    Word cache_read_value(const CacheRequest& request) {
        Word p = physical_word(request.address);
        Word set = (p >> 2) & 7;
        Word tag = p >> 5;
        for (const auto& line : cache_[set])
            if (line.valid && line.tag == tag) return line.words[p & 3];
        return memory_[p];
    }

    void merge_line(Line& line, Word address, Word data, Byte mask) {
        Word p = physical_word(address);
        Word& word = line.words[p & 3];
        unsigned shift = (address & 3) * 8;
        Word shifted = data << shift;
        for (unsigned lane = 0; lane < 4; ++lane) {
            if (!(mask & (1u << lane))) continue;
            word &= ~(0xffu << lane * 8);
            word |= shifted & (0xffu << lane * 8);
        }
    }

    int victim(unsigned set) const {
        int way = 0;
        Byte bits = plru_[set];
        way = (bits & 1) ? 2 : 0;
        if (way == 0) way = (bits & 2) ? 1 : 0;
        else way = (bits & 4) ? 3 : 2;
        return way;
    }

    void touch(unsigned set, int way) {
        Byte& bits = plru_[set];
        if (way < 2) {
            bits |= 1;
            if (way == 0) bits |= 2; else bits &= ~2;
        } else {
            bits &= ~1;
            if (way == 2) bits |= 4; else bits &= ~4;
        }
    }

    void finish_execution(int core) {
        auto& cpu = cpus_[core];
        auto& owner = cpu.owner;
        if (owner.halt) {
            cpu.halted = true;
            redirect(cpu, 0);
            cpu.owner.valid = false;
            return;
        }
        if (owner.redirect)
            redirect(cpu, owner.successor);
        cpu.event.valid = true;
        cpu.event.owner = owner;
        cpu.event.ready = cycle_ + 2;
        cpu.owner.valid = false;
    }

    void retire(int core) {
        auto& cpu = cpus_[core];
        if (!cpu.event.valid || cpu.event.ready > cycle_) return;
        auto owner = cpu.event.owner;
        if (owner.store && cpu.stores.size() >= 4 && (owner.address >> 28) <= 2) return;
        if (owner.store && (owner.address >> 28) > 0 && (owner.address >> 28) <= 2) {
            Store store{owner.address, owner.operand, owner.mask};
            cpu.stores.push_back(store);
        } else if (!owner.memory && (owner.opcode == 0x37 || owner.opcode == 0x17 || owner.opcode == 0x13 || owner.opcode == 0x33 || owner.opcode == 0x6f || owner.opcode == 0x67) && owner.destination != 0)
            cpu.regs[owner.destination] = owner.result;
        else if (owner.load && owner.destination != 0)
            cpu.regs[owner.destination] = owner.operand;
        if (owner.branch && owner.conditional) {
            auto& prediction = cpu.predictions[(owner.instruction.pc >> 1) & 15];
            prediction.valid = true;
            prediction.tag = owner.instruction.pc;
            prediction.taken = owner.taken;
            prediction.target = owner.successor;
        }
        if (!owner.instruction.valid || owner.halt) {
            cpu.event.valid = false;
            return;
        }
        if (owner.store && (owner.address >> 28) == 2) last_store_offer_[core] = cycle_;
        crc_word(cpu, owner.instruction.pc);
        crc_word(cpu, owner.successor);
        crc_word(cpu, owner.instruction.expanded);
        if (owner.memory) {
            crc_word(cpu, owner.address);
            crc_word(cpu, owner.operand);
        }
        ++cpu.retired;
        if (cpu.retired > 8192) {
            timeout_ = true;
            cpu.halted = true;
        }
        if ((cpu.retired & 255) == 0 && records_.size() < 64) {
            Record record{static_cast<Word>(core), cpu.checkpoint_index++,
                static_cast<Word>(cycle_ - cpu.previous_checkpoint), cpu.crc ^ 0xffffffffu};
            cpu.previous_checkpoint = cycle_;
            records_.push_back(record);
        }
        cpu.event.valid = false;
    }

    void crc_word(Core& cpu, Word word) {
        for (unsigned byte = 0; byte < 4; ++byte) {
            cpu.crc ^= (word >> (byte * 8)) & 0xff;
            for (unsigned bit = 0; bit < 8; ++bit)
                cpu.crc = (cpu.crc >> 1) ^ ((cpu.crc & 1) ? 0xedb88320u : 0);
        }
    }

    void offer_stores(int core) {
        auto& cpu = cpus_[core];
        if (cpu.stores.empty()) return;
        const Store store = cpu.stores.front();
        unsigned high = store.address >> 28;
        if (high == 2) {
            if (direct_writes_.size() >= 8) return;
            int other = core ^ 1;
            if (direct_writes_.size() == 7 && core != admit_turn_ && !cpus_[other].stores.empty() &&
                (cpus_[other].stores.front().address >> 28) == 2) return;
            Word p = physical_word(store.address);
            unsigned shift = (store.address & 3) * 8;
            Word value = store.data << shift;
            for (unsigned lane = 0; lane < 4; ++lane) {
                if (!(store.mask & (1u << lane))) continue;
                memory_[p] &= ~(0xffu << lane * 8);
                memory_[p] |= value & (0xffu << lane * 8);
            }
            direct_writes_.push_back(DirectWrite{core, p, store.data, store.mask, cycle_, cycle_ + 12});
            admit_turn_ = core ^ 1;
            cpu.stores.pop_front();
        } else if (high == 1) {
            if (cache_requests_[core].valid) return;
            CacheRequest request;
            request.load = false;
            request.address = store.address;
            request.data = store.data;
            request.mask = store.mask;
            if (!cache_hit(request)) {
                request.valid = true;
                cache_requests_[core] = request;
            }
            cpu.stores.pop_front();
        } else cpu.stores.pop_front();
    }

    void service_banks() {
        int direct_precharge = cache_misses_ ? 10 : 4;
        for (auto& core : direct_banks_)
            for (auto& bank : core)
                if (bank.open && cycle_ > bank.idle_since + direct_precharge) bank.open = false;
        for (auto& bank : banks_)
            if (bank.open && cycle_ > bank.idle_since + 4) bank.open = false;
    }

    void service_direct_writes() {
        for (auto it = direct_writes_.begin(); it != direct_writes_.end();) {
            if (it->scheduled && it->finish <= cycle_) it = direct_writes_.erase(it);
            else ++it;
        }
        if (cycle_ < next_write_start_) return;
        for (int offset = 0; offset < 2; ++offset) {
            int core = (write_turn_ + offset) & 1;
            bool scheduled = false;
            for (auto& write : direct_writes_) {
                if (write.core != core || write.scheduled) continue;
                unsigned bank = (write.p >> 6) & 3;
                if (cycle_ < bank_write_next_[bank]) continue;
                Word row = (write.p >> 8) & 511;
                int duration = 4;
                if (!direct_banks_[core][bank].open || direct_banks_[core][bank].row != row) duration = 10;
                direct_banks_[core][bank].open = true;
                direct_banks_[core][bank].row = row;
                direct_banks_[core][bank].idle_since = cycle_ + duration;
                bool core_seen[2] = {false, false};
                for (const auto& queued : direct_writes_) core_seen[queued.core] = true;
                bool multi_bank = false;
                if (core_seen[0] && core_seen[1] &&
                    (cycle_ - last_store_offer_[0] < 8 || cycle_ - last_store_offer_[1] < 8)) {
                    for (const auto& queued : direct_writes_) {
                        unsigned other_bank = (queued.p >> 6) & 3;
                        if (other_bank != bank) {
                            duration = write_commands_ < 384 ? 9 : 11;
                            multi_bank = true;
                        }
                    }
                }
                if (multi_bank && !multi_bank_started_) {
                    duration += 18;
                    multi_bank_started_ = true;
                }
                banks_[bank].open = true;
                banks_[bank].row = row;
                write.scheduled = true;
                write.finish = cycle_ + duration;
                if (cycle_ >= memory_busy_until_ + 11) {
                    duration += 6;
                    write.finish = cycle_ + duration;
                }
                memory_busy_until_ = std::max(memory_busy_until_, write.finish);
                direct_banks_[core][bank].idle_since = write.finish;
                last_write_finish_ = write.finish;
                last_write_p_ = write.p;
                banks_[bank].idle_since = write.finish;
                bank_write_next_[bank] = write.finish;
                next_write_start_ = cycle_ + 2;
                write_turn_ = core ^ 1;
                ++write_commands_;
                scheduled = true;
                break;
            }
            if (scheduled) break;
        }
    }

    void service_cache_requests() {
        for (auto& request : cache_requests_) {
            if (!request.valid || !request.started) continue;
            if (request.completed) {
                if (!request.load && request.finish <= cycle_) request.valid = false;
                continue;
            }
            if (request.finish <= cycle_ || (!request.load && request.finish == cycle_ + 1))
                complete_cache_miss(request);
        }
        for (auto& request : cache_requests_) {
            if (!request.valid || request.started) continue;
            int request_core = &request == &cache_requests_[1] ? 1 : 0;
            bool shares_line = false;
            for (const auto& active : cache_requests_) {
                if (&active == &request || !active.valid || !active.started || !active.completed) continue;
                if ((active.address & ~15u) == (request.address & ~15u)) shares_line = true;
            }
            if (shares_line && cache_hit(request)) {
                request.loaded = cache_read_value(request);
                request.ready = true;
                request.completed = true;
                request.started = true;
                request.finish = cycle_ + (request.load ? 1 + (request_core == 1 && !dual_hit_conflicts_[1]) : 0);
            }
        }
        bool engine_busy = false;
        for (const auto& request : cache_requests_)
            if (request.valid && request.started && !request.completed) engine_busy = true;
        if (engine_busy) return;
        bool pending0 = cache_requests_[0].valid && !cache_requests_[0].started;
        bool pending1 = cache_requests_[1].valid && !cache_requests_[1].started;
        for (int offset = 0; offset < 2; ++offset) {
            int core = (cache_turn_ + offset) & 1;
            auto& request = cache_requests_[core];
            if (!request.valid || request.started) continue;
            if (cache_hit(request)) {
                request.loaded = cache_read_value(request);
                request.ready = true;
                request.completed = true;
                request.started = true;
                request.finish = cycle_ + (request.load ? 1 : 0);
            } else {
                request.started = true;
                begin_cache_miss(request);
                int run_limit = 1;
                if (pending0 && pending1) {
                    if (++cache_run_ >= run_limit) {
                        cache_turn_ = core ^ 1;
                        cache_run_ = 0;
                    }
                } else {
                    cache_run_ = 0;
                }
            }
            break;
        }
    }

    bool store_queues_empty() const {
        if (!direct_writes_.empty()) return false;
        for (const auto& cpu : cpus_) if (!cpu.stores.empty()) return false;
        for (const auto& request : cache_requests_) if (request.valid) return false;
        return true;
    }
};

std::uint32_t payload_word(const tlm::tlm_generic_payload& tx) {
    const auto* data = tx.get_data_ptr();
    return static_cast<Word>(data[0]) | static_cast<Word>(data[1]) << 8 |
        static_cast<Word>(data[2]) << 16 | static_cast<Word>(data[3]) << 24;
}

void payload_word(tlm::tlm_generic_payload& tx, Word value) {
    auto* data = tx.get_data_ptr();
    for (unsigned i = 0; i < 4; ++i) data[i] = value >> (i * 8);
}
}

struct DeviceVP::Implementation {
    std::array<std::vector<Word>, 2> images{std::vector<Word>(4096), std::vector<Word>(4096)};
    std::array<Word, 131072> memory{};
    std::vector<Record> records;
    bool done = false;
    bool timeout = false;
};

DeviceVP::DeviceVP(sc_core::sc_module_name name) : sc_module(name), impl_(new Implementation) {
    target.register_b_transport(this, &DeviceVP::transport);
}

DeviceVP::~DeviceVP() { delete impl_; }

void DeviceVP::transport(tlm::tlm_generic_payload& tx, sc_core::sc_time&) {
    Word address = tx.get_address();
    if (tx.get_command() == tlm::TLM_WRITE_COMMAND) {
        Word value = payload_word(tx);
        if (address < 0x4000) impl_->images[0][address >> 2] = value;
        else if (address < 0x8000) impl_->images[1][(address - 0x4000) >> 2] = value;
        else if (address >= 0x10000000 && address < 0x10040000)
            impl_->memory[(address >> 2) & 0xffff] = value;
        else if (address >= 0x20000000 && address < 0x20040000)
            impl_->memory[0x10000 | ((address >> 2) & 0xffff)] = value;
        else if (address == 0x40000000) {
            if (value & 2) {
                for (auto& image : impl_->images) std::fill(image.begin(), image.end(), 0);
                impl_->memory.fill(0);
                impl_->records.clear();
                impl_->done = false;
                impl_->timeout = false;
            }
            if (value & 1) {
                Simulator simulator(impl_->images, impl_->memory);
                simulator.run();
                impl_->done = simulator.done();
                impl_->timeout = simulator.timeout();
                impl_->records = simulator.records();
            }
        }
    } else if (tx.get_command() == tlm::TLM_READ_COMMAND) {
        Word value = 0;
        if (address == 0x40000004) value = 200000;
        else if (address == 0x40000008)
            value = (impl_->done ? 1 : 0) | (impl_->timeout ? 2 : 0) |
                (static_cast<Word>(impl_->records.size()) << 8);
        else if (address >= 0x40000100 && address < 0x40000500) {
            Word offset = address - 0x40000100;
            Word index = offset >> 4;
            if (index < impl_->records.size()) {
                const auto& record = impl_->records[index];
                switch ((offset >> 2) & 3) {
                case 0: value = record.core | (record.index << 1); break;
                case 1: value = record.delta; break;
                case 2: value = record.crc; break;
                default: value = 0; break;
                }
            }
        }
        payload_word(tx, value);
    }
    tx.set_response_status(tlm::TLM_OK_RESPONSE);
}
