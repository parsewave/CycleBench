#include "device_vp.h"

#include <algorithm>
#include <cstdint>
#include <deque>
#include <map>
#include <set>
#include <tuple>

using Word = std::uint32_t;

DeviceVP::DeviceVP(sc_core::sc_module_name name) : sc_core::sc_module(name) {
    target_socket.register_b_transport(this, &DeviceVP::transport);
    config_reset();
    soft_reset();
}

void DeviceVP::config_reset() {
    surfaces_.fill(0);
    for (auto& mask : masks_) mask.fill(0);
    for (Word s = 0; s < 4; ++s) for (Word m = 0; m < 8; ++m)
        for (Word ty = 0; ty < 16; ++ty) for (Word tx = 0; tx < 16; ++tx) {
            Word vtile = (s << 11) | (m << 8) | (ty << 4) | tx;
            pages_[vtile] = (vtile ^ ty) & 0x1fff;
        }
}

void DeviceVP::soft_reset() {
    status_ = 0;
    ops_.fill(0);
    digests_.fill(0x811c9dc5);
    checkpoints_.clear();
}

void DeviceVP::write_config(Word index, Word value) {
    if (index < 4) surfaces_[index] = value & 3;
    else if (index >= 0x10 && index < 0x30) {
        Word offset = index - 0x10;
        masks_[offset >> 3][offset & 7] = value;
    } else if (index >= 0x2000 && index < 0x4000) pages_[index - 0x2000] = value & 0x1fff;
}

void DeviceVP::digest_byte(Word& hash, std::uint8_t byte) {
    hash = (hash ^ byte) * 0x01000193u;
}

void DeviceVP::digest_operation(Word& hash, const Operation& op) {
    digest_byte(hash, op.tag);
    for (unsigned i = 0; i < 4; ++i) digest_byte(hash, (op.value >> (8 * i)) & 255);
}

std::uint32_t DeviceVP::texel(unsigned surface, unsigned mip, int x, int y) const {
    int dim = 256 >> mip;
    auto bound = [dim, this, surface](int coordinate) {
        if ((surfaces_[surface] & 2) == 0) return coordinate & (dim - 1);
        return std::max(0, std::min(dim - 1, coordinate));
    };
    x = bound(x);
    y = bound(y);
    unsigned tx = static_cast<unsigned>(x) >> 4;
    unsigned ty = static_cast<unsigned>(y) >> 4;
    if ((masks_[surface][ty >> 1] >> (16 * (ty & 1) + tx)) & 1u) return 0;
    Word vtile = (surface << 11) | (mip << 8) | (ty << 4) | tx;
    Word physical = (surfaces_[surface] & 1) ? pages_[vtile] : vtile;
    Word address = (physical << 4) | (((y >> 2) & 3) << 2) | ((x >> 2) & 3);
    unsigned p = 4 * (y & 3) + (x & 3);
    Word word = (((address << 2) | (p >> 2)) * 0x04010201u) + 0x13572468u;
    return (word >> (8 * (p & 3))) & 255;
}

std::uint32_t DeviceVP::bilinear(unsigned surface, unsigned mip, unsigned, int x, int y,
                                 unsigned fu, unsigned fv) const {
    std::uint64_t result = 0;
    result += static_cast<std::uint64_t>((16 - fu) * (16 - fv)) * texel(surface, mip, x, y);
    result += static_cast<std::uint64_t>(fu * (16 - fv)) * texel(surface, mip, x + 1, y);
    result += static_cast<std::uint64_t>((16 - fu) * fv) * texel(surface, mip, x, y + 1);
    result += static_cast<std::uint64_t>(fu * fv) * texel(surface, mip, x + 1, y + 1);
    return static_cast<std::uint32_t>(result);
}

std::uint32_t DeviceVP::sample(const StreamState& state, Word insn, bool quad,
                               std::uint64_t& packed) const {
    unsigned uvreg = (insn >> 18) & 15;
    unsigned surface = (insn >> 16) & 3;
    unsigned bias = (insn >> 13) & 7;
    unsigned mode = (insn >> 11) & 3;
    Word uv = uvreg ? state.regs[uvreg] : 0;
    unsigned u = uv & 4095;
    unsigned v = (uv >> 16) & 4095;
    unsigned lod = (state.gradient >> 4) & 7;
    unsigned lf = state.gradient & 15;
    unsigned mip = std::min(7u, lod + bias);
    int dir_u = static_cast<int>((state.gradient >> 9) & 3);
    int dir_v = static_cast<int>((state.gradient >> 7) & 3);
    if (dir_u & 2) dir_u -= 4;
    if (dir_v & 2) dir_v -= 4;
    unsigned taps = mode == 3 ? ((state.gradient >> 11) & 15) : 1;
    if (mode == 2 && lf != 0 && mip != 7) taps = 2;
    taps = std::max(1u, taps);
    packed = 0;
    std::uint32_t first_sum = 0;
    unsigned lanes = quad ? 4 : 1;
    for (unsigned lane = 0; lane < lanes; ++lane) {
        auto pass = [&](unsigned h, int tap) {
            unsigned U = u >> h;
            unsigned V = v >> h;
            unsigned fu = U & 15;
            unsigned fv = V & 15;
            int x = static_cast<int>(U >> 4) + static_cast<int>(lane & 1) + dir_u * tap;
            int y = static_cast<int>(V >> 4) + static_cast<int>(lane >> 1) + dir_v * tap;
            if (mode == 0) return texel(surface, h, x, y) << 8;
            return bilinear(surface, h, u, x, y, fu, fv);
        };
        std::uint32_t pixel = 0;
        std::uint32_t sum = 0;
        if (mode == 2 && taps == 2) {
            std::uint32_t p0 = pass(mip, 0);
            std::uint32_t p1 = pass(mip + 1, 0);
            pixel = ((16 - lf) * p0 + lf * p1) >> 4;
            sum = pixel;
        } else if (mode == 3) {
            static constexpr unsigned reciprocal[9] = {0, 256, 128, 85, 64, 51, 42, 36, 32};
            for (unsigned tap = 0; tap < taps; ++tap) sum += pass(mip, static_cast<int>(tap));
            pixel = (sum * reciprocal[taps]) >> 8;
            pixel &= 0xffff;
        } else {
            pixel = pass(mip, 0);
            sum = pixel;
        }
        if (lane == 0) first_sum = sum;
        packed |= static_cast<std::uint64_t>(pixel & 0xffff) << (16 * lane);
    }
    if (quad) return 0;
    return (taps << 28) | (mip << 25) | (first_sum & 0x00ffffffu);
}

void DeviceVP::execute_stream(unsigned stream, StreamState& state) const {
    state = StreamState{};
    const auto& memory = imem_[stream];
    Word size = imem_size_[stream];
    for (unsigned steps = 0; steps < 131328; ++steps) {
        Word pc = state.pc;
        if (pc >= size) break;
        Word insn = memory[pc];
        unsigned opcode = insn >> 26;
        if (opcode == 23) break;
        Operation operation;
        operation.insn = insn;
        operation.pc = pc;
        operation.next_pc = (pc + 1) & 1023;
        unsigned rd = (insn >> 22) & 15;
        unsigned ra = (insn >> 18) & 15;
        unsigned rb = (insn >> 14) & 15;
        Word a = ra ? state.regs[ra] : 0;
        Word b = rb ? state.regs[rb] : 0;
        auto scalar_write = [&](Word value) {
            operation.tag = rd ? static_cast<std::uint8_t>(0x40 | rd) : 0;
            operation.value = rd ? value : 0;
            if (rd) state.regs[rd] = value;
        };
        auto quad_write = [&](std::uint64_t value) {
            unsigned qd = rd & 7;
            state.quads[qd] = value;
            operation.tag = static_cast<std::uint8_t>(0xc0 | qd);
            operation.value = static_cast<Word>(value) ^ static_cast<Word>(value >> 32);
        };
        if (opcode <= 4) {
            Word value = opcode == 0 ? a + b : opcode == 1 ? a - b : opcode == 2 ? a & b
                         : opcode == 3 ? a | b : a ^ b;
            scalar_write(value);
        } else if (opcode == 5) {
            int immediate = static_cast<int>((insn >> 6) & 4095);
            if (immediate & 2048) immediate -= 4096;
            scalar_write(a + static_cast<Word>(immediate));
        } else if (opcode == 6 || opcode == 7) {
            unsigned shift = (insn >> 6) & 31;
            scalar_write(opcode == 6 ? a << shift : a >> shift);
        } else if (opcode == 8) scalar_write(((insn >> 6) & 0xffff) << 16);
        else if (opcode == 9) scalar_write(static_cast<Word>(static_cast<std::uint64_t>(a) * b));
        else if (opcode == 10) {
            auto half = [](Word value, unsigned shift) {
                return static_cast<int>(static_cast<std::int16_t>(value >> shift));
            };
            auto length = [](int x, int y) {
                std::uint64_t ax = x < 0 ? -static_cast<std::int64_t>(x) : x;
                std::uint64_t ay = y < 0 ? -static_cast<std::int64_t>(y) : y;
                return std::max(ax, ay) + (std::min(ax, ay) >> 1);
            };
            std::uint64_t lx = length(half(a, 0), half(a, 16));
            std::uint64_t ly = length(half(b, 0), half(b, 16));
            std::uint64_t major = std::max(lx, ly);
            std::uint64_t minor = std::max<std::uint64_t>(16, std::min(lx, ly));
            unsigned lod = 0;
            while (lod < 7 && ((minor >> 4) >> (lod + 1)) != 0) ++lod;
            unsigned lf = (minor >> lod) & 15;
            unsigned taps = static_cast<unsigned>(std::min<std::uint64_t>(8,
                std::max<std::uint64_t>(1, (major + minor - 1) / minor)));
            int gu = lx >= ly ? half(a, 0) : half(b, 0);
            int gv = lx >= ly ? half(a, 16) : half(b, 16);
            unsigned du = (gu > 0) ? 1 : gu < 0 ? 3 : 0;
            unsigned dv = (gv > 0) ? 1 : gv < 0 ? 3 : 0;
            Word gradient = (taps << 11) | (du << 9) | (dv << 7) | (lod << 4) | lf;
            state.gradient = gradient;
            scalar_write(gradient << 17);
        } else if (opcode >= 11 && opcode <= 13) {
            bool taken = opcode == 11 ? a == b : opcode == 12 ? a != b : a < b;
            operation.taken = taken;
            if (taken) {
                int displacement = static_cast<int>((insn >> 4) & 1023);
                if (displacement & 512) displacement -= 1024;
                operation.next_pc = (pc + displacement) & 1023;
            }
            operation.value = (static_cast<Word>(taken) << 10) | operation.next_pc;
        } else if (opcode == 14) {
            operation.taken = true;
            operation.next_pc = insn & 1023;
            operation.value = (1u << 10) | operation.next_pc;
        } else if (opcode == 15) {
            quad_write(static_cast<std::uint64_t>(a) |
                       (static_cast<std::uint64_t>(b) << 32));
        } else if (opcode >= 16 && opcode <= 18) {
            std::uint64_t old = state.quads[rd & 7];
            std::uint64_t value = 0;
            for (unsigned lane = 0; lane < 4; ++lane) {
                std::uint64_t x = (state.quads[ra & 7] >> (16 * lane)) & 0xffff;
                std::uint64_t y = (state.quads[rb & 7] >> (16 * lane)) & 0xffff;
                std::uint64_t z = (old >> (16 * lane)) & 0xffff;
                std::uint64_t result = opcode == 16 ? x + y : opcode == 17 ? x * y : x * y + z;
                value |= (result & 0xffff) << (16 * lane);
            }
            quad_write(value);
        } else if (opcode == 19) {
            std::uint64_t value = state.quads[ra & 7];
            Word low = (((value >> 16) & 0xffff) + (value & 0xffff)) & 0xffff;
            Word high = ((value >> 48) ^ ((value >> 32) & 0xffff)) & 0xffff;
            scalar_write((high << 16) | low);
        } else if (opcode == 20 || opcode == 21) {
            std::uint64_t packed = 0;
            Word value = sample(state, insn, opcode == 21, packed);
            if (opcode == 20) scalar_write(value);
            else quad_write(packed);
            unsigned mode = (insn >> 11) & 3;
            unsigned lod = (state.gradient >> 4) & 7;
            unsigned lf = state.gradient & 15;
            unsigned mip = std::min(7u, lod + ((insn >> 13) & 7));
            unsigned taps = mode == 3 ? ((state.gradient >> 11) & 15) :
                            (mode == 2 && lf != 0 && mip != 7 ? 2 : 1);
            operation.sample_taps = std::max(1u, taps);
            operation.sample_mode = mode;
            operation.sample_virtual = (surfaces_[(insn >> 16) & 3] & 1) != 0;
            unsigned surface = (insn >> 16) & 3;
            unsigned u = a & 4095;
            unsigned v = (a >> 16) & 4095;
            int du = (state.gradient >> 9) & 3;
            int dv = (state.gradient >> 7) & 3;
            if (du & 2) du -= 4;
            if (dv & 2) dv -= 4;
            std::set<Word> blocks;
            unsigned lanes = opcode == 21 ? 4 : 1;
            for (unsigned pass = 0; pass < operation.sample_taps; ++pass) {
                unsigned h = mip + (mode == 2 ? pass : 0);
                unsigned U = u >> h;
                unsigned V = v >> h;
                for (unsigned lane = 0; lane < lanes; ++lane) {
                    int x = static_cast<int>(U >> 4) + (lane & 1) + (mode == 3 ? du * pass : 0);
                    int y = static_cast<int>(V >> 4) + (lane >> 1) + (mode == 3 ? dv * pass : 0);
                    for (unsigned corner = 0; corner < (mode == 0 ? 1u : 4u); ++corner) {
                        int cx = x + (corner & 1);
                        int cy = y + (corner >> 1);
                        int dim = 256 >> h;
                        auto bound = [dim, this, surface](int c) {
                            return (surfaces_[surface] & 2) ? std::max(0, std::min(dim - 1, c)) : c & (dim - 1);
                        };
                        cx = bound(cx); cy = bound(cy);
                        unsigned tx = static_cast<unsigned>(cx) >> 4;
                        unsigned ty = static_cast<unsigned>(cy) >> 4;
                        if ((masks_[surface][ty >> 1] >> (16 * (ty & 1) + tx)) & 1u) continue;
                        Word vtile = (surface << 11) | (h << 8) | (ty << 4) | tx;
                        Word physical = (surfaces_[surface] & 1) ? pages_[vtile] : vtile;
                        Word block = (physical << 4) | (((cy >> 2) & 3) << 2) | ((cx >> 2) & 3);
                        blocks.insert(block);
                    }
                }
            }
            operation.sample_blocks.assign(blocks.begin(), blocks.end());
        }
        state.trace.push_back(operation);
        state.pc = operation.next_pc;
    }
}

void DeviceVP::schedule(StreamState& state, unsigned stream, std::uint64_t& end_cycle, bool shared_sampling) {
    (void)stream;
    std::array<std::uint64_t, 16> scalar_ready{};
    std::array<std::uint64_t, 16> scalar_waw{};
    std::array<unsigned, 16> scalar_producer{};
    std::array<bool, 16> scalar_collision{};
    std::array<std::uint64_t, 8> quad_ready{};
    std::vector<std::uint64_t> retire;
    retire.reserve(state.trace.size());
    std::uint64_t fetch_ready = 0;
    std::uint64_t previous_issue = 0;
    std::uint64_t previous_retire = 0;
    std::uint64_t next_lod = 0;
    std::uint64_t next_vector = 0;
    std::uint64_t next_reduce = 0;
    std::uint64_t next_sample = 0;
    std::uint64_t next_writeback = 0;
    std::uint64_t virtual_origin = 0;
    std::vector<std::uint64_t> sample_free;
    std::map<Word, std::uint64_t> block_ready;
    std::array<std::deque<Word>, 64> cache_sets;
    unsigned sample_number = 0;
    Word previous_demand = 0;
    bool have_demand = false;
    bool spatial_learned = false;
    for (std::size_t index = 0; index < state.trace.size(); ++index) {
        const Operation& operation = state.trace[index];
        Word insn = operation.insn;
        unsigned opcode = insn >> 26;
        unsigned rd = (insn >> 22) & 15;
        unsigned ra = (insn >> 18) & 15;
        unsigned rb = (insn >> 14) & 15;
        std::uint64_t issue = index == 0 ? 0 : fetch_ready;
        auto read_scalar = [&](unsigned reg) {
            if (reg) {
                issue = std::max(issue, scalar_ready[reg] +
                    0);
            }
        };
        if ((opcode <= 7) || (opcode >= 9 && opcode <= 13) || opcode == 15 ||
            (opcode >= 20 && opcode <= 21)) read_scalar(ra);
        if (opcode <= 4 || opcode == 9 || opcode == 10 || (opcode >= 11 && opcode <= 13) || opcode == 15) read_scalar(rb);
        if (opcode <= 10 || opcode == 19 || opcode == 20) {
            if (rd) {
                bool same_class = (opcode <= 8 && scalar_producer[rd] <= 8) ||
                                  (opcode == 10 && scalar_producer[rd] == 10);
                issue = std::max(issue, same_class ? scalar_ready[rd] : scalar_waw[rd]);
            }
        }
        if ((opcode >= 15 && opcode <= 18) || opcode == 21) issue = std::max(issue, quad_ready[rd & 7]);
        if (opcode >= 16 && opcode <= 18) {
            issue = std::max(issue, quad_ready[ra & 7]);
            issue = std::max(issue, quad_ready[rb & 7]);
            issue = std::max(issue, next_vector);
        }
        if (opcode == 19) {
            issue = std::max(issue, quad_ready[ra & 7]);
            issue = std::max(issue, next_reduce);
        }
        if (opcode == 10) {
            issue = std::max(issue, next_lod);
            if (index > 0) {
                Word previous = state.trace[index - 1].insn;
                unsigned previous_rd = (previous >> 22) & 15;
                unsigned previous_ra = (previous >> 18) & 15;
                unsigned previous_rb = (previous >> 14) & 15;
                if ((previous >> 26) == 9 && previous_rd != rd && (previous_ra == rd || previous_rb == rd))
                    issue = std::max(issue, previous_issue + 2);
            }
        }
        if (opcode == 20 || opcode == 21) issue = std::max(issue, next_sample);
        if (index >= 16 && opcode < 20) issue = std::max(issue, retire[index - 16]);
        std::uint64_t latency = 4;
        if ((opcode >= 11 && opcode <= 15) || opcode == 22) latency = 2;
        if (opcode == 10) latency = 3;
        if (opcode >= 16 && opcode <= 18) latency = 6;
        if (opcode == 19) latency = 7;
        if (opcode == 21) latency = 35;
        std::uint64_t sample_result = 0;
        std::uint64_t sample_occupancy = 0;
        if (opcode == 20) {
            if (sample_free.size() >= 6) issue = std::max(issue, sample_free[sample_free.size() - 6]);
            unsigned taps = operation.sample_taps;
            bool sequential_blocks = have_demand && !operation.sample_blocks.empty() &&
                                     operation.sample_blocks.front() == previous_demand + 1;
            spatial_learned = spatial_learned || sequential_blocks;
            if (!operation.sample_blocks.empty()) {
                previous_demand = operation.sample_blocks.front();
                have_demand = true;
            }
            bool zero = operation.sample_blocks.empty();
            unsigned missing = 0;
            for (Word block : operation.sample_blocks) {
                auto found = block_ready.find(block);
                if (found == block_ready.end() || found->second > issue) ++missing;
            }
            if (operation.sample_virtual && !zero) {
                if (sample_number == 0) virtual_origin = issue;
                unsigned taps = operation.sample_taps;
                if (sample_number < 6) {
                    static constexpr unsigned startup[6] = {63, 92, 121, 150, 153, 156};
                    static constexpr unsigned startup_tri[6] = {120, 177, 234, 291, 295, 299};
                    static constexpr unsigned startup_aniso[6] = {93, 126, 159, 192, 197, 202};
                    static constexpr unsigned startup_aniso2[6] = {79, 110, 141, 172, 176, 180};
                    unsigned latency = startup[sample_number];
                    if (operation.sample_mode == 2 && taps == 2) latency = startup_tri[sample_number];
                    if (operation.sample_mode == 3 && taps >= 3) latency = startup_aniso[sample_number];
                    if (operation.sample_mode == 3 && taps == 2) latency = startup_aniso2[sample_number];
                    sample_result = virtual_origin + latency;
                    sample_occupancy = (operation.sample_mode == 2 && taps == 2 ? 120 :
                        operation.sample_mode == 3 && taps >= 3 ? 93 :
                        operation.sample_mode == 3 && taps == 2 ? 79 : 63) - (issue - virtual_origin);
                } else if (operation.sample_mode == 2 && taps == 2) {
                    sample_result = issue + 200;
                    sample_occupancy = 32;
                } else if (operation.sample_mode == 3 && taps >= 3) {
                    sample_result = issue + 132;
                    sample_occupancy = 49;
                } else if (operation.sample_mode == 3 && taps == 2) {
                    sample_result = issue + (sample_number < 8 ? 118 : 116);
                    sample_occupancy = 36;
                } else {
                    sample_result = issue + 104;
                    sample_occupancy = 20;
                }
                for (Word block : operation.sample_blocks) block_ready[block] = virtual_origin + 63;
            } else if (zero) {
                static constexpr unsigned result_latency[4] = {0, 17, 28, 41};
                static constexpr unsigned occupancy[4] = {0, 17, 26, 39};
                if (taps <= 3) {
                    sample_result = issue + result_latency[taps];
                    sample_occupancy = occupancy[taps];
                } else {
                    sample_occupancy = 13 * taps;
                    sample_result = issue + sample_occupancy + 2;
                }
            } else {
                unsigned extra = 2 * taps + (operation.sample_mode == 2 && taps == 2 ? 1 : 0);
                unsigned base_occupancy = taps == 1 ? 17 : 13 * taps;
                sample_occupancy = base_occupancy + extra;
                sample_result = issue + sample_occupancy + 2;
                if (taps == 1) sample_result = issue + 19;
                if (operation.sample_mode == 3 && taps == 2) {
                    sample_occupancy = 32;
                    sample_result = issue + 32;
                } else if (operation.sample_mode == 3 && taps >= 3) {
                    sample_occupancy = 13 * taps + 2 * taps + 2;
                    sample_result = issue + sample_occupancy + 1;
                }
                if (missing) sample_result += 12 * missing + (missing ? 1 : 0);
                if (missing) sample_occupancy += 12 * missing + (missing ? 1 : 0);
                if (operation.sample_mode == 3 && taps == 2) {
                    sample_occupancy = missing ? 47 : 33;
                    if (missing) sample_result = issue + 47;
                }
                for (Word block : operation.sample_blocks) {
                    auto found = block_ready.find(block);
                    if (found == block_ready.end()) {
                        unsigned set = (((block >> 8) & 1) << 5) | (((block >> 2) & 3) << 3) |
                                       (((block >> 4) & 1) << 2) | (block & 3);
                        unsigned upper = (((block >> 12) & 7) << 3) | (((block >> 15) & 3) << 1) |
                                         ((block >> 9) & 1);
                        set ^= upper & 63;
                        auto& ways = cache_sets[set];
                        if (ways.size() == 4) {
                            block_ready.erase(ways.front());
                            ways.pop_front();
                        }
                        ways.push_back(block);
                        block_ready[block] = issue + sample_occupancy;
                        if (spatial_learned && block_ready.find(block + 1) == block_ready.end()) {
                            Word prefetch = block + 1;
                            unsigned pset = (((prefetch >> 8) & 1) << 5) | (((prefetch >> 2) & 3) << 3) |
                                            (((prefetch >> 4) & 1) << 2) | (prefetch & 3);
                            unsigned pupper = (((prefetch >> 12) & 7) << 3) | (((prefetch >> 15) & 3) << 1) |
                                              ((prefetch >> 9) & 1);
                            pset ^= pupper & 63;
                            auto& pways = cache_sets[pset];
                            if (pways.size() == 4) {
                                block_ready.erase(pways.front());
                                pways.pop_front();
                            }
                            pways.push_back(prefetch);
                            block_ready[prefetch] = issue;
                        }
                    } else {
                        unsigned set = (((block >> 8) & 1) << 5) | (((block >> 2) & 3) << 3) |
                                       (((block >> 4) & 1) << 2) | (block & 3);
                        unsigned upper = (((block >> 12) & 7) << 3) | (((block >> 15) & 3) << 1) |
                                         ((block >> 9) & 1);
                        set ^= upper & 63;
                        auto& ways = cache_sets[set];
                        auto way = std::find(ways.begin(), ways.end(), block);
                        if (way != ways.end()) { ways.erase(way); ways.push_back(block); }
                    }
                }
            }
            if (shared_sampling && !zero) {
                if (operation.sample_taps >= 2) {
                    if (operation.sample_virtual && operation.sample_mode == 3 && operation.sample_taps >= 3)
                        sample_occupancy += sample_number <= 64 ? 25 : 23;
                    else sample_occupancy += (sample_occupancy + 1) / 2;
                } else sample_occupancy += operation.sample_virtual ? 4 : 5;
            }
            sample_free.push_back(issue + sample_occupancy);
            ++sample_number;
            latency = sample_result - issue;
        }
        if (opcode == 21) {
            if (sample_free.size() >= 6) issue = std::max(issue, sample_free[sample_free.size() - 6]);
            bool zero = operation.sample_blocks.empty();
            bool cold = false;
            for (Word block : operation.sample_blocks) {
                auto found = block_ready.find(block);
                if (found == block_ready.end() || found->second > issue) cold = true;
            }
            if (zero) {
                sample_result = issue + (sample_number < 6 ? 19 : 20);
                sample_occupancy = sample_number < 6 ? 19 : 25;
            } else {
                sample_result = issue + (cold || sample_number < 6 || rd == 0 ? 34 : 25);
                sample_occupancy = cold || sample_number < 6 ? 34 : 32;
                for (Word block : operation.sample_blocks)
                    if (block_ready.find(block) == block_ready.end()) block_ready[block] = issue + 34;
            }
            sample_free.push_back(issue + sample_occupancy);
            ++sample_number;
            latency = sample_result - issue;
        }
        std::uint64_t done = issue + latency;
        bool scalar_write = rd != 0 && (opcode <= 10 || opcode == 19 || opcode == 20);
        bool write_collision = false;
        if (scalar_write) {
            std::uint64_t writeback = std::max(done, next_writeback);
            write_collision = writeback > done;
            done = writeback + (write_collision ? 1 : 0);
            next_writeback = writeback + 1;
            scalar_collision[rd] = opcode == 10 && index > 0 && (state.trace[index - 1].insn >> 26) != 9;
        }
        if (index != 0) done = std::max(done, previous_retire + 1);
        retire.push_back(done);
        previous_retire = done;
        previous_issue = issue;
        fetch_ready = issue + 1 + (write_collision ? 1 : 0);
        if ((opcode >= 11 && opcode <= 14) && operation.taken) fetch_ready = issue + 2;
        if (opcode <= 9) {
            if (rd) {
                scalar_ready[rd] = issue + (opcode == 9 ? 4 : 1);
                scalar_waw[rd] = issue + (opcode == 9 ? 4 : 3);
                scalar_producer[rd] = opcode;
            }
        } else if (opcode == 10) {
            next_lod = issue + 3;
            if (rd) {
                scalar_ready[rd] = issue + (index == 0 ? 2 : 3);
                scalar_waw[rd] = issue + (index == 0 ? 2 : 3) +
                    (write_collision && index > 0 && (state.trace[index - 1].insn >> 26) == 9 &&
                     (((state.trace[index - 1].insn >> 22) & 15) != rd) ? 2 : 0);
                scalar_producer[rd] = opcode;
            }
        } else if (opcode == 15) quad_ready[rd & 7] = issue + 2;
        else if (opcode >= 16 && opcode <= 18) {
            next_vector = issue + 5;
            quad_ready[rd & 7] = issue + 6;
        } else if (opcode == 19) {
            next_reduce = issue + 7;
            if (rd) scalar_ready[rd] = issue + 7;
        } else if (opcode == 20 || opcode == 21) {
            unsigned spacing = 2;
            if (opcode == 21) spacing = sample_number <= 6 ? 4 : 5;
            else if (operation.sample_mode == 3 && operation.sample_taps >= 2) spacing = 2 * operation.sample_taps - 1;
            else if (!operation.sample_blocks.empty() && sample_number <= 4) spacing = 1;
            next_sample = issue + spacing;
            if (opcode == 20 && rd) scalar_ready[rd] = done;
            if (opcode == 21) quad_ready[rd & 7] = issue + 21;
        }
    }
    Word hash = 0x811c9dc5;
    Word count = 0;
    for (std::size_t i = 0; i < retire.size(); ++i) {
        digest_operation(hash, state.trace[i]);
        ++count;
        if (count % 128 == 0) {
            Checkpoint checkpoint;
            checkpoint.id = (stream << 16) | (count / 128 - 1);
            checkpoint.cycle = static_cast<Word>(retire[i] + 1);
            checkpoint.digest = hash;
            checkpoints_.push_back(checkpoint);
        }
    }
    ops_[stream] = count;
    digests_[stream] = hash;
    end_cycle = retire.empty() ? 0 : retire.back() + 1;
}

void DeviceVP::simulate(bool) {
    soft_reset();
    status_ = 1;
    std::array<StreamState, 2> states;
    execute_stream(0, states[0]);
    execute_stream(1, states[1]);
    std::array<std::uint64_t, 2> ends{};
    auto has_samples = [](const StreamState& state) {
        for (const Operation& op : state.trace) if ((op.insn >> 26) == 20 || (op.insn >> 26) == 21) return true;
        return false;
    };
    bool dual_sampling = has_samples(states[0]) && has_samples(states[1]);
    schedule(states[0], 0, ends[0], dual_sampling);
    schedule(states[1], 1, ends[1], dual_sampling);
    std::stable_sort(checkpoints_.begin(), checkpoints_.end(), [](const Checkpoint& a, const Checkpoint& b) {
        return std::tie(a.cycle, a.id) < std::tie(b.cycle, b.id);
    });
    if (checkpoints_.size() > 1024) checkpoints_.resize(1024);
    std::array<Word, 2> elapsed{};
    for (Checkpoint& checkpoint : checkpoints_) {
        unsigned stream = checkpoint.id >> 16;
        Word absolute = checkpoint.cycle;
        checkpoint.cycle = absolute - elapsed[stream];
        elapsed[stream] = absolute;
    }
    status_ = (status_ & 12) | 2;
}

void DeviceVP::transport(tlm::tlm_generic_payload& tx, sc_core::sc_time&) {
    auto fail = [&tx]() { tx.set_response_status(tlm::TLM_COMMAND_ERROR_RESPONSE); };
    if (tx.get_data_length() != 4 || tx.get_data_ptr() == nullptr || (tx.get_address() & 3) != 0) {
        fail();
        return;
    }
    Word value = 0;
    const unsigned char* bytes = tx.get_data_ptr();
    if (tx.is_write()) for (unsigned i = 0; i < 4; ++i) value |= Word(bytes[i]) << (8 * i);
    else if (!tx.is_read()) { fail(); return; }
    Word address = tx.get_address();
    if (tx.is_write()) {
        switch (address) {
        case 0:
            if (value & 4) config_reset();
            if (value & 1) soft_reset();
            if ((value & 2) && !(status_ & 1)) simulate(true);
            break;
        case 8: selected_stream_ = value & 1; break;
        case 12: selected_imem_ = value & 1023; break;
        case 16:
            if (!(status_ & 1)) imem_[selected_stream_][selected_imem_] = value;
            if (selected_imem_ + 1 > imem_size_[selected_stream_]) imem_size_[selected_stream_] = selected_imem_ + 1;
            break;
        case 20: selected_config_ = value & 0x3fff; break;
        case 24:
            if (status_ & 1) status_ |= 8;
            else write_config(selected_config_, value);
            break;
        default: fail(); return;
        }
    } else {
        switch (address) {
        case 0: value = status_; break;
        case 4: value = 262144; break;
        case 0x20: value = ops_[0]; break;
        case 0x24: value = ops_[1]; break;
        case 0x28: value = digests_[0]; break;
        case 0x2c: value = digests_[1]; break;
        case 0x30: value = checkpoints_.size(); break;
        default:
            if (address >= 0x1000 && address < 0x4000) {
                Word offset = address - 0x1000;
                unsigned index = offset / 12;
                if (index < checkpoints_.size()) {
                    const Checkpoint& checkpoint = checkpoints_[index];
                    value = offset % 12 == 0 ? checkpoint.id : offset % 12 == 4 ? checkpoint.cycle : checkpoint.digest;
                    break;
                }
            }
            fail();
            return;
        }
        unsigned char* output = tx.get_data_ptr();
        for (unsigned i = 0; i < 4; ++i) output[i] = value >> (8 * i);
    }
    tx.set_response_status(tlm::TLM_OK_RESPONSE);
}
