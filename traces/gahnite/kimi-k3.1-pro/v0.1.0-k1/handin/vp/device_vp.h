#pragma once
#include <systemc>
#include <tlm>
#include <tlm_utils/simple_target_socket.h>
#include <array>
#include <cstdint>
#include <deque>
#include <vector>

struct DeviceVP : sc_core::sc_module {
    tlm_utils::simple_target_socket<DeviceVP> target_socket{"target_socket"};
    explicit DeviceVP(sc_core::sc_module_name);
    void transport(tlm::tlm_generic_payload&, sc_core::sc_time&);

private:
    using Word = std::uint32_t;
    struct Checkpoint { Word id, elapsed, digest, absolute; };
    struct Surface { bool virt = false, clamp = false; };
    struct Operation {
        Word insn = 0, pc = 0, next_pc = 0, tag = 0, value = 0, uv = 0, mip = 0, gradient = 0;
        std::int32_t source_a = -1, source_b = -1;
        std::int32_t source_qa = -1, source_qb = -1;
        std::vector<Word> blocks, vtiles, logical_blocks;
    };
    struct StreamState {
        std::array<Word,16> r{};
        std::array<std::uint64_t,8> q{};
        Word gradient = 0;
        Word pc = 0;
        std::vector<Operation> trace;
    };

    std::array<std::vector<Word>,2> imem_{};
    std::array<Word,2> ops_{};
    std::array<Word,2> digests_{};
    std::array<Surface,4> surfaces_{};
    std::array<std::array<Word,8>,4> zmask_{};
    std::array<Word,8192> ptmap_{};
    std::vector<Checkpoint> checkpoints_{};
    Word control_ = 0, status_ = 2, stream_select_ = 0, imem_index_ = 0, config_index_ = 0;
    static constexpr Word execution_limit_ = 262144;

    void soft_reset();
    void config_reset();
    void start();
    void execute_stream(unsigned, StreamState&);
    Word execute_sample(StreamState&, Operation&, bool);
    void timing(std::array<StreamState,2>&);
    void retire(unsigned, const Operation&, Word, Word&, Word&, Word&);
    std::uint32_t config_read(Word) const;
    void config_write(Word, Word);
    Word read(Word);
    void write(Word, Word);
};
