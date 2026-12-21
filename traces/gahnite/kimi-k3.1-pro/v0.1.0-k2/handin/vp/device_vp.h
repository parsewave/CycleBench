#pragma once
#include <systemc>
#include <tlm>
#include <tlm_utils/simple_target_socket.h>
#include <array>
#include <cstdint>
#include <vector>

struct DeviceVP : sc_core::sc_module {
    tlm_utils::simple_target_socket<DeviceVP> target_socket{"target_socket"};
    explicit DeviceVP(sc_core::sc_module_name);
    void transport(tlm::tlm_generic_payload&, sc_core::sc_time&);

private:
    using Word = std::uint32_t;
    struct Checkpoint {
        Word id = 0;
        Word cycle = 0;
        Word digest = 0;
    };
    struct Operation {
        Word insn = 0;
        Word pc = 0;
        Word next_pc = 0;
        Word value = 0;
        std::uint8_t tag = 0;
        bool taken = false;
        unsigned sample_taps = 0;
        unsigned sample_mode = 0;
        bool sample_virtual = false;
        std::vector<Word> sample_blocks;
    };
    struct StreamState {
        std::array<Word, 16> regs{};
        std::array<std::uint64_t, 8> quads{};
        Word gradient = 0;
        Word pc = 0;
        Word ops = 0;
        Word digest = 0x811c9dc5;
        std::vector<Operation> trace;
    };

    std::array<std::array<Word, 1024>, 2> imem_{};
    std::array<Word, 2> imem_size_{};
    std::array<Word, 4> surfaces_{};
    std::array<std::array<Word, 8>, 4> masks_{};
    std::array<Word, 8192> pages_{};
    Word selected_stream_ = 0;
    Word selected_imem_ = 0;
    Word selected_config_ = 0;
    Word status_ = 0;
    std::array<Word, 2> ops_{};
    std::array<Word, 2> digests_{};
    std::vector<Checkpoint> checkpoints_;

    void soft_reset();
    void config_reset();
    void write_config(Word index, Word value);
    void simulate(bool);
    void execute_stream(unsigned, StreamState&) const;
    void schedule(StreamState&, unsigned, std::uint64_t&, bool);
    std::uint32_t texel(unsigned, unsigned, int, int) const;
    std::uint32_t bilinear(unsigned, unsigned, unsigned, int, int, unsigned, unsigned) const;
    std::uint32_t sample(const StreamState&, Word, bool, std::uint64_t&) const;
    static void digest_byte(Word&, std::uint8_t);
    static void digest_operation(Word&, const Operation&);
};
