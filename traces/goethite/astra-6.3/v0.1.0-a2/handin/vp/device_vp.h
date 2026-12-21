#pragma once
#include <systemc>
#include <tlm>
#include <tlm_utils/simple_target_socket.h>
#include <cstdint>
#include <vector>
#include <array>
#include <string>
#include <utility>

struct DeviceVp : sc_core::sc_module {
    tlm_utils::simple_target_socket<DeviceVp> target_sock{"target_sock"};
    explicit DeviceVp(sc_core::sc_module_name);
    void transport(tlm::tlm_generic_payload&, sc_core::sc_time&);

    struct TileDesc { uint32_t act{},wt{},idx{},out{},hwkgrp{},strides{},flags{}; };
    struct DmaDesc { uint32_t src{},dst{},rows_lines{},strides{}; };
    struct Ckpt { uint32_t eng{}, idx{}, delta{}, crc{}; };
    struct EngineResult { uint32_t count=0, crc=0xffffffffu, last_cycle=0, next_ckpt=128; };
    struct Retire { uint32_t inc=0, crc=0, work=0, any=0, extra=0, skip=0, mode=0; };
    struct RunResult {
        uint32_t status=0,total=0,words_dma=0, ckcount=0;
        std::array<EngineResult,3> e{};
        std::vector<Ckpt> ck;
    };

    std::vector<uint8_t> mem;
    std::array<std::array<int,16>,2> palettes;
    std::vector<TileDesc> tiles[2];
    std::vector<DmaDesc> dmas;
    uint32_t max_cycles=2000000;
    bool reset_seen=false, started=false;
    RunResult result;
    std::array<std::vector<Retire>,3> retire;

    static uint32_t load32(const std::vector<uint8_t>&, uint32_t);
    static void store32(std::vector<uint8_t>&, uint32_t, uint32_t);
    static int8_t sb(uint8_t v) { return static_cast<int8_t>(v); }
    static uint32_t crc_word(uint32_t, uint32_t);
    static uint32_t crc_byte(uint32_t, uint8_t);
    void execute();
    void process_tile(unsigned, const TileDesc&, std::vector<uint32_t>&, uint32_t&, uint32_t&);
    void process_dma(const DmaDesc&, uint32_t&, uint32_t&);
    void build_checkpoints();
    uint32_t estimate_cycles() const;
};
