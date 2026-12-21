#include "device_vp.h"
#include <tlm_utils/simple_initiator_socket.h>
#include <algorithm>
#include <array>
#include <charconv>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Word = std::uint32_t;
using Tokens = std::vector<std::string>;
constexpr unsigned limit = 262144;
constexpr size_t byte_limit = 1048576;

void require(bool ok, const char* message = "invalid program") {
    if (!ok) throw std::runtime_error(message);
}

int number(std::string s, int low, int high) {
    bool neg = s.size() && s[0] == '-';
    if (neg) s.erase(0, 1);
    bool hex = s.substr(0, 2) == "0x" || s.substr(0, 2) == "0X";
    if (hex) s.erase(0, 2);
    require(!s.empty() && s.size() <= 8 && (!neg || low < 0));
    Word n = 0;
    auto end = s.data() + s.size();
    auto r = std::from_chars(s.data(), end, n, hex ? 16 : 10);
    require(r.ec == std::errc{} && r.ptr == end && n <= Word(neg ? -low : high));
    return neg ? -int(n) : int(n);
}

Word bitmap(std::string s) {
    if (s.substr(0, 2) == "0x" || s.substr(0, 2) == "0X") s.erase(0, 2);
    require(!s.empty() && s.size() <= 8);
    Word n = 0;
    auto end = s.data() + s.size();
    auto r = std::from_chars(s.data(), end, n, 16);
    require(r.ec == std::errc{} && r.ptr == end);
    return n;
}

Word reg(const std::string& s, bool vector = false) {
    require(s.size() >= 2 && s[0] == (vector ? 'q' : 'r'));
    int i = number(s.substr(1), 0, vector ? 7 : 15);
    require(s.substr(1) == std::to_string(i));
    return i;
}

bool label(const std::string& s) {
    constexpr auto letters = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_";
    return !s.empty() && s.size() <= 64 && s.find_first_of(letters) == 0 &&
           s.find_first_not_of(std::string(letters) + "0123456789") == std::string::npos;
}

struct Stream {
    std::vector<Tokens> code;
    std::map<std::string, unsigned> labels;
    std::vector<std::pair<size_t, int>> loops;

    void add(Tokens t) {
        if (t[0].back() == ':') {
            t[0].pop_back();
            require(loops.empty() && label(t[0]) && labels.emplace(t[0], code.size()).second);
            t.erase(t.begin());
            if (t.empty()) return;
            require(t[0] != "REPEAT" && t[0] != "ENDREP");
        }
        if (t[0] == "REPEAT") {
            require(t.size() == 2 && loops.size() < 16);
            int n = number(t[1], 0, 1024);
            require(n > 0);
            loops.emplace_back(code.size(), n);
        } else if (t[0] == "ENDREP") {
            require(t.size() == 1 && !loops.empty());
            auto [start, count] = loops.back();
            loops.pop_back();
            size_t len = code.size() - start;
            require(len && start + len * count <= 1024);
            for (size_t j = 0; j < len * (count - 1); ++j) code.push_back(code[start + j]);
        } else {
            require(code.size() < 1024);
            code.push_back(std::move(t));
        }
    }

    Word encode(unsigned pc) const {
        const auto& t = code[pc];
        static const std::map<std::string, Word> opcodes = {
            {"ADD",0}, {"SUB",1}, {"AND",2}, {"OR",3}, {"XOR",4}, {"ADDI",5},
            {"SHLI",6}, {"SHRI",7}, {"LUI",8}, {"MUL",9}, {"LODCALC",10},
            {"BEQ",11}, {"BNE",12}, {"BLT",13}, {"JMP",14}, {"QPACK",15},
            {"QADD",16}, {"QMUL",17}, {"QMAD",18}, {"QREDUCE",19},
            {"SAMPLE",20}, {"QSAMPLE",21}, {"FENCE",22}, {"HALT",23}
        };
        Word op = opcodes.at(t[0]), w = op << 26;
        require(t.size() == (op >= 22 ? 1 : op >= 20 ? 6 : op == 14 ? 2 :
                             op == 19 || op == 8 ? 3 : 4));
        if (op >= 22) return w;
        if (op >= 20) {
            static const std::map<std::string, Word> modes = {
                {"NEAR",0}, {"BILIN",1}, {"TRILIN",2}, {"ANISO",3}
            };
            return w | reg(t[1], op == 21)<<22 | reg(t[2])<<18 |
                   number(t[3],0,3)<<16 | number(t[4],0,7)<<13 | modes.at(t[5])<<11;
        }
        if (op == 14) return w | labels.at(t[1]);
        if (op >= 11 && op <= 13) {
            int offset = int(labels.at(t[3])) - int(pc);
            require(offset >= -512 && offset <= 511);
            return w | reg(t[1])<<18 | reg(t[2])<<14 | (Word(offset)&1023)<<4;
        }
        w |= reg(t[1], op >= 15 && op <= 18)<<22;
        if (op == 8) return w | number(t[2],0,65535)<<6;
        w |= reg(t[2], op >= 16)<<18;
        if (op == 19) return w;
        if (op == 5) return w | (Word(number(t[3],-2048,2047))&4095)<<6;
        if (op == 6 || op == 7) return w | number(t[3],0,31)<<6;
        return w | reg(t[3], op >= 16)<<14;
    }
};

struct Image {
    std::vector<std::pair<Word,Word>> config;
    std::array<std::vector<Word>,2> imem;

    void configure(const Tokens& t) {
        require(t.size() >= 2);
        Word s = number(t[1],0,3);
        if (t[0] == "SURF") {
            require(t.size() == 4 && (t[2] == "VIRT=0" || t[2] == "VIRT=1") &&
                    (t[3] == "WRAP=WRAP" || t[3] == "WRAP=CLAMP"));
            config.emplace_back(s, (t[2] == "VIRT=1") + 2*(t[3] == "WRAP=CLAMP"));
        } else if (t[0] == "ZMASK") {
            require(t.size() == 4);
            config.emplace_back(16+8*s+number(t[2],0,7), bitmap(t[3]));
        } else {
            require(t[0] == "PTMAP" && t.size() == 6);
            Word v = s<<11 | number(t[2],0,7)<<8 | number(t[3],0,15)<<4 | number(t[4],0,15);
            config.emplace_back(0x2000+v, number(t[5],0,8191));
        }
    }

    explicit Image(std::istream& in) {
        std::string raw(byte_limit+1, '\0');
        in.read(raw.data(), raw.size());
        require(!in.bad() && in.gcount() > 0 && size_t(in.gcount()) <= byte_limit);
        raw.resize(in.gcount());
        for (size_t i = 0; i < raw.size(); ++i) {
            char c = raw[i];
            require((c >= ' ' && c <= '~') || c == '\t' || c == '\n' ||
                    (c == '\r' && i+1 < raw.size() && raw[i+1] == '\n'));
        }
        Stream streams[2];
        int current = -1;
        bool first = true;
        std::istringstream input(raw);
        for (std::string line; std::getline(input, line);) {
            line.resize(std::min(line.size(),line.find('#')));
            std::istringstream row(line);
            Tokens t;
            for (std::string token; row >> token;) t.push_back(token);
            if (t.empty()) continue;
            require(t.size() <= 7);
            for (const auto& token : t) require(token.size() <= 65);
            bool marker = first && t == Tokens{"TEXMAP"};
            first = false;
            if (marker) continue;
            if (t[0] == "STREAM") {
                require(current < 1 && t.size() == 2 && t[1] == std::to_string(current+1));
                ++current;
            } else if (current < 0) configure(t);
            else streams[current].add(std::move(t));
        }
        require(current == 1);
        for (unsigned s = 0; s < 2; ++s) {
            const Stream& stream = streams[s];
            require(stream.loops.empty() && !stream.code.empty() && stream.code.back() == Tokens{"HALT"});
            for (const auto& entry : stream.labels) require(entry.second < stream.code.size());
            for (unsigned i = 0; i < stream.code.size(); ++i) imem[s].push_back(stream.encode(i));
        }
    }
};

std::string digest(Word d) {
    std::ostringstream s;
    s << std::hex << std::setw(8) << std::setfill('0') << d;
    return s.str();
}

struct Bench : sc_core::sc_module {
    tlm_utils::simple_initiator_socket<Bench> bus{"bus"};
    const Image& image;
    std::string result;
    explicit Bench(sc_core::sc_module_name name, const Image& program)
        : sc_core::sc_module(name), image(program) {
        SC_THREAD(run);
    }

    Word access(Word addr, tlm::tlm_command cmd, Word data = 0) {
        unsigned char bytes[4];
        for (int i = 0; i < 4; ++i) bytes[i] = data >> (8*i);
        tlm::tlm_generic_payload tx;
        tx.set_command(cmd);
        tx.set_address(addr);
        tx.set_data_ptr(bytes);
        tx.set_data_length(4);
        tx.set_streaming_width(4);
        tx.set_byte_enable_ptr(nullptr);
        tx.set_response_status(tlm::TLM_INCOMPLETE_RESPONSE);
        sc_core::sc_time delay = sc_core::SC_ZERO_TIME;
        bus->b_transport(tx, delay);
        if (delay != sc_core::SC_ZERO_TIME) wait(delay);
        require(tx.is_response_ok(), "MMIO transaction failed");
        Word v = 0;
        for (int i = 0; i < 4; ++i) v |= Word(bytes[i]) << (8*i);
        return v;
    }

    void write(Word addr, Word v) { access(addr, tlm::TLM_WRITE_COMMAND, v); }
    Word read(Word addr) { return access(addr, tlm::TLM_READ_COMMAND); }

    void execute() {
        write(0,4);
        write(0,1);
        while (read(0)&1) wait(1, sc_core::SC_NS);
        require(read(4) == limit, "bad run limit");
        for (auto [addr,value] : image.config) {
            write(0x14,addr);
            write(0x18,value);
        }
        for (Word s = 0; s < 2; ++s) {
            write(8,s);
            for (Word i = 0; i < image.imem[s].size(); ++i) {
                write(12,i);
                write(16,image.imem[s][i]);
            }
        }
        write(0,2);
        Word status;
        while (!((status = read(0)) & 2)) wait(1, sc_core::SC_NS);
        require(!(status & ~14u), "bad terminal flags");
        Word ops[] = {read(0x20),read(0x24)};
        Word hash[] = {read(0x28),read(0x2c)};
        Word count = read(0x30);
        Word total = 0;
        for (unsigned s = 0; s < 2; ++s) {
            require(ops[s] <= limit && (ops[s] || hash[s] == 0x811c9dc5), "bad retirement");
            total += ops[s]/128;
        }
        require(count == std::min(1024u,total) &&
                (total <= 1024 || ((status&8) && total <= 1026)), "bad checkpoint count");
        Word index[2]{}, elapsed[2]{}, last = 0, prev = 0;
        std::ostringstream out;
        for (Word i = 0; i < count; ++i) {
            Word base = 0x1000+12*i;
            Word id = read(base), s = id>>16, idx = id&65535;
            Word delta = read(base+4), d = read(base+8);
            require(s < 2 && idx == index[s]++ && index[s]*128 <= ops[s] &&
                    delta >= 128 && delta <= limit-elapsed[s], "invalid checkpoint");
            elapsed[s] += delta;
            require(elapsed[s] > last || (last == elapsed[s] && prev < s), "bad checkpoint order");
            prev = s;
            last = elapsed[s];
            require(ops[s] != index[s]*128 || hash[s] == d, "inconsistent digest");
            out << "CKPT s" << s << " idx=" << idx << " ops=128 cyc=" << delta
                << " digest=" << digest(d) << '\n';
        }
        // Overflow ends the run on the retirement edge. Each stream can
        // contribute at most one unstored interval, with no later operations.
        for (unsigned s = 0; s < 2; ++s) {
            Word tail = ops[s] - 128*index[s];
            require(tail <= 128 && elapsed[s] + tail <= limit, "bad final retirement count");
        }
        const char* state = (status&8) ? "ERR" : (status&4) ? "LIMIT" : "OK";
        out << "DONE status=" << state << " ops0=" << ops[0] << " ops1=" << ops[1]
            << " ckpts=" << count << " digest0=" << digest(hash[0])
            << " digest1=" << digest(hash[1]) << '\n';
        result = out.str();
    }

    void run() {
        try {
            execute();
        } catch (const std::exception& e) {
            std::cerr << e.what() << '\n';
        }
        sc_core::sc_stop();
    }
};
} // namespace

int sc_main(int argc, char** argv) {
    try {
        sc_core::sc_report_handler::set_actions(sc_core::SC_INFO, sc_core::SC_DO_NOTHING);
        require(argc == 3 && std::string(argv[1]) == "--program", "usage: device_vp --program PATH|-");
        std::ifstream file;
        if (std::string(argv[2]) != "-") {
            file.open(argv[2], std::ios::binary);
            require(file.good(), "cannot open program");
        }
        Image program(file.is_open() ? static_cast<std::istream&>(file) : std::cin);
        DeviceVP model("device");
        Bench bench("bench", program);
        bench.bus.bind(model.target_socket);
        sc_core::sc_start(1, sc_core::SC_SEC);
        require(!bench.result.empty(), "model did not complete");
        std::cout << bench.result;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}

int main(int argc, char** argv) {
    return sc_core::sc_elab_and_sim(argc, argv);
}
