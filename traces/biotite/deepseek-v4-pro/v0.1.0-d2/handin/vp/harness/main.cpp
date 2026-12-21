#include "../device_vp.h"
#include <tlm_utils/simple_initiator_socket.h>
#include <array>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

namespace {
struct Entry { int operand = 0; std::uint32_t value = 0; unsigned tag = 0; };
struct Row { unsigned mode = 0; unsigned dst = 0; std::vector<Entry> entries; };
struct Parsed { std::vector<std::uint32_t> data; std::array<std::vector<Row>, 2> rows; };

bool integer_token(const std::string& token) {
  if (token.empty()) return false;
  std::size_t p = (token[0] == '+' || token[0] == '-') ? 1U : 0U;
  if (p == token.size()) return false;
  if (p + 2U <= token.size() && token[p] == '0' && (token[p + 1U] == 'x' || token[p + 1U] == 'X')) {
    p += 2U;
    if (p == token.size()) return false;
    for (; p < token.size(); ++p) {
      const char c = token[p];
      if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F'))) return false;
    }
    return true;
  }
  for (; p < token.size(); ++p) if (token[p] < '0' || token[p] > '9') return false;
  return true;
}

long long integer(const std::string& token, bool signed_value) {
  if (!integer_token(token)) throw std::runtime_error("bad integer");
  const bool neg = token[0] == '-';
  std::size_t p = (token[0] == '+' || token[0] == '-') ? 1U : 0U;
  int base = 10;
  if (p + 2U <= token.size() && token[p] == '0' && (token[p + 1U] == 'x' || token[p + 1U] == 'X')) { base = 16; p += 2U; }
  unsigned long long magnitude = 0;
  const auto limit = static_cast<unsigned long long>(std::numeric_limits<long long>::max());
  for (; p < token.size(); ++p) {
    unsigned digit = 0;
    const char c = token[p];
    if (c >= '0' && c <= '9') digit = unsigned(c - '0');
    else if (c >= 'a' && c <= 'f') digit = unsigned(c - 'a') + 10U;
    else digit = unsigned(c - 'A') + 10U;
    if (magnitude > (limit - digit) / unsigned(base)) throw std::runtime_error("integer overflow");
    magnitude = magnitude * unsigned(base) + digit;
  }
  if (!signed_value && neg) throw std::runtime_error("negative integer");
  if (neg) return -static_cast<long long>(magnitude);
  return static_cast<long long>(magnitude);
}

std::string strip_line(const std::string& input) {
  const auto comment = input.find('#');
  std::string line = input.substr(0, comment);
  if (!line.empty() && line.back() == '\r') line.pop_back();
  while (!line.empty() && (line.back() == ' ' || line.back() == '\t')) line.pop_back();
  std::size_t first = 0;
  while (first < line.size() && (line[first] == ' ' || line[first] == '\t')) ++first;
  return line.substr(first);
}

Parsed parse_program_text(const std::string& text) {
  for (unsigned char c : text) if (c >= 0x80U) throw std::runtime_error("program must be ASCII");
  Parsed parsed;
  parsed.data.assign(0x20000U, 0U);
  int stream = -1;
  Row* current = nullptr;
  std::istringstream input(text);
  std::string raw;
  while (std::getline(input, raw)) {
    const std::string clean = strip_line(raw);
    if (clean.empty()) continue;
    std::istringstream fields_stream(clean);
    std::string op;
    fields_stream >> op;
    std::vector<std::string> fields;
    std::string field;
    while (fields_stream >> field) fields.push_back(field);
    if (op == "VEC") {
      if (fields.size() != 2U) throw std::runtime_error("VEC fields");
      const long long address = integer(fields[0], false), value = integer(fields[1], true);
      if (address < 0 || address >= 0x20000LL || value < -0x80000000LL || value >= 0x100000000LL) throw std::runtime_error("VEC range");
      parsed.data[static_cast<std::size_t>(address)] = static_cast<std::uint32_t>(value);
      continue;
    }
    if (op == "VEC_SEQ") {
      if (fields.size() != 4U) throw std::runtime_error("VEC_SEQ fields");
      const long long address = integer(fields[0], false), count = integer(fields[1], false), seed = integer(fields[2], true), step = integer(fields[3], true);
      if (address < 0 || address >= 0x20000LL || count <= 0 || count > 0x20000LL - address || seed < -0x80000000LL || seed >= 0x100000000LL || step < -0x80000000LL || step >= 0x100000000LL) throw std::runtime_error("VEC_SEQ range");
      std::uint32_t value = static_cast<std::uint32_t>(seed), delta = static_cast<std::uint32_t>(step);
      for (long long i = 0; i < count; ++i) { parsed.data[static_cast<std::size_t>(address + i)] = value; value += delta; }
      continue;
    }
    if (op == "STREAM") {
      if (fields.size() != 1U || (fields[0] != "0" && fields[0] != "1")) throw std::runtime_error("STREAM fields");
      if (current && current->mode == 1U && current->entries.empty()) throw std::runtime_error("empty UPD");
      stream = fields[0] == "0" ? 0 : 1;
      current = nullptr;
      continue;
    }
    if (op == "ROW") {
      if (stream < 0 || fields.size() != 2U) throw std::runtime_error("ROW fields");
      unsigned mode = 0;
      if (fields[0] == "SPMV") mode = 0;
      else if (fields[0] == "UPD") mode = 1;
      else if (fields[0] == "CONST_MAC") mode = 2;
      else throw std::runtime_error("ROW mode");
      const long long destination = integer(fields[1], false);
      if (destination < 0 || destination >= 0x20000LL || (mode == 1U && destination != 0)) throw std::runtime_error("ROW range");
      if (current && current->mode == 1U && current->entries.empty()) throw std::runtime_error("empty UPD");
      parsed.rows[static_cast<std::size_t>(stream)].push_back(Row{mode, static_cast<unsigned>(destination), {}});
      current = &parsed.rows[static_cast<std::size_t>(stream)].back();
      continue;
    }
    if (op == "NZ") {
      if (!current || (fields.size() != 2U && fields.size() != 3U)) throw std::runtime_error("NZ fields");
      const long long operand = integer(fields[0], true), value = integer(fields[1], true);
      if (value < -0x80000000LL || value >= 0x100000000LL) throw std::runtime_error("NZ value");
      const bool operand_ok = current->mode == 2U ? (operand >= -65536LL && operand <= 65535LL) : (operand >= 0 && operand < 0x20000LL);
      if (!operand_ok) throw std::runtime_error("NZ operand");
      unsigned tag = 0;
      if (fields.size() == 3U) { const long long parsed_tag = integer(fields[2], false); if (parsed_tag < 0 || parsed_tag > 31) throw std::runtime_error("NZ tag"); tag = static_cast<unsigned>(parsed_tag); }
      current->entries.push_back(Entry{static_cast<int>(operand), static_cast<std::uint32_t>(value), tag});
      continue;
    }
    throw std::runtime_error("unknown command");
  }
  if (current && current->mode == 1U && current->entries.empty()) throw std::runtime_error("empty UPD");
  if (parsed.rows[0].empty()) throw std::runtime_error("stream 0 rows");
  unsigned total = 0;
  for (const auto& rows : parsed.rows) {
    unsigned entries = 0;
    for (const auto& row : rows) entries += static_cast<unsigned>(row.entries.size());
    if (rows.size() + entries > 4096U) throw std::runtime_error("CSR overflow");
    for (const auto& row : rows) total += row.entries.empty() ? 1U : static_cast<unsigned>(row.entries.size());
  }
  if (total < 128U || total > 3072U || (total % 128U) != 0U) throw std::runtime_error("operation count");
  return parsed;
}

std::string read_file(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("cannot open program");
  return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

std::string read_socket(const std::string& path) {
  if (path.size() >= sizeof(sockaddr_un::sun_path)) throw std::runtime_error("socket path too long");
  const int fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
  if (fd < 0) throw std::runtime_error("cannot create socket");
  sockaddr_un address{};
  address.sun_family = AF_UNIX;
  std::copy(path.begin(), path.end(), address.sun_path);
  if (::connect(fd, reinterpret_cast<const sockaddr*>(&address), sizeof(address)) < 0) { ::close(fd); throw std::runtime_error("cannot connect socket"); }
  std::string text;
  char buffer[4096];
  for (;;) {
    const ssize_t got = ::read(fd, buffer, sizeof(buffer));
    if (got == 0) break;
    if (got < 0) { ::close(fd); throw std::runtime_error("socket read failed"); }
    text.append(buffer, static_cast<std::size_t>(got));
  }
  ::close(fd);
  return text;
}

class Driver final : public sc_core::sc_module {
 public:
  tlm_utils::simple_initiator_socket<Driver> initiator;
  Driver(sc_core::sc_module_name name, std::string program, std::string socket)
      : sc_core::sc_module(name), initiator("initiator"), program_(std::move(program)), socket_(std::move(socket)) { SC_THREAD(run); }
  int exit_code() const { return exit_code_; }
 private:
  std::string program_, socket_;
  int exit_code_ = 2;
  void transfer(bool write, std::uint64_t address, std::uint32_t& value) {
    tlm::tlm_generic_payload payload;
    payload.set_command(write ? tlm::TLM_WRITE_COMMAND : tlm::TLM_READ_COMMAND);
    payload.set_address(address);
    payload.set_data_ptr(reinterpret_cast<unsigned char*>(&value));
    payload.set_data_length(4);
    payload.set_streaming_width(4);
    payload.set_byte_enable_ptr(nullptr);
    payload.set_response_status(tlm::TLM_INCOMPLETE_RESPONSE);
    sc_core::sc_time delay = sc_core::SC_ZERO_TIME;
    initiator->b_transport(payload, delay);
    if (delay != sc_core::SC_ZERO_TIME) wait(delay);
    if (payload.get_response_status() != tlm::TLM_OK_RESPONSE) throw std::runtime_error("TLM transfer rejected");
  }
  static void put_word(std::vector<std::uint32_t>& words, std::size_t index, std::uint32_t value) { if (index >= words.size()) words.resize(index + 1U); words[index] = value; }
 public:
  void run() {
    try {
      const Parsed parsed = parse_program_text(socket_.empty() ? read_file(program_) : read_socket(socket_));
      std::uint32_t value = 2;
      transfer(true, 0x00100000ULL, value);
      for (std::size_t i = 0; i < parsed.data.size(); ++i) if (parsed.data[i] != 0U) { value = parsed.data[i]; transfer(true, static_cast<std::uint64_t>(i) * 4U, value); }
      for (unsigned stream = 0; stream < 2U; ++stream) {
        const auto& rows = parsed.rows[stream];
        const unsigned entry_base = static_cast<unsigned>(rows.size());
        std::vector<std::uint32_t> words(2U * 4096U, 0U);
        unsigned entry_cursor = entry_base;
        for (unsigned row_index = 0; row_index < rows.size(); ++row_index) {
          const auto& row = rows[row_index];
          const unsigned entry_offset = entry_cursor - entry_base;
          put_word(words, 2U * row_index, (row.mode << 17) | row.dst);
          put_word(words, 2U * row_index + 1U, (entry_offset << 16) | static_cast<unsigned>(row.entries.size()));
          for (const auto& entry : row.entries) { put_word(words, 2U * entry_cursor, (entry.tag << 17) | (static_cast<unsigned>(entry.operand) & 0x1ffffU)); put_word(words, 2U * entry_cursor + 1U, entry.value); ++entry_cursor; }
        }
        const std::uint64_t base = stream == 0U ? 0x00080000ULL : 0x00088000ULL;
        for (unsigned i = 0; i < entry_cursor * 2U; ++i) { value = words[i]; transfer(true, base + 4ULL * i, value); }
        value = 0; transfer(true, 0x00100008ULL + 12ULL * stream, value);
        value = static_cast<std::uint32_t>(rows.size()); transfer(true, 0x0010000cULL + 12ULL * stream, value);
        value = entry_base; transfer(true, 0x00100010ULL + 12ULL * stream, value);
      }
      value = 1; transfer(true, 0x00100000ULL, value);
      value = 0; transfer(false, 0x00100004ULL, value);
      if ((value & 2U) == 0U || (value & 4U) != 0U) throw std::runtime_error("device did not complete successfully");
      unsigned checkpoint = 0;
      for (;;) {
        value = 0; transfer(false, 0x00100030ULL, value); if (value == 0U) break;
        std::uint32_t duration = 0, digest0 = 0, digest1 = 0;
        transfer(false, 0x00100034ULL, duration); transfer(false, 0x00100038ULL, digest0); transfer(false, 0x0010003cULL, digest1);
        std::cout << "CKPT " << checkpoint++ << " " << duration << " " << std::hex;
        std::cout.width(8); std::cout.fill('0'); std::cout << digest0 << " "; std::cout.width(8); std::cout << digest1 << std::dec << "\n";
      }
      std::uint32_t total = 0, digest0 = 0, digest1 = 0;
      transfer(false, 0x00100028ULL, total); transfer(false, 0x00100020ULL, digest0); transfer(false, 0x00100024ULL, digest1);
      std::cout << "DONE " << total << " " << std::hex;
      std::cout.width(8); std::cout.fill('0'); std::cout << digest0 << " "; std::cout.width(8); std::cout << digest1 << std::dec << "\n";
      exit_code_ = 0;
    } catch (const std::exception& error) { std::cerr << "probe transport error: " << error.what() << '\n'; }
  }
};

struct Arguments { std::string program, socket; };
Arguments parse_arguments(int argc, char** argv) {
  Arguments result;
  for (int i = 1; i < argc; ++i) {
    const std::string argument(argv[i]);
    if (argument == "--socket") {
      if (i + 1 >= argc || !result.socket.empty()) throw std::runtime_error("usage: device_vp [PROGRAM] [--socket PATH]");
      result.socket = argv[++i];
    } else if (result.program.empty()) result.program = argument;
    else throw std::runtime_error("usage: device_vp [PROGRAM] [--socket PATH]");
  }
  if (result.program.empty() && result.socket.empty()) throw std::runtime_error("usage: device_vp [PROGRAM] [--socket PATH]");
  return result;
}
}  // namespace

int sc_main(int argc, char** argv) {
  try {
    const Arguments arguments = parse_arguments(argc, argv);
    DeviceVP device("device");
    Driver driver("driver", arguments.program, arguments.socket);
    driver.initiator.bind(device.sock);
    sc_core::sc_start(sc_core::sc_time(100, sc_core::SC_MS));
    return driver.exit_code();
  } catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 64; }
}

int main(int argc, char** argv) { return sc_core::sc_elab_and_sim(argc, argv); }
