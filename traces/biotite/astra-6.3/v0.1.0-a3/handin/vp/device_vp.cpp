#include "device_vp.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <deque>
#include <limits>
#include <utility>

namespace {
using Word = std::uint32_t;
using Address = std::uint64_t;

Word load32(const unsigned char* p) {
  return Word(p[0]) | (Word(p[1]) << 8) | (Word(p[2]) << 16) | (Word(p[3]) << 24);
}

void store32(unsigned char* p, Word value) {
  for (unsigned i = 0; i < 4; ++i) p[i] = static_cast<unsigned char>(value >> (8 * i));
}

constexpr unsigned kLimit = 2000000;
constexpr unsigned kPending = std::numeric_limits<unsigned>::max();

enum Mode : unsigned { Spmv, Update, Constant };

unsigned multiply_cycles(Word v) {
  const Word magnitude = (v >> 31) ? 0u - v : v;
  if (magnitude < 0x100u) return 1;
  if (magnitude < 0x10000u) return 2;
  if (magnitude < 0x1000000u) return 3;
  return 4;
}

struct Operation {
  Mode mode = Spmv;
  Word dst = 0, col = 0, value = 0, tag = 0;
  bool last = false;
  bool memory() const { return value && mode != Constant; }
  bool store() const { return last && mode != Update; }
};

struct Id {
  unsigned stream = 0, slot = 0;
};

struct Slot {
  Operation op;
  unsigned ready = kPending;
  Word operand = 0;
};

struct Store {
  Word dst, value;
  unsigned issued;
};

struct Stream {
  // A row header takes a CSR read of its own. An empty header produces
  // a complete operation without reading the entry SRAM.
  unsigned row = 0, rows = 0, base = 0, entry = 0, left = 0;
  Operation header;
  std::deque<Operation> fifo;
  std::array<Slot, 8> rob{};
  unsigned head = 0, used = 0;
  std::deque<Store> stores;
  unsigned store_port = 0;
  Word acc = 0;
  bool executing = false;
  unsigned finish = 0;
  Operation current;
  Word result = 0;
  bool done() const {
    return row == rows && !left && fifo.empty() && !used && !executing && stores.empty();
  }
};

struct Request {
  Id id;
  Word line;
  unsigned arrival;
};

struct Line {
  Word address = 0;
  bool valid = false, dirty = false;
  unsigned owner = 0, stamp = 0;
  std::array<Word, 4> words{};
  unsigned retry = 0, retry_until = 0;
};

struct Miss {
  bool valid = false, sent = false, prefetch = false;
  Word line = 0;
  unsigned allocated = 0, arrival = kPending;
  std::array<Id, 4> waiters{};
  unsigned count = 0;
  std::array<Word, 4> words{};
};

struct Stride {
  int previous = -1, stride = 0;
  unsigned confidence = 0;
};

struct Command {
  enum Source { Fill, WriteBack, Store0, Store1 } source;
  Word word;
  unsigned index, queued;
  unsigned bank() const { return word >> 15; }
  unsigned row() const { return (word >> 8) & 127; }
  bool burst() const { return source == Fill || source == WriteBack; }
};

struct Bank {
  int row = -1;
  unsigned last = 0;
};
}  // namespace

// The blocking START runs whole core edges. Each queue is changed only on
// acceptance. An outstanding request references its original private ROB slot.
struct DeviceVP::Execution {
  DeviceVP& device;
  unsigned now = 0, previous = 0;
  bool error = false;
  std::array<Stream, 2> streams{};
  std::deque<Request> gather;
  unsigned admit = 0, pair_order = 0, grant = 0;
  unsigned recent_line = kPending;
  std::array<unsigned, 2> starvation{};

  std::array<std::array<Line, 4>, 32> cache{};
  std::array<Line, 4> victims{};
  std::deque<Line> writebacks;
  std::array<Miss, 4> misses{};
  unsigned stamp = 0, next_update = 0, update_busy = 0;
  std::array<Stride, 8> training{};
  std::array<bool, 32> marked{};
  std::array<unsigned, 4> reservations{};
  unsigned debt = 0;

  std::array<Bank, 4> banks{};
  std::deque<Command> window;
  unsigned dram_free = 0, memory_turn = 2, refresh = 0;
  bool last_writeback = false;
  bool last_store = false;

  explicit Execution(DeviceVP& d) : device(d) {
    for (unsigned s = 0; s < 2; ++s) {
      auto& st = streams[s];
      st.row = d.stream_regs_[3 * s];
      const unsigned rows = d.stream_regs_[3 * s + 1];
      st.base = d.stream_regs_[3 * s + 2];
      if (st.row > 4096 || rows > 4096 - st.row || st.base > 4096) error = true;
      st.rows = st.row + rows;
    }
  }

  void fetch(unsigned s) {
    auto& st = streams[s];
    if (st.fifo.size() == 8) return;
    const auto& csr = device.csr_[s];
    if (!st.left) {
      if (st.row == st.rows) return;
      const unsigned p = 2 * st.row++;
      const Word lo = csr[p], hi = csr[p + 1];
      const unsigned mode = (lo >> 17) & 3;
      st.entry = st.base + (hi >> 16);
      st.left = hi & 0xffff;
      if (mode > Constant || st.entry + st.left > 4096 ||
          (mode == Update && (!st.left || (lo & 0x1ffff)))) {
        error = true;
        return;
      }
      st.header = {Mode(mode), lo & 0x1ffff, 0, 0, 0, !st.left};
      if (!st.left) st.fifo.push_back(st.header);
    } else {
      const unsigned p = 2 * st.entry++;
      Operation op = st.header;
      op.col = csr[p] & 0x1ffff;
      op.tag = (csr[p] >> 17) & 31;
      op.value = csr[p + 1];
      op.last = --st.left == 0;
      st.fifo.push_back(op);
    }
  }

  Slot& slot(Id id) { return streams[id.stream].rob[id.slot]; }

  // Wait for earlier row results before testing the forwarding buffer. An
  // older buffered version must not bypass a producer still in the ROB.
  bool producer(unsigned s, Word col) const {
    const auto& st = streams[s];
    for (unsigned i = st.used; i; --i) {
      const auto& x = st.rob[(st.head + i - 1) & 7];
      if (x.op.store() && x.op.dst == col) return true;
    }
    return st.executing && st.current.store() && st.current.dst == col;
  }

  void dispatch(unsigned space) {
    // Slots freed by arbitration become visible on the following edge. The
    // FIFO head and the next ROB index remain stable during backpressure.
    unsigned first = space >= 2 ? pair_order : admit;
    unsigned accepted = 0;
    if (!gather.empty() && !available(gather.front()) && space >= 2)
      first = admit;
    for (unsigned pass = 0; pass < 2; ++pass) {
      const unsigned s = first ^ pass;
      auto& st = streams[s];
      if (st.fifo.empty() || st.used == 8) continue;
      const auto op = st.fifo.front();
      const Id id{s, (st.head + st.used) & 7};
      Slot x;
      x.op = op;

      if (!op.memory()) {
        x.ready = now + 2;
        if (op.mode == Constant)
          x.operand = op.col | ((op.col & 0x10000) ? 0xfffe0000u : 0u);
      } else {
        if (producer(s, op.col)) continue;
        if (op.mode == Spmv) {
          for (auto it = st.stores.rbegin(); it != st.stores.rend(); ++it) {
            if (it->dst == op.col) {
              x.ready = now + 2;
              x.operand = it->value;
              break;
            }
          }
        }
        if (x.ready == kPending) {
          if (accepted == space) continue;
          gather.push_back({id, op.col >> 2, now});
          if (space == 1) admit = 1 - s;
          if (++accepted == 2) pair_order = 1 - first;
        }
      }
      slot(id) = x;
      ++st.used;
      st.fifo.pop_front();
    }
  }

  void execute(unsigned s) {
    auto& st = streams[s];
    if (!st.executing) {
      if (!st.used) return;
      const Slot& x = st.rob[st.head];
      if (x.ready > now) return;
      const auto op = x.op;
      st.current = op;
      st.executing = true;
      st.finish = now;
      if (op.mode == Update) {
        st.result = x.operand;
      } else {
        const Word product = x.operand * op.value;
        st.acc += product;
        st.result = op.last ? st.acc : product;
        if (op.value) st.finish += multiply_cycles(op.value) - 1 + unsigned(op.last);
      }
      st.head = (st.head + 1) & 7;
      --st.used;
    }
    if (st.finish > now) return;
    if (st.current.store()) {
      if (st.stores.size() == 4) return;
      const Word dst = st.current.dst;
      st.stores.push_back({dst, st.result, now});
      write_data(dst, st.result, s, false);
      st.acc = 0;
    }
    auto& digest = device.digest_[s];
    digest = ((digest << 5) | (digest >> 27)) ^ st.result;
    ++device.total_ops_;
    st.executing = false;
  }

  Line* lookup(Word line) {
    for (auto& l : cache[line & 31])
      if (l.valid && l.address == line) return &l;
    return nullptr;
  }

  void write_data(Word word, Word data, unsigned s, bool dirty) {
    // The architectural array is also the snoop image. Dirty lines still
    // require a write-back transfer when they leave the victim buffer.
    device.data_[word] = data;
    auto update = [&](Line& l) {
      l.words[word & 3] = data;
      l.owner = s;
      l.dirty |= dirty;
    };
    if (Line* l = lookup(word >> 2)) update(*l);
    for (auto& l : victims)
      if (l.valid && l.address == (word >> 2)) update(l);
    for (auto& m : misses)
      if (m.valid && m.line == (word >> 2)) m.words[word & 3] = data;
  }

  template <std::size_t N>
  Line& oldest(std::array<Line, N>& set) {
    Line* p = &set[0];
    for (auto& line : set) {
      if (!line.valid) return line;
      if (line.stamp < p->stamp) p = &line;
    }
    return *p;
  }

  bool install(const Miss& m) {
    auto& target = oldest(cache[m.line & 31]);
    if (target.valid) {
      auto& v = oldest(victims);
      if (v.valid && v.dirty) {
        if (writebacks.size() == 4) return false;
        writebacks.push_back(v);
      }
      v = target;
      v.stamp = ++stamp;
    }
    target = {m.line, true, false, 0, ++stamp, m.words};
    marked[m.line & 31] = m.prefetch;
    return true;
  }

  // A grant reads the cache word once. A later store cannot change a
  // completed operand waiting for an earlier slot to retire.
  void respond(Id id, unsigned ready) {
    auto& x = slot(id);
    const Word col = x.op.col;
    const auto& line = *lookup(col >> 2);
    x.operand = line.words[col & 3];
    if (x.op.mode == Update) {
      x.operand += x.op.value;
      write_data(col, x.operand, id.stream, true);
    }
    x.ready = ready;
  }

  void complete_fills() {
    for (auto& m : misses) {
      if (!m.valid || m.arrival > now) continue;
      const bool replacing = oldest(cache[m.line & 31]).valid;
      if (!install(m)) continue;
      if (m.count == m.waiters.size()) {
        auto& line = *lookup(m.line);
        unsigned users = 0;
        for (auto id : m.waiters) users |= 1u << id.stream;
        line.retry = now + (users == 3 ? 5 : 7);
        line.retry_until = now + (users == 3 ? 3 : 2);
      }
      // Moving the displaced line to a victim slot also uses the data port.
      unsigned delivery = now + 2 + unsigned(replacing);
      // A returning update batch reserves the atomic port for the data
      // beats and the final handoff to the miss allocator.
      const unsigned previous_batch = update_busy;
      unsigned updates = 0;
      for (unsigned i = 0; i < m.count; ++i) {
        const Id id = m.waiters[i];
        if (slot(id).op.mode == Update) {
          delivery = std::max(next_update, delivery);
          next_update = delivery + (i ? 2 : 1);
          ++updates;
          update_busy = std::max({delivery, now + 4, previous_batch + 2 * updates + 2});
        }
        respond(id, delivery);
      }
      if (m.prefetch) {
        for (auto& line : reservations)
          if (line == m.line + 1) line = 0;
      }
      m = {};
    }
  }

  Miss* inflight(Word line) {
    for (auto& m : misses) if (m.valid && m.line == line) return &m;
    return nullptr;
  }

  Miss* allocate(Word line, bool prefetch) {
    for (auto& m : misses) {
      if (m.valid) continue;
      m.valid = true;
      m.line = line;
      m.allocated = now;
      m.prefetch = prefetch;
      for (unsigned i = 0; i < 4; ++i) m.words[i] = device.data_[line * 4 + i];
      return &m;
    }
    return nullptr;
  }

  void train(const Request& req) {
    auto& tr = training[slot(req.id).op.tag & 7];
    const int delta = int(req.line) - tr.previous;
    if (delta && tr.previous >= 0 && tr.stride == delta && delta <= 32 && delta >= -32)
      ++tr.confidence;
    else tr.confidence = 0;
    tr.stride = delta;
    tr.previous = int(req.line);
    if (!tr.confidence || debt >= 6) return;
    const int candidate = tr.previous + delta * 4;
    if (candidate < 0 || candidate >= 32768 || lookup(candidate) || inflight(candidate)) return;
    for (const auto& v : victims)
      if (v.valid && v.address == Word(candidate)) return;
    for (auto& r : reservations) {
      if (r) continue;
      if (allocate(candidate, true)) {
        r = candidate + 1;
        debt = std::min(7u, debt + 2);
        tr.confidence = 0;
      }
      break;
    }
  }

  bool serve(const Request& req) {
    auto& x = slot(req.id);
    Line* line = lookup(req.line);
    bool victim = false;
    if (!line) {
      for (auto& v : victims) {
        if (!v.valid || v.address != req.line) continue;
        line = &oldest(cache[req.line & 31]);
        std::swap(*line, v);
        victim = true;
        break;
      }
    }
    if (line) {
      if (x.op.mode == Update && next_update > now + 5) return false;
      unsigned ready = now + (victim ? 7 : 5);
      if (x.op.mode == Spmv && line->retry) {
        ready = std::max(ready, line->retry);
        line->retry = ready + (req.arrival < line->retry_until ? 2 : 1);
      }
      if (x.op.mode == Update) next_update = ready + 2;
      line->stamp = ++stamp;
      if (marked[req.line & 31]) {
        marked[req.line & 31] = false;
        if (debt) --debt;
      }
      respond(req.id, ready);
      return true;
    }
    Miss* m = inflight(req.line);
    if (m && m->count == m->waiters.size()) return false;
    if (!m) {
      m = allocate(req.line, false);
      if (!m) return false;
      if (debt) --debt;
    }
    m->waiters[m->count++] = req.id;
    train(req);
    return true;
  }

  bool available(const Request& req) {
    // When a blocked request is bypassed, preserve the order of earlier
    // accesses to the same word within its stream, including atomics.
    const auto& op = slot(req.id).op;
    for (const auto& older : gather) {
      if (&older == &req) break;
      if (older.id.stream != req.id.stream || older.line != req.line) continue;
      const auto& prev = slot(older.id).op;
      if (prev.col == op.col && (op.mode == Update || prev.mode == Update)) return false;
    }
    if (op.mode == Update && next_update > now + 5) return false;
    if (lookup(req.line)) return true;
    for (const auto& v : victims)
      if (v.valid && v.address == req.line) return true;
    if (Miss* m = inflight(req.line)) return m->count < m->waiters.size();
    if (op.mode == Update && now + 2 < update_busy) return false;
    return std::any_of(misses.begin(), misses.end(), [](const Miss& m) { return !m.valid; });
  }

  void arbitrate() {
    if (gather.empty()) return;
    std::array<bool, 2> waiting{};
    for (const auto& r : gather) waiting[r.id.stream] = true;
    unsigned best = gather.size(), priority = 0;
    for (unsigned i = 0; i < gather.size(); ++i) {
      const auto& r = gather[i];
      const unsigned s = r.id.stream, age = now - r.arrival;
      if (!available(r)) continue;
      unsigned score = age * 4 + 2 * (r.line == recent_line);
      if (starvation[s] >= 8) score += 128;
      if (score > priority) { priority = score; best = i; }
    }
    if (best == gather.size()) return;
    const auto req = gather[best];
    bool used[2]{};
    if (serve(req)) {
      used[req.id.stream] = true;
      gather.erase(gather.begin() + best);
      grant = 1 - req.id.stream;
      recent_line = req.line;
      // Only a second read from the other requester can share this grant.
      if (slot(req.id).op.mode != Update) {
        for (auto it = gather.begin(); it != gather.end(); ++it) {
          if (it->id.stream != grant || it->line != req.line) continue;
          if (slot(it->id).op.mode != Update && available(*it)) {
            if (lookup(req.line)) {
              respond(it->id, slot(req.id).ready);
            } else if (!serve(*it)) break;
            used[grant] = true;
            gather.erase(it);
          }
          break;
        }
      }
    }
    for (unsigned i = 0; i < 2; ++i)
      starvation[i] = waiting[i] && !used[i] ? std::min(starvation[i] + 1, 255u) : 0;
  }

  void issue_command() {
    if (window.size() + unsigned(dram_free > now) >= 8) return;
    for (unsigned i = 0; i < 4; ++i) {
      const unsigned source = (memory_turn + i) & 3;
      if (source == Command::Fill) {
        unsigned index = 4;
        for (unsigned j = 0; j < 4; ++j) {
          const auto& m = misses[j];
          if (!m.valid || m.sent || now < m.allocated + 2) continue;
          if (index == 4 || m.allocated < misses[index].allocated ||
              (m.allocated == misses[index].allocated && !m.prefetch))
            index = j;
        }
        if (index == 4) continue;
        auto& m = misses[index];
        window.push_back({Command::Fill, m.line * 4, index, now});
        m.sent = true;
      } else if (source == Command::WriteBack) {
        if (writebacks.empty()) continue;
        window.push_back({Command::WriteBack, writebacks.front().address * 4, 0, now});
        writebacks.pop_front();
      } else {
        auto& st = streams[source - 2];
        if (st.stores.empty() || now < st.store_port || st.stores.front().issued + 2 > now)
          continue;
        window.push_back({Command::Source(source), st.stores.front().dst, 0, now});
        st.stores.pop_front();
        st.store_port = now + 2;
      }
      memory_turn = (source + 1) & 3;
      break;
    }
  }

  void memory_tick() {
    // Allow a refresh to wait for an idle command edge, but bound the
    // accumulated debt under continuous traffic.
    if (now % 1024 == 0) ++refresh;
    if (dram_free > now) return;
    if (refresh && (window.empty() || refresh >= 2)) {
      --refresh;
      banks = {};
      dram_free = now + 20;
      last_store = last_writeback = false;
      return;
    }
    for (auto& bank : banks) if (now - bank.last > 32) bank.row = -1;
    if (window.empty()) return;
    auto selected = window.begin();
    if (now - selected->queued < 32) {
      for (auto it = window.begin(); it != window.end(); ++it) {
        if (banks[it->bank()].row == int(it->row())) {
          selected = it;
          break;
        }
      }
    }
    const Command cmd = *selected;
    window.erase(selected);
    auto& bank = banks[cmd.bank()];
    const bool conflict = bank.row >= 0 && bank.row != int(cmd.row());
    const bool cold = bank.row < 0;
    unsigned latency = cmd.burst() ? 8 : 2;
    // While the data bus is serving other banks, an already queued
    // request can precharge and activate its own bank independently.
    const unsigned overlap = now - std::max(bank.last, cmd.queued);
    if (conflict) {
      const unsigned penalty = (last_store && !cmd.burst()) ? 9 : 6;
      const unsigned hidden = cmd.burst() ? 3 : penalty;
      latency += penalty - std::min(hidden, overlap);
    }
    if (cold) latency += 3 - std::min(now - cmd.queued, 3u);
    if (cmd.burst() && last_store && now == dram_free) latency += 1 + conflict;
    const bool writeback = cmd.source == Command::WriteBack;
    if (now == dram_free && writeback != last_writeback) ++latency;
    last_store = !cmd.burst();
    last_writeback = writeback;
    dram_free = now + latency;
    bank.row = cmd.row();
    bank.last = dram_free;
    if (cmd.source == Command::Fill) misses[cmd.index].arrival = dram_free + 5;
  }

  bool drained() const {
    if (!streams[0].done() || !streams[1].done() || !gather.empty() ||
        !window.empty() || !writebacks.empty() || now < dram_free) return false;
    for (const auto& m : misses) if (m.valid) return false;
    return true;
  }

  void run() {
    while (!error && !drained()) {
      if (now == kLimit) { error = true; break; }
      ++now;
      const unsigned space = 8 - gather.size();
      complete_fills();
      arbitrate();
      execute(0);
      execute(1);
      // A dual retirement may straddle a boundary. Both digests are sampled
      // at the end of the edge, including the operation over the boundary.
      if (device.total_ops_ / 128 > device.pending_checkpoints_.size()) {
        if (device.pending_checkpoints_.size() == 128) { error = true; break; }
        device.pending_checkpoints_.push_back(
            {now - previous, device.digest_[0], device.digest_[1]});
        previous = now;
      }
      issue_command();
      dispatch(space);
      fetch(0);
      fetch(1);
      memory_tick();
    }
  }
};

DeviceVP::DeviceVP(sc_core::sc_module_name name)
    : sc_core::sc_module(name), sock("sock") {
  sock.register_b_transport(this, &DeviceVP::b_transport);
}

void DeviceVP::reset_execution() {
  total_ops_ = last_cycles_ = status_ = 0;
  pending_checkpoints_.clear();
  checkpoint_shadow_ = {};
  digest_ = {};
}

void DeviceVP::execute_start() {
  reset_execution();
  status_ = 1;
  Execution execution(*this);
  execution.run();
  last_cycles_ = execution.now;
  status_ = execution.error ? 4 : 2;
}

bool DeviceVP::read_word(Address a, Word& value) {
  if (a < kCsr0Base) {
    value = data_[a / 4];
    return true;
  }
  if (a < kCsr1Base + 0x8000) {
    value = csr_[a >= kCsr1Base][(a & 0x7fff) / 4];
    return true;
  }
  if (a < kMmioBase || a >= kMmioEnd) return false;
  const unsigned offset = a - kMmioBase;
  if (offset >= 8 && offset <= 0x1c) {
    value = stream_regs_[(offset - 8) / 4];
    return true;
  }
  switch (offset) {
    case 0x04:
      value = status_ | (Word(pending_checkpoints_.size()) << 8);
      break;
    case 0x20: value = digest_[0]; break;
    case 0x24: value = digest_[1]; break;
    case 0x28: value = total_ops_; break;
    case 0x30:
      value = !pending_checkpoints_.empty();
      if (value) {
        checkpoint_shadow_ = pending_checkpoints_.front();
        pending_checkpoints_.pop_front();
      }
      break;
    case 0x34: value = checkpoint_shadow_.delta; break;
    case 0x38: value = checkpoint_shadow_.digest0; break;
    case 0x3c: value = checkpoint_shadow_.digest1; break;
    default: return false;
  }
  return true;
}

bool DeviceVP::write_word(Address a, Word value) {
  if (a < kCsr0Base) {
    data_[a / 4] = value;
  } else if (a < kCsr1Base + 0x8000) {
    csr_[a >= kCsr1Base][(a & 0x7fff) / 4] = value;
  } else if (a == kMmioBase) {
    if (value & 2) reset_execution();
    if (value & 1) execute_start();
  } else if (a >= kMmioBase + 8 && a <= kMmioBase + 0x1c) {
    stream_regs_[(a - kMmioBase - 8) / 4] = value;
  } else return false;
  return true;
}

void DeviceVP::b_transport(tlm::tlm_generic_payload& tx, sc_core::sc_time& delay) {
  const Address a = tx.get_address();
  auto* p = tx.get_data_ptr();
  tx.set_response_status(tlm::TLM_ADDRESS_ERROR_RESPONSE);
  if (!p || (a & 3) || tx.get_data_length() != 4 ||
      tx.get_streaming_width() != 4 || tx.get_byte_enable_ptr()) return;
  if (tx.is_read()) {
    Word value;
    if (!read_word(a, value)) return;
    store32(p, value);
  } else if (tx.is_write()) {
    const Word value = load32(p);
    if ((status_ & 1) && !(a == kMmioBase && (value & 2))) {
      if (a < kCsr1Base + 0x8000 || a == kMmioBase ||
          (a >= kMmioBase + 8 && a <= kMmioBase + 0x1c))
        tx.set_response_status(tlm::TLM_COMMAND_ERROR_RESPONSE);
      return;
    }
    if (!write_word(a, value)) return;
    if (a == kMmioBase && (value & 1))
      delay += sc_core::sc_time(10.0 * last_cycles_, sc_core::SC_NS);
  } else return;
  tx.set_response_status(tlm::TLM_OK_RESPONSE);
}
