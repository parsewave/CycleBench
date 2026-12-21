#include "device_vp.h"
#include <optional>
#include <utility>
#include <vector>

static_assert(SC_VERSION_MAJOR == 3 && SC_VERSION_MINOR == 0 && SC_VERSION_PATCH == 3,
              "This target uses SystemC 3.0.3");

namespace engine {
using Word = std::uint32_t;
using Data = std::array<Word, 131072>;
using Sram = std::array<Word, 8192>;

// Geometry, in the units carried between the stages.
constexpr int FifoDepth = 8, RobDepth = 8, StoreDepth = 4, GatherDepth = 8;
constexpr int Sets = 32, Ways = 4, LineWords = 4, MissSlots = 4, Waiters = 4;
constexpr int Victims = 4, Writebacks = 4, TrainRows = 8, Reservations = 4, MaxDebt = 7;
constexpr int Banks = 4, Window = 8, Interval = 128, CycleLimit = 2000000;
constexpr int Lines = 131072 / LineWords;

// Early exit, urgency, fairness and training. All cycle gaps below are
// inclusive deadlines: an event on c permits the next one on c + gap.
constexpr int BitsPerStep = 8;     // magnitude bits consumed by an active MAC edge
constexpr int StoreHigh = 3;       // urgent stream occupancy
constexpr int Promote = 12;        // resident gather age
constexpr int Starve = 4;          // eligible grants lost by one stream
constexpr int WriteHigh = 3;       // enter write-back pressure
constexpr int WriteLow = 1;        // leave write-back pressure
constexpr int StrideBits = 4;      // signed line difference in a history row
constexpr int Confidence = 2;      // consecutive matching deltas before prediction
constexpr int Saturation = 3;      // tolerate a single in-range outlier here
constexpr int LossCost = 3;        // peer discards an unused prefetch
constexpr int Credit = 1;          // one useful hit, merged fill or demand miss

// Bank constraints, shared command/data bus, scheduling and refresh.
constexpr int Rcd = 3;             // ACT to first column
constexpr int Rp = 3;              // PRE to ACT (also PREA to REF)
constexpr int Ras = 7;             // ACT to PRE
constexpr int Rtp = 2;             // RD to PRE
constexpr int Wr = 3;              // write data to PRE
constexpr int Ccd = 2;             // column to column
constexpr int Rtw = 3;             // RD to WR
constexpr int Wtr = 4;             // WR to RD
constexpr int Rrd = 2;             // ACT to ACT
constexpr int Faw = 16;            // four-activate window
constexpr int ReadLat = 3;         // RD to returned data
constexpr int WriteLat = 2;        // WR to committed data
constexpr int AgeLimit = 16;       // promotion since request acceptance
constexpr int IdleClose = 32;      // idle since ACT or column
constexpr int RefPeriod = 1024;    // edges per all-bank refresh obligation
constexpr int RefLimit = 2;        // obligations forcing a drain
constexpr int RefBusy = 12;        // REF to foreground command

struct Store { int address; Word value; };
struct Gather {
  int stream, rob, address, tag;
  bool last, update;
  Word amount;
  int line() const { return address / LineWords; }
  int offset() const { return address % LineWords; }
};
struct Reply { int rob; Word value; };
struct Feedback {
  bool accepted = false, popStore = false, lockStore = false;
  std::optional<Reply> reply;
};

// One private CSR reader, retirement pipe and store FIFO per stream.
struct Stream {
  enum Mode { Spmv, Update, Immediate };
  struct Op {
    Mode mode;
    int dest, operand, tag;
    Word value;
    bool last;
  };
  struct Slot { Op op; int id; std::optional<Word> x; };
  struct Multiply { int left = 0, dest = 0; bool last = false; Word product = 0; } mac;

  const Sram& ram;
  int header, rows, base, entry = 0, remaining = 0, destination = 0;
  Mode mode = Spmv;
  enum Read { None, Header, Element, Final } pending = None;
  int index = 0, tail = 0;
  std::deque<Op> fifo;
  std::deque<Slot> rob;
  std::deque<Store> stores;
  std::optional<Gather> offer;
  bool locked = false, commit = false;
  Word sum = 0, digest = 0;

  Stream(const Sram& image, const Word* cfg)
      : ram(image), header(cfg[0]), rows(cfg[1]), base(cfg[2]) {}

  bool done() const {
    return !rows && !remaining && pending == None && fifo.empty() && rob.empty()
        && !mac.left && !commit && stores.empty();
  }

  // Reserve FIFO space before returning the prior read or popping a dispatch.
  void fetch() {
    const bool space = fifo.size() + (pending != None) < FifoDepth;
    if (pending != None) {
      const Word lo = ram[2 * index], hi = ram[2 * index + 1];
      if (pending == Header) {
        mode = Mode((lo >> 17) & 3);
        destination = lo & 0x1ffff;
        remaining = hi & 0xffff;
        entry = base + (hi >> 16);
        if (!remaining) fifo.push_back({mode, destination, 0, 0, 0, true});
      } else {
        fifo.push_back({mode, destination, int(lo & 0x1ffff), int((lo >> 17) & 31),
                        hi, pending == Final});
      }
      pending = None;
    }
    if (!space) return;
    if (remaining) {
      index = entry++ % 4096;
      pending = --remaining ? Element : Final;
    } else if (rows) {
      --rows;
      index = header++ % 4096;
      pending = Header;
    }
  }

  bool producing(int address) const {
    if ((commit || (mac.left && mac.last)) && mac.dest == address) return true;
    for (const auto& h : rob)
      if (h.op.mode != Update && h.op.last && h.op.dest == address) return true;
    return false;
  }

  // Consult all pre-edge producers, even one that commits or drains now.
  std::optional<Slot> dispatch(int stream, bool accepted) {
    if (accepted) offer.reset();
    if (offer || fifo.empty() || rob.size() == RobDepth) return {};
    const Op& op = fifo.front();
    Slot slot{op, tail, 0u};
    if (!op.value) return slot;  // zero skip also implements empty row close
    if (op.mode == Immediate) {
      slot.x = Word(op.operand ^ 0x10000) - 0x10000u;
      return slot;
    }
    if (producing(op.operand)) return {};
    for (auto it = stores.rbegin(); it != stores.rend(); ++it) {
      if (it->address != op.operand) continue;
      if (op.mode == Update) return {};
      slot.x = it->value;
      return slot;
    }
    slot.x.reset();
    offer = Gather{stream, tail, op.operand, op.tag, op.last, op.mode == Update, op.value};
    return slot;
  }

  static int iterations(Word value) {
    Word magnitude = value >> 31 ? 0u - value : value;
    int steps = 1;
    while ((magnitude >>= BitsPerStep) != 0) ++steps;
    return steps;
  }

  Word close(int dest) {
    stores.push_back({dest, sum});
    commit = false;
    return std::exchange(sum, 0u);
  }

  // An engaged optional is a retirement, including a result of zero.
  std::optional<Word> execute() {
    if (commit) {
      if (stores.size() == StoreDepth) return {};
      return close(mac.dest);
    }
    if (!mac.left) {
      if (rob.empty() || !rob.front().x) return {};
      const auto [op, id, x] = rob.front();
      const bool zeroClose = !op.value && op.last && op.mode != Update;
      if (zeroClose && stores.size() == StoreDepth) return {};
      rob.pop_front();
      if (zeroClose) return close(op.dest);
      if (!op.value) return 0u;
      if (op.mode == Update) return *x;
      mac = {iterations(op.value), op.dest, op.last, op.value * *x};
    }
    if (--mac.left) return {};
    sum += mac.product;
    if (!mac.last) return mac.product;
    commit = true;
    return {};
  }

  bool step(int stream, const Feedback& feedback) {
    auto next = dispatch(stream, feedback.accepted);
    fetch();
    auto result = execute();
    if (feedback.lockStore) locked = true;
    if (feedback.popStore) {
      stores.pop_front();
      locked = false;
    }
    if (feedback.reply) {
      for (auto& slot : rob)
        if (slot.id == feedback.reply->rob) slot.x = feedback.reply->value;
    }
    if (next) {
      rob.push_back(*next);
      tail = (tail + 1) % RobDepth;
      fifo.pop_front();
    }
    if (result) digest = ((digest << 5) | (digest >> 27)) ^ *result;
    return result.has_value();
  }
};

struct Beat {
  int address, id;
  Word data;
  bool write;
  int bank() const { return address >> 15; }
  int row() const { return (address >> 8) & 127; }
};

// One command per edge. A queued request can first propose PRE or ACT,
// and leaves the window only when its column command actually issues.
struct Memory {
  struct Bank {
    int row = -1, opened = -CycleLimit, closed = -CycleLimit;
    int read = -CycleLimit, written = -CycleLimit, active = -CycleLimit;
    bool canClose(int c) const {
      return c >= std::max({opened + Ras, read + Rtp, written + Wr});
    }
    void close(int c) { row = -1; closed = c; }
  };
  struct Transfer { Beat beat; int due; };
  struct Request { Beat beat; int arrival; };
  std::array<Bank, Banks> banks{};
  std::deque<int> activates;
  std::deque<Transfer> bus;
  std::vector<Request> queue;
  int lastRead = -CycleLimit, lastWrite = -CycleLimit, lastDue = -CycleLimit;
  int refreshed = -CycleLimit, debt = 0;
  bool draining = false;

  bool empty() const { return queue.empty() && bus.empty(); }
  bool ready() const { return queue.size() < Window; }

  enum Command { Blocked, Open, Close, Column };
  Command proposal(const Beat& beat, int c) const {
    const Bank& b = banks[beat.bank()];
    if (b.row < 0) {
      if (c < b.closed + Rp) return Blocked;
      if (!activates.empty() && c < activates.back() + Rrd) return Blocked;
      if (activates.size() == 4 && c < activates.front() + Faw) return Blocked;
      return Open;
    }
    if (beat.row() != b.row) return b.canClose(c) ? Close : Blocked;
    if (bus.size() == Window || c < b.opened + Rcd ||
        c < std::max(lastRead, lastWrite) + Ccd) return Blocked;
    if (beat.write) return c >= lastRead + Rtw && c + WriteLat > lastDue ? Column : Blocked;
    return c >= lastWrite + Wtr && c + ReadLat > lastDue ? Column : Blocked;
  }

  // Forced refresh can interrupt a nonempty request window. Deferred
  // refresh uses idle time. A queued request survives PREA and recovery.
  bool refresh(int c) {
    if (c % RefPeriod == 0) ++debt;
    if (c < refreshed + RefBusy) return true;
    draining |= debt >= RefLimit || (debt && queue.empty() && c > lastDue);
    if (!draining) return false;
    if (c <= lastDue) return true;
    bool open = false, clear = true;
    for (const auto& b : banks) {
      if (b.row >= 0 && !b.canClose(c)) return true;
      open |= b.row >= 0;
      clear &= c >= b.closed + Rp;
    }
    if (open) {
      for (auto& b : banks) if (b.row >= 0) b.close(c);
    } else if (clear) {
      refreshed = c;
      --debt;
      draining = false;
    }
    return true;
  }

  void command(int c) {
    if (refresh(c)) return;
    bool pending[Banks]{};
    int rank = 3, reserved = -1;
    auto chosen = queue.end();
    Command action = Blocked;
    for (auto it = queue.begin(); it != queue.end(); ++it) {
      const Beat& beat = it->beat;
      pending[beat.bank()] = true;
      if (beat.bank() == reserved) continue;
      const bool aged = c >= it->arrival + AgeLimit;
      if (it == queue.begin() && aged) reserved = beat.bank();
      if (std::any_of(queue.begin(), it, [&](const Request& older) {
            return older.beat.address == beat.address;
          })) continue;
      const Command cmd = proposal(beat, c);
      const int priority = aged ? 0 : cmd == Column ? 1 : 2;
      if (cmd != Blocked && priority < rank) {
        chosen = it;
        action = cmd;
        rank = priority;
      }
    }
    if (chosen == queue.end()) {
      for (int k = 0; k < Banks; ++k) {
        auto& b = banks[k];
        if (b.row >= 0 && !pending[k] && c >= b.active + IdleClose && b.canClose(c)) {
          b.close(c);
          break;
        }
      }
      return;
    }
    const Beat beat = chosen->beat;
    auto& b = banks[beat.bank()];
    if (action == Open) {
      b.row = beat.row();
      b.opened = b.active = c;
      activates.push_back(c);
      if (activates.size() > 4) activates.pop_front();
    } else if (action == Close) {
      b.close(c);
    } else {
      b.active = c;
      if (beat.write) {
        lastWrite = c;
        lastDue = b.written = c + WriteLat;
      } else {
        lastRead = b.read = c;
        lastDue = c + ReadLat;
      }
      bus.push_back({beat, lastDue});
      queue.erase(chosen);
    }
  }

  // The data edge precedes the registered acknowledgement by one edge.
  std::optional<Beat> step(int c, Data& data, const std::optional<Beat>& request) {
    const bool accept = ready();
    command(c);
    if (request && accept) queue.push_back({*request, c});
    std::optional<Beat> ack;
    if (!bus.empty() && bus.front().due < c) {
      ack = bus.front().beat;
      bus.pop_front();
    }
    if (!bus.empty() && bus.front().due == c) {
      auto& beat = bus.front().beat;
      if (beat.write) data[beat.address] = beat.data;
      else beat.data = data[beat.address];
    }
    return ack;
  }
};

// A prediction carries its training stream along both registered stages.
// The owner stays attached if the second stage waits for an MSHR.
struct Predictor {
  struct History { int key = -1, last = 0, stride = 0, matches = 0; };
  struct Prediction { int line = -1, owner = 0; };
  struct Events {
    std::optional<Gather> miss;
    bool cancel = false, grant = false, peer = false, merged = false;
    int evicted = -1, used = -1, returned = -1;
  };
  std::array<History, TrainRows> table{};
  Prediction next;
  std::array<Prediction, Reservations> slots{};
  std::array<int, Sets> marks;
  int waiting = -1, debt = 0;
  bool training = false;

  Predictor() { marks.fill(-1); }
  bool empty() const {
    return !training && std::all_of(slots.begin(), slots.end(),
                                    [](Prediction p) { return p.line < 0; });
  }
  Prediction train(const Gather& g) {
    const int key = g.stream * 32 + g.tag;
    auto& h = table[key % TrainRows];
    const int delta = g.line() - h.last;
    const int limit = 1 << (StrideBits - 1);
    if (key != h.key || !delta || delta < -limit || delta >= limit) {
      h = {key, g.line(), 0, 0};
      return {};
    }
    h.last = g.line();
    if (h.stride == delta) {
      h.matches = std::min(Saturation, h.matches + 1);
      if (h.matches >= Confidence) return {h.last + delta, g.stream};
    } else if (h.matches == Saturation) {
      --h.matches;
    } else {
      h.stride = delta;
      h.matches = 1;
    }
    return {};
  }

  void step(const Events& e) {
    // Test duplicates and capacity against the old reservations.
    bool held = waiting >= 0 && !e.cancel && !e.grant;
    int reserve = -1;
    if (!held && !debt && next.line >= 0 && next.line < Lines) {
      for (int i = 0; i < Reservations; ++i) {
        if (slots[i].line == next.line) { reserve = -1; break; }
        if (reserve < 0 && slots[i].line < 0) reserve = i;
      }
    }
    if (e.cancel) slots[waiting] = {};
    if (!held) waiting = reserve;
    if (reserve >= 0) slots[reserve] = next;

    int balance = debt;
    if (e.evicted >= 0) {
      auto& mark = marks[e.evicted % Sets];
      if (e.peer && mark == e.evicted) balance += LossCost;
      if (!e.peer || mark == e.evicted) mark = -1;
    }
    if (e.used >= 0 && marks[e.used % Sets] == e.used) {
      marks[e.used % Sets] = -1;
      balance -= Credit;
    }
    if (e.returned >= 0) {
      const int line = slots[e.returned].line;
      marks[line % Sets] = e.merged ? -1 : line;
      slots[e.returned] = {};
      if (e.merged) balance -= Credit;
    }
    training = e.miss.has_value();
    if (training) balance -= Credit;
    debt = std::clamp(balance, 0, MaxDebt);
    next = training ? train(*e.miss) : Prediction{};
  }
};

using Streams = std::array<Stream, 2>;
using Responses = std::array<Feedback, 2>;
bool buffered(const Streams& pipes, int line) {
  for (const auto& p : pipes)
    for (const auto& b : p.stores) if (b.address / LineWords == line) return true;
  return false;
}

enum Source { L1, InFlight, Victim, Writeback, Cold };
struct Location { Source source; int index; };
struct Issue {
  std::optional<Gather> primary, partner;
  Location hit{Cold, -1};
  bool demandWaiting = false;
};
struct Port {
  int fill = -1, snoop = -1, freeMiss = -1;
  bool available = false;
};

struct Cache {
  using Words = std::array<Word, LineWords>;
  struct Line {
    int line = -1, owner = 0;
    bool dirty = false;
    Words words{};
  };
  struct Miss {
    int line = -1, owner = 0, token = -1, sent = 0;
    unsigned received = 0;
    Words words{};
    std::vector<Gather> wait;
    bool active() const { return line >= 0; }
    bool free() const { return !active() && wait.empty(); }
    bool pure() const { return token >= 0 && wait.empty(); }
    bool update() const { return !wait.empty() && wait.front().update; }
  };
  static constexpr unsigned AllWords = (1u << LineWords) - 1;
  std::array<Line, Sets * Ways> l1{};
  std::array<unsigned, Sets> tree{};
  std::array<Line, Victims> victims{};
  int nextVictim = 0, snoopTurn = 0;
  std::array<Miss, MissSlots> misses{};
  std::deque<Line> wb;
  int wbHead = 0, wbSent = 0;
  unsigned wbAck = 0;
  bool pressure = false;

  // Direct responses can overlap another read. Only a second port cycle
  // for an eviction, swap, update or WB forward excludes the next lookup.
  enum Phase { Idle, Install, Swap, Modify, Forward } phase = Idle;
  int installing = -1, way = -1, swapSlot = -1;
  Gather modifying{};
  std::array<std::optional<Reply>, 2> direct{};
  int client = -1, pinned = -1, turn = 0;

  int replacement(int line) const {
    const int first = (line % Sets) * Ways;
    for (int w = 0; w < Ways; ++w) if (l1[first + w].line < 0) return first + w;
    const unsigned bits = tree[line % Sets], half = bits & 1;
    return first + 2 * half + ((bits >> (1 + half)) & 1);
  }
  void touch(int k, int stream) {
    // Root points at the half to evict. Its child points at the way.
    const int w = k % Ways;
    const unsigned child = 2u << (w / 2);
    auto& bits = tree[k / Ways];
    bits = (bits & ~(1u | child)) | (w < 2) | (w % 2 ? 0 : child);
    l1[k].owner = stream;
  }
  Location lookup(int line) const {
    const int first = (line % Sets) * Ways;
    for (int k = first; k < first + Ways; ++k) if (l1[k].line == line) return {L1, k};
    for (int k = 0; k < MissSlots; ++k) if (misses[k].line == line) return {InFlight, k};
    for (int k = 0; k < Victims; ++k) if (victims[k].line == line) return {Victim, k};
    for (int k = 0; k < int(wb.size()); ++k) if (wb[k].line == line) return {Writeback, k};
    return {Cold, -1};
  }
  bool eligible(const Gather& g, Location hit, int freeMiss) const {
    switch (hit.source) {
      case InFlight: {
        const auto& m = misses[hit.index];
        return !g.update && !m.update() && m.wait.size() < Waiters;
      }
      case Writeback: return !g.update;
      case Cold:
        return freeMiss >= 0 && !(pressure && victims[nextVictim].line >= 0 &&
                                  l1[replacement(g.line())].dirty);
      default: return true;
    }
  }

  // First choose an install (demand before pure prefetch), then a store
  // snoop. Gather arbitration sees this decision and the same old directory.
  Port select(const Streams& pipes, Responses& back) const {
    Port port;
    for (int i = 0; i < MissSlots; ++i) {
      const auto& m = misses[i];
      if (port.freeMiss < 0 && m.free()) port.freeMiss = i;
      if (!m.active() || m.received != AllWords || phase != Idle) continue;
      if (wb.size() == Writebacks && victims[nextVictim].dirty &&
          l1[replacement(m.line)].line >= 0) continue;
      if (port.fill < 0 || (misses[port.fill].pure() && !m.pure())) port.fill = i;
    }
    if (phase == Install) port.fill = installing;
    for (int s : {snoopTurn, 1 - snoopTurn}) {
      const auto& p = pipes[s];
      if (p.locked || p.stores.empty()) continue;
      const Source src = lookup(p.stores.front().address / LineWords).source;
      back[s].lockStore = src == Cold;
      if ((src == L1 || src == Victim) && phase == Idle && port.fill < 0 && port.snoop < 0)
        port.snoop = s;
    }
    port.available = phase == Idle && port.fill < 0 && port.snoop < 0;
    return port;
  }

  void respond(Responses& back) {
    for (int s = 0; s < 2; ++s) back[s].reply = direct[s];
    direct = {};
    for (auto& m : misses) {
      if (m.active() || m.wait.empty()) continue;
      for (auto it = m.wait.begin(); it != m.wait.end();) {
        auto& out = back[it->stream].reply;
        if (out) { ++it; continue; }
        out = Reply{it->rob, m.words[it->offset()]};
        it = m.wait.erase(it);
      }
    }
  }

  // RR order is fill, write-back, store 0, store 1. Pin both the client
  // and fill index on refusal. The selected producer retains its beat.
  std::optional<Beat> request(bool ready, const Streams& pipes, Responses& back) {
    if (client < 0) {
      pinned = -1;
      for (int i = 0; i < MissSlots; ++i)
        if (misses[i].active() && misses[i].sent < LineWords) { pinned = i; break; }
      unsigned mask = (pinned >= 0) | ((!wb.empty() && wbSent < LineWords) << 1);
      unsigned urgent = 0;
      for (int s = 0; s < 2; ++s) if (pipes[s].locked) {
        mask |= 4u << s;
        if (pipes[s].stores.size() >= StoreHigh) urgent |= 4u << s;
      }
      if (wb.size() == Writebacks && (mask & 2)) mask = 2;
      else if (pressure && (mask & 3)) mask &= 3;
      else if (urgent) mask = urgent;
      if (!mask) return {};
      client = turn;
      while (!(mask & (1u << client))) client = (client + 1) % 4;
    }
    Beat beat{};
    if (!client) {
      auto& m = misses[pinned];
      beat = {m.line * LineWords + m.sent, pinned, 0, false};
      if (ready) ++m.sent;
    } else if (client == 1) {
      const auto& b = wb.front();
      beat = {b.line * LineWords + wbSent, 8 + wbHead, b.words[wbSent], true};
      if (ready) ++wbSent;
    } else {
      const auto& b = pipes[client - 2].stores.front();
      beat = {b.address, 10 + client, b.value, true};
      back[client - 2].popStore = ready;
    }
    if (ready) {
      turn = (client + 1) % 4;
      client = -1;
    }
    return beat;
  }
  void acknowledge(const Beat& b) {
    const int offset = b.address % LineWords;
    if (!b.write) {
      auto& m = misses[b.id];
      m.words[offset] = b.data;
      m.received |= 1u << offset;
    } else if (b.id == 8 + wbHead) {
      wbAck |= 1u << offset;
      if (wbAck == AllWords) {
        wb.pop_front();
        wbHead = (wbHead + 1) % Writebacks;
        wbSent = wbAck = 0;
      }
    }
  }

  void install(int index, Predictor::Events& ev) {
    auto& m = misses[index];
    const int k = replacement(m.line);
    const bool evict = l1[k].line >= 0;
    if (evict && phase != Install) {
      installing = index;
      phase = Install;
      return;
    }
    int owner = m.owner;
    if (m.token >= 0) {
      ev.returned = m.token;
      ev.merged = !m.wait.empty();
      if (ev.merged) owner = m.wait.front().stream;
    }
    if (evict) {
      ev.evicted = l1[k].line;
      ev.peer = l1[k].owner != owner;
      auto& slot = victims[nextVictim];
      if (slot.dirty) wb.push_back(slot);
      slot = l1[k];
      nextVictim = (nextVictim + 1) % Victims;
    }
    if (m.update()) m.words[m.wait.front().offset()] += m.wait.front().amount;
    l1[k] = {m.line, owner, m.update(), m.words};
    touch(k, owner);
    m.line = -1;  // retained data serves the waiters independently of L1
    phase = Idle;
  }

  void finishHit(Predictor::Events& ev) {
    if (phase != Forward) {
      auto& line = l1[way];
      if (phase == Swap) {
        ev.evicted = line.line;
        ev.peer = line.owner != modifying.stream;
        std::swap(line, victims[swapSlot]);
      } else {
        ev.used = line.line;
      }
      if (modifying.update) {
        line.words[modifying.offset()] += modifying.amount;
        line.dirty = true;
      }
      touch(way, modifying.stream);
    }
    phase = Idle;
  }
  void hit(const Issue& issue, Predictor::Events& ev) {
    const auto& g = *issue.primary;
    const auto [source, k] = issue.hit;
    if (source == InFlight) {
      misses[k].wait.push_back(g);
      return;
    }
    const Line& line = source == L1 ? l1[k] : source == Victim ? victims[k] : wb[k];
    direct[g.stream] = Reply{g.rob, line.words[g.offset()] + (g.update ? g.amount : 0u)};
    if (issue.partner) {
      const auto& p = *issue.partner;
      direct[p.stream] = Reply{p.rob, line.words[p.offset()]};
    }
    if (source == L1 && !g.update) {
      touch(k, g.stream);
      ev.used = g.line();
    } else {
      modifying = g;
      way = source == L1 ? k : replacement(g.line());
      swapSlot = k;
      phase = source == Victim ? Swap : source == L1 ? Modify : Forward;
    }
  }

  void service(Port port, const Issue& issue, const Streams& pipes,
               Responses& back, Predictor& pref, const std::optional<Beat>& ack) {
    Predictor::Events ev;
    if (issue.primary && issue.hit.source == Cold) ev.miss = issue.primary;
    if (pref.waiting >= 0) {
      const int line = pref.slots[pref.waiting].line;
      ev.cancel = lookup(line).source != Cold || buffered(pipes, line) ||
                  (issue.primary && issue.primary->line() == line);
      ev.grant = !ev.cancel && !ev.miss && !issue.demandWaiting && port.freeMiss >= 0;
    }
    respond(back);
    if (port.fill >= 0) {
      install(port.fill, ev);
    } else if (phase != Idle) {
      finishHit(ev);
    } else if (port.snoop >= 0) {
      const int s = port.snoop;
      const auto& b = pipes[s].stores.front();
      const auto [source, k] = lookup(b.address / LineWords);
      auto& line = source == L1 ? l1[k] : victims[k];
      line.words[b.address % LineWords] = b.value;
      line.dirty = true;
      back[s].popStore = true;
      snoopTurn = 1 - s;
    } else if (issue.primary && !ev.miss) {
      hit(issue, ev);
    }
    // Capture WB snoops before releasing a just-acknowledged entry.
    if (ack) acknowledge(*ack);
    if (ev.miss || ev.grant) {
      auto& m = misses[port.freeMiss];
      m = Miss{};
      if (ev.miss) {
        m.line = ev.miss->line();
        m.owner = ev.miss->stream;
        m.wait.push_back(*ev.miss);
      } else {
        m.token = pref.waiting;
        m.line = pref.slots[m.token].line;
        m.owner = pref.slots[m.token].owner;
      }
    }
    if (wb.size() >= WriteHigh) pressure = true;
    else if (wb.size() <= WriteLow) pressure = false;
    pref.step(ev);
  }
};

// The vector itself is the age order. Equal keys keep the older entry.
// Physical slot numbers cannot break a tie.
struct Scheduler {
  struct Resident { Gather g; int arrival; };
  std::vector<Resident> queue;
  int admit = 0, turn = 0, recent = -1;
  int lost[2]{};

  using Priority = std::array<int, 5>;
  Priority priority(const Resident& r, Source source, int c) const {
    const Gather& g = r.g;
    const bool cold = source == Cold, peer = g.stream != turn;
    if (c > r.arrival + Promote) return {0}; // age zero on first resident edge
    if (lost[g.stream] >= Starve) return {1, cold, !g.last};
    if (!cold) return {2, g.line() != recent, !g.last, source, peer};
    return {g.last ? 3 : 4, peer};
  }

  Issue step(int c, const Streams& pipes, Responses& back, const Cache& cache, Port port) {
    const int size = int(queue.size()), spaces = GatherDepth - size;
    Issue issue;
    bool eligible[2]{}, live[GatherDepth]{};
    Priority best{5};
    int primary = -1, partner = -1;
    for (int i = 0; i < size; ++i) {
      const auto& g = queue[i].g;
      const auto hit = cache.lookup(g.line());
      if (!cache.eligible(g, hit, port.freeMiss) || buffered(pipes, g.line())) continue;
      if (std::any_of(queue.begin(), queue.begin() + i, [&](const Resident& r) {
            return r.g.address == g.address && (g.update || r.g.update);
          })) continue;
      live[i] = eligible[g.stream] = true;
      if (hit.source == Cold) issue.demandWaiting = true;
      const auto key = priority(queue[i], hit.source, c);
      if (port.available && key < best) {
        best = key;
        primary = i;
        issue.primary = g;
        issue.hit = hit;
      }
    }
    if (issue.primary) {
      const auto& g = *issue.primary;
      turn = 1 - g.stream;
      recent = g.line();
      if (issue.hit.source == L1 && !g.update) {
        for (int i = 0; i < size; ++i) {
          const auto& p = queue[i].g;
          if (live[i] && p.stream == turn && !p.update && p.line() == recent) {
            partner = i;
            issue.partner = p;
            break;
          }
        }
      }
      lost[g.stream] = 0;
      if (partner >= 0) lost[turn] = 0;
      else if (eligible[turn]) lost[turn] = std::min(Starve, lost[turn] + 1);
      if (partner > primary) queue.erase(queue.begin() + partner);
      queue.erase(queue.begin() + primary);
      if (partner >= 0 && partner < primary) queue.erase(queue.begin() + partner);
    }

    // No same-edge recycling, even when both reads coalesced.
    const int first = admit;
    int count = 0;
    for (int s : {first, 1 - first}) {
      if (count == spaces || !pipes[s].offer) continue;
      queue.push_back({*pipes[s].offer, c});
      back[s].accepted = true;
      ++count;
      if (spaces == 1) admit = 1 - s;
    }
    if (count == 2) admit = 1 - first;
    return issue;
  }
};

// The sole time base is c, the active edge after START. Each step resolves
// old-state choices before freeing any entry visible to those choices.
struct Engine {
  Data& data;
  Streams pipes;
  Scheduler scheduler;
  Cache cache;
  Predictor predictor;
  Memory memory;
  int total = 0;

  Engine(Data& mem, const Sram& s0, const Sram& s1, const Word* cfg)
      : data(mem), pipes{Stream(s0, cfg), Stream(s1, cfg + 3)} {}

  bool step(int c) {
    Responses back{};
    const auto port = cache.select(pipes, back);
    const auto issue = scheduler.step(c, pipes, back, cache, port);
    const auto beat = cache.request(memory.ready(), pipes, back);
    const bool drained = pipes[0].done() && pipes[1].done() && cache.wb.empty() &&
                         !beat && memory.empty() && predictor.empty();
    const auto ack = memory.step(c, data, beat);
    cache.service(port, issue, pipes, back, predictor, ack);
    for (int s = 0; s < 2; ++s) total += pipes[s].step(s, back[s]);
    return drained;
  }
};
}  // namespace engine

DeviceVP::DeviceVP(sc_core::sc_module_name name) : sc_module(name), sock("sock") {
  sock.register_b_transport(this, &DeviceVP::b_transport);
}

void DeviceVP::clear_execution() {
  status_ = total_ = 0;
  digest_ = {};
  checkpoints_.clear();
  shadow_ = {};
}

unsigned DeviceVP::execute_start() {
  clear_execution();
  status_ = 1;
  engine::Engine core(data_, csr_[0], csr_[1], config_.data());
  int next = engine::Interval, last = 0;
  for (int c = 1; c <= engine::CycleLimit; ++c) {
    const bool drained = core.step(c);
    // Capture both post-edge digests even on a two-retirement crossing.
    if (core.total >= next) {
      if (checkpoints_.size() == 128) { status_ = 4; return c; }
      checkpoints_.push_back({Word(c - last), core.pipes[0].digest, core.pipes[1].digest});
      next += engine::Interval;
      last = c;
    }
    if (drained) {
      total_ = core.total;
      digest_ = {core.pipes[0].digest, core.pipes[1].digest};
      status_ = 2;
      return c;
    }
  }
  status_ = 4;
  return engine::CycleLimit;
}

bool DeviceVP::access(Word a, Word& value, bool write, sc_core::sc_time& delay) {
  auto transfer = [&](Word& word) {
    if (write) word = value;
    else value = word;
    return true;
  };
  if (a < 0x80000) return transfer(data_[a / 4]);
  if (a < 0x90000) return transfer(csr_[(a >> 15) & 1][(a & 0x7fff) / 4]);
  if (a >= 0x100008 && a <= 0x10001c) {
    const int reg = (a - 0x100008) / 4;
    if (write) value &= reg % 3 == 1 ? 0x1fff : 0xfff;
    return transfer(config_[reg]);
  }
  if (write) {
    if (a != 0x100000) return false;
    if (value & 2) clear_execution();
    else if (value & 1) {
      const unsigned cycles = execute_start();
      delay += sc_core::sc_time(10.0 * cycles, sc_core::SC_NS);
    }
    return true;
  }
  switch (a) {
    case 0x100004: value = status_ | (Word(checkpoints_.size()) << 8); break;
    case 0x100020: value = digest_[0]; break;
    case 0x100024: value = digest_[1]; break;
    case 0x100028: value = total_; break;
    case 0x100030:
      value = !checkpoints_.empty();
      if (value) {
        shadow_ = checkpoints_.front();
        checkpoints_.pop_front();
      }
      break;
    case 0x100034: value = shadow_.delta; break;
    case 0x100038: value = shadow_.digest0; break;
    case 0x10003c: value = shadow_.digest1; break;
    default: return false;
  }
  return true;
}

void DeviceVP::b_transport(tlm::tlm_generic_payload& trans, sc_core::sc_time& delay) {
  auto* bytes = trans.get_data_ptr();
  const auto a = trans.get_address();
  trans.set_response_status(tlm::TLM_ADDRESS_ERROR_RESPONSE);
  if (!bytes || trans.get_data_length() != 4 || trans.get_streaming_width() != 4 ||
      trans.get_byte_enable_ptr() || (a & 3) || a >= 0x100040) return;
  if (!trans.is_read() && !trans.is_write()) {
    trans.set_response_status(tlm::TLM_COMMAND_ERROR_RESPONSE);
    return;
  }
  Word value = 0;
  if (trans.is_write()) {
    for (int i = 0; i < 4; ++i) value |= Word(bytes[i]) << (8 * i);
    if ((status_ & 1) && (a < 0x90000 || (a >= 0x100008 && a <= 0x10001c))) {
      trans.set_response_status(tlm::TLM_COMMAND_ERROR_RESPONSE);
      return;
    }
  }
  if (!access(Word(a), value, trans.is_write(), delay)) return;
  if (trans.is_read())
    for (int i = 0; i < 4; ++i) bytes[i] = std::uint8_t(value >> (8 * i));
  trans.set_response_status(tlm::TLM_OK_RESPONSE);
}
