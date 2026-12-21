# Processor and memory interface

A run starts all three cores together on one clock. They execute their own instruction memories and share one byte-addressed data space. Every run starts fresh. There is one execution mode, no host-selected timing, and no other source of instructions or data.

## Program format

Use an ASCII file of 1 through 1048576 bytes. Printable characters, horizontal tabs and LF or CRLF line endings are legal. The last newline is optional. A `#` starts a comment through end of line. Blank lines and outer horizontal whitespace are ignored. Spelling is case-sensitive. Separate directives and their fields, and a mnemonic and its operands, with spaces or tabs. Use commas between instruction operands. Horizontal whitespace around commas, parentheses and the core header colon is optional.

1. The first statement is `OPS N`. N is unsigned decimal, a multiple of 128 in 128 through 4096. It is the number of instructions to retire **per core**.
2. Zero or more `MEM aaaa dddddddd` lines set initial 32-bit words. Write exactly 4 and 8 hexadecimal digits respectively, either case, without prefixes. Addresses are unique byte offsets divisible by four from 0000 through FFFC. Unspecified bytes are zero. The low byte goes at the stated address.
3. Give `CORE 0:`, `CORE 1:`, `CORE 2:` in that order, each on a line of its own. Each section holds 1 through 1024 instructions, one per line. Instruction addresses are zero-based word indices. A label matching `[A-Za-z_][A-Za-z0-9_]*:` may appear alone or immediately before an instruction, at most one per line. The colon follows the name directly. Labels denote the next instruction, are unique within a core and can refer forward or backward. Branch, jump and call targets are local label names.
4. Register spellings are `r0` through `r15` without padding. A signed immediate i ranges from -2048 through 2047. An upper immediate u ranges from 0 through 65535. Use decimal digits or `0x` followed by hexadecimal digits. A leading minus is allowed only on i. Decimal leading zeroes do not change the radix. No plus signs or digit separators.

An empty stream, missing or repeated section, extra operand, bad punctuation, unknown name, label past the last instruction, out-of-range field or any other syntax violation rejects the whole file. There are no explicit idle, checkpoint or halt instructions. Loops are legal. Running off the loaded instruction stream before the retirement target is an execution error. The last retired instruction can leave the next PC just beyond the stream.

## Architectural state and instructions

PC starts at zero on each core. The 16 registers hold 32 bits. Registers r1 through r14 start at zero. r0 always reads zero and r15 always reads the core number. Writes to either have no effect on the register. A discarded result still performs the instruction's other effects. r14 is an ordinary writable register and holds the call link.

Instructions are 32-bit words. Bits 31 through 26 hold the hexadecimal opcode below. Every unused bit is zero. Source operands use the old register values. Arithmetic wraps modulo 2^32, comparisons and shifts are unsigned except where stated. A comparison yields 0 or 1. PC normally advances to the next word. PC and control targets use 10 bits. In the tables d, a and b are register operands, x and y the values of a and b, and t a label.

| Opcode | Assembly | Value written to d |
|---|---|---|
| 00 | ADD d,a,b | x + y |
| 01 | SUB d,a,b | x − y |
| 02 | AND d,a,b | bitwise AND |
| 03 | OR d,a,b | bitwise OR |
| 04 | XOR d,a,b | bitwise XOR |
| 05 | SLT d,a,b | signed two's-complement x < y |
| 06 | SHADD d,a,b | (x << 2) + y |
| 07 | ROTXOR d,a,b | rotate x right by 7 bits, then XOR with y |
| 08 | MUL16 d,a,b | unsigned product of the low 16 bits of x and y |
| 09 | SRLV d,a,b | logical right shift of x by y[4:0] |
| 0A | DIVU d,a,b | integer quotient x / y, or FFFFFFFF for y = 0 |
| 0B | REMU d,a,b | remainder x modulo y, or x for y = 0 |

For 00 through 0B, encode d at [25:22], a at [21:18], b at [17:14]. For 0C through 0F the first two fields are d and a, and [11:0] holds i in two's complement. The effective byte address is x plus sign-extended i, masked with 0xFFFC for words or 0xFFFE for halfwords. This rounds down and wraps within 64 KiB. Data and instruction words are little-endian. Byte j occupies bits [8j+7:8j].

| Opcode | Assembly | Effect |
|---|---|---|
| 0C | ADDI d,a,i | d gets x plus sign-extended i |
| 0D | LDW d,i(a) | d gets a word |
| 0E | LDH d,i(a) | d gets a zero-extended halfword |
| 0F | LRW d,i(a) | d gets a word and the core reserves its line |
| 10 | LUI d,u | d gets u shifted left 16 bits |
| 11 | STW b,i(a) | store y as a word |
| 12 | STH b,i(a) | store y[15:0] as a halfword |
| 13 | FENCE | order earlier stores and active data miss before subsequent memory accesses |
| 14 | SCW d,b,i(a) | conditional word store of y, d gets 0 on success or 1 on failure |

For 10, d is [25:22] and u is [15:0]. For 11 and 12, b is [25:22], a is [21:18], i is [11:0]. For 13, [25:0] is zero. For 14, d is [25:22], a is [21:18], b is [17:14], i is [11:0].

| Opcode | Assembly | Control action |
|---|---|---|
| 15 | BEQ a,b,t | branch to t if x equals y |
| 16 | BNE a,b,t | branch to t if x differs from y |
| 17 | BLTU a,b,t | branch to t if unsigned x < y |
| 18 | JMP t | go to t |
| 19 | CALL t | write zero-extended (PC + 1)[9:0] to r14 and go to t |
| 1A | RET | go to r14[9:0] |

For 15 through 17, a is [25:22], b is [21:18]. For 15 through 19, [9:0] is the absolute target instruction index. For 1A, [25:22] is 14 and all other operand bits are zero.

### Shared data and ordering

Ordinary stores post to the issuing core's buffer. Loads observe their own earlier stores by byte lane, including buffered data. Other cores see coherent data at ownership and write completion. FENCE drains the core's posted stores and completes its active data miss. LRW and SCW also order prior buffered stores. These are local ordering operations. They do not flush the shared cache.

Each LRW replaces that core's reservation for a 16-byte line, registered locally and at the directory even on a hit. A read by another core can share the line without breaking the reservation. Local eviction, invalidation, a remote transfer of write ownership or an inclusive eviction breaks it. SCW needs a valid matching line reservation and exclusive write permission. Shared copies require a directory upgrade with peer invalidations. Only one competing conditional writer can succeed on the same reservations. Success stores the word and clears the successful reservation. Failure leaves memory unchanged. Each attempt retires as one instruction, including failure.

## Organization and delivery

The host preloads code and memory while stopped. Run resets execution state while preserving those images. The three cores start at the same clock boundary with empty pipelines, buffers, queues and caches, no reservations and closed memory rows. Each has a private 1024 × 32-bit single-port instruction memory. Each running front end offers at most one instruction per tick from its current fetch PC, continuously from launch. Each core issues and retires in order, at most one instruction per tick. No host scheduler selects an arrival time. A checkpoint takes a snapshot without draining or resetting any structure.

* Each core has five stages for fetch, decode, execution, memory and writeback. Execution has a basic path and a second execution stage for SHADD, ROTXOR, MUL16 and SRLV. The register file has two read ports and one write port. The decode scoreboard tracks destinations and readiness in both execution stages and memory, including branch operands. Bypass paths connect writeback to decode and execution and memory results to execution. Issue requires operand readiness and downstream capacity. Pipeline registers retain unaccepted work. Speculative fetch and decode state can be discarded on redirection.
* Each core has an 8-bit global branch history, a 64 × 2-bit bimodal table indexed by PC[5:0], a 256 × 2-bit table indexed by PC[7:0] XOR history, and a 64 × 2-bit tournament chooser indexed by history[5:0]. A direct-mapped 16-entry typed target buffer uses PC[3:0] and a 6-bit tag, 10-bit target and 2-bit type. A circular four-entry return stack holds predicted links, a top pointer and depth. Speculative history and stack changes have rollback snapshots. Execution resolves control flow and trains prediction state. RET always uses the architectural link for its actual target.
* All cores share one non-pipelined unsigned early-out radix-4 divider for DIVU and REMU. Each core has one request latch and a 6-bit deficit balance. The unit tracks its active owner, busy flag, 5-bit iteration countdown and arbitration cursor.
* Each load/store unit offers at most one memory operation per tick through a two-entry skid buffer into its private data cache. Transfers require valid data and receiving capacity. A refused offer stays valid with unchanged contents. Each core has a six-entry age-ordered store buffer with addresses, data, byte masks, full-coverage forwarding, partial-overlap detection and high/low watermark drain hysteresis. Posted stores feed the cache through background and urgent drain service.

### Private caches and interconnect

* Each private data cache is 1 KiB, 16 sets × 4 ways × 16 bytes. Address bits [7:4] select a set and [15:8] are the tag. A line has modified, exclusive, shared or invalid state, transient fill, upgrade and eviction state, a prefetch-use flag and a 2-bit prefetch-aware static re-reference prediction value. Each way uses single-port data storage with byte enables. One demand miss record tracks the line and outstanding permissions. A separate snoopable one-entry dirty victim latch holds displaced data through write-back acknowledgement. Snoop, fill, demand, drain and prefetch traffic share cache access.
* Non-atomic demand misses train a four-entry address-stream stride predictor per core. Each entry holds a 12-bit line, signed 4-bit stride, 2-bit confidence and 2-bit replacement state. Each core has one prefetch miss record with demand merging, one pending second-line latch for degree-two prediction, and a 16-prefetch accuracy window tracking issuance and use. Accuracy selects a degree regime and controls a 5-bit cooldown timer. Prefetches are nonbinding shared reads.
* Each core holds one local line reservation, a 4-bit consecutive conditional failure counter and a 6-bit exponential backoff timer for LRW reissue. The directory has three authoritative line reservations, each with a 4-bit starvation counter and a 5-bit progress lease timer. Broken reservations contribute to contention state. Leases govern competing writes.
* Four ports connect the three private caches and the home directory. Each port supports three virtual channels for requests, forwards and invalidations, and responses respectively. Messages are 192 bits. The fabric has depth-two queues per source, destination and channel, a selection cursor per destination, and 12 receive FIFOs of depth two with two credits each. Each source offers at most one message per tick and each destination accepts at most one per tick. Admission requires queue space, delivery consumes a receive credit and dequeue returns it. A channel can operate independently of another channel's credits. Coherence tracks peer invalidation acknowledgements, clean and dirty ownership transfers and snoop data including displaced lines.

### Shared cache, directory and memory

* The directory takes requests from its request receive FIFO into eight pending entries with 5-bit ages. Four active miss records track request and victim lines, pinned ways, data and acknowledgements. Line conflicts, free records and write-back capacity gate allocation. Four-tier arbitration uses one 6-bit deficit balance per core and dynamic promotion. Prefetch admission accounts for available records and write-back occupancy.
* The inclusive shared cache is 4 KiB, 64 sets × 4 ways × 16 bytes. Set bits are [9:4] and tag bits [15:10]. Each way has single-port data storage. Each line records validity, dirty and reference bits, directory state, a three-bit sharer mask, a two-bit owner and a two-bit re-reference prediction value. Dynamic replacement uses set dueling with four static insertion leaders, four bimodal insertion leaders and 56 followers, a 10-bit selector and a bimodal insertion counter. A miss selects and pins a victim at record allocation. Eviction invalidates private copies and collects owner data. Overtaken write-backs cannot overwrite newer data.
* A four-entry snoopable write-back buffer holds ready or reserved dirty victims from allocation, accepts returning owner data, forwards matching data and tracks memory acknowledgements. Its drain mode uses high/low watermark hysteresis. A periodic error-correction (ECC) scrub patrol shares directory and cache resources. A free-running 7-bit timer creates work, with a 3-bit pending count, set/way cursor, opportunistic and urgent service, cold-line aging and proactive cleaning of unshared dirty data into the write-back buffer.
* The shared memory controller takes reads and write-backs through a two-entry skid buffer into a six-entry marked batching queue. Each entry identifies source, address, data and destination record. Scheduling tracks batch marks, each core's remaining batch load, row state, write drain and a bank arbitration cursor. There is one command port. The shared data bus tracks direction and a 4-bit turnaround timer. Activation history holds four timestamps. Responses use an eight-entry 192-bit FIFO and a two-entry skid buffer back to the shared cache.
* The 64 KiB memory has four single-port open-row banks, each with 64 rows of 16 lines. Bank is address[5:4], column [9:6], row [15:10], line [15:4]. Each bank tracks its open row and a 5-bit command timer. Periodic staggered refresh uses an 8-bit timer, rotating bank pointer and four 3-bit postponement debt counters. Opportunistic and urgent refresh service closes the affected row.

## Results and time base

Each core stops retiring at N and freezes its own total. Younger instructions have no architectural effects. Other cores continue. At every multiple of 128 retirements, take the architectural state **after** retirement and report the duration since the preceding checkpoint on that core, starting from the common run boundary. Each duration is an integer count of device clock ticks. Counters exclude host transfers and final memory extraction. No state is reinitialized at interval boundaries.

Return these ASCII records, one per line, in ascending (core, index) order followed by one completion record. Indices start at zero separately on each core. Decimal fields have no padding. Checksums have eight hexadecimal digits without a prefix.

```text
CKPT c=<core> idx=<index> dt=<duration> digest=<register_crc>
DONE c0=<total0> c1=<total1> c2=<total2> mem_crc=<memory_crc>
```

Each total is the sum of that core's durations. Use reflected CRC-32 with polynomial 0xEDB88320, initial accumulator 0xFFFFFFFF and final XOR 0xFFFFFFFF. For each byte in order, XOR it into the low byte, then perform eight logical right shifts, XORing the polynomial after each shift whose old low bit was one. Each digest starts a fresh CRC over 60 bytes, r1 through r14 in order then the zero-extended architectural next PC[9:0], each serialized as four little-endian bytes. After the last core stops, drain outstanding stores, dirty private lines, write-backs and dirty shared lines into coherent memory. Compute a fresh CRC over all 65536 bytes in ascending address order.

## Model socket and local execution

Build with `/app/vp/build.sh`. The fixed harness constructs `DeviceVp(sc_core::sc_module_name)`, an `sc_module` with a public `tlm_utils::simple_target_socket<DeviceVp> socket`. Its scheduled initiator uses blocking transport. Each access is an aligned four-byte little-endian word with streaming width four, no byte enables and initially zero delay. Set the response to `TLM_OK_RESPONSE` for supported transfers. Report transaction errors for invalid accesses. Reserved bits read as zero.

| Byte address | Access | Contents |
|---|---|---|
| 0x00000 + 0x1000*c + 4*i | W | preloaded instruction i of core c, i = 0..1023 |
| 0x10000 + a | W | initial data word at byte offset a |
| 0x20000 | W | per-core target N in [15:0] |
| 0x20004 | W | bit 0 starts reset and execution |
| 0x20008 | R | timeout [17], done [16], total checkpoint records [15:0] |
| 0x2000C | W/R | run cap, default 300000 ticks |
| 0x20010, 0x20014, 0x20018 | R | frozen totals in core order |
| 0x2001C | R | final memory CRC |
| 0x30000 + 16*i | R | sorted record i, i = 0..95, core in [1:0] |
| record + 4 | R | per-core interval index [15:0] |
| record + 8 | R | interval duration [31:0] |
| record + 12 | R | register CRC [31:0] |

The harness preloads all supplied instructions and MEM words, writes N and the cap, reads back the cap, then writes 1 to run. No host writes occur during execution. Complete the run in that transaction and add `sc_time(max(total0,total1,total2)*10, SC_NS)` to its delay. One device tick represents 10 ns of simulation time. Other transfers carry zero delay. The harness consumes annotated delay, reads status, then reads the result records. Successful completion by the cap sets done only. On exhaustion set timeout only, annotate the cap and expose complete checkpoints only. Timeout has no DONE line. Incomplete status, inconsistent counts or totals, excess simulation time or a transaction error fails the run.

`/app/vp/device_vp --prog FILE [--max-cycles C] [--out FILE]` accepts `-` for program standard input. C is decimal from 1 through 300000. Output defaults to standard output. Errors exit nonzero. The verifier supplies programs on standard input and uses the default cap. It allows 120 seconds for a build, 15 seconds per program, 65536 standard output bytes per program and 1800 seconds for the whole grading run.

The build uses C++17 with `-O2 -Wall -Wextra -Werror -pthread`, SystemC 3.0.3 and TLM-2.0. All .cpp, .cc and .cxx translation units under the hand-in directory outside top-level harness/ and build/ are compiled. Keep device_vp.h and device_vp.cpp. Use ordinary source files and headers, no symlinks. The harness alone defines main and sc_main. Simulation entry, kernel controls and dynamic symbol loading are reserved. Do not use sc_start, sc_stop, sc_pause, sc_initialize, sc_elab_and_sim, sc_get_curr_simcontext, sc_simcontext, elaborate, prepare_to_simulate, dlopen or dlsym in hand-in code. The verifier replaces the build script and harness.

## Probe service

```text
BUDGET = 2500000 operations
RUN_TIMEOUT = 15 seconds
```

Run `python3 /app/probe.py --budget` for the free balance or `python3 /app/probe.py FILE [--results DIR]` to submit one raw assembly file. The client uses PROBE_URL and an optional PROBE_TOKEN. A submission writes the device records to standard output, the receipt summary to standard error and atomically publishes program.asm, output.txt and receipt.json under DIR/<probe number>. DIR defaults to /app/results. Probe numbers are service-wide integers starting at 1. A non-success status exits nonzero.

The service accepts a single positive Content-Length up to 1048576 bytes, with no transfer encoding. Bad framing is refused without charge. Syntax errors and insufficient funds cost zero. A valid launch reserves 3 × N operations. A completed run costs that amount. A runtime failure (including the device cap) or wall timeout returns any complete checkpoint prefix without DONE and costs the greater of 384 operations and 128 times the number of returned intervals. An interrupted launch or invalid output consumes the reservation. Service launch errors cost zero. The output limit is 65536 bytes. The ledger persists across restarts. Saved results and local model runs remain available without charge.

## Graded program distribution

These counts describe the exact 84 graded programs. Length is the number of instructions retired **per core**. All three cores run in every program. The opening is the first 128 instructions retired on each core.

| Group | Programs | Minimum | Median | Maximum | Opening |
|---|---:|---:|---:|---:|---|
| G0 | 4 | 256 | 384 | 512 | Concurrent straight-line arithmetic and division |
| G1 | 4 | 512 | 768 | 1024 | Cold fills and competing conditional writes |
| G2 | 4 | 512 | 768 | 1024 | Branches, shared data and cold private fills |
| G3 | 4 | 512 | 768 | 1024 | Conditional writers contending on shared lines |
| G4 | 4 | 512 | 768 | 1024 | Strided reads and shared updates within cache capacity |
| G5 | 4 | 768 | 1024 | 1536 | Concurrent computation, sharing and replacement traffic |
| long | 60 | 1024 | 1536 | 2048 | Three-core computation, shared lines and dirty replacements |

### Retired instructions across all cores

Arithmetic includes ordinary and complex arithmetic, logic and immediate instructions. Division includes DIVU and REMU. Control includes branches, jumps, calls and returns. Loads and stores count ordinary accesses. Reservations count LRW and SCW, including failed attempts. Each column sums executions over the group's programs, including repeated loop bodies.

| Group | Arithmetic | Division | Control | Loads | Stores | Reservations | Fences |
|---|---:|---:|---:|---:|---:|---:|---:|
| G0 | 2859 | 1749 | 0 | 0 | 0 | 0 | 0 |
| G1 | 2520 | 0 | 0 | 2160 | 1872 | 2592 | 72 |
| G2 | 2755 | 660 | 1266 | 2455 | 2020 | 0 | 60 |
| G3 | 2922 | 600 | 1147 | 1070 | 0 | 3477 | 0 |
| G4 | 2518 | 792 | 1289 | 1205 | 1008 | 2332 | 72 |
| G5 | 3464 | 464 | 1420 | 2798 | 3137 | 1704 | 69 |
| long | 64609 | 21150 | 31428 | 61728 | 52961 | 43100 | 1504 |

### Retired instructions in the opening intervals only

| Group | Arithmetic | Division | Control | Loads | Stores | Reservations | Fences |
|---|---:|---:|---:|---:|---:|---:|---:|
| G0 | 960 | 576 | 0 | 0 | 0 | 0 | 0 |
| G1 | 420 | 0 | 0 | 360 | 312 | 432 | 12 |
| G2 | 491 | 0 | 221 | 458 | 364 | 0 | 2 |
| G3 | 548 | 102 | 212 | 26 | 0 | 648 | 0 |
| G4 | 446 | 130 | 215 | 181 | 168 | 384 | 12 |
| G5 | 471 | 96 | 341 | 72 | 332 | 216 | 8 |
| long | 7149 | 1032 | 3228 | 1272 | 6485 | 3782 | 92 |

A program passes when all three cores' interval durations, register digests and totals and the final memory CRC match. The long score and the six paid group scores are each the fraction of programs passed in that group. The reward is `0.8 * long + 0.2 * mean(paid_groups)`.
