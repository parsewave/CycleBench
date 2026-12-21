# Dual processor device

Each run starts two independent instruction streams on a common clock. They share a write-back data cache and a banked memory system. The device has one operating mode. The visible results are interval durations and cumulative architectural checksums.

## Program files

Use `python3 /app/probe.py --program FILE` for the device and `/app/vp/device_vp --program FILE` for the local model. The latter also accepts `--program -` for standard input. Files are plain ASCII of 1 through 1048576 bytes. Use printable characters, space and horizontal tab, with LF or CRLF line endings. A final newline is optional. A `#` starts a comment through end of line. Empty and comment-only lines have no effect. Text is case sensitive.

1. Zero or more `MEM address word ...` lines give initial data. Each line contains a word-aligned byte address and at least one 32-bit word, all hexadecimal with optional `0x` or `0X` prefix. Fields are separated by whitespace. Each word advances the address by four bytes within the same data region. The last initializer at an address takes effect. Count all words, including overwrites, toward the combined 1024-word limit.
2. Place `CORE0:` and then `CORE1:` on lines of their own, each followed by its code. Each block must end in `ebreak`. A block containing just `ebreak` is valid. Both blocks must be present.
3. Put one instruction on a line. Separate the mnemonic from its operands by whitespace. Use commas between operands with optional surrounding whitespace. Write registers as `x0` through `x31` without leading zeros. Memory operands have the form `offset(base)` with no internal spaces. Each operand has at most 128 characters. Constants are decimal (leading zeros stay decimal) or prefixed hexadecimal. A signed field permits a leading minus. No plus signs, separators or expressions.
4. A label starts with a letter or underscore followed by letters, digits or underscores, at most 128 characters total. Append a colon without a space. One label may stand alone or precede an instruction. It denotes the next instruction's byte PC after expansion. Names are unique within each core, excluding `CORE0` and `CORE1`. Direct targets are local labels or even signed byte offsets relative to the instruction PC. Forward and backward labels are legal.
5. `.repeat N` and `.endr` on their own lines enclose a nonempty sequence of instructions. Use a decimal count from 1 through 256. No nesting or label definitions inside. Expansion precedes address assignment. The assembled size, including the final break, must fit in 4096 words per core. Instructions occupy consecutive bytes without alignment padding.

The assembler rejects missing or duplicate sections, malformed fields, unknown operations, undefined labels, out-of-range operands and limit violations. There are no host scheduling, idle, memory modification or checkpoint directives. The host supplies the complete program before execution.

## Instruction semantics

Both cores start at local byte PC 0 with 32 zeroed 32-bit registers. Reads of `x0` return zero and writes have no effect. Arithmetic wraps modulo 2^32. Signed operands use two's complement. The normal successor is the address just beyond the instruction. A link writes this address even for an indirect jump with overlapping source and destination. The source values come from before the instruction. All data is little-endian.

Ordinary instructions occupy four bytes. In the table, `d`, `a` and `b` are registers, `i` is a signed 12-bit immediate and `t` is a direct target. The assembler in `vp/harness/main.cpp` defines the exact bit encodings delivered to the instruction memories.

| Form | Effect |
|---|---|
| `lui d,u`, `auipc d,u` | Shift the 20-bit field left by 12. Write the result or add it to this PC, respectively. Field range −524288 through 1048575. |
| `add sub and or xor` with `d,a,b` | Sum, difference, bitwise AND, OR or exclusive OR. |
| `sll srl sra` with `d,a,b` | Left, logical right or arithmetic right shift by the low five bits of `b`. |
| `slt sltu` with `d,a,b` | Signed or unsigned less-than, yielding 0 or 1. |
| `addi andi ori xori slti sltiu` with `d,a,i` | Corresponding register operation with a sign-extended immediate, including for unsigned comparison. |
| `slli srli srai` with `d,a,n` | Corresponding shift with amount 0 through 31. |
| `mul mulh mulhsu mulhu` with `d,a,b` | Low product, or upper half of the 64-bit product with signed/signed, signed/unsigned or unsigned/unsigned operands. |
| `div divu rem remu` with `d,a,b` | Signed or unsigned quotient truncated toward zero, or corresponding remainder. Zero divisor gives all ones for quotient and the dividend for remainder. Signed minimum divided by −1 gives signed minimum and remainder zero. |
| `beq bne blt bge bltu bgeu` with `a,b,t` | Branch on equality, inequality, signed less-than or greater-or-equal, or the two unsigned comparisons. Signed 13-bit displacement. |
| `jal d,t`, `jalr d,i(a)` | Link and jump. Direct uses a signed 21-bit displacement. Indirect uses `a+i` with bit 0 cleared. |
| `lb lh lw lbu lhu` with `d,i(a)` | Load a byte, halfword or word at `a+i`. Extend signed for `lb lh` and unsigned for `lbu lhu`. |
| `sb sh sw` with `b,i(a)` | Store the low byte, halfword or word of `b` at `a+i`. |
| `fence`, `fence.i` | Drain older posted stores from this core. The instruction fence also discards prefetched instructions and refetches the successor. Neither flushes the data cache. |
| `ebreak` | Halt this core via a breakpoint. This is a trap and contributes no retirement. |

Compact instructions occupy two bytes. Their expansions below describe both the operation and the 32-bit instruction used for checksumming. The successor still uses the original length.

| Form | Expansion |
|---|---|
| `c.nop` | `addi x0,x0,0` |
| `c.li d,n`, `c.addi d,n` | `addi d,x0,n` or `addi d,d,n`, with signed 6-bit `n` |
| `c.mv d,b`, `c.add d,b` | `add d,x0,b` or `add d,d,b`, with `b` other than `x0` |
| `c.lw d,n(a)`, `c.sw b,n(a)` | `lw` or `sw` with both registers in `x8` through `x15` and word-aligned offset 0 through 124 |
| `c.j t` | `jal x0,t` with signed 12-bit displacement |
| `c.beqz a,t`, `c.bnez a,t` | `beq a,x0,t` or `bne a,x0,t` with `a` in `x8` through `x15` and signed 9-bit displacement |

Compact arithmetic hints (destination `x0` or `c.addi` with zero immediate) expand to `addi x0,x0,0`. A four-byte instruction starting at the upper half of a word takes its low half from that word and its high half from the next.

The assembler also accepts the following ordinary-width abbreviations. Each emitted instruction counts separately.

- `nop` means `addi x0,x0,0`. `mv d,a` means `addi d,a,0`.
- `j t` means `jal x0,t`. `ret` means `jalr x0,0(x1)`.
- `li d,v` takes −2147483648 through 4294967295. Let `lo` be the sign extension of the low 12 bits and `hi` the upper 20 bits of `v−lo` modulo 2^32. With zero `hi` emit `addi d,x0,lo`. Otherwise emit `lui d,hi` and append `addi d,d,lo` only for nonzero `lo`.

## Memory and delivery

The host loads two private synchronous instruction memories of 16 KiB each. Both cores start together. Fetch offers up to one aligned word per core per clock from release, subject to a free fetch entry and no outstanding fetch response. Each instruction starts a fetch, including instructions sharing a word. A conditional prediction selects a fetch address. A successor mismatch or trap discards stale work. Instructions issue in program order with one execute owner per core. Each core retires at most one instruction per clock. Instruction and companion data event sinks are always ready. There are no external interrupts.

Each core has one independent data port offering at most one load or posted store per clock. A request transfers on valid and ready, and a refused data offer keeps its fields until accepted. Each core has one outstanding read slot. Posted writes enter the store FIFO at retirement if there is space and leave it at downstream acceptance. Only the head supplies a write offer. A fence requires an empty local FIFO. There is no host injection during execution.

| Data byte addresses for preload | Physical word number `p` | Path |
|---|---|---|
| `0x10000000..0x1003ffff` | `(address >> 2) & 0xffff` | Cached, rows 0 through 255 |
| `0x20000000..0x2003ffff` | `0x10000 OR ((address >> 2) & 0xffff)` | Direct, rows 256 through 511 |

Thus the final word starts at `0x1003fffc` or `0x2003fffc`. For core data accesses, the high address nibble selects path 1 or 2 and bits 17 through 0 select bytes within it. Other high nibbles read as zero and discard stores. Instruction memory is private to fetch. Fetch selects the word with PC bits 13 through 2 and the halfword with bit 1. Addresses outside the 16 KiB image thus alias within it. The architectural PC remains 32 bits for address arithmetic and checksums. Require natural alignment for halfword and word accesses. A misaligned data instruction or illegal instruction traps without a data transfer or retirement and redirects to the reset trap vector at zero. The breakpoint instead marks its core halted.

## Structures

All of the following share the same clock, with a 1:1 ratio between processors and memory. State persists across checkpoints.

- Each processor has a four-entry completed-instruction FIFO, one split halfword latch, a single pending fetch response with stale-response tracking, and 16 direct-mapped conditional prediction entries. Each entry holds validity, a PC tag, target and one direction bit. The low four halfword-PC bits index it. Retired conditional branches train the table. Prediction and actual successor feed redirect control. Execution holds one instruction's operands, destination and result, with a single instruction event slot and its optional data companion. Each core has one early-out shift-add multiplier with remaining multiplier magnitude state and one bit-serial divider with quotient, remainder and iteration state.
- Per core, a four-entry posted store FIFO holds word addresses, four byte enables and data. A load takes the newest matching local byte for each covered lane. Coverage of the entire aligned word allows local forwarding. Otherwise the core merges the saved bytes over a memory word before extraction. A held store offer, a load request and its saved mask/data, one read-in-flight flag with a two-bit response source, and one cached write-response flag track the port.
- The shared 512-byte data cache has two ports, each with a single pending request slot. A free port can accept one word request per clock independently of the other port. Eight sets each hold four 16-byte lines with valid and dirty bits, tags and four data words. Word offset is `p[1:0]`, set `p[4:2]` and tag `p[15:5]`. Accesses feed three tree pseudo-LRU bits per set. Stores merge byte lanes and mark lines dirty. One refill engine tracks set, way, tag and word position for allocation on load or store miss. A weighted miss arbiter keeps turn and run state for contests. Dirty eviction starts a one-line write-back buffer with address and word cursor. Refill and write-back each have a word stream in increasing line offset. The cache tracks conflicts with the buffered line.
- Memory comprises 131072 words (512 KiB) in four banks of 512 rows by 64 words. Column is `p[5:0]`, bank `p[7:6]` and row `p[16:8]`. Banks 0 and 1 form group 0, banks 2 and 3 form group 1. The two paths have disjoint rows and share all banks.
- Controller ports 0 and 1 serve direct requests from cores 0 and 1 respectively. Port 2 serves the cache. Port 2 has a separate four-word write-back staging buffer and fill count. A full staged line or refill forms one four-word transaction. A direct transaction carries one word. Each port can admit one transaction per clock, simultaneously up to the number of free entries in the shared eight-entry queue. A rotating admission pointer tracks the three ports. Queue entries retain source, address, direction, masks, data, seven-bit age, burst type and beat index. The controller tracks same-line dependencies, row hits, age-based starvation, read and write counts, a write-drain hysteresis bit and a single burst owner.
- One command bus serves the rank. Each bank holds an open flag and nine-bit row tag. Per-bank activation, column, precharge, write-recovery and refresh timing counters, group and channel activation/column spacing and bus-direction counters, and a four-activation history govern command eligibility. A tagged read pipeline routes responses. A masked write pipeline commits data to the array. Each bank has a six-bit open-row idle timer for automatic precharge. A six-bit channel idle counter, rank precharge power-down state and wake counter track closed-bank inactivity, pending work and wake-up.
- A periodic refresh timer feeds a three-bit postponement debt counter. A drain latch, two-bit bank cursor and two-bit per-bank refresh round counter track per-bank and all-bank maintenance. Refresh remains active as a timing source during power-down.
- Each bank has a six-bit rolling accumulated activation counter and a four-entry hot-row table with valid bits, nine-bit row tags and seven-bit saturating counts. Activations feed these structures. A full-table miss decrements the counts. Refresh and mitigation affect activation history. A shared four-entry victim queue holds bank, row and double-sided flags. Detection includes hot rows at `r ± 2` modulo 512 in the same bank. The counters and queue feed soft and forced targeted refresh requests, including double-sided mitigation.

## Completion and records

A normal run ends after both breakpoints and drain of pending data requests, responses, cache work, queued transactions, staged writes and data pipelines. Dirty resident cache lines need no final flush. Limits are 8192 normal retirements per core and 200000 device clocks per run. Exactly 8192 normal retirements followed by a breakpoint are legal. An attempt to exceed the retirement cap or failure to finish within the clock limit yields `STATUS TIMEOUT`. There is no runtime override.

The output has one ASCII line for each complete interval of 256 normal retirements on a core, then exactly one terminal line, each LF-terminated.

```text
CKPT c=<core> idx=<index> delta=<duration> crc=<hex8>
```

Core is 0 or 1. Each core numbers records independently from zero. Duration is the integer number of common device clocks since that core's preceding checkpoint, initially measured from simultaneous execution release. Records are in completion order, core 0 before core 1 on ties. The CRC prints as eight lowercase hexadecimal digits with leading zeros. The final line is `STATUS OK` or `STATUS TIMEOUT`. Both retain completed intervals and omit partial intervals. A program with no complete intervals prints just the status.

Each core has its own retirement count, checkpoint index and prior checkpoint clock, and a 32-bit running CRC initialized to `0xffffffff`. On each normal retirement feed these 32-bit words in order.

1. The instruction byte PC, actual successor byte PC and expanded instruction encoding. Ordinary encodings are unchanged.
2. For a load or store only, the effective byte address and right-justified operand. The load operand includes forwarding and extension even with destination `x0`. A store contributes the low 8, 16 or 32 source bits zero-extended. Memory bus traffic itself contributes nothing.

Process each word least-significant byte first. XOR each byte into the low CRC byte, then perform eight logical right shifts, XORing `0xedb88320` after each shift whose discarded bit was one. Report the running state XOR `0xffffffff` including the interval's last operation. Continue with the unmodified running state. Traps never enter the CRC.

## Model interface

The harness binds one initiator to `DeviceVP::target` and uses blocking TLM-2.0 transport. Every transfer is a naturally aligned 32-bit little-endian word with length and streaming width 4, no byte-enable array and initially zero annotated delay. Return `TLM_OK_RESPONSE` for valid accesses. The initiator honors returned delay. The control interface has the following byte addresses.

| Address | Access | Meaning |
|---|---|---|
| `0x0000..0x3fff` | W | Core 0 instruction image |
| `0x4000..0x7fff` | W | Core 1 instruction image, with local PC 0 at the base |
| Both data regions above | W | Initial memory words |
| `0x40000000` | W | Control bit 1 resets all state and zero-fills both instruction memories and all 512 KiB of data memory. Bit 0 starts both cores. |
| `0x40000004` | R | Fixed maximum of 200000 clocks. Writes ignored. |
| `0x40000008` | R | Status bit 0 DONE, bit 1 TIMEOUT, bits 15 through 8 number of complete records across both cores |
| `0x40000100 + 16*i` | R | Record `i` in completion order, starting at zero, up to 64 records |

In each record, word 0 has core ID in bit 0 and the core-local index in bits 15 through 1. Word 1 is the graded duration in device clocks. Word 2 is the reported CRC. Word 3 and all unused bits are zero.

The harness resets, loads code in increasing word order for core 0 then core 1, writes initialized data in address order, reads the maximum, and starts. All omitted bytes including trailing padding are zero. Reset clears counters, in-flight work, predictions and cache validity and starts the rank active with banks closed. The harness polls status at 1 ns intervals of simulation time until DONE, then reads the records. TIMEOUT also sets DONE. The harness bounds SystemC execution at 1 ms. The transport clock and polling interval do not define the graded duration.

Build with `/app/vp/build.sh`. It compiles `device_vp.cpp` and all `.cc`, `.cpp` and `.cxx` sources below `/app/vp` outside the top-level `harness` and `build` directories with C++17, `-O2 -Wall -Wextra -Werror -pthread`. Use local headers and the installed SystemC 3.0.3 library. The fixed harness defines `main` and `sc_main` and controls simulation. Model code must leave kernel entry, elaboration, simulation control and dynamic loading to the harness and library. The verifier allows 30 seconds per program, 240 seconds for a build and at most 65536 stdout bytes per program. The verifier allows 4800 seconds for the whole grading run. Model sources and headers may not define entry points or use `sc_main`, `main`, `sc_elab_and_sim`, `sc_start`, `sc_stop`, `sc_pause`, `sc_simcontext`, `sc_get_curr_simcontext`, `sc_curr_simcontext`, `prepare_to_simulate`, `elaborate`, `dlopen` or `dlsym`.

## Probe accounting

Probe budget is 1,200,000 operations.
Probe runtime limit is 30 seconds per program.

The budget covers 4687 minimum charges or 292 programs of 2048 operations per core. The charge is `max(256, retired0 + retired1)` in normal operations, including executed loop iterations and expanded instructions. Complete intervals count even on timeout. If retirement diagnostics are unavailable, the service counts completed programs from their instruction paths and uses the complete intervals for a timed-out or unresolvable path. A rejected request, service error or insufficient balance gives no device output and costs nothing. The service never delivers an answer exceeding the remaining budget. A balance below 256 operations cannot fund another run. Local runs and reading receipts are free.

`python3 /app/probe.py --budget` reports the remaining operations and simulator SHA-256. The client uses `PROBE_URL` and the optional `PROBE_TOKEN`. Each submitted program with a receipt gets its own atomically published folder in `/app/results` or the directory specified by `--out DIR`. The files are `input.wprog`, `output.txt` and `receipt.json`. The client sends device text to stdout and the receipt location and charge to stderr.

## Graded programs

The counts below reflect the exact graded programs. There are 60 long programs and 6 paid groups of 4 programs, for 84 programs in total. Both cores retire the same number of instructions in each program and their writes address disjoint words. Length is the number of normal retirements on one core. In G1 through G5 and Long the first data access on each core is its second instruction.

| Group | Programs | Least | Median | Greatest | Opening interval |
|---|---:|---:|---:|---:|---|
| G0 | 4 | 512 | 512 | 768 | Full-width register arithmetic on both cores |
| G1 | 4 | 768 | 1024 | 1280 | Direct stores across four banks, followed by direct reads |
| G2 | 4 | 768 | 1024 | 1280 | Direct stores and cached loads on both cores |
| G3 | 4 | 768 | 1024 | 1280 | Full-width straight-line stores and loads at separate addresses |
| G4 | 4 | 768 | 1024 | 1280 | Two store streams, integer work and conditional branches |
| G5 | 4 | 768 | 1024 | 1280 | Direct store streams and shared cache sets on both cores |
| Long | 60 | 1536 | 2048 | 2560 | Direct stores, conditional loops and cached loads on both cores |

The operation counts sum both cores across all programs in a group. Opening counts include the first 256 retirements on each core. Compact instructions count by their expansions. The integer column includes control transfers. Iterative operations include multiply, divide and remainder. Each executed loop iteration contributes its own operations.

| Group | Interval scope | Integer | Loads | Stores and fences | Iterative |
|---|---|---:|---:|---:|---:|
| G0 | All | 2764 | 0 | 0 | 1844 |
| G0 | Opening | 1232 | 0 | 0 | 816 |
| G1 | All | 2630 | 2456 | 2370 | 736 |
| G1 | Opening | 424 | 400 | 1224 | 0 |
| G2 | All | 2972 | 2636 | 1768 | 816 |
| G2 | Opening | 188 | 128 | 1684 | 48 |
| G3 | All | 2636 | 2370 | 2370 | 816 |
| G3 | Opening | 40 | 510 | 1434 | 64 |
| G4 | All | 3124 | 2698 | 2370 | 0 |
| G4 | Opening | 576 | 176 | 1296 | 0 |
| G5 | All | 2640 | 2456 | 2446 | 650 |
| G5 | Opening | 576 | 222 | 1214 | 36 |
| Long | All | 74160 | 83260 | 73420 | 14920 |
| Long | Opening | 8880 | 120 | 21600 | 120 |

G0 uses straight-line full-width register operations. G1 uses only the direct data path. G2 includes a cached scan with dirty evictions. G3 uses full-width instructions without control transfers and keeps load and store addresses separate. G4 excludes iterative operations. G5 and Long combine all instruction families on shared cache sets and memory banks.

A program passes when all ordered records for both cores and the final status match exactly. Each group contributes its share of programs passed. The reward is `0.8 * long + 0.2 * mean(paid_groups)`.
