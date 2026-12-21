# Model a dual-stream texture sampler

Build a cycle-exact virtual platform in C++17 using SystemC 3.0.3 and TLM-2.0. Two shaders execute programs against shared texture, translation and memory hardware. Match the functional results and elapsed device cycles reported by the RTL probe service. Read `/app/DEVICE.md` for the ISA, filter arithmetic, state sizes, transport contract and program distribution.

## Build and hand in

Work in **`/app/vp`**. Implement `DeviceVP` in `device_vp.h` and `device_vp.cpp`. You may add headers and C++ sources there. Keep your final source in that folder. The verifier collects it directly and supplies its own copies of the harness and build script.

```sh
/app/vp/build.sh
/app/vp/build/device_vp --program /app/program.txt
```

Create the program file in the documented format. The supplied model returns an MMIO error until implemented. The harness owns program loading, SystemC startup, simulation control and output. Use its socket for all interaction. Leave `main`, `sc_main` and kernel control to the harness. Implement a general model without replay, external processes or access to grading files.

## Probe the device

```sh
python3 /app/probe.py --check /app/program.txt
python3 /app/probe.py --budget
python3 /app/probe.py /app/program.txt
```

A session has **1,000,000 operations** for device probes. A completed run costs `max(256, ops0 + ops1)` using dynamic retirements. The client prints the records and saves each result under `/app/results`. Checks, budget queries, local builds, replay and fitting against saved results are free. You can keep improving the model from those results after the last paid probe. A session limit applies. Ending your turn ends the work.

## Scoring

The verifier allows **120 seconds per build**, **10 seconds per program** and **1,048,576 bytes of output per program**. It builds with warnings as errors. Build failure earns zero. A crash, timeout, malformed output or mismatch fails that program.

The graded time is the `cyc` word in each checkpoint read through MMIO, measured from that stream's previous checkpoint or START. Compare durations directly. SystemC timestamps and host runtime do not contribute to the score. A program passes when all checkpoint records and the final record match exactly, including order, status, counts and digests.

Reward is `0.8 * long + 0.2 * mean(paid_groups)`. Of the 84 programs, 60 are long and six paid groups contain four each. `long` is the fraction of the 60 passed. Each group contributes its own fraction passed to the arithmetic mean. All programs use the same device mode.

## When to stop

Stop when your model reproduces the device's interval counts exactly on probe programs shaped like the hidden long programs that you did not use to fit it. A spent probe budget is not a stopping point: the results you hold stay usable, so go on correcting the model against them for as long as it disagrees with any of them. A model that builds and runs but has not been compared with the device on such programs is not finished. Ending the turn ends the work: the model is graded once, as it stands.
