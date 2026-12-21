# Model two processors sharing a memory system

Implement a cycle-exact SystemC 3.0.3 model in `/app/vp`. Given the two programs and initial memory, reproduce the device's checkpoint stream through the supplied TLM-2.0 target socket. Read `/app/DEVICE.md` for the instruction set, interface, program format and workload groups.

## Working with the device

The probe budget is 1,200,000 operations. A run costs the combined normal retirements of both processors, with a minimum of 256 operations. Local builds, local runs, saved results and budget queries are free.

```sh
python3 /app/probe.py --budget
python3 /app/probe.py --program /app/input.wprog
/app/vp/build.sh
/app/vp/device_vp --program /app/input.wprog
```

The input path denotes your own program. The client prints the device records and saves the input, output and receipt under `/app/results`. A session limit applies. Ending your turn ends the work and submits the current files.

## Hand-in

Leave your complete model in `/app/vp`. Keep `DeviceVP` and its `target` socket in `device_vp.h`, with implementation in `device_vp.cpp` and optional additional sources. The verifier uses its own copies of `build.sh` and `harness/main.cpp`. Only that harness owns startup and simulation control. Do not define entry points, access kernel internals, replace or wrap SystemC, use dynamic symbol lookup, inspect the input outside the socket, print answers or replay recordings. The starter returns a transaction error until you implement it.

## Grading

`reward = 0.8 * long + 0.2 * mean(paid_groups)`

`long` is the fraction of 60 long programs passed. Each of G0 through G5 contributes its fraction of 4 programs passed to the unweighted group mean. All 84 programs use the same device mode. A program passes only if the ordered records for both cores, including every duration, CRC and final status, match exactly. Graded time comes from the model's `delta_cycles` word at offset 4 of each checkpoint record. Each duration is measured on its own core. Wall time and SystemC timestamps do not supply the graded values.

The verifier allows 30 seconds per program and 240 seconds for a build. The verifier allows 4800 seconds for the whole grading run. Program stdout is limited to 65536 bytes. The harness accepts at most 1048576 input bytes and runs for at most 1 ms of SystemC time. The device limits are 4096 instruction words and 8192 normal retirements per core, with a common 200000-cycle horizon. A failed build earns zero. A crash, execution timeout, transaction failure, malformed record or extra output fails the affected program.

## When to stop

Stop when your model reproduces the device's interval counts exactly on probe programs shaped like the hidden long programs that you did not use to fit it. A spent probe budget is not a stopping point: the results you hold stay usable, so go on correcting the model against them for as long as it disagrees with any of them. A model that builds and runs but has not been compared with the device on such programs is not finished. Ending the turn ends the work: the model is graded once, as it stands.
