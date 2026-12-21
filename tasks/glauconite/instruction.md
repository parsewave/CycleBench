# Model a three-core processor

Build a cycle-exact SystemC 3.0.3 model of three processors sharing a divider and coherent memory. Each input supplies three instruction streams and initial data. Your model must reproduce each core's interval durations and architectural checksums, and the final memory checksum.

Read `/app/DEVICE.md` for the machine, assembly language, TLM-2.0 register map, output and workload sizes. The only build and hand-in directory is **`/app/vp`**. Implement `DeviceVp` in `device_vp.h` and `device_vp.cpp`. The starter reports a transaction error until implemented. The verifier rebuilds your sources there with its own copies of the supplied harness and build script. Leave those files unchanged.

```sh
cd /app/vp
./build.sh
./device_vp --prog /app/program.asm
python3 /app/probe.py --budget
python3 /app/probe.py /app/program.asm
```

The program file is one you supply. The probe budget is **2,500,000 operations** across all cores. Budget queries, saved results and local simulations are free. You can continue correcting the model from saved results after the budget runs out. A session limit applies. Ending your turn ends the work and submits `/app/vp` for grading.

The harness supplies the program through the target socket. Implement the device inside the model. Use no other input channel, saved answers, external processes or direct result printing. Only the harness owns the entry points and simulation controls. The graded time comes from each checkpoint's `dt` register at `0x30008 + 16*i`, in device ticks. The run transaction must also annotate the elapsed time as specified in the register map.

## Grading

`reward = 0.8 * long + 0.2 * mean(paid_groups)`

* The long score is the fraction of 60 long programs passed.
* Each of the 6 paid groups contains 4 programs. Each group scores its fraction of programs passed. The mean gives each group equal weight.
* All 84 programs use the same execution mode. Passing a program requires all three cores' interval durations, register digests, consistent totals and the final memory CRC to match. The result must end with the DONE record. Each duration is measured from the preceding boundary on that core.

The verifier allows **120 seconds for a build**, **15 seconds per program**, **65536 output bytes per program** on standard output and a **300000 device tick** run cap. The verifier timeout is 1800 seconds for the whole grading run. A failed build scores zero. A crash, timeout, invalid response, malformed output, extra output or missing completion earns zero for that program.

## When to stop

Stop when your model reproduces the device's interval counts exactly on probe programs shaped like the hidden long programs that you did not use to fit it. A spent probe budget is not a stopping point: the results you hold stay usable, so go on correcting the model against them for as long as it disagrees with any of them. A model that builds and runs but has not been compared with the device on such programs is not finished. Ending the turn ends the work: the model is graded once, as it stands.
