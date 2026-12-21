# Model a dual convolution engine

Implement a cycle-exact SystemC 3.0.3 / TLM-2.0 target for the device in `/app/DEVICE.md`. A program runs two convolution engines and a memory mover concurrently. Match the interval durations, checksums, retirement totals and final drain time reported by the probe service.

## Work and hand-in

Build and hand in **/app/vp**. Edit `device_vp.cpp` and `device_vp.h`, keeping the `DeviceVp` constructor and `target_sock` interface. The supplied target reports an unimplemented transaction. You can add source files and headers there. The verifier uses its own copies of `build.sh` and `harness/main.cpp`. The build compiles all `.cpp`, `.cc` and `.cxx` files recursively outside the top-level `harness/` and `build/` directories with C++17, `-O2 -Wall -Wextra -Werror -pthread`.

```sh
cd /app/vp
./build.sh
./device_vp --prog /app/program.txt
python3 /app/probe.py --budget
python3 /app/probe.py /app/program.txt
```

Supply your own program file. The model also accepts standard input. The probe client writes the device records to stdout and saves each receipt, input and output together under `/app/results`. The probe budget is 2500000 operations. Only admitted device runs incur a charge. Local builds, simulations and reuse of saved results are free, including after the probe budget runs out.

Implement a general model driven by socket transactions. The harness owns both entry points, simulation control and stdout. Keep the kernel and library intact. Do not define entry points, access kernel internals, perform dynamic symbol lookup, launch other programs, intercept I/O, replay stored answers or contact the service from your model. The fixed build checks source and object files for unauthorized entry points and kernel control. The reserved names are listed in the datasheet.

## Grading

`0.8 * long + 0.2 * mean(paid_groups)`

`long` is the fraction of long programs passed. Each entry of `paid_groups` is the fraction passed in one of six equally weighted groups. The program counts and lengths are in the workload table in `/app/DEVICE.md`. A program passes only if every CKPT and DONE field matches exactly. Checkpoints use durations since the preceding checkpoint of the same engine. The harness reads the model's interval durations from the result array and the total from the status block. The START transaction must advance SystemC time by that total in nanoseconds.

The verifier allows 30 seconds per program, 180 seconds for a build and 4800 seconds for the whole grading run. It has 4 CPUs and 4096 MiB of memory. The output limit is 65536 bytes of stdout per program. The simulation cap is 2000000 device cycles. A failed build scores zero. A crash, timeout, malformed or extra output, or incomplete result fails the program.

A session limit applies. Ending your turn ends the work. Leave the finished model in `/app/vp`.

## When to stop

Stop when your model reproduces the device's interval counts exactly on probe programs shaped like the hidden long programs that you did not use to fit it. A spent probe budget is not a stopping point: the results you hold stay usable, so go on correcting the model against them for as long as it disagrees with any of them. A model that builds and runs but has not been compared with the device on such programs is not finished. Ending the turn ends the work: the model is graded once, as it stands.
