# QSYCL

QSYCL is an **open-source** C++ framework that extends the SYCL heterogeneous-computing standard to quantum computing. It exposes quantum simulators, emulators, and real QPUs as first-class SYCL devices, so a single circuit-construction API runs unchanged across backends. Thus, switching hardware is just a matter of changing a device type, with no change to circuit-level code.

Contributions and new backends are welcome; see [Adding a new device backend](#adding-a-new-device-backend) below.

## Architecture

```
Circuit API        include/quantum/circuit.hpp, src/circuit.cpp
                    (gates + measurement, no device knowledge)
       |
Quantum Runtime     include/quantum/runtime.hpp, src/runtime.cpp
                    (state lifecycle, scheduling gates onto a Backend)
       |
Device Selector     include/quantum/device_selector.hpp, src/device_selector.cpp
                    (wraps SYCL device selection: CPU/GPU/FPGA/custom)
       |
Backend             include/quantum/backend.hpp (abstract interface)
Implementation      backends/cpu/     <- state-vector simulator, host
                    backends/gpu/     <- state-vector simulator, NVIDIA GPU
                    backends/cunqa/   <- delegates to the CUNQA emulator
                    backends/qpu/     <- abstract QPU interface + QMIO implementation
```

Only `Backend` is device-specific. `Circuit`, `QuantumRuntime`, and `DeviceSelector`
are fully device-agnostic.

## Build

Requires the Intel oneAPI DPC++/C++ Compiler (`icpx`), which provides SYCL.

```bash
source /path/to/intel/oneapi/setvars.sh   # sets up icpx on PATH
cmake -B build # -DENABLE_GPU_BACKEND=ON -DENABLE_CUNQA_BACKEND=ON -DENABLE_QPU_BACKEND=ON
cmake --build build
./build/bell_state
```

If you're on a machine without Intel oneAPI, you can substitute another SYCL
implementation (AdaptiveCpp/hipSYCL, ComputeCpp) by changing the compiler and,
if needed, the `-fsycl` flags in `CMakeLists.txt` to that implementation's equivalents.

## Usage

```cpp
#include "quantum/circuit.hpp"
#include "quantum/runtime.hpp"

using namespace quantum;

Circuit bell(2);
bell.h(0).cnot(0, 1);   // or bell.h(0); bell.cnot(0,1);

QuantumRuntime runtime(DeviceType::CPU);
runtime.run(bell);

auto state = runtime.state_vector();             // exact amplitudes (only simulated backends)
auto counts = runtime.sample_counts(bell, 1000);  // simulated measurement shots
```

Chainable gate calls: `h`, `x`, `y`, `z`, `s`, `t`, `rx`, `ry`, `rz`, `cnot`, `cz`, `crx`, `cry`, `crz`, `swap`, `measure`.

Multi-controlled X: `ccx(a, b, target)` (Toffoli) and `mcx({c0, c1, ...}, target)` for any number of controls. They are recorded as one `GateType::MCX` op (`qubits = {controls..., target}`). The CPU and GPU backends apply it natively in a single kernel. CUNQA and the QPU backends decompose it into `h`/`cx`/`rz`/`t`/`tdg`: 6 CNOTs for a Toffoli, and 2^(k+1)-2 CNOTs for k ≥ 3 controls, so keep k small on those backends.

Print any circuit with `std::cout << circuit;` (or `circuit.draw()` for the string):

```
     ┌───┐              ┌─┐
q_0: ┤ H ├──■───────────┤M├───
     └───┘┌─┴─┐┌───────┐└╥┘
q_1: ─────┤ X ├┤ Rz(π) ├─╫────
          └───┘└───────┘ ║ ┌─┐
q_2: ────────────────────╫─┤M├
                         ║ └╥┘
c: 2/════════════════════╩══╩═
                         0  1
```

`■` marks a control and `X` the ends of a swap. Measurements go down to the classical register `c`, labelled with their bit position in the result. Symbolic parameters print as `θ[0]`, `θ[1]`, ... Lines longer than 80 characters fold; use `circuit.draw(width)` to change width, or `circuit.draw(0)` to never fold.

### Importing OpenQASM

Existing OpenQASM 2.0 programs (and the matching OpenQASM 3 subset) can be imported as a `Circuit` and run on any backend:

```cpp
#include "quantum/qasm.hpp"

Circuit c = from_qasm_file("ghz.qasm");          // or from_qasm(qasm_text)
QuantumRuntime runtime(DeviceType::CUNQA);        // any backend
auto counts = runtime.sample_counts(c, 1000);
```

Every qelib1/stdgates gate (`u1/u2/u3`, `p`, `sx`, `cy`, `ch`, `cp`, `cu3`, `rxx/ryy/rzz`, `cswap`, ...) and every user `gate` definition is lowered to the gate set all backends translate (`h x y z s sdg t tdg rx ry rz cx cz swap crx cry crz mcx`). `ccx`, `c3x`, `c4x` and `mcx` become a single `Circuit::mcx` op. The lowering is exact up to a global phase, which measurements cannot see. Measurements are kept in classical-bit order. `reset`, classical `if`, `opaque` gates and gates after a measurement on the same qubit are rejected with a `QasmError` that gives the line number. See [include/quantum/qasm.hpp](include/quantum/qasm.hpp) for the full list.

## Backends

| Backend | Device type | What it does | Details |
|---|---|---|---|
| CPU | `DeviceType::CPU` | State-vector simulator, SYCL kernels on host | [backends/cpu/README.md](backends/cpu/README.md) |
| GPU | `DeviceType::GPU` | State-vector simulator, SYCL kernels on NVIDIA GPU, state resident in USM | [backends/gpu/README.md](backends/gpu/README.md) |
| CUNQA | `DeviceType::CUNQA` | Delegates to a qraised CUNQA vQPU over ZeroMQ; falls back to CPU | [backends/cunqa/README.md](backends/cunqa/README.md) |
| QMIO | `DeviceType::QMIO` | Concrete implementation for CESGA's QMIO, using an abstract QPU interface | [backends/qpu/README.md](backends/qpu/README.md) |

The CPU and GPU backends compute locally via SYCL kernels; CUNQA and QPU use SYCL only for device selection and delegate execution to an external system.

## Adding a new device backend

1. Create `backends/<name>/` implementing the `Backend` interface from
   `include/quantum/backend.hpp` (mirror `backends/cpu` for simulation or `backends/cunqa` for dispatchers).
2. Define the new `DeviceType` in `include/quantum/device_selector.hpp`.
3. Define `DeviceSelector::make_queue(DeviceType::<Name>)` in `src/device_selector.cpp`.
4. Register it in `src/backend_factory.cpp`'s `BackendFactory::create()`.
5. Add the new source file and include dir to `CMakeLists.txt`.
6. Add a `backends/<name>/README.md` documenting it, and link it from the table above.

Nothing in `Circuit`, `QuantumRuntime`, or user code needs to change: callers just pass
the new `DeviceType` instead of `DeviceType::CPU`.

For hardware SYCL can't auto-detect with a built-in selector (a custom ASIC, a specific
FPGA image, picking among several GPUs by memory size), use
`DeviceSelector::make_queue_custom()` with your own scoring function and construct that
backend directly instead of going through `BackendFactory`.

## Known limitations of this reference implementation

- State-vector simulation only: memory is `O(2^n)`, so it's practical up to roughly
  26–28 qubits depending on available RAM.
- No gate fusion or circuit optimization pass: gates are applied one at a time, exactly
  as scheduled.
- `CPUBackend::sample()` of simulator backends regenerates the full probability distribution each call rather
  than caching it across repeated sampling.

## Build from Dockerfile to Apptainer

The Dockerfile provides the SYCL environment and compiles the library. First, build and test the Docker image:

```bash
docker build -t qsycl .
docker run --rm -it qsycl
```

Once the image has been verified, convert it to an Apptainer SIF image:

```bash
apptainer build qsycl.sif docker-daemon://qsycl:latest
```

The resulting `qsycl.sif` image contains the required environment, dependencies, and compiled library.


## Next steps

- [ ] Additional simulator backends beyond the current state-vector CPU/GPU implementations.
- [ ] Additional QPU hardware behind the existing abstract QPU interface, alongside QMIO.
- [ ] Extensive benchmarking.
- [ ] Gate fusion / circuit optimization passes ahead of execution.

## License

MIT License — Copyright (c) 2026 Nicolás Fernández Otero

Permission is hereby granted, free of charge, to any person obtaining a copy of this
software and associated documentation files (the "Software"), to deal in the Software
without restriction, including without limitation the rights to use, copy, modify,
merge, publish, distribute, sublicense, and/or sell copies of the Software, and to
permit persons to whom the Software is furnished to do so, subject to the following
conditions:

The above copyright notice and this permission notice shall be included in all copies
or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A
PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT
HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF
CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR
THE USE OR OTHER DEALINGS IN THE SOFTWARE.
