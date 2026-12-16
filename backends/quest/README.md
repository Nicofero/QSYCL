# QuEST backend

`quest_backend.cpp` runs QSYCL circuits on the [QuEST](https://quest.qtechtheory.org)
state-vector simulator (v4 API). Like CUNQA it is a **delegating backend**: QSYCL builds
the circuit and QuEST does all the simulation, in its own memory, with its own kernels.
Its main use is as a reference point: the benchmarks in `examples/benchmarking/` can run
the same circuits on QSYCL's own simulators and on QuEST.

## One backend, two devices

QuEST is exposed as two QSYCL devices that share one implementation (`QuESTBackend`).
The device type only decides where QuEST keeps the state vector:

| Device type | QuEST deployment | Requirement |
|---|---|---|
| `DeviceType::QuESTCPU` | state in host memory, OpenMP-multithreaded | any QuEST build (OpenMP if QuEST was built with it) |
| `DeviceType::QuESTGPU` | state in GPU memory | QuEST built with `-DQUEST_ENABLE_CUDA=ON` (or `-DQUEST_ENABLE_HIP=ON`) |

```cpp
QuantumRuntime runtime(DeviceType::QuESTCPU);   // or DeviceType::QuESTGPU
```

`DeviceType::QuESTGPU` throws at construction if QuEST has no GPU acceleration (built
without CUDA/HIP, or no GPU visible), so a benchmark skips that device instead of
silently running on the CPU.

## Building

Build QuEST first (double precision, the default), then point QSYCL at it with
`QUEST_ROOT`, either as a CMake variable or as an environment variable:

```bash
# QuEST, CPU only (OpenMP):
cmake -S ~/QuEST -B ~/QuEST/build && cmake --build ~/QuEST/build -j
# QuEST with GPU support (needed for DeviceType::QuESTGPU), e.g. an RTX 3080 Ti (sm_86):
cmake -S ~/QuEST -B ~/QuEST/build_cuda -DQUEST_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 \
      -DCMAKE_CUDA_COMPILER=/usr/bin/nvcc -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-12
cmake --build ~/QuEST/build_cuda -j

# QSYCL with the QuEST backend:
cmake -B build -DENABLE_QUEST_BACKEND=ON -DQUEST_ROOT=$HOME/QuEST
cmake --build build --target bell_state_quest
./build/bell_state_quest        # QuESTCPU
./build/bell_state_quest gpu    # QuESTGPU
```

`QUEST_ROOT` can be either:

- **an installed QuEST** (`cmake --install`): QSYCL uses its exported CMake package from
  `<QUEST_ROOT>/lib/cmake/QuEST` (target `QuEST::QuEST`);
- **a QuEST source tree built in place**: headers from `<QUEST_ROOT>/quest/include`, and the
  generated `quest/include/config.h` and `libQuEST` from the build directory, by default
  `<QUEST_ROOT>/build` (override with `-DQUEST_BUILD_DIR=<dir>`).

**nvcc and the host compiler.** QuEST passes its C++ compiler to nvcc as the host
compiler. Each CUDA version accepts only some GCC versions: CUDA 12.0 (Ubuntu's
`/usr/bin/nvcc`) rejects GCC 13 with `unsupported GNU version! gcc versions later than 12
are not supported`. Give nvcc a GCC it supports with `-DCMAKE_CUDA_HOST_COMPILER=g++-12`
(QuEST's own C++ files can stay on GCC 13). A newer CUDA toolkit (e.g. 13.x) accepts
GCC 13, but its runtime must not be newer than what the NVIDIA driver supports (the
"CUDA Version" shown by `nvidia-smi`), or every GPU call fails at run time.

To keep a CPU-only and a GPU build of QuEST side by side, build them in different
directories and select one with `QUEST_BUILD_DIR`:

```bash
cmake -B build -DENABLE_QUEST_BACKEND=ON -DQUEST_ROOT=$HOME/QuEST -DQUEST_BUILD_DIR=$HOME/QuEST/build_cuda
```

QuEST must be built with double precision (`FLOAT_PRECISION=2`, its default); the backend
checks this at compile time.

## How QSYCL maps onto QuEST

- **Environment.** QuEST's environment is per process and can only be initialised once,
  so every `QuESTBackend` shares one: it is created with automated deployments
  (`initCustomQuESTEnv(0, -1, -1)`: no MPI, GPU and OpenMP if available) the first time a
  QuEST device is used, and finalised at exit.
- **Errors are exceptions.** QuEST's default error handler calls `exit()`. The backend
  replaces it with one that throws `std::runtime_error`, so for example a Qureg too large
  for memory makes a benchmark point fail instead of ending the whole process.
- **Qureg reuse.** `initialize(n)` allocates a Qureg once per qubit count and only resets
  it to |0...0> for the next circuit of the same size.
- **Gates** map to QuEST's own functions (`applyHadamard`, `applyRotateX`,
  `applyControlledPauliX`, `applyMultiControlledPauliX`, ...). `U(θ, φ, λ)` has no QuEST
  equivalent and is applied as QSYCL's own 2×2 matrix (`applyCompMatr1`); S† and T† are
  phase shifts. Rotations follow the same convention as QSYCL (`exp(-iθP/2)`), and qubit
  `k` is bit `k` of the basis index in both, so states match QSYCL's CPU backend
  exactly (checked by `tests/test_quest.cpp`).
- **`expectation()`** uses `calcExpecPauliStrSum` on the device: no state copy. The
  Observable is converted to a QuEST `PauliStrSum` once and reused while it does not
  change (a VQE evaluates the same Hamiltonian every time).
- **`expectation_batch()`** is Backend's default: the circuits of a batch run one after
  another inside QuEST, each evaluated with `expectation()`. QuEST has no batched
  multi-state evaluation and no on-device optimizer loop, so in `bench_vqe` the `native`
  method falls back to `host`.
- **`sample()`** computes the marginal probabilities of the measured qubits with
  `calcProbsOfAllMultiQubitOutcomes` (on the device; only 2^k values for k measured qubits
  reach the host) and draws the shots on the host. The state is not collapsed.
- **`probabilities()`** is computed by QuEST on the device; `get_state()` copies the
  amplitudes back with `getQuregAmps`.

## Benchmarking

The benchmark programs accept `quest_cpu` and `quest_gpu` as device names:

```bash
./build/bench_circuit --devices quest_cpu,cpu --modes latency,throughput
./build/bench_vqe --devices quest_cpu --methods host,sequential
scripts/benchmarking.sh quest_cpu                      # VQE sweep (also quest_gpu)
CIRCUIT_DEVICES=quest_cpu scripts/benchmarking.sh circuit
```

Notes for fair comparisons:

- QuEST's CPU threads follow `OMP_NUM_THREADS` (default: every core). Set it to the same
  core count the other backends get. On small states QuEST's cost is dominated by
  OpenMP overhead (one parallel region per gate and per Pauli term), so fewer threads
  can be faster there.
- In `bench_vqe`, QuEST's `host` method computes each expectation inside QuEST, while
  `sequential` copies the state out and reduces it on the host. For small states the
  copy is cheaper than QuEST's per-term OpenMP regions, so `sequential` can be the faster
  of the two below ~14 qubits.
