cmake_minimum_required(VERSION 3.20)

if(NOT DEFINED CMAKE_CXX_COMPILER)
    set(CMAKE_CXX_COMPILER icpx CACHE STRING "C++ compiler")
endif()

project(quantum_sycl CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
option(ENABLE_GPU_BACKEND "Build the SYCL GPU backend" OFF)
option(ENABLE_CUNQA_BACKEND "Build the CUNQA backend" OFF)
option(ENABLE_QPU_BACKEND "Build the QPU backend" OFF)


# This project targets Intel oneAPI DPC++ (icpx). Configure with:
#   cmake -B build -DCMAKE_CXX_COMPILER=icpx
if(NOT CMAKE_CXX_COMPILER MATCHES "icpx")
    message(WARNING
        "CMAKE_CXX_COMPILER is not icpx. Configure with "
        "-DCMAKE_CXX_COMPILER=icpx to build with SYCL support.")
endif()

add_compile_options(-fsycl)
add_link_options(-fsycl)

# GPU builds: every target is compiled for CUDA and for spir64 (CPU), and every
# executable is linked with both. The device images are packed into the binary at
# the final executable link, so the targets must be set globally: a PRIVATE link
# option on a static library is never applied to the executables that use it.
if(ENABLE_GPU_BACKEND)
    add_compile_options(-fsycl-targets=nvptx64-nvidia-cuda,spir64)
    add_link_options(-fsycl-targets=nvptx64-nvidia-cuda,spir64)
endif()

# --- Core library: Circuit API + Runtime + device selector (device-agnostic) ---
add_library(quantum_core
    src/circuit.cpp
    src/runtime.cpp
    src/device_selector.cpp
    src/backend_factory.cpp
    src/backend.cpp
    src/observable.cpp
    src/vqa.cpp
    src/gradient_utils.cpp
    src/native_vqa.cpp
    src/shot_expectation.cpp
    src/qasm_import.cpp
    src/circuit_draw.cpp
)
target_include_directories(quantum_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

if(ENABLE_GPU_BACKEND)
    target_compile_definitions(quantum_core PRIVATE QUANTUM_ENABLE_GPU)
endif()

if(ENABLE_CUNQA_BACKEND)
    target_compile_definitions(quantum_core PRIVATE QUANTUM_ENABLE_CUNQA)
endif()

if(ENABLE_QPU_BACKEND)
    target_compile_definitions(quantum_core PRIVATE QUANTUM_ENABLE_QPU)
endif()

# --- Algorithms library: ansatzes, Hamiltonian builders, vqe()/qaoa() ---
# Built on top of quantum_core only (Circuit/Observable/VQA); backends are
# reached through the runtime, so this does not depend on any backend target.
add_library(quantum_algorithms
    src/algorithms/ansatz.cpp
    src/algorithms/hamiltonians.cpp
    src/algorithms/algorithms.cpp
)
target_include_directories(quantum_algorithms PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(quantum_algorithms PUBLIC quantum_core)

# --- CPU backend ---
add_library(quantum_backend_cpu
    backends/cpu/cpu_backend.cpp
)
target_include_directories(quantum_backend_cpu PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/backends/cpu
)
target_link_libraries(quantum_core PUBLIC quantum_backend_cpu)
target_link_libraries(quantum_backend_cpu PUBLIC quantum_core)


# --- GPU backend ---
if(ENABLE_GPU_BACKEND)
    add_library(quantum_backend_gpu
        backends/gpu/gpu_backend.cpp
    )
    target_include_directories(quantum_backend_gpu PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/backends/gpu
    )
    target_link_libraries(quantum_core PUBLIC quantum_backend_gpu)
    target_link_libraries(quantum_backend_gpu PUBLIC quantum_core)
endif()


if(ENABLE_CUNQA_BACKEND OR ENABLE_QPU_BACKEND)
    # CUNQABackend and QPUBackend talks to cunqa directly over ZeroMQ + a JSON registry
    # file (see backends/cunqa/cunqa_backend.cpp for why -- cunqa's own
    # CMake install doesn't export a linkable C++ library). That means
    # two new, ordinary dependencies, unrelated to cunqa's own build:
    #   - nlohmann::json  (header-only)
    #   - libzmq + cppzmq (libzmq is a compiled lib; cppzmq is the
    #     header-only zmq.hpp C++ wrapper cunqa's own client uses)
    #
    # We prefer whatever's already on the system (likely on an HPC
    # cluster via a module or system package) and only fall back to
    # fetching sources if nothing is found. The libzmq wire protocol is
    # stable across versions, so this does NOT need to match whatever
    # version cunqa itself was built against.

    include(FetchContent)

    find_package(nlohmann_json 3.11 QUIET)
    if(NOT nlohmann_json_FOUND)
        message(STATUS "nlohmann_json not found on system, fetching it")
        FetchContent_Declare(nlohmann_json
            GIT_REPOSITORY https://github.com/nlohmann/json.git
            GIT_TAG v3.11.3
        )
        FetchContent_MakeAvailable(nlohmann_json)
    endif()

    # libzmq: try a CMake package config first (common if installed via
    # a package manager or built+installed manually), then pkg-config
    # (common for a plain ./configure && make install or system package).
    find_package(ZeroMQ QUIET)
    if(NOT ZeroMQ_FOUND)
        find_package(PkgConfig QUIET)
        if(PkgConfig_FOUND)
            pkg_check_modules(ZMQ QUIET libzmq)
        endif()
    endif()

    if(NOT ZeroMQ_FOUND AND NOT ZMQ_FOUND)
        message(WARNING
            "libzmq not found via find_package(ZeroMQ) or pkg-config. "
            "Install it (or 'module load' it on an HPC cluster) and "
            "re-configure, or point CMAKE_PREFIX_PATH/PKG_CONFIG_PATH "
            "at it -- ZeroMQ is not fetched/built automatically here "
            "since it's a compiled system library, not header-only.")
    endif()

    # cppzmq (zmq.hpp): header-only, rarely packaged on its own, so we
    # fetch it directly rather than requiring the system to have it.
    find_package(cppzmq QUIET)
    if(NOT cppzmq_FOUND)
        message(STATUS "cppzmq not found on system, fetching it")
        set(CPPZMQ_BUILD_TESTS OFF CACHE BOOL "" FORCE)
        FetchContent_Declare(cppzmq
            GIT_REPOSITORY https://github.com/zeromq/cppzmq.git
            GIT_TAG v4.10.0
        )
        FetchContent_MakeAvailable(cppzmq)
    endif()
    
endif()

# --- CUNQA backend ---
if(ENABLE_CUNQA_BACKEND)

    add_library(quantum_backend_cunqa
        backends/cunqa/cunqa_backend.cpp
    )
    target_include_directories(quantum_backend_cunqa PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/backends/cunqa
    )

    # CUNQABackend falls back to CPUBackend when no vQPU is found (see
    # cunqa_backend.cpp), so it needs cpu_backend.hpp and the compiled
    # quantum_backend_cpu target -- quantum_core links quantum_backend_cpu
    # PUBLIC already, but we depend on it directly too since we #include
    # its header, not just transitively use it.
    target_link_libraries(quantum_backend_cunqa PUBLIC
        quantum_core
        quantum_backend_cpu
        nlohmann_json::nlohmann_json
    )

    if(TARGET cppzmq)
        target_link_libraries(quantum_backend_cunqa PUBLIC cppzmq)
    else()
        # find_package(cppzmq) succeeded but didn't define the usual
        # imported target name on this system -- link libzmq directly.
        target_include_directories(quantum_backend_cunqa PUBLIC ${cppzmq_SOURCE_DIR})
    endif()

    if(ZeroMQ_FOUND)
        target_link_libraries(quantum_backend_cunqa PUBLIC libzmq)
    elseif(ZMQ_FOUND)
        target_include_directories(quantum_backend_cunqa PUBLIC ${ZMQ_INCLUDE_DIRS})
        target_link_libraries(quantum_backend_cunqa PUBLIC ${ZMQ_LIBRARIES})
    endif()

    target_link_libraries(quantum_core PUBLIC quantum_backend_cunqa)
    target_link_libraries(quantum_backend_cunqa PUBLIC quantum_core)
endif()


# --- QPU backend ---
if(ENABLE_QPU_BACKEND)

    # QPU backend uses nlohmann::json and ZeroMQ, just like CUNQA.
    # The dependencies are fetched or discovered in the CUNQA block
    # above when both backends are enabled.

    add_library(quantum_backend_qpu
        backends/qpu/qpu_backend.cpp
        backends/qpu/qmio/qmio_backend.cpp
        backends/qpu/utils/qasm2_export.cpp
        backends/qpu/utils/safe_pickle.cpp
    )

    target_include_directories(quantum_backend_qpu PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/backends/qpu
        ${CMAKE_CURRENT_SOURCE_DIR}/backends/qpu/qmio
        ${CMAKE_CURRENT_SOURCE_DIR}/backends/qpu/utils
    )

    target_link_libraries(quantum_backend_qpu PUBLIC
        quantum_core
        quantum_backend_cpu
        nlohmann_json::nlohmann_json
    )

    if(TARGET cppzmq)
        target_link_libraries(quantum_backend_qpu PUBLIC cppzmq)
    else()
        target_include_directories(quantum_backend_qpu PUBLIC
            ${cppzmq_SOURCE_DIR}
        )
    endif()

    if(ZeroMQ_FOUND)
        target_link_libraries(quantum_backend_qpu PUBLIC libzmq)
    elseif(ZMQ_FOUND)
        target_include_directories(quantum_backend_qpu PUBLIC
            ${ZMQ_INCLUDE_DIRS}
        )
        target_link_libraries(quantum_backend_qpu PUBLIC
            ${ZMQ_LIBRARIES}
        )
    endif()

    target_link_libraries(quantum_core PUBLIC quantum_backend_qpu)
    target_link_libraries(quantum_backend_qpu PUBLIC quantum_core)

endif()

# --- Example GPU ---
if(ENABLE_GPU_BACKEND)
    add_executable(bell_state_gpu examples/bell_state_gpu.cpp)
    target_link_libraries(bell_state_gpu PRIVATE quantum_core)
endif()

# --- Example CPU --- 
add_executable(bell_state examples/bell_state.cpp)
target_link_libraries(bell_state PRIVATE quantum_core)


# --- Example VQE (works on any backend; swap the DeviceType in the source) ---
add_executable(vqe examples/vqe.cpp)
target_link_libraries(vqe PRIVATE quantum_core)

# --- Run an OpenQASM file on any backend: ./run_qasm <file.qasm> [cpu|gpu|cunqa|qmio] [shots] ---
add_executable(run_qasm examples/run_qasm.cpp)
target_link_libraries(run_qasm PRIVATE quantum_core)

# --- Examples using the ansatz library and the vqe()/qaoa() drivers ---
add_executable(vqe_ising examples/vqe_ising.cpp)
target_link_libraries(vqe_ising PRIVATE quantum_algorithms)
add_executable(qaoa_maxcut examples/qaoa_maxcut.cpp)
target_link_libraries(qaoa_maxcut PRIVATE quantum_algorithms)

# Native vs host-loop timing sweep: ./bench_native [circuit_dev] [optimizer_dev] [min_q] [max_q] [iters] [reps]
add_executable(bench_native examples/bench_native.cpp)
target_link_libraries(bench_native PRIVATE quantum_algorithms)

# Native vs host-loop timing sweep: ./bench_native [circuit_dev] [optimizer_dev] [min_q] [max_q] [iters] [reps]
add_executable(bench_cunqa examples/bench_cunqa.cpp)
target_link_libraries(bench_cunqa PRIVATE quantum_algorithms)

# General VQE benchmark: every execution method (native / host / sequential) on every
# built backend, plus a CUNQA vQPU-count sweep. Driven over SLURM by scripts/benchmarking.sh.
option(BUILD_BENCH "Build the benchmarking executables" OFF)
if(BUILD_BENCH)
    add_executable(bench_vqe examples/benchmarking/bench_vqe.cpp)
    target_link_libraries(bench_vqe PRIVATE quantum_algorithms)

# Single-circuit latency and qubit limits per backend (no VQE batching).
add_executable(bench_circuit examples/benchmarking/bench_circuit.cpp)
target_link_libraries(bench_circuit PRIVATE quantum_algorithms)
endif()

# --- Tests (host-only logic: Param/bind/Observable/VQA) ---
option(BUILD_TESTS "Build the unit tests" OFF)
if(BUILD_TESTS)
    add_executable(test_vqa tests/test_vqa.cpp)
    target_link_libraries(test_vqa PRIVATE quantum_core)

    # SYCL-native kernels vs an independent host simulator. Run it on the
    # devices you actually use:  ./test_native_vqa [cpu|gpu] [cpu|gpu]
    add_executable(test_native_vqa tests/test_native_vqa.cpp)
    target_include_directories(test_native_vqa PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
    target_link_libraries(test_native_vqa PRIVATE quantum_core)

    # Ansatz library, Hamiltonian builders, vqe()/qaoa(). Works on any backend:
    #   ./test_algorithms [cpu|gpu]      (no argument = host reference backend)
    add_executable(test_algorithms tests/test_algorithms.cpp)
    target_include_directories(test_algorithms PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
    target_link_libraries(test_algorithms PRIVATE quantum_algorithms)

    # OpenQASM importer: every gate lowering vs its exact unitary. Host-only.
    add_executable(test_qasm tests/test_qasm.cpp)
    target_link_libraries(test_qasm PRIVATE quantum_core)

    # Circuit::draw() ASCII diagrams. Host-only.
    add_executable(test_draw tests/test_draw.cpp)
    target_link_libraries(test_draw PRIVATE quantum_core)
endif()

# --- Example CUNQA ---
if (ENABLE_CUNQA_BACKEND)
    add_executable(bell_state_cunqa examples/bell_state_cunqa.cpp)
    target_link_libraries(bell_state_cunqa PRIVATE quantum_core)

endif()

# --- Example QPU ---
if (ENABLE_QPU_BACKEND)
    add_executable(bell_state_qpu examples/bell_state_qpu.cpp)
    target_link_libraries(bell_state_qpu PRIVATE quantum_core)
endif()