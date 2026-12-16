// Bell state on the QuEST simulator.
//   ./bell_state_quest        QuEST on the CPU (DeviceType::QuESTCPU)
//   ./bell_state_quest gpu    QuEST on the GPU (DeviceType::QuESTGPU, needs QuEST built with CUDA/HIP)
#include "quantum/circuit.hpp"
#include "quantum/runtime.hpp"
#include <cstring>
#include <iostream>

int main(int argc, char** argv) {
    using namespace quantum;

    // 1. Build the circuit with the user-facing API. No device concepts here.
    Circuit bell(2);
    bell.h(0).cnot(0, 1);

    // 2. Pick the device. QuESTCPU and QuESTGPU share one backend; the device
    //    type only decides where QuEST keeps the state vector.
    const bool gpu = argc > 1 && !std::strcmp(argv[1], "gpu");
    try {
        QuantumRuntime runtime(gpu ? DeviceType::QuESTGPU : DeviceType::QuESTCPU);
        std::cout << "Running on: " << runtime.device_name() << "\n\n";

        // 3. Inspect the exact state vector (fine for small circuits).
        runtime.run(bell);
        std::cout << "State vector:\n";
        auto state = runtime.state_vector();
        for (std::size_t i = 0; i < state.size(); ++i) {
            std::cout << "  |" << i << "> : " << state[i] << "\n";
        }

        // 4. Or sample it like real hardware would.
        std::cout << "\nMeasurement counts (1000 shots):\n";
        auto counts = runtime.sample_counts(bell, 1000);
        for (const auto& [bitstring, count] : counts) {
            std::cout << "  " << bitstring << " : " << count << "\n";
        }
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
