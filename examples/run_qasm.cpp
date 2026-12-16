// Imports an OpenQASM file and runs it on any backend.
//
//   ./run_qasm <file.qasm> [cpu|gpu|cunqa|qmio|quest_cpu|quest_gpu] [shots]
//
// The same imported Circuit runs unchanged on every backend: from_qasm()
// lowers all gates to the set every backend translates.
#include "quantum/qasm.hpp"
#include "quantum/runtime.hpp"

#include <cstdlib>
#include <cstring>
#include <iostream>

using namespace quantum;

static DeviceType parse_device(const char* s) {
    if (!std::strcmp(s, "cpu")) return DeviceType::CPU;
    if (!std::strcmp(s, "gpu")) return DeviceType::GPU;
    if (!std::strcmp(s, "cunqa")) return DeviceType::CUNQA;
    if (!std::strcmp(s, "qmio")) return DeviceType::QMIO;
    if (!std::strcmp(s, "quest_cpu")) return DeviceType::QuESTCPU;
    if (!std::strcmp(s, "quest_gpu")) return DeviceType::QuESTGPU;
    throw std::invalid_argument(std::string("unknown device '") + s +
                                "' (use cpu, gpu, cunqa, qmio, quest_cpu or quest_gpu)");
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "usage: " << argv[0] << " <file.qasm> [cpu|gpu|cunqa|qmio|quest_cpu|quest_gpu] [shots]\n";
        return 2;
    }
    try {
        const Circuit circuit = from_qasm_file(argv[1]);
        const DeviceType device = parse_device(argc > 2 ? argv[2] : "cpu");
        const std::size_t shots = argc > 3 ? std::strtoul(argv[3], nullptr, 10) : 1024;

        std::cout << "Imported " << argv[1] << ": " << circuit.num_qubits() << " qubits, "
                  << circuit.operations().size() << " gates\n";

        QuantumRuntime runtime(device);
        std::cout << "Running on: " << runtime.device_name() << "\n\n";

        for (const auto& [bitstring, count] : runtime.sample_counts(circuit, shots)) {
            std::cout << "  " << bitstring << " : " << count << "\n";
        }
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
