#include "quantum/backend_factory.hpp"
#include "../backends/cpu/cpu_backend.hpp"

#ifdef QUANTUM_ENABLE_GPU
#include "../backends/gpu/gpu_backend.hpp"
#endif

#ifdef QUANTUM_ENABLE_CUNQA
#include "../backends/cunqa/cunqa_backend.hpp"
#endif

#ifdef QUANTUM_ENABLE_QPU
#include "../backends/qpu/qpu_backend.hpp"
#include "../backends/qpu/qmio/qmio_backend.hpp"
#endif

#ifdef QUANTUM_ENABLE_QUEST
#include "../backends/quest/quest_backend.hpp"
#endif

#include <stdexcept>

namespace quantum {

std::unique_ptr<Backend> BackendFactory::create(DeviceType type) {
    switch (type) {
        case DeviceType::CPU:
            return std::make_unique<backends::CPUBackend>();
        case DeviceType::GPU:
            #ifdef QUANTUM_ENABLE_GPU
                return std::make_unique<backends::GPUBackend>();
            #else
                throw std::runtime_error("GPU backend was not built.");
            #endif
        case DeviceType::FPGA:
        case DeviceType::FPGA_EMULATOR:
            throw std::runtime_error("FPGA backend not implemented yet.");
        case DeviceType::CUNQA:
            #ifdef QUANTUM_ENABLE_CUNQA
                return std::make_unique<backends::CUNQABackend>();
            #else
                throw std::runtime_error("CUNQA backend was not built.");
            #endif
        case DeviceType::QMIO:
            #ifdef QUANTUM_ENABLE_QPU
                return std::make_unique<backends::QmioBackend>();
            #else
                throw std::runtime_error("QPU backend was not built.");
            #endif
        case DeviceType::QPU:
            throw std::runtime_error("QPU backend must be from specific provider.");
        case DeviceType::QuESTCPU:
        case DeviceType::QuESTGPU:
            #ifdef QUANTUM_ENABLE_QUEST
                // Same backend; the device type only picks where QuEST keeps the state.
                return std::make_unique<backends::QuESTBackend>(
                    type == DeviceType::QuESTGPU ? backends::QuESTBackend::Deployment::GPU
                                                 : backends::QuESTBackend::Deployment::CPU);
            #else
                throw std::runtime_error("QuEST backend was not built (configure with -DENABLE_QUEST_BACKEND=ON -DQUEST_ROOT=<path>).");
            #endif
        case DeviceType::CUSTOM:
            throw std::runtime_error("CUSTOM backend not implemented yet.");
    }
    throw std::runtime_error("Unknown DeviceType");
}

} // namespace quantum
