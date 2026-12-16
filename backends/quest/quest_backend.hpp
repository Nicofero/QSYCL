#pragma once

#include "quantum/backend.hpp"

#include <memory>
#include <random>
#include <string>
#include <vector>

namespace quantum::backends {

// QuEST (https://quest.qtechtheory.org, v4 API) behind QSYCL's Backend interface.
//
// QuEST is an external state-vector simulator, so this is a delegating backend
// like CUNQA: QSYCL does no simulation of its own here, every gate, expectation
// value and probability is computed by QuEST on QuEST's own memory.
//
// One implementation serves two QSYCL devices. The device only decides where
// QuEST places the state (its "deployment"):
//   DeviceType::QuESTCPU -> QuESTBackend(Deployment::CPU): Qureg in host memory,
//                           OpenMP-multithreaded if QuEST was built with it.
//   DeviceType::QuESTGPU -> QuESTBackend(Deployment::GPU): Qureg in GPU memory,
//                           needs QuEST built with CUDA (or HIP).
// Everything else (gate mapping, sampling, expectations) is shared.
//
// QuEST types never appear in this header (pimpl), so code that includes it
// does not need QuEST's include paths.
class QuESTBackend : public Backend {
public:
    enum class Deployment { CPU, GPU };

    explicit QuESTBackend(Deployment where);
    ~QuESTBackend() override;
    QuESTBackend(const QuESTBackend&) = delete;
    QuESTBackend& operator=(const QuESTBackend&) = delete;

    // Reuses the current Qureg (reset to |0...0>) when the qubit count is
    // unchanged, so a batch of same-size circuits allocates only once.
    void initialize(std::size_t num_qubits) override;
    void apply_gate(const GateOp& op) override;
    std::vector<Complex> get_state() const override;

    // Computed by QuEST on the device; only the 2^n probabilities come back.
    std::vector<double> probabilities() const override;

    // Marginal probabilities of the measured qubits are computed by QuEST on
    // the device (2^k values for k measured qubits); the shots are drawn on the
    // host from that distribution. The state is not collapsed.
    std::vector<unsigned long long> sample(
        const std::vector<std::size_t>& qubits, std::size_t shots) override;

    std::string device_name() const override;

    // <psi|H|psi> with QuEST's calcExpecPauliStrSum (on the device, no state
    // copy). Backend's default expectation_batch() calls this once per circuit,
    // so batches run one circuit after another inside QuEST.
    double expectation(const Observable& obs) override;

    Deployment deployment() const { return where_; }

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    Deployment where_;
    std::size_t num_qubits_ = 0;
    std::mt19937_64 rng_{std::random_device{}()};

    void require_state(const char* what) const;
};

} // namespace quantum::backends
