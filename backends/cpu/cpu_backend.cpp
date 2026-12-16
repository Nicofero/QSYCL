#include "cpu_backend.hpp"
#include "quantum/gates.hpp"
#include "quantum/native_vqa.hpp"
#include "quantum/sampling.hpp"
#include "quantum/device_selector.hpp"
#include <stdexcept>
#include <algorithm>
#include <numeric>

namespace quantum::backends {

CPUBackend::CPUBackend()
    : queue_(DeviceSelector::make_queue(DeviceType::CPU)) {}

void CPUBackend::initialize(std::size_t num_qubits) {
    if (num_qubits == 0 || num_qubits > 30) {
        throw std::invalid_argument("CPUBackend: num_qubits must be in [1, 30] for this reference implementation");
    }
    num_qubits_ = num_qubits;
    std::size_t dim = std::size_t(1) << num_qubits;
    state_.assign(dim, Complex(0.0, 0.0));
    state_[0] = Complex(1.0, 0.0);
}

void CPUBackend::apply_single_qubit_matrix(std::size_t qubit, const Matrix2x2& m) {
    std::size_t dim = state_.size();
    std::size_t mask = std::size_t(1) << qubit;

    sycl::buffer<Complex, 1> buf(state_.data(), sycl::range<1>(dim));
    queue_.submit([&](sycl::handler& h) {
        auto acc = buf.get_access<sycl::access::mode::read_write>(h);
        Matrix2x2 mat = m; // captured by value, kernel-safe
        h.parallel_for(sycl::range<1>(dim / 2), [=](sycl::id<1> idx) {
            std::size_t i = idx[0];
            std::size_t low = i & (mask - 1);
            std::size_t high = i & ~(mask - 1);
            std::size_t i0 = (high << 1) | low;
            std::size_t i1 = i0 | mask;

            Complex a0 = acc[i0];
            Complex a1 = acc[i1];
            acc[i0] = mat[0] * a0 + mat[1] * a1;
            acc[i1] = mat[2] * a0 + mat[3] * a1;
        });
    }).wait();
}

void CPUBackend::apply_controlled_matrix(std::size_t control, std::size_t target, const Matrix2x2& m) {
    std::size_t dim = state_.size();
    std::size_t mask_t = std::size_t(1) << target;
    std::size_t mask_c = std::size_t(1) << control;

    sycl::buffer<Complex, 1> buf(state_.data(), sycl::range<1>(dim));
    queue_.submit([&](sycl::handler& h) {
        auto acc = buf.get_access<sycl::access::mode::read_write>(h);
        Matrix2x2 mat = m;
        h.parallel_for(sycl::range<1>(dim / 2), [=](sycl::id<1> idx) {
            std::size_t i = idx[0];
            std::size_t low = i & (mask_t - 1);
            std::size_t high = i & ~(mask_t - 1);
            std::size_t i0 = (high << 1) | low;
            std::size_t i1 = i0 | mask_t;

            if (i0 & mask_c) { // control bit is identical on i0 and i1
                Complex a0 = acc[i0];
                Complex a1 = acc[i1];
                acc[i0] = mat[0] * a0 + mat[1] * a1;
                acc[i1] = mat[2] * a0 + mat[3] * a1;
            }
        });
    }).wait();
}

void CPUBackend::apply_multi_controlled_matrix(const std::vector<std::size_t>& controls,
                                               std::size_t target, const Matrix2x2& m) {
    std::size_t dim = state_.size();
    std::size_t mask_t = std::size_t(1) << target;
    std::size_t mask_c = 0;
    for (std::size_t c : controls) mask_c |= std::size_t(1) << c;

    sycl::buffer<Complex, 1> buf(state_.data(), sycl::range<1>(dim));
    queue_.submit([&](sycl::handler& h) {
        auto acc = buf.get_access<sycl::access::mode::read_write>(h);
        Matrix2x2 mat = m;
        h.parallel_for(sycl::range<1>(dim / 2), [=](sycl::id<1> idx) {
            std::size_t i = idx[0];
            std::size_t low = i & (mask_t - 1);
            std::size_t high = i & ~(mask_t - 1);
            std::size_t i0 = (high << 1) | low;
            std::size_t i1 = i0 | mask_t;

            if ((i0 & mask_c) == mask_c) { // all controls set (same on i0 and i1)
                Complex a0 = acc[i0];
                Complex a1 = acc[i1];
                acc[i0] = mat[0] * a0 + mat[1] * a1;
                acc[i1] = mat[2] * a0 + mat[3] * a1;
            }
        });
    }).wait();
}

void CPUBackend::apply_swap_gate(std::size_t qubit_a, std::size_t qubit_b) {
    std::size_t dim = state_.size();
    std::size_t mask_a = std::size_t(1) << qubit_a;
    std::size_t mask_b = std::size_t(1) << qubit_b;

    sycl::buffer<Complex, 1> buf(state_.data(), sycl::range<1>(dim));
    queue_.submit([&](sycl::handler& h) {
        auto acc = buf.get_access<sycl::access::mode::read_write>(h);
        h.parallel_for(sycl::range<1>(dim), [=](sycl::id<1> idx) {
            std::size_t i = idx[0];
            if ((i & mask_a) == 0 && (i & mask_b) != 0) {
                std::size_t j = (i | mask_a) & ~mask_b;
                Complex tmp = acc[i];
                acc[i] = acc[j];
                acc[j] = tmp;
            }
        });
    }).wait();
}

void CPUBackend::apply_gate(const GateOp& op) {
    using namespace quantum::gates;
    switch (op.type) {
        case GateType::H:  apply_single_qubit_matrix(op.qubits[0], H()); break;
        case GateType::X:  apply_single_qubit_matrix(op.qubits[0], X()); break;
        case GateType::Y:  apply_single_qubit_matrix(op.qubits[0], Y()); break;
        case GateType::Z:  apply_single_qubit_matrix(op.qubits[0], Z()); break;
        case GateType::S:  if (op.dagger) apply_single_qubit_matrix(op.qubits[0], Sdg());
                           else apply_single_qubit_matrix(op.qubits[0], S()); break;
        case GateType::T:  if (op.dagger) apply_single_qubit_matrix(op.qubits[0], Tdg());
                           else apply_single_qubit_matrix(op.qubits[0], T()); break;
        case GateType::U:  apply_single_qubit_matrix(op.qubits[0], U(op.params[0], op.params[1], op.params[2])); break;
        case GateType::RX: apply_single_qubit_matrix(op.qubits[0], RX(op.params[0])); break;
        case GateType::RY: apply_single_qubit_matrix(op.qubits[0], RY(op.params[0])); break;
        case GateType::RZ: apply_single_qubit_matrix(op.qubits[0], RZ(op.params[0])); break;
        case GateType::CNOT: apply_controlled_matrix(op.qubits[0], op.qubits[1], X()); break;
        case GateType::CZ:   apply_controlled_matrix(op.qubits[0], op.qubits[1], Z()); break;
        case GateType::CRX:  apply_controlled_matrix(op.qubits[0], op.qubits[1], RX(op.params[0])); break;
        case GateType::CRY:  apply_controlled_matrix(op.qubits[0], op.qubits[1], RY(op.params[0])); break;
        case GateType::CRZ:  apply_controlled_matrix(op.qubits[0], op.qubits[1], RZ(op.params[0])); break;
        case GateType::SWAP: apply_swap_gate(op.qubits[0], op.qubits[1]); break;
        case GateType::MCX:  apply_multi_controlled_matrix(
                                 {op.qubits.begin(), op.qubits.end() - 1}, op.qubits.back(), X()); break;
        case GateType::MEASURE: break;
    }
}

std::vector<Complex> CPUBackend::get_state() const {
    return state_;
}

// Probabilities and sampling (see quantum/sampling.hpp): on the host for small
// states (up to kHostSampleMaxQubits, where kernel launches cost more than the
// work), otherwise as SYCL kernels on this backend's CPU device. The state lives
// in the host vector state_; kernels read it through a buffer built from a const
// pointer, so nothing is written back.
std::vector<double> CPUBackend::probabilities() const {
    if (state_.empty()) throw std::runtime_error("CPUBackend::probabilities called before initialize()");
    if (num_qubits_ <= native::sampling_detail::kHostSampleMaxQubits) {
        std::vector<double> probs(state_.size());
        for (std::size_t i = 0; i < state_.size(); ++i) probs[i] = state_[i].norm();
        return probs;
    }
    sycl::buffer<Complex, 1> buf(static_cast<const Complex*>(state_.data()), sycl::range<1>(state_.size()));
    return native::device_probabilities(
        queue_, [&](sycl::handler& h) { return buf.get_access<sycl::access::mode::read>(h); }, num_qubits_);
}

std::vector<unsigned long long> CPUBackend::sample(
    const std::vector<std::size_t>& qubits, std::size_t shots) {
    if (state_.empty()) throw std::runtime_error("CPUBackend::sample called before initialize()");
    // Small states: the host version beats kernel launches (the state is already on the host).
    if (num_qubits_ <= native::sampling_detail::kHostSampleMaxQubits)
        return native::sample_state_host(state_.data(), num_qubits_, qubits, shots, rng_);
    sycl::buffer<Complex, 1> buf(static_cast<const Complex*>(state_.data()), sycl::range<1>(state_.size()));
    return native::sample_state(
        queue_, [&](sycl::handler& h) { return buf.get_access<sycl::access::mode::read>(h); }, num_qubits_, qubits,
        shots, rng_);
}

std::string CPUBackend::device_name() const {
    return "CPU (SYCL: " + queue_.get_device().get_info<sycl::info::device::name>() + ")";
}

std::vector<double> CPUBackend::expectation_batch(const Circuit& ansatz, const Observable& obs,
                                              const EvalBatch& batch) {
    return native::expectation_batch(queue_, ansatz, obs, batch);
}

bool CPUBackend::run_native_vqa(const Circuit& ansatz, const Observable& obs,
                           const VQAOptions& options,
                           std::vector<double>& theta, VQAResult& result) {
    sycl::queue optimizer_q = DeviceSelector::make_queue(options.optimizer_device);
    return native::run_native_vqa(queue_, optimizer_q, ansatz, obs, options, theta, result);
}

} // namespace quantum::backends
