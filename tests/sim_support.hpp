#pragma once

// Tiny host-only state-vector simulator for the tests.
//
// Deliberately independent of every backend (no SYCL, no backend code): it
// applies each gate as a plain loop over the amplitudes, using only the gate
// matrices from quantum/gates.hpp. Tests use it as a reference backend
// (RefBackend in test_algorithms.cpp) and to build exact reference states.
//
// Conventions match QSYCL: qubit k is bit k of the basis index; MCX lists every
// control and then the target; MEASURE is a no-op (sampling is separate).

#include "quantum/gates.hpp"
#include "quantum/types.hpp"

#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

namespace simsup {

using quantum::Complex;
using quantum::GateOp;
using quantum::GateType;
using quantum::Matrix2x2;

// |0...0> on n qubits.
inline std::vector<Complex> zero_state(std::size_t n) {
    std::vector<Complex> s(std::size_t(1) << n, Complex(0.0, 0.0));
    s[0] = Complex(1.0, 0.0);
    return s;
}

// Applies the 2x2 matrix m (row-major) to `target`. If `control` >= 0, only on
// basis states where that qubit is 1.
inline void apply(std::vector<Complex>& s, std::size_t target, long control, const Matrix2x2& m) {
    const std::size_t t = std::size_t(1) << target;
    for (std::size_t i = 0; i < s.size(); ++i) {
        if (i & t) continue; // visit each (i0, i1) pair once, from its |..0..> half
        if (control >= 0 && !((i >> control) & 1u)) continue;
        const Complex a0 = s[i], a1 = s[i | t];
        s[i] = m[0] * a0 + m[1] * a1;
        s[i | t] = m[2] * a0 + m[3] * a1;
    }
}

// Applies m to `target` on basis states where every qubit in `controls` is 1.
inline void apply_multi_controlled(std::vector<Complex>& s, const std::vector<std::size_t>& controls,
                                   std::size_t target, const Matrix2x2& m) {
    std::size_t cmask = 0;
    for (std::size_t c : controls) cmask |= std::size_t(1) << c;
    const std::size_t t = std::size_t(1) << target;
    for (std::size_t i = 0; i < s.size(); ++i) {
        if ((i & t) || (i & cmask) != cmask) continue;
        const Complex a0 = s[i], a1 = s[i | t];
        s[i] = m[0] * a0 + m[1] * a1;
        s[i | t] = m[2] * a0 + m[3] * a1;
    }
}

inline void apply_swap(std::vector<Complex>& s, std::size_t a, std::size_t b) {
    const std::size_t ma = std::size_t(1) << a, mb = std::size_t(1) << b;
    for (std::size_t i = 0; i < s.size(); ++i) {
        if ((i & ma) && !(i & mb)) std::swap(s[i], s[(i & ~ma) | mb]); // |..1..0..> <-> |..0..1..>
    }
}

// Applies one QSYCL gate. Angles must be numeric (bind the circuit first).
inline void apply_op(std::vector<Complex>& s, const GateOp& op) {
    namespace g = quantum::gates;
    const auto& q = op.qubits;
    const auto ctl = [&](std::size_t i) { return static_cast<long>(q[i]); };
    switch (op.type) {
        case GateType::H: apply(s, q[0], -1, g::H()); break;
        case GateType::X: apply(s, q[0], -1, g::X()); break;
        case GateType::Y: apply(s, q[0], -1, g::Y()); break;
        case GateType::Z: apply(s, q[0], -1, g::Z()); break;
        case GateType::S: apply(s, q[0], -1, op.dagger ? g::Sdg() : g::S()); break;
        case GateType::T: apply(s, q[0], -1, op.dagger ? g::Tdg() : g::T()); break;
        case GateType::U: apply(s, q[0], -1, g::U(op.params[0], op.params[1], op.params[2])); break;
        case GateType::RX: apply(s, q[0], -1, g::RX(op.params[0])); break;
        case GateType::RY: apply(s, q[0], -1, g::RY(op.params[0])); break;
        case GateType::RZ: apply(s, q[0], -1, g::RZ(op.params[0])); break;
        case GateType::CNOT: apply(s, q[1], ctl(0), g::X()); break;
        case GateType::CZ: apply(s, q[1], ctl(0), g::Z()); break;
        case GateType::CRX: apply(s, q[1], ctl(0), g::RX(op.params[0])); break;
        case GateType::CRY: apply(s, q[1], ctl(0), g::RY(op.params[0])); break;
        case GateType::CRZ: apply(s, q[1], ctl(0), g::RZ(op.params[0])); break;
        case GateType::SWAP: apply_swap(s, q[0], q[1]); break;
        case GateType::MCX:
            apply_multi_controlled(s, std::vector<std::size_t>(q.begin(), q.end() - 1), q.back(), g::X());
            break;
        case GateType::MEASURE: break;
        default: throw std::invalid_argument("simsup::apply_op: unsupported gate");
    }
}

} // namespace simsup
