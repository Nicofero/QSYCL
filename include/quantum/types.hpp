#pragma once

#include <vector>
#include <array>
#include <cstddef>
#include <cmath>
#include <string>
#include <ostream>
#include "quantum/parameter.hpp"

namespace quantum {

// A small, SYCL-device-friendly complex number.
// (std::complex has patchy device-side support across SYCL backends,
// so the runtime uses this plain struct everywhere instead.)
struct Complex {
    double re = 0.0;
    double im = 0.0;

    Complex() = default;
    Complex(double r, double i = 0.0) : re(r), im(i) {}

    Complex operator+(const Complex& o) const { return {re + o.re, im + o.im}; }
    Complex operator-(const Complex& o) const { return {re - o.re, im - o.im}; }
    Complex operator*(const Complex& o) const {
        return {re * o.re - im * o.im, re * o.im + im * o.re};
    }
    Complex conj() const { return {re, -im}; }
    double norm() const { return re * re + im * im; }
    
    friend std::ostream& operator<<(std::ostream& os, const Complex& c) {
    os << c.re;

    if (c.im >= 0)
        os << " + " << c.im << "i";
    else
        os << " - " << -c.im << "i";

    return os;
}
};

// Every gate the Circuit API can emit. MEASURE is included so the runtime
// can treat measurement as just another scheduled operation.
enum class GateType {
    H, X, Y, Z, S, T, U,
    RX, RY, RZ,
    CNOT, CZ, SWAP, CRX, CRY, CRZ,
    MCX,
    MEASURE
};

// A single scheduled operation. `qubits` holds 1 or 2 target indices
// depending on the gate (MCX: every control, then the target last);
// `params` holds the angle for parameterized gates.
struct GateOp {
    GateType type;
    std::vector<std::size_t> qubits;
    std::vector<double> params;
    std::string label; // optional, for debugging/printing circuits
    bool dagger = false; // optional, for controlled/daggered gates

    // Symbolic angle expressions, parallel to `params`. EMPTY for fully numeric
    // gates (every existing backend only ever sees this case: the runtime
    // requires Circuit::bind() first). When non-empty, symbolic[i] describes
    // how params[i] is derived from the parameter vector; params[i] then holds
    // only a placeholder (the expression's value at theta = 0).
    std::vector<Param> symbolic;

    bool is_parametric() const {
        for (const auto& p : symbolic) if (p.is_symbolic()) return true;
        return false;
    }
};

// 2x2 unitary, row-major: [m00, m01, m10, m11]
using Matrix2x2 = std::array<Complex, 4>;

} // namespace quantum
