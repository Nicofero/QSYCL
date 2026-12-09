#pragma once

#include "quantum/circuit.hpp"

#include <stdexcept>
#include <string>

namespace quantum {

// Thrown for any OpenQASM text the importer cannot turn into a Circuit.
// The message starts with "from_qasm: line N:" pointing at the culprit.
class QasmError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

// Imports an OpenQASM program into a Circuit that runs on ANY backend.
//
// Every QASM gate is lowered to the gate set that all backends (CPU, GPU,
// CUNQA, QMIO/QPU) translate: h x y z s sdg t tdg rx ry rz cx cz swap
// crx cry crz mcx. Decompositions are exact up to a global phase, which no
// measurement can observe (state_vector() may differ by that phase).
//
// Supported:
//   * OpenQASM 2.0 (qelib1.inc) and the matching OpenQASM 3 subset
//     (stdgates.inc, `qubit[n] q;`, `bit[n] c;`, `c = measure q;`).
//   * Several quantum/classical registers. Qubits are numbered in
//     declaration order: qreg a[2]; qreg b[3];  ->  a = 0..1, b = 2..4.
//   * The qelib1/stdgates gates: id x y z h s sdg t tdg sx sxdg
//     rx ry rz p u1 u2 u3 u U  cx CX cy cz ch swap crx cry crz cp cu1
//     cu3 rxx ryy rzz cswap, and ccx c3x c4x `mcx c..., t;` (any number
//     of controls), which become a single Circuit::mcx() op.
//   * User `gate` definitions (expanded inline), register broadcasting
//     (`h q;`, `cx a, b;`), angle expressions (pi, + - * / ^, sin, cos,
//     tan, exp, ln, sqrt, ...), `barrier` (ignored), comments.
//   * `measure q[i] -> c[j];` Circuit::measure() is called in classical-
//     bit order, so bit k of a sample is the k-th measured classical bit.
//
// Not supported (throws QasmError): reset, classical control (`if`),
// opaque gates, gates applied to a qubit after it was measured
// (Circuit measures at the end), and includes other than
// qelib1.inc / stdgates.inc.
Circuit from_qasm(const std::string& source);

// Reads `path` and calls from_qasm() on its contents.
Circuit from_qasm_file(const std::string& path);

} // namespace quantum
