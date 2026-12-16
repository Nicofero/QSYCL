#pragma once

#include "quantum/types.hpp"

#include <cstddef>
#include <string>
#include <vector>

namespace quantum {
namespace backends {

// Serializes a buffered gate list plus a measurement plan into OpenQASM
// 2.0 text -- QMIO's expected program format for the "openqasm"
// program_format (the only one QmioBackend implements; QIR text/bitcode
// are a documented gap, see qmio_backend.hpp).
//
// ASSUMED, matching the GateOp convention already established for the
// CUNQA backend: op.label names the gate (case-insensitive), op.qubits
// holds its operand qubit indices, op.params holds any rotation angle.
std::string to_qasm2(std::size_t num_qubits,
                      const std::vector<GateOp>& gates,
                      const std::vector<std::size_t>& measured_qubits);

// Converts one key of a QMIO counts object (e.g. "001") into a QSYCL readout.
// QMIO writes the classical register with c[0] as the LEFTMOST character (job
// 634045: "x q[2]" returned mostly "001"), and to_qasm2() measures the j-th
// requested qubit into c[j], so character j becomes readout bit j. Spaces are
// ignored; any other character, or a length other than `num_clbits`, throws.
unsigned long long readout_from_clbit_key(const std::string& key, std::size_t num_clbits);

} // namespace backends
} // namespace quantum
