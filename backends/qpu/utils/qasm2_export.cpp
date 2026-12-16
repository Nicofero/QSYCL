#include "qasm2_export.hpp"

#include <algorithm>
#include <cctype>
#include <functional>
#include <iomanip>
#include <limits>
#include <ostream>
#include <string>
#include <sstream>
#include <stdexcept>

namespace quantum {
namespace backends {

namespace {

std::string lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(),
                    [](unsigned char c) { return std::tolower(c); });
    return s;
}

bool one_of(const std::string& s, std::initializer_list<const char*> options) {
    for (const char* o : options) {
        if (s == o) return true;
    }
    return false;
}

// Multi-controlled X, qubits = {controls..., target}, written with
// qelib1.inc gates only: 1 control -> cx, 2 -> the 6-CNOT Toffoli,
// k >= 3 -> h * C^kZ * h with C^kZ from cx + rz in Gray-code order
// (phase pi*x_1...x_m = sum over non-empty subsets S of
// (-1)^(|S|-1) * pi/2^(m-1) * XOR(S)). Exact up to a global phase;
// 2^(k+1)-1 rz and 2^(k+1)-2 cx for k controls.
void write_mcx(std::ostream& out, const std::vector<std::size_t>& qs,
               const std::function<void(std::size_t, std::size_t)>& cx) {
    auto q = [](std::size_t i) { return "q[" + std::to_string(i) + "]"; };
    auto one = [&](const char* g, std::size_t t) { out << g << " " << q(t) << ";\n"; };
    const std::size_t target = qs.back();

    if (qs.size() == 2) {
        cx(qs[0], target);
        return;
    }
    if (qs.size() == 3) {
        const std::size_t a = qs[0], b = qs[1];
        one("h", target);
        cx(b, target); one("tdg", target);
        cx(a, target); one("t", target);
        cx(b, target); one("tdg", target);
        cx(a, target); one("t", b); one("t", target);
        one("h", target);
        cx(a, b); one("t", a); one("tdg", b);
        cx(a, b);
        return;
    }

    constexpr double kPi = 3.14159265358979323846;
    const std::size_t m = qs.size();
    const double base = kPi / static_cast<double>(std::size_t{1} << (m - 1));
    one("h", target);
    for (std::size_t h = 0; h < m; ++h) {             // parities whose highest qubit is h
        const std::size_t count = std::size_t{1} << h;
        for (std::size_t i = 0; i < count; ++i) {
            if (i > 0) {
                std::size_t flipped = 0;               // Gray code i-1 -> i toggles bit ctz(i)
                while (!((i >> flipped) & 1)) ++flipped;
                cx(qs[flipped], qs[h]);
            }
            std::size_t subset_size = 1;
            for (std::size_t g = i ^ (i >> 1); g; g >>= 1) subset_size += g & 1;
            out << "rz(" << (subset_size % 2 ? base : -base) << ") " << q(qs[h]) << ";\n";
        }
        if (h > 0) cx(qs[h - 1], qs[h]);               // last Gray code is 100..0: restore qs[h]
    }
    one("h", target);
}

// Writes CNOTs that respect a device's native directions. With no couplings
// given, every CNOT is written as requested. Otherwise, for qubits the list
// covers (any qubit appearing in it), cx(c,t) is written as is when c->t is
// native, as H.H cx(t,c) H.H when only t->c is, and rejected when the pair is
// not coupled. Qubits outside the list pass through unchanged.
class CxWriter {
public:
    CxWriter(std::ostream& out, const std::vector<Coupling>& native) : out_(out), native_(native) {
        for (const auto& [c, t] : native_) {
            known_.push_back(c);
            known_.push_back(t);
        }
    }

    bool constrained() const { return !native_.empty(); }
    bool native(std::size_t c, std::size_t t) const {
        return std::find(native_.begin(), native_.end(), Coupling{c, t}) != native_.end();
    }

    void operator()(std::size_t c, std::size_t t) const {
        if (!constrained() || native(c, t) || !covered(c) || !covered(t)) {
            write(c, t);
        } else if (native(t, c)) {
            // CX(c->t) = (H x H) CX(t->c) (H x H)
            h(c); h(t);
            write(t, c);
            h(c); h(t);
        } else {
            throw std::runtime_error("to_qasm2: qubits " + std::to_string(c) + " and " + std::to_string(t) +
                                     " are not coupled on this device (native CNOTs: " + list() +
                                     "); place the circuit on coupled qubits");
        }
    }

    // CZ is symmetric: use whichever direction is native (H on the target side).
    void cz(std::size_t a, std::size_t b) const {
        if (!constrained()) {
            out_ << "cz q[" << a << "],q[" << b << "];\n";
        } else if (native(b, a) && !native(a, b)) {
            h(a); write(b, a); h(a);
        } else {
            h(b); (*this)(a, b); h(b);
        }
    }

private:
    std::ostream& out_;
    const std::vector<Coupling>& native_;
    std::vector<std::size_t> known_;

    bool covered(std::size_t q) const { return std::find(known_.begin(), known_.end(), q) != known_.end(); }
    void write(std::size_t c, std::size_t t) const { out_ << "cx q[" << c << "],q[" << t << "];\n"; }
    void h(std::size_t q) const { out_ << "h q[" << q << "];\n"; }
    std::string list() const {
        std::string s;
        for (const auto& [c, t] : native_) s += (s.empty() ? "" : ", ") + std::to_string(c) + "->" + std::to_string(t);
        return s;
    }
};

} // namespace

std::string to_qasm2(std::size_t num_qubits,
                      const std::vector<GateOp>& gates,
                      const std::vector<std::size_t>& measured_qubits,
                      const std::vector<Coupling>& native_cx) {
    std::ostringstream out;
    const CxWriter cx(out, native_cx);
    // Full double precision: the default 6 digits would distort angles.
    out << std::setprecision(std::numeric_limits<double>::max_digits10);
    out << "OPENQASM 3.0;\n";
    out << "include \"qelib1.inc\";\n";
    out << "qreg q[" << num_qubits << "];\n";
    out << "creg c[" << measured_qubits.size() << "];\n";

    for (const auto& op : gates) {
        std::string label = lower(op.label);
        // qelib1.inc calls the phase gate "u1"; "p" is the OpenQASM 3 /
        // newer-Qiskit spelling of the same gate, so alias it here
        // rather than emitting a name qelib1.inc doesn't define.
        std::string qasm_name = (label == "p") ? "u1" : label;

        if (one_of(label, {"id", "x", "y", "z", "h", "s", "sdg", "sx",
                            "sxdg", "t", "tdg"})) {
            if (op.qubits.empty()) {
                throw std::runtime_error(
                    "to_qasm2: gate '" + op.label + "' has no target qubit");
            }
            out << qasm_name << " q[" << op.qubits[0] << "];\n";
        } else if (label == "swap") {
            // The QMIO server rejects "swap" (TypeError on the server, job 634045),
            // so write it as the equivalent three CNOTs.
            if (op.qubits.size() < 2) {
                throw std::runtime_error("to_qasm2: gate 'swap' needs two qubits");
            }
            const auto a = op.qubits[0], b = op.qubits[1];
            cx(a, b);
            cx(b, a);
            cx(a, b);
        } else if (label == "u") {
            // QSYCL's U(theta, phi, lambda) is qelib1's u3 (same matrix).
            if (op.qubits.empty() || op.params.size() < 3) {
                throw std::runtime_error("to_qasm2: gate 'U' needs a qubit and three parameters");
            }
            out << "u3(" << op.params[0] << "," << op.params[1] << "," << op.params[2] << ") q["
                << op.qubits[0] << "];\n";
        } else if (one_of(label, {"cx", "cy", "cz", "ch"})) {
            if (op.qubits.size() < 2) {
                throw std::runtime_error(
                    "to_qasm2: gate '" + op.label + "' needs two qubits");
            }
            if (label == "cx") cx(op.qubits[0], op.qubits[1]);
            else if (label == "cz") cx.cz(op.qubits[0], op.qubits[1]);
            else out << qasm_name << " q[" << op.qubits[0] << "],q[" << op.qubits[1] << "];\n";
        } else if (one_of(label, {"rx", "ry", "rz", "p", "u1"})) {
            if (op.qubits.empty() || op.params.empty()) {
                throw std::runtime_error(
                    "to_qasm2: gate '" + op.label + "' needs a qubit and a parameter");
            }
            out << qasm_name << "(" << op.params[0] << ") q[" << op.qubits[0] << "];\n";
        }   
        else if (one_of(label, {"crx", "cry", "crz"})) {
            if (op.qubits.size() < 2 || op.params.empty()) {
                throw std::runtime_error(
                    "to_qasm2: gate '" + op.label +
                    "' needs two qubits and a parameter");
            }

            const auto control = op.qubits[0];
            const auto target  = op.qubits[1];
            const double theta = op.params[0];

            if (label == "crz") {
                out << "rz(" << theta / 2.0 << ") q[" << target << "];\n";
                cx(control, target);
                out << "rz(" << -theta / 2.0 << ") q[" << target << "];\n";
                cx(control, target);

            } else if (label == "cry") {
                out << "ry(" << theta / 2.0 << ") q[" << target << "];\n";
                cx(control, target);
                out << "ry(" << -theta / 2.0 << ") q[" << target << "];\n";
                cx(control, target);

            } else { // crx
                out << "h q[" << target << "];\n";
                out << "rz(" << theta / 2.0 << ") q[" << target << "];\n";
                cx(control, target);
                out << "rz(" << -theta / 2.0 << ") q[" << target << "];\n";
                cx(control, target);
                out << "h q[" << target << "];\n";
            }
        }
        else if (label == "mcx") {
            if (op.qubits.size() < 2) {
                throw std::runtime_error(
                    "to_qasm2: gate 'mcx' needs at least one control and a target");
            }
            write_mcx(out, op.qubits, std::cref(cx));
        }
        else {
            throw std::runtime_error(
                "to_qasm2: gate '" + op.label +
                "' has no known OpenQASM 2.0 translation -- extend to_qasm2()");
        }
    }

    for (std::size_t clbit = 0; clbit < measured_qubits.size(); ++clbit) {
        out << "measure q[" << measured_qubits[clbit] << "] -> c[" << clbit << "];\n";
    }

    return out.str();
}

unsigned long long readout_from_clbit_key(const std::string& key, std::size_t num_clbits) {
    std::string bits;
    for (char ch : key) {
        if (ch == '0' || ch == '1') bits.push_back(ch);
        else if (!std::isspace(static_cast<unsigned char>(ch)))
            throw std::runtime_error("readout_from_clbit_key: unexpected character in result key '" + key + "'");
    }
    if (bits.size() != num_clbits) {
        throw std::runtime_error("readout_from_clbit_key: result key '" + key + "' has " +
                                 std::to_string(bits.size()) + " bits, expected " + std::to_string(num_clbits));
    }
    if (num_clbits > 64) throw std::runtime_error("readout_from_clbit_key: more than 64 classical bits");
    // Character j is c[j], and to_qasm2 measures the j-th requested qubit into
    // c[j], so character j becomes readout bit j (QSYCL's convention).
    unsigned long long readout = 0;
    for (std::size_t j = 0; j < num_clbits; ++j)
        if (bits[j] == '1') readout |= 1ULL << j;
    return readout;
}

} // namespace backends
} // namespace quantum
