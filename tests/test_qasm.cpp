// Tests for the OpenQASM importer (quantum/qasm.hpp).
//
// Every built-in gate is imported, simulated with a small host simulator
// (independent of the SYCL backends) and compared, up to a global phase,
// against the gate's unitary written out directly from its definition.
// The rest checks the parser: registers, broadcasting, user gates,
// expressions, measurement order, and the error paths.
//
// Host-only: needs no SYCL device.   Usage: ./test_qasm
#include "quantum/qasm.hpp"
#include "quantum/gates.hpp"

#include <cmath>
#include <cstdio>
#include <functional>
#include <set>
#include <string>
#include <vector>

using namespace quantum;

static int failures = 0;
#define CHECK(cond)                                                          \
    do {                                                                     \
        if (!(cond)) {                                                       \
            std::printf("  FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);    \
            ++failures;                                                      \
        }                                                                    \
    } while (0)

using State = std::vector<Complex>;
using Mat = std::vector<std::vector<Complex>>;   // Mat[row][col]

// ---------------------------------------------------------- host simulator
// Basis index bit k = qubit k (the convention of the CPU/GPU backends).

void apply_1q(State& s, std::size_t q, const Matrix2x2& m, long control = -1) {
    const std::size_t bit = std::size_t{1} << q;
    for (std::size_t i = 0; i < s.size(); ++i) {
        if (i & bit) continue;
        if (control >= 0 && !((i >> control) & 1)) continue;
        const Complex a = s[i], b = s[i | bit];
        s[i] = m[0] * a + m[1] * b;
        s[i | bit] = m[2] * a + m[3] * b;
    }
}

void apply_op(State& s, const GateOp& op) {
    using namespace gates;
    const std::size_t q0 = op.qubits[0];
    switch (op.type) {
    case GateType::H:  apply_1q(s, q0, H()); break;
    case GateType::X:  apply_1q(s, q0, X()); break;
    case GateType::Y:  apply_1q(s, q0, Y()); break;
    case GateType::Z:  apply_1q(s, q0, Z()); break;
    case GateType::S:  apply_1q(s, q0, op.dagger ? Sdg() : S()); break;
    case GateType::T:  apply_1q(s, q0, op.dagger ? Tdg() : T()); break;
    case GateType::U:  apply_1q(s, q0, U(op.params[0], op.params[1], op.params[2])); break;
    case GateType::RX: apply_1q(s, q0, RX(op.params[0])); break;
    case GateType::RY: apply_1q(s, q0, RY(op.params[0])); break;
    case GateType::RZ: apply_1q(s, q0, RZ(op.params[0])); break;
    case GateType::CNOT: apply_1q(s, op.qubits[1], X(), (long)q0); break;
    case GateType::CZ:   apply_1q(s, op.qubits[1], Z(), (long)q0); break;
    case GateType::CRX:  apply_1q(s, op.qubits[1], RX(op.params[0]), (long)q0); break;
    case GateType::CRY:  apply_1q(s, op.qubits[1], RY(op.params[0]), (long)q0); break;
    case GateType::CRZ:  apply_1q(s, op.qubits[1], RZ(op.params[0]), (long)q0); break;
    case GateType::SWAP: {
        const std::size_t a = std::size_t{1} << q0, b = std::size_t{1} << op.qubits[1];
        for (std::size_t i = 0; i < s.size(); ++i)
            if ((i & a) && !(i & b)) std::swap(s[i], s[(i & ~a) | b]);
        break;
    }
    case GateType::MCX: {
        std::size_t mask = 0;
        for (std::size_t i = 0; i + 1 < op.qubits.size(); ++i) mask |= std::size_t{1} << op.qubits[i];
        const std::size_t t = std::size_t{1} << op.qubits.back();
        for (std::size_t i = 0; i < s.size(); ++i)
            if ((i & mask) == mask && !(i & t)) std::swap(s[i], s[i | t]);
        break;
    }
    case GateType::MEASURE: break;
    }
}

Mat unitary_of(const Circuit& c) {
    const std::size_t dim = std::size_t{1} << c.num_qubits();
    Mat u(dim, std::vector<Complex>(dim));
    for (std::size_t col = 0; col < dim; ++col) {
        State s(dim);
        s[col] = Complex(1);
        for (const auto& op : c.operations()) apply_op(s, op);
        for (std::size_t row = 0; row < dim; ++row) u[row][col] = s[row];
    }
    return u;
}

bool equal_up_to_phase(const Mat& a, const Mat& b) {
    Complex phase;   // a = phase * b
    bool have_phase = false;
    for (std::size_t r = 0; r < a.size(); ++r) {
        for (std::size_t c = 0; c < a.size(); ++c) {
            if (!have_phase && b[r][c].norm() > 1e-6) {
                const Complex x = a[r][c] * b[r][c].conj();
                phase = Complex(x.re / b[r][c].norm(), x.im / b[r][c].norm());
                have_phase = true;
            }
        }
    }
    if (!have_phase || std::abs(phase.norm() - 1.0) > 1e-9) return false;
    for (std::size_t r = 0; r < a.size(); ++r)
        for (std::size_t c = 0; c < a.size(); ++c)
            if ((a[r][c] - phase * b[r][c]).norm() > 1e-18) return false;
    return true;
}

// ------------------------------------------------- reference unitaries
// Built straight from each gate's definition, independently of the
// decompositions in the importer.

std::size_t bit(std::size_t i, std::size_t q) { return (i >> q) & 1; }

Mat build(std::size_t n, const std::function<Complex(std::size_t, std::size_t)>& f) {
    const std::size_t dim = std::size_t{1} << n;
    Mat m(dim, std::vector<Complex>(dim));
    for (std::size_t r = 0; r < dim; ++r)
        for (std::size_t c = 0; c < dim; ++c) m[r][c] = f(r, c);
    return m;
}

// V on qubit t, optionally controlled by qubit `ctrl`.
Mat controlled(std::size_t n, long ctrl, std::size_t t, const Matrix2x2& v) {
    return build(n, [&](std::size_t r, std::size_t c) {
        const std::size_t mask = std::size_t{1} << t;
        if ((r & ~mask) != (c & ~mask)) return Complex(0);
        if (ctrl >= 0 && !bit(c, ctrl)) return Complex(r == c ? 1.0 : 0.0);
        return v[bit(r, t) * 2 + bit(c, t)];
    });
}

// exp(-i theta/2 P(x)P) on qubits a, b.
Mat pauli_pair(std::size_t n, std::size_t a, std::size_t b, const Matrix2x2& p, double theta) {
    return build(n, [&](std::size_t r, std::size_t c) {
        const std::size_t mask = (std::size_t{1} << a) | (std::size_t{1} << b);
        if ((r & ~mask) != (c & ~mask)) return Complex(0);
        const Complex pp = p[bit(r, a) * 2 + bit(c, a)] * p[bit(r, b) * 2 + bit(c, b)];
        const Complex id(r == c ? 1.0 : 0.0);
        return Complex(std::cos(theta / 2)) * id + Complex(0, -std::sin(theta / 2)) * pp;
    });
}

Mat permutation(std::size_t n, const std::function<std::size_t(std::size_t)>& f) {
    return build(n, [&](std::size_t r, std::size_t c) { return Complex(f(c) == r ? 1.0 : 0.0); });
}

Matrix2x2 diag(Complex a, Complex b) { return {a, Complex(0), Complex(0), b}; }
Complex eix(double x) { return Complex(std::cos(x), std::sin(x)); }

// ------------------------------------------------------------------ tests

const std::set<std::string> kPortableLabels = {
    "h", "x", "y", "z", "s", "sdg", "t", "tdg", "rx", "ry", "rz",
    "cx", "cz", "swap", "crx", "cry", "crz", "mcx"};

bool portable(const Circuit& c) {
    for (const auto& op : c.operations()) {
        std::string l = op.label;
        for (auto& ch : l) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        if (!kPortableLabels.count(l)) return false;
    }
    return true;
}

void check_gate(const std::string& name, std::size_t n, const std::string& call, const Mat& expected) {
    const std::string src = "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[" +
                            std::to_string(n) + "];\n" + call + "\n";
    try {
        const Circuit c = from_qasm(src);
        const bool ok = equal_up_to_phase(unitary_of(c), expected) && portable(c);
        if (!ok) { std::printf("  FAIL gate %s  (%s)\n", name.c_str(), call.c_str()); ++failures; }
    } catch (const std::exception& e) {
        std::printf("  FAIL gate %s threw: %s\n", name.c_str(), e.what());
        ++failures;
    }
}

void test_builtin_gates() {
    std::printf("built-in gates vs reference unitaries\n");
    using namespace gates;
    const double a = 0.37, b = -1.21, l = 2.05;

    // Single-qubit gates, on qubit 1 of 2 to also check the qubit index.
    check_gate("id", 2, "id q[1];", controlled(2, -1, 1, diag(1, 1)));
    check_gate("x", 2, "x q[1];", controlled(2, -1, 1, X()));
    check_gate("y", 2, "y q[1];", controlled(2, -1, 1, Y()));
    check_gate("z", 2, "z q[1];", controlled(2, -1, 1, Z()));
    check_gate("h", 2, "h q[1];", controlled(2, -1, 1, H()));
    check_gate("s", 2, "s q[1];", controlled(2, -1, 1, S()));
    check_gate("sdg", 2, "sdg q[1];", controlled(2, -1, 1, Sdg()));
    check_gate("t", 2, "t q[1];", controlled(2, -1, 1, T()));
    check_gate("tdg", 2, "tdg q[1];", controlled(2, -1, 1, Tdg()));
    const Matrix2x2 sx = {Complex(.5, .5), Complex(.5, -.5), Complex(.5, -.5), Complex(.5, .5)};
    const Matrix2x2 sxdg = {sx[0].conj(), sx[1].conj(), sx[2].conj(), sx[3].conj()};
    check_gate("sx", 2, "sx q[1];", controlled(2, -1, 1, sx));
    check_gate("sxdg", 2, "sxdg q[1];", controlled(2, -1, 1, sxdg));
    check_gate("rx", 2, "rx(0.37) q[1];", controlled(2, -1, 1, RX(a)));
    check_gate("ry", 2, "ry(0.37) q[1];", controlled(2, -1, 1, RY(a)));
    check_gate("rz", 2, "rz(0.37) q[1];", controlled(2, -1, 1, RZ(a)));
    check_gate("p", 2, "p(2.05) q[1];", controlled(2, -1, 1, diag(1, eix(l))));
    check_gate("u1", 2, "u1(2.05) q[1];", controlled(2, -1, 1, diag(1, eix(l))));
    check_gate("u2", 2, "u2(-1.21, 2.05) q[1];", controlled(2, -1, 1, U(M_PI / 2, b, l)));
    check_gate("u3", 2, "u3(0.37, -1.21, 2.05) q[1];", controlled(2, -1, 1, U(a, b, l)));
    check_gate("u", 2, "u(0.37, -1.21, 2.05) q[1];", controlled(2, -1, 1, U(a, b, l)));
    check_gate("U", 2, "U(0.37, -1.21, 2.05) q[1];", controlled(2, -1, 1, U(a, b, l)));

    // Two-qubit gates with control 1, target 0 (reversed on purpose).
    check_gate("cx", 2, "cx q[1], q[0];", controlled(2, 1, 0, X()));
    check_gate("CX", 2, "CX q[1], q[0];", controlled(2, 1, 0, X()));
    check_gate("cy", 2, "cy q[1], q[0];", controlled(2, 1, 0, Y()));
    check_gate("cz", 2, "cz q[1], q[0];", controlled(2, 1, 0, Z()));
    check_gate("ch", 2, "ch q[1], q[0];", controlled(2, 1, 0, H()));
    check_gate("crx", 2, "crx(0.37) q[1], q[0];", controlled(2, 1, 0, RX(a)));
    check_gate("cry", 2, "cry(0.37) q[1], q[0];", controlled(2, 1, 0, RY(a)));
    check_gate("crz", 2, "crz(0.37) q[1], q[0];", controlled(2, 1, 0, RZ(a)));
    check_gate("cp", 2, "cp(2.05) q[1], q[0];", controlled(2, 1, 0, diag(1, eix(l))));
    check_gate("cu1", 2, "cu1(2.05) q[1], q[0];", controlled(2, 1, 0, diag(1, eix(l))));
    check_gate("cu3", 2, "cu3(0.37, -1.21, 2.05) q[1], q[0];", controlled(2, 1, 0, U(a, b, l)));
    check_gate("swap", 2, "swap q[0], q[1];",
               permutation(2, [](std::size_t i) { return ((i & 1) << 1) | ((i >> 1) & 1); }));
    check_gate("rzz", 2, "rzz(0.37) q[0], q[1];", pauli_pair(2, 0, 1, Z(), a));
    check_gate("rxx", 2, "rxx(0.37) q[0], q[1];", pauli_pair(2, 0, 1, X(), a));
    check_gate("ryy", 2, "ryy(0.37) q[0], q[1];", pauli_pair(2, 0, 1, Y(), a));

    // Three-qubit gates with a scrambled qubit order.
    check_gate("ccx", 3, "ccx q[2], q[0], q[1];", permutation(3, [](std::size_t i) {
        return (bit(i, 2) && bit(i, 0)) ? i ^ 2 : i;
    }));
    check_gate("cswap", 3, "cswap q[1], q[2], q[0];", permutation(3, [](std::size_t i) {
        if (!bit(i, 1) || bit(i, 2) == bit(i, 0)) return i;
        return i ^ 5;
    }));
}

void test_mcx() {
    std::printf("Circuit::mcx / ccx\n");
    // k controls on k+2 qubits: controls and target scattered, one qubit idle.
    for (std::size_t k = 1; k <= 6; ++k) {
        const std::size_t n = k + 2;
        std::vector<std::size_t> order(n);
        for (std::size_t i = 0; i < n; ++i) order[i] = (2 * n - 1 - i + n / 2) % n;   // reversed rotation
        const std::vector<std::size_t> controls(order.begin(), order.begin() + k);
        const std::size_t target = order[k];

        Circuit c(n);
        c.mcx(controls, target);
        const Mat expected = permutation(n, [&](std::size_t i) {
            for (std::size_t q : controls) if (!bit(i, q)) return i;
            return i ^ (std::size_t{1} << target);
        });
        std::vector<std::size_t> qubits = controls;
        qubits.push_back(target);
        const bool one_op = c.operations().size() == 1 && c.operations()[0].type == GateType::MCX &&
                            c.operations()[0].qubits == qubits;
        const bool ok = one_op && equal_up_to_phase(unitary_of(c), expected) && portable(c);
        if (!ok) { std::printf("  FAIL mcx with %zu control(s)\n", k); ++failures; }
    }
    {   // ccx == mcx with two controls
        Circuit a(3), b(3);
        a.ccx(2, 0, 1);
        b.mcx({2, 0}, 1);
        CHECK(equal_up_to_phase(unitary_of(a), unitary_of(b)));
    }
    {   // Bad calls throw and leave the circuit untouched.
        Circuit c(3);
        bool threw = false;
        try { c.mcx({0, 1}, 1); } catch (const std::invalid_argument&) { threw = true; }
        CHECK(threw);
        threw = false;
        try { c.mcx({0, 5}, 1); } catch (const std::out_of_range&) { threw = true; }
        CHECK(threw);
        threw = false;
        try { c.mcx({}, 1); } catch (const std::invalid_argument&) { threw = true; }
        CHECK(threw);
        CHECK(c.operations().empty());
    }
    {   // From QASM: mcx (any arity), c3x, ccx inside cswap.
        const auto mcx_ref = [](std::size_t n, std::vector<std::size_t> ctrl, std::size_t t) {
            return permutation(n, [=](std::size_t i) {
                for (std::size_t q : ctrl) if (!bit(i, q)) return i;
                return i ^ (std::size_t{1} << t);
            });
        };
        check_gate("mcx(5)", 6, "mcx q[5], q[0], q[3], q[1], q[4], q[2];", mcx_ref(6, {5, 0, 3, 1, 4}, 2));
        check_gate("mcx(1)", 2, "mcx q[1], q[0];", mcx_ref(2, {1}, 0));
        check_gate("c3x", 4, "c3x q[3], q[1], q[0], q[2];", mcx_ref(4, {3, 1, 0}, 2));
        check_gate("c4x", 5, "c4x q[0], q[1], q[2], q[3], q[4];", mcx_ref(5, {0, 1, 2, 3}, 4));
    }
}

template <class F>
void expect_error(const char* what, F&& f) {
    try {
        f();
        std::printf("  FAIL expected an error: %s\n", what);
        ++failures;
    } catch (const QasmError&) {
    }
}

void test_parser() {
    std::printf("parser features\n");

    {   // Bell state as the QPU exporter writes it, measurements included.
        const Circuit c = from_qasm(
            "OPENQASM 3.0;\ninclude \"qelib1.inc\";\nqreg q[2];\ncreg c[2];\n"
            "h q[0];\ncx q[0],q[1];\nmeasure q[0] -> c[0];\nmeasure q[1] -> c[1];\n");
        CHECK(c.num_qubits() == 2);
        CHECK(c.operations().size() == 2);
        CHECK(c.measured_qubits() == (std::vector<std::size_t>{0, 1}));
    }
    {   // Several registers, comments, broadcasting, register-wide measure.
        const Circuit c = from_qasm(R"(
            OPENQASM 2.0;
            include "qelib1.inc";   // standard gates
            /* two quantum registers
               laid out a = 0..1, b = 2..4 */
            qreg a[2];
            qreg b[3];
            creg m[3];
            h b;              // 3 gates
            cx a[1], b;       // 3 gates, control repeated
            barrier a, b;
            measure b -> m;
        )");
        CHECK(c.num_qubits() == 5);
        CHECK(c.operations().size() == 6);
        CHECK(c.operations()[0].qubits == (std::vector<std::size_t>{2}));
        CHECK(c.operations()[5].qubits == (std::vector<std::size_t>{1, 4}));
        CHECK(c.measured_qubits() == (std::vector<std::size_t>{2, 3, 4}));
    }
    {   // Measurements are ordered by classical bit, not by statement.
        const Circuit c = from_qasm(
            "OPENQASM 2.0; qreg q[3]; creg c[3];"
            "measure q[0] -> c[2]; measure q[2] -> c[0]; measure q[1] -> c[1];");
        CHECK(c.measured_qubits() == (std::vector<std::size_t>{2, 1, 0}));
    }
    {   // User-defined gates, nested, with parameter expressions.
        const Circuit c = from_qasm(R"(
            OPENQASM 2.0;
            include "qelib1.inc";
            gate myrot(theta, phi) a { rz(theta / 2) a; ry(-phi * 2 + pi) a; }
            gate pair(t) x, y { myrot(t, t ^ 2) x; cx x, y; myrot(sin(t), 0) y; }
            qreg q[2];
            pair(0.5) q[1], q[0];
        )");
        const auto& ops = c.operations();
        CHECK(ops.size() == 5);
        CHECK(ops[0].qubits[0] == 1 && std::abs(ops[0].params[0] - 0.25) < 1e-12);
        CHECK(std::abs(ops[1].params[0] - (-0.5 + M_PI)) < 1e-12);
        CHECK(ops[2].qubits == (std::vector<std::size_t>{1, 0}));
        CHECK(ops[3].qubits[0] == 0 && std::abs(ops[3].params[0] - std::sin(0.5) / 2) < 1e-12);
    }
    {   // A user definition overrides a built-in of the same name.
        const Circuit c = from_qasm("qreg q[1]; gate h a { x a; } h q[0];");
        CHECK(c.operations().size() == 1 && c.operations()[0].type == GateType::X);
    }
    {   // Expression precedence: -2^2 = -4, 2*3+1 = 7, 1.5e-1, unicode pi.
        const Circuit c = from_qasm(
            "qreg q[1]; rz(-2^2) q[0]; rz(2*3+1) q[0]; rz(1.5e-1) q[0]; rz(\xCF\x80/2) q[0];");
        const auto& ops = c.operations();
        CHECK(std::abs(ops[0].params[0] + 4) < 1e-12);
        CHECK(std::abs(ops[1].params[0] - 7) < 1e-12);
        CHECK(std::abs(ops[2].params[0] - 0.15) < 1e-12);
        CHECK(std::abs(ops[3].params[0] - M_PI / 2) < 1e-12);
    }
    {   // OpenQASM 3 declarations and measurement assignment.
        const Circuit c = from_qasm(R"(
            OPENQASM 3.0;
            include "stdgates.inc";
            qubit[2] q;
            bit[2] c;
            h q[0];
            cx q[0], q[1];
            c = measure q;
        )");
        CHECK(c.num_qubits() == 2);
        CHECK(c.measured_qubits() == (std::vector<std::size_t>{0, 1}));
    }
    {   // No measurements: the runtime's default (measure all) applies.
        const Circuit c = from_qasm("OPENQASM 2.0; qreg q[2]; x q;");
        CHECK(c.measured_qubits().empty());
        CHECK(c.operations().size() == 2);
    }

    std::printf("error handling\n");
    expect_error("unknown gate", [] { from_qasm("qreg q[1]; foo q[0];"); });
    expect_error("undeclared register", [] { from_qasm("qreg q[1]; h r[0];"); });
    expect_error("index out of range", [] { from_qasm("qreg q[1]; h q[1];"); });
    expect_error("wrong arity", [] { from_qasm("qreg q[2]; rx q[0];"); });
    expect_error("repeated qubit", [] { from_qasm("qreg q[2]; cx q[0], q[0];"); });
    expect_error("broadcast size mismatch", [] { from_qasm("qreg a[2]; qreg b[3]; cx a, b;"); });
    expect_error("gate after measure", [] {
        from_qasm("qreg q[1]; creg c[1]; measure q[0] -> c[0]; h q[0];");
    });
    expect_error("mcx with one qubit", [] { from_qasm("qreg q[2]; mcx q[0];"); });
    expect_error("mcx after measure", [] {
        from_qasm("qreg q[3]; creg c[1]; measure q[0] -> c[0]; mcx q[0], q[1], q[2];");
    });
    expect_error("reset", [] { from_qasm("qreg q[1]; reset q[0];"); });
    expect_error("if", [] { from_qasm("qreg q[1]; creg c[1]; if (c==1) x q[0];"); });
    expect_error("opaque", [] { from_qasm("qreg q[1]; opaque g a; g q[0];"); });
    expect_error("other include", [] { from_qasm("include \"mylib.inc\"; qreg q[1];"); });
    expect_error("no qubits", [] { from_qasm("OPENQASM 2.0;"); });
    expect_error("missing semicolon", [] { from_qasm("qreg q[1] h q[0];"); });
    expect_error("recursive gate", [] { from_qasm("qreg q[1]; gate g a { g a; } g q[0];"); });
    expect_error("missing file", [] { from_qasm_file("/nonexistent/file.qasm"); });

    try {
        from_qasm("qreg q[1];\n\nfoo q[0];");
        ++failures;
    } catch (const QasmError& e) {
        CHECK(std::string(e.what()).find("line 3") != std::string::npos);
    }
}

int main() {
    test_builtin_gates();
    test_mcx();
    test_parser();
    if (failures) {
        std::printf("\n%d check(s) FAILED\n", failures);
        return 1;
    }
    std::printf("\nall QASM import tests passed\n");
    return 0;
}
