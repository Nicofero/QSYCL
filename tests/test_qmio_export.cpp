// The OpenQASM export used by the QMIO backend (backends/qpu/utils/qasm2_export)
// and the decoding of QMIO result keys. Needs no QPU and no ZeroMQ.
//
// Export check: circuits are written with to_qasm2(), read back with QSYCL's own
// OpenQASM importer, and both run on the CPU backend; the states must agree up
// to a global phase. Covers every gate QSYCL emits, the decompositions (SWAP as
// three CNOTs, CZ, CRX/CRY/CRZ, MCX), U as u3, and QMIO's native CNOT
// directions (a reversed CNOT written as H.H CX H.H).
#include "qasm2_export.hpp"
#include "quantum/circuit.hpp"
#include "quantum/qasm.hpp"
#include "quantum/runtime.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace quantum;

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("[%s] %s\n", ok ? " ok " : "FAIL", what.c_str());
    if (!ok) ++failures;
}

// |<a|b>|, 1 when the states agree up to a global phase.
double overlap(const std::vector<Complex>& a, const std::vector<Complex>& b) {
    std::complex<double> s = 0.0;
    for (std::size_t i = 0; i < a.size() && i < b.size(); ++i)
        s += std::conj(std::complex<double>(a[i].re, a[i].im)) * std::complex<double>(b[i].re, b[i].im);
    return a.size() == b.size() ? std::abs(s) : 0.0;
}

// Native CNOT directions of QMIO's physical qubits 0-7 (job 634110).
const std::vector<backends::Coupling> kQmio = {{0, 1}, {2, 1}, {2, 3}, {4, 3}, {5, 4}, {6, 3}, {7, 0}};

Circuit random_circuit(std::size_t n, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> angle(-M_PI, M_PI);
    auto q = [&] { return std::size_t(rng() % n); };
    auto pair = [&](std::size_t& a, std::size_t& b) {
        a = q();
        do b = q(); while (b == a);
    };
    Circuit c(n);
    for (std::size_t i = 0; i < n; ++i) c.h(i);
    for (int k = 0; k < 60; ++k) {
        std::size_t a, b;
        switch (k % 17) {
            case 0: c.x(q()); break;
            case 1: c.y(q()); break;
            case 2: c.z(q()); break;
            case 3: c.s(q()); break;
            case 4: c.sdg(q()); break;
            case 5: c.t(q()); break;
            case 6: c.tdg(q()); break;
            case 7: c.u(q(), angle(rng), angle(rng), angle(rng)); break;
            case 8: c.rx(q(), angle(rng)); break;
            case 9: c.ry(q(), angle(rng)); break;
            case 10: c.rz(q(), angle(rng)); break;
            case 11: pair(a, b); c.cnot(a, b); break;
            case 12: pair(a, b); c.cz(a, b); break;
            case 13: pair(a, b); c.swap(a, b); break;
            case 14: pair(a, b); c.crx(a, b, angle(rng)); break;
            case 15: pair(a, b); c.cry(a, b, angle(rng)); break;
            case 16: {
                pair(a, b);
                std::size_t t = q();
                while (t == a || t == b) t = q();
                c.mcx({a, b}, t);
                break;
            }
        }
        if (k % 7 == 0) { pair(a, b); c.crz(a, b, angle(rng)); }
    }
    return c;
}

} // namespace

int main() {
    QuantumRuntime cpu(DeviceType::CPU);

    // 1. Export round trip, every gate type, no coupling constraint.
    for (unsigned seed : {1u, 2u, 3u, 4u}) {
        const std::size_t n = 3 + seed % 3;
        const Circuit c = random_circuit(n, seed);
        std::vector<std::size_t> all(n);
        for (std::size_t i = 0; i < n; ++i) all[i] = i;
        const std::string qasm = backends::to_qasm2(n, c.operations(), all);
        Circuit back(1);
        try {
            back = from_qasm(qasm);
        } catch (const std::exception& e) {
            check(false, std::string("exported program re-imports: ") + e.what());
            continue;
        }
        cpu.run(c);
        const auto want = cpu.state_vector();
        cpu.run(back);
        const double ov = overlap(want, cpu.state_vector());
        check(std::abs(ov - 1.0) < 1e-9, "export round trip, " + std::to_string(n) + " qubits, seed " +
                                             std::to_string(seed) + " (|<a|b>| = " + std::to_string(ov) + ")");
    }

    // 2. QMIO's native CNOT directions. Chain 5-4-3-2 has natives 5->4, 4->3 and
    //    2->3; every two-qubit gate on it, in either orientation, must be written
    //    with native CNOTs only (no cz, no reversed cx) and give the same state.
    const std::vector<std::pair<std::size_t, std::size_t>> chain = {{5, 4}, {4, 3}, {3, 2}};
    for (unsigned seed : {11u, 12u, 13u}) {
        std::mt19937 rng(seed);
        std::uniform_real_distribution<double> angle(-M_PI, M_PI);
        Circuit c(6);
        for (std::size_t q : {2, 3, 4, 5}) c.h(q).rz(q, angle(rng));
        for (int k = 0; k < 40; ++k) {
            auto [a, b] = chain[rng() % chain.size()];
            if (rng() % 2) std::swap(a, b); // both orientations
            switch (k % 6) {
                case 0: c.cnot(a, b); break;
                case 1: c.cz(a, b); break;
                case 2: c.swap(a, b); break;
                case 3: c.crx(a, b, angle(rng)); break;
                case 4: c.cry(a, b, angle(rng)); break;
                case 5: c.crz(a, b, angle(rng)); break;
            }
            c.ry(a, angle(rng));
        }
        const std::string qasm = backends::to_qasm2(6, c.operations(), {2, 3, 4, 5}, kQmio);
        bool only_native = true;
        for (std::size_t pos = qasm.find("cx q["); pos != std::string::npos; pos = qasm.find("cx q[", pos + 1)) {
            std::size_t ctl = 0, tgt = 0;
            std::sscanf(qasm.c_str() + pos, "cx q[%zu],q[%zu]", &ctl, &tgt);
            only_native &= std::find(kQmio.begin(), kQmio.end(), backends::Coupling{ctl, tgt}) != kQmio.end();
        }
        const bool no_cz = qasm.find("cz ") == std::string::npos;
        cpu.run(c);
        const auto want = cpu.state_vector();
        cpu.run(from_qasm(qasm));
        const double ov = overlap(want, cpu.state_vector());
        check(only_native && no_cz && std::abs(ov - 1.0) < 1e-9,
              "native directions on chain 5-4-3-2, seed " + std::to_string(seed) + ": only native CNOTs, |<a|b>| = " +
                  std::to_string(ov));
    }
    {
        Circuit rev(2);
        rev.cnot(1, 0); // only 0->1 is native
        const std::string q = backends::to_qasm2(2, rev.operations(), {0, 1}, kQmio);
        check(q.find("h q[1];\nh q[0];\ncx q[0],q[1];\nh q[1];\nh q[0];") != std::string::npos,
              "cx 1->0 is written as H.H cx 0->1 H.H");
    }
    {
        Circuit bad(4);
        bad.cnot(1, 3); // 1 and 3 are not coupled
        bool threw = false;
        try { backends::to_qasm2(4, bad.operations(), {1, 3}, kQmio); } catch (const std::runtime_error&) { threw = true; }
        check(threw, "a CNOT between uncoupled qubits (1, 3) throws");
    }
    {
        Circuit outside(12);
        outside.cnot(10, 11); // qubits not in the list: written unchanged
        const std::string q = backends::to_qasm2(12, outside.operations(), {10, 11}, kQmio);
        check(q.find("cx q[10],q[11];") != std::string::npos && q.find("h q[") == std::string::npos,
              "qubits outside the coupling list pass through unchanged");
    }

    // 3. SWAP is exported as three CNOTs, never as "swap" (the QMIO server rejects it).
    {
        Circuit c(2);
        c.x(0).swap(0, 1);
        const std::string qasm = backends::to_qasm2(2, c.operations(), {0, 1});
        check(qasm.find("swap") == std::string::npos &&
                  qasm.find("cx q[0],q[1];\ncx q[1],q[0];\ncx q[0],q[1];") != std::string::npos,
              "SWAP is written as cx a,b; cx b,a; cx a,b");
    }

    // 4. Result keys: c[0] is the leftmost character.
    check(backends::readout_from_clbit_key("001", 3) == 0b100, "key '001' (c[2]=1) -> readout bit 2");
    check(backends::readout_from_clbit_key("100", 3) == 0b001, "key '100' (c[0]=1) -> readout bit 0");
    check(backends::readout_from_clbit_key("1 1 0", 3) == 0b011, "spaces in keys are ignored");
    bool threw = false;
    try { backends::readout_from_clbit_key("01", 3); } catch (const std::runtime_error&) { threw = true; }
    check(threw, "a key of the wrong length throws");
    threw = false;
    try { backends::readout_from_clbit_key("0x1", 3); } catch (const std::runtime_error&) { threw = true; }
    check(threw, "a key with other characters throws");
    {
        Circuit c(3);
        c.x(2);
        const std::string qasm = backends::to_qasm2(3, c.operations(), {0, 1, 2});
        check(qasm.find("measure q[2] -> c[2];") != std::string::npos &&
                  backends::readout_from_clbit_key("001", 3) == 0b100,
              "X on q[2]: measured into c[2], QMIO key '001' decodes to qubit 2 = 1");
    }

    std::printf("\n%s (%d failure%s)\n", failures ? "FAILED" : "all passed", failures, failures == 1 ? "" : "s");
    return failures ? 1 : 0;
}
