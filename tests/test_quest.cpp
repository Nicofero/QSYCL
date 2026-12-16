// QuEST backend vs QSYCL's CPU backend (the reference).
//   ./test_quest        tests DeviceType::QuESTCPU
//   ./test_quest gpu    tests DeviceType::QuESTGPU (QuEST built with CUDA/HIP)
//
// Covers every GateType, the qubit ordering of states, probabilities and
// samples, expectation values with X/Y/Z terms, Qureg reuse across sizes, and
// that QuEST errors are thrown as exceptions instead of exiting the process.
#include "quantum/backend_factory.hpp"
#include "quantum/observable.hpp"
#include "quantum/types.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace quantum;

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("[%s] %s\n", ok ? " ok " : "FAIL", what.c_str());
    if (!ok) ++failures;
}

GateOp gate(GateType t, std::vector<std::size_t> q, std::vector<double> p = {}, bool dagger = false) {
    GateOp op;
    op.type = t;
    op.qubits = std::move(q);
    op.params = std::move(p);
    op.dagger = dagger;
    return op;
}

// A random circuit that uses every gate type at least once.
std::vector<GateOp> random_circuit(std::size_t n, std::size_t length, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> angle(-M_PI, M_PI);
    auto qubit = [&] { return std::size_t(rng() % n); };
    auto pair = [&] {
        std::size_t a = qubit(), b = qubit();
        while (b == a) b = qubit();
        return std::vector<std::size_t>{a, b};
    };

    std::vector<GateOp> ops;
    for (std::size_t q = 0; q < n; ++q) ops.push_back(gate(GateType::H, {q})); // spread amplitude everywhere
    const std::vector<GateType> kinds = {GateType::H,    GateType::X,   GateType::Y,   GateType::Z,  GateType::S,
                                         GateType::T,    GateType::U,   GateType::RX,  GateType::RY, GateType::RZ,
                                         GateType::CNOT, GateType::CZ,  GateType::SWAP, GateType::CRX,
                                         GateType::CRY,  GateType::CRZ, GateType::MCX};
    for (std::size_t i = 0; i < length; ++i) {
        const GateType t = kinds[i % kinds.size()];
        switch (t) {
            case GateType::S:
            case GateType::T: ops.push_back(gate(t, {qubit()}, {}, rng() % 2)); break; // also the adjoints
            case GateType::U: ops.push_back(gate(t, {qubit()}, {angle(rng), angle(rng), angle(rng)})); break;
            case GateType::RX:
            case GateType::RY:
            case GateType::RZ: ops.push_back(gate(t, {qubit()}, {angle(rng)})); break;
            case GateType::CNOT:
            case GateType::CZ:
            case GateType::SWAP: ops.push_back(gate(t, pair())); break;
            case GateType::CRX:
            case GateType::CRY:
            case GateType::CRZ: ops.push_back(gate(t, pair(), {angle(rng)})); break;
            case GateType::MCX: {
                std::vector<std::size_t> all(n);
                for (std::size_t q = 0; q < n; ++q) all[q] = q;
                std::shuffle(all.begin(), all.end(), rng);
                all.resize(std::min<std::size_t>(n, 1 + rng() % 3 + 1)); // 1-3 controls + target
                ops.push_back(gate(t, all));
                break;
            }
            default: ops.push_back(gate(t, {qubit()})); break;
        }
    }
    return ops;
}

double max_diff(const std::vector<Complex>& a, const std::vector<Complex>& b) {
    double d = a.size() == b.size() ? 0.0 : INFINITY;
    for (std::size_t i = 0; i < a.size() && i < b.size(); ++i)
        d = std::max(d, std::hypot(a[i].re - b[i].re, a[i].im - b[i].im));
    return d;
}

double max_diff(const std::vector<double>& a, const std::vector<double>& b) {
    double d = a.size() == b.size() ? 0.0 : INFINITY;
    for (std::size_t i = 0; i < a.size() && i < b.size(); ++i) d = std::max(d, std::abs(a[i] - b[i]));
    return d;
}

Observable random_observable(std::size_t n, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> coeff(-1.0, 1.0);
    Observable H(n);
    H.add_term(0.3, std::string(n, 'I')); // identity term
    const char paulis[] = "IXYZ";
    for (int k = 0; k < 12; ++k) {
        std::string s(n, 'I');
        for (auto& c : s) c = paulis[rng() % 4];
        H.add_term(coeff(rng), s);
    }
    return H;
}

} // namespace

int main(int argc, char** argv) {
    const bool gpu = argc > 1 && !std::strcmp(argv[1], "gpu");
    const DeviceType dev = gpu ? DeviceType::QuESTGPU : DeviceType::QuESTCPU;

    std::unique_ptr<Backend> quest, ref;
    try {
        quest = BackendFactory::create(dev);
        ref = BackendFactory::create(DeviceType::CPU);
    } catch (const std::exception& e) {
        std::printf("cannot create backends: %s\n", e.what());
        return 1;
    }
    std::printf("QuEST: %s\nreference: %s\n\n", quest->device_name().c_str(), ref->device_name().c_str());

    // 1. Every gate type, several sizes and seeds: state, probabilities, <H>.
    for (std::size_t n : {3, 5, 8}) {
        for (unsigned seed : {1u, 2u, 3u}) {
            const auto ops = random_circuit(n, 120, seed * 31 + static_cast<unsigned>(n));
            quest->initialize(n);
            ref->initialize(n);
            for (const auto& op : ops) {
                quest->apply_gate(op);
                ref->apply_gate(op);
            }
            const std::string tag = std::to_string(n) + " qubits, seed " + std::to_string(seed);
            check(max_diff(quest->get_state(), ref->get_state()) < 1e-10, "state matches CPU (" + tag + ")");
            check(max_diff(quest->probabilities(), ref->probabilities()) < 1e-10,
                  "probabilities match CPU (" + tag + ")");
            const Observable H = random_observable(n, seed + 100);
            const double eq = quest->expectation(H), er = expectation_value(ref->get_state(), H);
            check(std::abs(eq - er) < 1e-10, "expectation matches CPU (" + tag + "): " + std::to_string(eq) +
                                                 " vs " + std::to_string(er));
        }
    }

    // 2. Readout bit order: X on qubits 0 and 2 of 4, deterministic outcomes.
    quest->initialize(4);
    quest->apply_gate(gate(GateType::X, {0}));
    quest->apply_gate(gate(GateType::X, {2}));
    {
        auto all = quest->sample({}, 50);
        bool ok = true;
        for (auto r : all) ok &= r == 0b0101;
        check(ok, "sample(all qubits) returns 0b0101 for X(0) X(2)");
        auto sub = quest->sample({2, 1}, 50); // readout bit 0 = qubit 2, bit 1 = qubit 1
        ok = true;
        for (auto r : sub) ok &= r == 0b01;
        check(ok, "sample({2,1}) maps readout bit k to the k-th requested qubit");
    }

    // 3. Sample statistics on a Bell state.
    quest->initialize(2);
    quest->apply_gate(gate(GateType::H, {0}));
    quest->apply_gate(gate(GateType::CNOT, {0, 1}));
    {
        std::map<unsigned long long, int> counts;
        for (auto r : quest->sample({}, 20000)) ++counts[r];
        const double f00 = counts[0] / 20000.0, f11 = counts[3] / 20000.0;
        check(counts[1] == 0 && counts[2] == 0 && std::abs(f00 - 0.5) < 0.02 && std::abs(f11 - 0.5) < 0.02,
              "Bell state samples ~50/50 on 00/11 (" + std::to_string(counts[0]) + "/" +
                  std::to_string(counts[3]) + ")");
    }

    // 4. Qureg reuse: re-initialising must reset to |0...0>, also after a size change.
    quest->initialize(3);
    quest->apply_gate(gate(GateType::X, {1}));
    quest->initialize(3);
    {
        auto s = quest->get_state();
        check(std::abs(s[0].re - 1.0) < 1e-12 && max_diff(quest->probabilities(),
                                                          std::vector<double>{1, 0, 0, 0, 0, 0, 0, 0}) < 1e-12,
              "initialize() on the same size resets to |000>");
    }
    quest->initialize(6);
    check(quest->get_state().size() == 64 && std::abs(quest->get_state()[0].re - 1.0) < 1e-12,
          "initialize() on a new size allocates |000000>");

    // 5. QuEST errors are exceptions, not exit(): a Qureg far too large to allocate.
    try {
        quest->initialize(60);
        check(false, "initialize(60) should throw");
    } catch (const std::exception& e) {
        check(true, std::string("initialize(60) throws: ") + e.what());
    }
    quest->initialize(2); // still usable afterwards
    check(quest->get_state().size() == 4, "backend still usable after a QuEST error");

    std::printf("\n%s (%d failure%s)\n", failures ? "FAILED" : "all passed", failures, failures == 1 ? "" : "s");
    return failures ? 1 : 0;
}
