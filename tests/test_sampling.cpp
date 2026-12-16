// Device-side probabilities() and sample() of the SYCL simulators
// (quantum/sampling.hpp) against the host reference simulator in sim_support.hpp.
//   ./test_sampling        CPU backend
//   ./test_sampling gpu    GPU backend
//
// Covers every path of sample_state(): all qubits or a subset (with and without
// the marginal kernel's chunking), one outcome per block or a walk inside
// blocks (more than 2^16 outcomes), outcomes with zero probability, permuted
// readout order, and input validation. Statistical checks use 5-sigma bounds.
#include "quantum/backend_factory.hpp"
#include "quantum/types.hpp"
#include "sim_support.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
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

GateOp gate(GateType t, std::vector<std::size_t> q, std::vector<double> p = {}) {
    GateOp op;
    op.type = t;
    op.qubits = std::move(q);
    op.params = std::move(p);
    return op;
}

// An entangled state with a far-from-uniform distribution.
std::vector<GateOp> skewed_circuit(std::size_t n, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> angle(-1.2, 1.2);
    std::vector<GateOp> ops;
    for (std::size_t q = 0; q < n; ++q) ops.push_back(gate(GateType::RY, {q}, {angle(rng)}));
    for (std::size_t q = 0; q + 1 < n; ++q) ops.push_back(gate(GateType::CNOT, {q, q + 1}));
    for (std::size_t q = 0; q < n; ++q) ops.push_back(gate(GateType::RY, {q}, {angle(rng)}));
    for (std::size_t q = 0; q < n; ++q) ops.push_back(gate(GateType::RZ, {q}, {angle(rng)}));
    return ops;
}

void run(Backend& b, const std::vector<GateOp>& ops, std::size_t n, std::vector<Complex>* ref = nullptr) {
    b.initialize(n);
    for (const auto& op : ops) b.apply_gate(op);
    if (ref) {
        *ref = simsup::zero_state(n);
        for (const auto& op : ops) simsup::apply_op(*ref, op);
    }
}

// Exact distribution of the readout of `which` (bit j = qubit which[j]).
std::vector<double> exact_readout(const std::vector<Complex>& psi, const std::vector<std::size_t>& which) {
    std::vector<double> p(std::size_t(1) << which.size(), 0.0);
    for (std::size_t i = 0; i < psi.size(); ++i) {
        std::size_t m = 0;
        for (std::size_t j = 0; j < which.size(); ++j) m |= ((i >> which[j]) & 1u) << j;
        p[m] += psi[i].norm();
    }
    return p;
}

// Compares the sampled and exact distributions of the readout bits `bits`
// (positions inside the readout). Per outcome, the count must be within
// 5 sigma of its expectation plus 3 shots: the extra shots keep the bound valid
// for rare outcomes (expected << 1 shot), where a normal approximation fails.
// *worst = largest |count - expected| as a fraction of that allowance (< 1 passes).
bool matches(const std::vector<unsigned long long>& shots, const std::vector<double>& exact,
             const std::vector<std::size_t>& bits, double* worst_fraction) {
    const std::size_t M = std::size_t(1) << bits.size();
    std::vector<double> want(M, 0.0), got(M, 0.0);
    auto project = [&](unsigned long long r) {
        std::size_t m = 0;
        for (std::size_t j = 0; j < bits.size(); ++j) m |= ((r >> bits[j]) & 1u) << j;
        return m;
    };
    for (std::size_t r = 0; r < exact.size(); ++r) want[project(r)] += exact[r];
    for (auto r : shots) got[project(r)] += 1.0;
    const double S = static_cast<double>(shots.size());
    double worst = 0.0;
    std::size_t worst_m = 0;
    for (std::size_t m = 0; m < M; ++m) {
        const double expected = want[m] * S;
        const double allowed = 5.0 * std::sqrt(expected * (1.0 - want[m])) + 3.0;
        const double frac = std::abs(got[m] - expected) / allowed;
        if (frac > worst) { worst = frac; worst_m = m; }
    }
    *worst_fraction = worst;
    if (worst >= 1.0)
        std::printf("       worst outcome %zu: expected %.3f shots (p = %.3e), got %.0f\n", worst_m,
                    want[worst_m] * S, want[worst_m], got[worst_m]);
    return worst < 1.0;
}

void statistical_case(Backend& b, std::size_t n, std::vector<std::size_t> which, std::vector<std::size_t> bits,
                      std::size_t shots, const std::string& label) {
    std::vector<Complex> ref;
    run(b, skewed_circuit(n, static_cast<unsigned>(n * 7 + which.size())), n, &ref);
    std::vector<std::size_t> resolved = which;
    if (resolved.empty())
        for (std::size_t q = 0; q < n; ++q) resolved.push_back(q);
    const auto exact = exact_readout(ref, resolved);
    const auto got = b.sample(which, shots);
    bool in_range = got.size() == shots;
    for (auto r : got) in_range &= r < exact.size() && exact[r] > 0.0;
    double worst = 0.0;
    const bool ok = matches(got, exact, bits, &worst);
    char buf[80];
    std::snprintf(buf, sizeof buf, " (worst deviation %.0f%% of the allowed)", 100.0 * worst);
    check(in_range && ok, label + buf);
}

} // namespace

int main(int argc, char** argv) {
    const bool gpu = argc > 1 && !std::strcmp(argv[1], "gpu");
    std::unique_ptr<Backend> b;
    try {
        b = BackendFactory::create(gpu ? DeviceType::GPU : DeviceType::CPU);
    } catch (const std::exception& e) {
        std::printf("cannot create backend: %s\n", e.what());
        return 1;
    }
    std::printf("backend: %s\n\n", b->device_name().c_str());

    // probabilities() on the device vs the reference.
    {
        std::vector<Complex> ref;
        run(*b, skewed_circuit(10, 1), 10, &ref);
        const auto p = b->probabilities();
        double d = p.size() == ref.size() ? 0.0 : 1.0;
        for (std::size_t i = 0; i < p.size() && i < ref.size(); ++i) d = std::max(d, std::abs(p[i] - ref[i].norm()));
        check(d < 1e-12, "probabilities() matches the reference (10 qubits)");
    }

    // Deterministic outcomes: X on some qubits, every shot must give the same readout.
    // 18 qubits: more than 2^16 outcomes, walk inside blocks. 25 qubits: above
    // kHostSampleMaxQubits, so the CPU backend also takes the device path.
    for (std::size_t n : {6, 18, 25}) {
        std::vector<GateOp> ops = {gate(GateType::X, {1}), gate(GateType::X, {4}), gate(GateType::X, {5})};
        run(*b, ops, n);
        auto all = b->sample({}, 200);
        bool ok = true;
        for (auto r : all) ok &= r == 0b110010ULL;
        check(ok, std::to_string(n) + " qubits, X(1,4,5), all qubits: readout 0b110010 every shot");
        auto sub = b->sample({5, 0, 4, 2}, 200); // bit j = qubit which[j]: 1,0,1,0
        ok = true;
        for (auto r : sub) ok &= r == 0b0101ULL;
        check(ok, std::to_string(n) + " qubits, readout of {5,0,4,2} in that order: 0b0101 every shot");
    }

    // Outcomes with zero probability are never drawn: GHZ on 18 qubits.
    {
        std::vector<GateOp> ops = {gate(GateType::H, {0})};
        for (std::size_t q = 0; q + 1 < 18; ++q) ops.push_back(gate(GateType::CNOT, {q, q + 1}));
        run(*b, ops, 18);
        const unsigned long long ones = (1ULL << 18) - 1;
        std::size_t zeros = 0, all_ones = 0, other = 0;
        for (auto r : b->sample({}, 20000)) (r == 0 ? zeros : r == ones ? all_ones : other)++;
        check(other == 0 && std::abs(zeros / 20000.0 - 0.5) < 0.02,
              "GHZ(18): only 0...0 and 1...1, about 50/50 (" + std::to_string(zeros) + "/" + std::to_string(all_ones) +
                  ", other " + std::to_string(other) + ")");
    }

    // Distributions, one case per path of sample_state().
    statistical_case(*b, 10, {}, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9}, 400000,
                     "10 qubits, all measured (one outcome per block), full distribution");
    statistical_case(*b, 10, {3, 7, 1}, {0, 1, 2}, 200000, "10 qubits, readout {3,7,1} (marginal, chunked)");
    statistical_case(*b, 12, {11}, {0}, 200000, "12 qubits, readout {11} (marginal of one qubit)");
    statistical_case(*b, 18, {}, {0, 1, 2}, 200000, "18 qubits, all measured (walk in blocks), qubits 0-2");
    statistical_case(*b, 18, {}, {15, 16, 17}, 200000, "18 qubits, all measured (walk in blocks), qubits 15-17");
    {
        std::vector<std::size_t> which;
        for (std::size_t q = 20; q-- > 2;) which.push_back(q); // 19..2: 18 qubits, reversed order
        statistical_case(*b, 20, which, {0, 1, 17}, 200000,
                         "20 qubits, readout of 18 qubits in reverse order (marginal + walk in blocks)");
    }

    // Above kHostSampleMaxQubits (24): the CPU backend's device path.
    statistical_case(*b, 25, {}, {0, 12, 24}, 100000, "25 qubits, all measured (device path on CPU too)");
    statistical_case(*b, 25, {24, 3, 11}, {0, 1, 2}, 100000, "25 qubits, readout {24,3,11} (device path on CPU too)");

    // Input validation.
    run(*b, {}, 4);
    check(b->sample({}, 0).empty(), "0 shots returns no readouts");
    bool threw = false;
    try { b->sample({4}, 10); } catch (const std::invalid_argument&) { threw = true; }
    check(threw, "qubit out of range throws");
    threw = false;
    try { b->sample({1, 1}, 10); } catch (const std::invalid_argument&) { threw = true; }
    check(threw, "a qubit listed twice throws");

    std::printf("\n%s (%d failure%s)\n", failures ? "FAILED" : "all passed", failures, failures == 1 ? "" : "s");
    return failures ? 1 : 0;
}
