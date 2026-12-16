#include "quest_backend.hpp"
#include "quantum/gates.hpp"

#include "quest.h"

#include <cmath>
#include <cstdlib>
#include <numeric>
#include <stdexcept>
#include <string>

static_assert(sizeof(qreal) == sizeof(double),
              "QSYCL's QuEST backend expects QuEST built with double precision (FLOAT_PRECISION=2)");

namespace quantum::backends {

namespace {

// QuEST's default input-error handler prints and calls exit(). Throwing
// instead lets the caller recover: e.g. a benchmark sweep records a Qureg too
// large for memory as a failed point and carries on.
void throw_quest_error(const char* func, const char* msg) {
    throw std::runtime_error(std::string("QuEST: ") + func + ": " + msg);
}

void finalize_quest_env() {
    if (isQuESTEnvInit()) finalizeQuESTEnv();
}

// The QuEST environment is process-wide and may be initialised only once
// (it cannot be re-initialised after finalizeQuESTEnv()), so every
// QuESTBackend shares this one. Deployments are automated (-1): QuEST
// enables multithreading and GPU acceleration if it was built with them and
// they are available; each Qureg then picks CPU or GPU explicitly.
// Distribution (MPI) is disabled.
// QuEST only accepts the error handler once the environment exists, so the
// handler is installed right after initialisation. With every deployment
// automated, initialisation itself has nothing left to reject.
const QuESTEnv& quest_env() {
    static const QuESTEnv env = [] {
        if (!isQuESTEnvInit()) {
            initCustomQuESTEnv(/*useDistrib=*/0, /*useGpuAccel=*/-1, /*useMultithread=*/-1);
            std::atexit(finalize_quest_env);
        }
        setQuESTInputErrorHandler(throw_quest_error);
        return getQuESTEnv();
    }();
    return env;
}

int to_int(std::size_t q) { return static_cast<int>(q); }

const char* precision_name() {
#if QUEST_FLOAT_PRECISION == 1
    return "single";
#elif QUEST_FLOAT_PRECISION == 2
    return "double";
#else
    return "quad";
#endif
}

} // namespace

struct QuESTBackend::Impl {
    Qureg qureg{};
    bool has_qureg = false;

    // The last observable converted to a QuEST PauliStrSum. A VQE evaluates the
    // same Hamiltonian for every circuit, so it is converted once and reused;
    // the comparison below costs O(terms).
    std::vector<PauliMask> sum_masks;
    std::size_t sum_qubits = 0;
    PauliStrSum sum{};
    bool has_sum = false;

    void destroy() {
        if (has_qureg && isQuESTEnvInit()) destroyQureg(qureg);
        has_qureg = false;
    }

    void destroy_sum() {
        if (has_sum && isQuESTEnvInit()) destroyPauliStrSum(sum);
        has_sum = false;
        sum_masks.clear();
    }

    bool sum_matches(const Observable& obs) const {
        if (!has_sum || sum_qubits != obs.num_qubits() || sum_masks.size() != obs.masks().size()) return false;
        for (std::size_t i = 0; i < sum_masks.size(); ++i) {
            const PauliMask &a = sum_masks[i], &b = obs.masks()[i];
            if (a.coeff != b.coeff || a.x != b.x || a.z != b.z) return false;
        }
        return true;
    }
};

QuESTBackend::QuESTBackend(Deployment where) : impl_(std::make_unique<Impl>()), where_(where) {
    const QuESTEnv& env = quest_env();
    if (where_ == Deployment::GPU && !env.isGpuAccelerated) {
        throw std::runtime_error(
            "QuESTGPU: QuEST has no GPU acceleration (QuEST built without CUDA/HIP, or no GPU visible). "
            "Rebuild QuEST with -DQUEST_ENABLE_CUDA=ON (or -DQUEST_ENABLE_HIP=ON), or use DeviceType::QuESTCPU.");
    }
}

QuESTBackend::~QuESTBackend() {
    try {
        impl_->destroy_sum();
        impl_->destroy();
    } catch (...) {
        // Never throw from a destructor (e.g. during exit after finalisation).
    }
}

void QuESTBackend::initialize(std::size_t num_qubits) {
    if (num_qubits == 0) throw std::invalid_argument("QuESTBackend: num_qubits must be at least 1");

    if (impl_->has_qureg && impl_->qureg.numQubits == to_int(num_qubits)) {
        initZeroState(impl_->qureg);
        return;
    }
    impl_->destroy();
    num_qubits_ = 0;

    const QuESTEnv& env = quest_env();
    const int use_gpu = where_ == Deployment::GPU ? 1 : 0;
    const int use_omp = (where_ == Deployment::CPU && env.isMultithreaded) ? 1 : 0;
    // QuEST validates the memory needed and throws (via throw_quest_error) if
    // the state does not fit in host or GPU memory. A new Qureg is |0...0>.
    impl_->qureg = createCustomQureg(to_int(num_qubits), /*isDensMatr=*/0, /*useDistrib=*/0, use_gpu, use_omp);
    impl_->has_qureg = true;
    num_qubits_ = num_qubits;
}

void QuESTBackend::require_state(const char* what) const {
    if (!impl_->has_qureg) throw std::runtime_error(std::string("QuESTBackend::") + what + " called before initialize()");
}

void QuESTBackend::apply_gate(const GateOp& op) {
    require_state("apply_gate");
    Qureg& q = impl_->qureg;
    const auto& qs = op.qubits;

    switch (op.type) {
        case GateType::H: applyHadamard(q, to_int(qs[0])); break;
        case GateType::X: applyPauliX(q, to_int(qs[0])); break;
        case GateType::Y: applyPauliY(q, to_int(qs[0])); break;
        case GateType::Z: applyPauliZ(q, to_int(qs[0])); break;
        // S = diag(1, i), T = diag(1, e^{i pi/4}); their adjoints are phase shifts.
        case GateType::S:
            if (op.dagger) applyPhaseShift(q, to_int(qs[0]), -M_PI / 2);
            else applyS(q, to_int(qs[0]));
            break;
        case GateType::T:
            if (op.dagger) applyPhaseShift(q, to_int(qs[0]), -M_PI / 4);
            else applyT(q, to_int(qs[0]));
            break;
        case GateType::U: {
            // QuEST has no U(theta, phi, lambda); apply QSYCL's own matrix so the
            // convention is identical to the other backends.
            const Matrix2x2 m = gates::U(op.params[0], op.params[1], op.params[2]);
            qcomp row0[2] = {qcomp(m[0].re, m[0].im), qcomp(m[1].re, m[1].im)};
            qcomp row1[2] = {qcomp(m[2].re, m[2].im), qcomp(m[3].re, m[3].im)};
            qcomp* rows[2] = {row0, row1};
            applyCompMatr1(q, to_int(qs[0]), getCompMatr1(rows));
            break;
        }
        // QuEST's rotations are exp(-i theta P / 2), the same convention as gates::RX/RY/RZ.
        case GateType::RX: applyRotateX(q, to_int(qs[0]), op.params[0]); break;
        case GateType::RY: applyRotateY(q, to_int(qs[0]), op.params[0]); break;
        case GateType::RZ: applyRotateZ(q, to_int(qs[0]), op.params[0]); break;
        case GateType::CNOT: applyControlledPauliX(q, to_int(qs[0]), to_int(qs[1])); break;
        case GateType::CZ: applyControlledPauliZ(q, to_int(qs[0]), to_int(qs[1])); break;
        case GateType::SWAP: applySwap(q, to_int(qs[0]), to_int(qs[1])); break;
        case GateType::CRX: applyControlledRotateX(q, to_int(qs[0]), to_int(qs[1]), op.params[0]); break;
        case GateType::CRY: applyControlledRotateY(q, to_int(qs[0]), to_int(qs[1]), op.params[0]); break;
        case GateType::CRZ: applyControlledRotateZ(q, to_int(qs[0]), to_int(qs[1]), op.params[0]); break;
        case GateType::MCX: {
            // Every control, then the target last.
            std::vector<int> controls;
            controls.reserve(qs.size() - 1);
            for (std::size_t i = 0; i + 1 < qs.size(); ++i) controls.push_back(to_int(qs[i]));
            applyMultiControlledPauliX(q, controls.data(), to_int(controls.size()), to_int(qs.back()));
            break;
        }
        case GateType::MEASURE: break; // measurement happens in sample(), as in the other backends
    }
}

std::vector<Complex> QuESTBackend::get_state() const {
    require_state("get_state");
    const qindex dim = qindex(1) << num_qubits_;
    std::vector<qcomp> amps(static_cast<std::size_t>(dim));
    getQuregAmps(amps.data(), impl_->qureg, 0, dim);
    std::vector<Complex> out(amps.size());
    for (std::size_t i = 0; i < amps.size(); ++i) out[i] = Complex(std::real(amps[i]), std::imag(amps[i]));
    return out;
}

std::vector<double> QuESTBackend::probabilities() const {
    require_state("probabilities");
    std::vector<int> all(num_qubits_);
    std::iota(all.begin(), all.end(), 0);
    std::vector<double> probs(std::size_t(1) << num_qubits_);
    // Outcome index bit k = outcome of all[k] = qubit k, i.e. the basis index.
    calcProbsOfAllMultiQubitOutcomes(probs.data(), impl_->qureg, all.data(), to_int(all.size()));
    return probs;
}

std::vector<unsigned long long> QuESTBackend::sample(const std::vector<std::size_t>& qubits, std::size_t shots) {
    require_state("sample");
    std::vector<int> which;
    if (qubits.empty()) {
        which.resize(num_qubits_);
        std::iota(which.begin(), which.end(), 0);
    } else {
        for (std::size_t q : qubits) which.push_back(to_int(q));
    }
    if (which.size() > 63) throw std::invalid_argument("QuESTBackend::sample: at most 63 qubits per readout");

    // Bit k of an outcome index is the outcome of which[k], which is exactly
    // QSYCL's readout convention, so a sampled index is the readout itself.
    std::vector<double> probs(std::size_t(1) << which.size());
    calcProbsOfAllMultiQubitOutcomes(probs.data(), impl_->qureg, which.data(), to_int(which.size()));
    std::discrete_distribution<unsigned long long> dist(probs.begin(), probs.end());

    std::vector<unsigned long long> results(shots);
    for (auto& r : results) r = dist(rng_);
    return results;
}

double QuESTBackend::expectation(const Observable& obs) {
    require_state("expectation");
    if (obs.num_qubits() != num_qubits_)
        throw std::invalid_argument("QuESTBackend::expectation: observable and state qubit counts differ");

    if (obs.num_terms() == 0) return 0.0;
    if (impl_->sum_matches(obs)) return calcExpecPauliStrSum(impl_->qureg, impl_->sum);

    // PauliMask -> QuEST PauliStr: bit q set in x and z is Y, only x is X, only z is Z.
    std::vector<PauliStr> strings;
    std::vector<qcomp> coeffs;
    strings.reserve(obs.num_terms());
    coeffs.reserve(obs.num_terms());
    for (const PauliMask& m : obs.masks()) {
        std::string paulis;
        std::vector<int> targets;
        for (std::size_t q = 0; q < num_qubits_; ++q) {
            const bool bx = (m.x >> q) & 1u, bz = (m.z >> q) & 1u;
            if (!bx && !bz) continue;
            paulis += bx && bz ? 'Y' : (bx ? 'X' : 'Z');
            targets.push_back(to_int(q));
        }
        if (targets.empty()) { // identity term
            paulis = "I";
            targets = {0};
        }
        strings.push_back(getPauliStr(paulis, targets));
        coeffs.push_back(qcomp(m.coeff, 0.0));
    }
    impl_->destroy_sum();
    impl_->sum = createPauliStrSum(strings.data(), coeffs.data(), static_cast<qindex>(strings.size()));
    impl_->has_sum = true;
    impl_->sum_masks = obs.masks();
    impl_->sum_qubits = obs.num_qubits();
    return calcExpecPauliStrSum(impl_->qureg, impl_->sum);
}

std::string QuESTBackend::device_name() const {
    const QuESTEnv& env = quest_env();
    std::string s = where_ == Deployment::GPU ? "QuEST GPU (" : "QuEST CPU (";
    s += std::string("v") + QUEST_VERSION_STRING + ", " + precision_name();
    if (where_ == Deployment::GPU) {
        s += env.isCuQuantumEnabled ? ", cuQuantum" : ", GPU";
    } else {
        s += env.isMultithreaded ? ", OpenMP" : ", single-threaded";
    }
    return s + ")";
}

} // namespace quantum::backends
