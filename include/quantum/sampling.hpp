#pragma once

// Measurement sampling and probabilities for the SYCL state-vector simulators
// (CPUBackend, GPUBackend), computed on the backend's own device.
//
// The previous implementation copied the whole state to the host (GPU), built
// a 2^n probability vector and a std::discrete_distribution over all 2^n basis
// states on one CPU thread, whatever qubits were measured. Cost and memory were
// O(2^n) on the host per sample() call (e.g. ~4 s and ~10 GB at 28 qubits).
//
// Here everything that touches 2^n values runs as SYCL kernels:
//   1. Marginal probabilities of the k measured qubits (2^k values), summed on
//      the device. Skipped when every qubit is measured: the probabilities are
//      then read straight from the amplitudes.
//   2. Block sums of those 2^k values (at most kMaxBlocks blocks), on the device.
//      Only the block sums are copied to the host.
//   3. On the host: each shot draws u in [0, total) and picks its block by binary
//      search over the block sums' running total.
//   4. On the device: each shot walks its block to the outcome where the running
//      sum first exceeds u. Only the outcomes come back.
// Peak extra device memory: 2^k doubles when k < n (none when k = n), plus the
// block sums and two values per shot. The host never holds anything of size 2^n.
//
// The outcome index is the readout itself: bit j of it is the outcome of
// qubits[j] (QSYCL's convention), because step 1 builds the marginal in that
// bit order. The random numbers come from the backend's std::mt19937_64, so a
// seeded backend still gives reproducible samples.
//
// State access is a parameter, so both backends share the algorithm:
//   GPUBackend: a USM device pointer          [p](sycl::handler&) { return p; }
//   CPUBackend: a buffer over its host vector [&](sycl::handler& h) { return buf.get_access<read>(h); }
// Anything returned must be indexable with a std::size_t inside a kernel.

#include "quantum/types.hpp"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace quantum::native {

namespace sampling_detail {

// At most this many blocks in step 2. Their sums are what the host reads back:
// 64 Ki doubles = 512 KiB, independent of the number of qubits.
inline constexpr std::size_t kMaxBlocks = std::size_t(1) << 16;

// CPUBackend keeps its state in host memory; up to this many qubits the host
// version (sample_state_host) is faster than launching kernels on the CPU
// device. Measured on an i9-12900K: host 76 ms vs device 110 ms at 24 qubits,
// host 315 ms vs device 133 ms at 26 qubits (GHZ and RealAmplitudes alike).
inline constexpr std::size_t kHostSampleMaxQubits = 24;

// Step 1 splits each marginal entry's sum into chunks so the kernel has at
// least this many work-items when few qubits are measured.
inline constexpr std::size_t kMinMarginalWorkItems = std::size_t(1) << 18;

// Bit positions, copyable into a kernel by value.
struct Positions {
    std::uint8_t pos[64] = {};
    std::size_t count = 0;
};

// Scatters the low `p.count` bits of `value` to the bit positions in `p`.
inline std::size_t deposit(std::size_t value, const Positions& p) {
    std::size_t out = 0;
    for (std::size_t j = 0; j < p.count; ++j) out |= ((value >> j) & std::size_t(1)) << p.pos[j];
    return out;
}

// Frees a USM allocation when it goes out of scope (also on exceptions).
class UsmArray {
public:
    UsmArray(sycl::queue& q, std::size_t n) : q_(q), p_(n ? sycl::malloc_device<double>(n, q) : nullptr) {
        if (n && !p_) throw std::runtime_error("sampling: sycl::malloc_device failed (out of device memory?)");
    }
    ~UsmArray() {
        if (p_) sycl::free(p_, q_);
    }
    UsmArray(const UsmArray&) = delete;
    UsmArray& operator=(const UsmArray&) = delete;
    double* get() const { return p_; }

private:
    sycl::queue& q_;
    double* p_;
};

template <class T>
class UsmTyped {
public:
    UsmTyped(sycl::queue& q, std::size_t n) : q_(q), p_(n ? sycl::malloc_device<T>(n, q) : nullptr) {
        if (n && !p_) throw std::runtime_error("sampling: sycl::malloc_device failed (out of device memory?)");
    }
    ~UsmTyped() {
        if (p_) sycl::free(p_, q_);
    }
    UsmTyped(const UsmTyped&) = delete;
    UsmTyped& operator=(const UsmTyped&) = delete;
    T* get() const { return p_; }

private:
    sycl::queue& q_;
    T* p_;
};

// Resolves `qubits` (empty = every qubit, in order) into the measured bit
// positions and the remaining ones, validating them.
inline void resolve_readout(std::size_t num_qubits, const std::vector<std::size_t>& qubits, Positions& meas,
                            Positions& rest) {
    std::uint64_t used = 0;
    if (qubits.empty()) {
        for (std::size_t q = 0; q < num_qubits; ++q) meas.pos[meas.count++] = static_cast<std::uint8_t>(q);
        used = num_qubits >= 64 ? ~std::uint64_t(0) : ((std::uint64_t(1) << num_qubits) - 1);
    } else {
        if (qubits.size() > 63) throw std::invalid_argument("sample: at most 63 qubits per readout");
        for (std::size_t q : qubits) {
            if (q >= num_qubits) throw std::invalid_argument("sample: qubit " + std::to_string(q) + " out of range");
            if ((used >> q) & 1u) throw std::invalid_argument("sample: qubit " + std::to_string(q) + " listed twice");
            used |= std::uint64_t(1) << q;
            meas.pos[meas.count++] = static_cast<std::uint8_t>(q);
        }
    }
    for (std::size_t q = 0; q < num_qubits; ++q)
        if (!((used >> q) & 1u)) rest.pos[rest.count++] = static_cast<std::uint8_t>(q);
}

} // namespace sampling_detail

// Host version for states that already live in host memory and are small
// enough that kernel launches would cost more than the work (CPUBackend below
// kHostSampleMaxQubits). One pass over the amplitudes builds the readout
// distribution (2^k values; byte lookup tables extract the measured bits), then
// a running sum and one binary search per shot. Same result convention and RNG
// use as sample_state().
inline std::vector<unsigned long long> sample_state_host(const Complex* state, std::size_t num_qubits,
                                                         const std::vector<std::size_t>& qubits, std::size_t shots,
                                                         std::mt19937_64& rng) {
    using namespace sampling_detail;
    Positions meas, rest;
    resolve_readout(num_qubits, qubits, meas, rest);
    if (shots == 0) return {};

    const std::size_t dim = std::size_t(1) << num_qubits;
    const std::size_t K = std::size_t(1) << meas.count;
    // table[t][byte] = readout bits contributed by bits 8t..8t+7 of a basis index
    const std::size_t nbytes = (num_qubits + 7) / 8;
    std::vector<std::uint64_t> table(nbytes * 256, 0);
    for (std::size_t j = 0; j < meas.count; ++j) {
        const std::size_t q = meas.pos[j], t = q / 8, bit = q % 8;
        for (std::size_t v = 0; v < 256; ++v)
            if ((v >> bit) & 1u) table[t * 256 + v] |= std::uint64_t(1) << j;
    }
    std::vector<double> cum(K, 0.0);
    for (std::size_t i = 0; i < dim; ++i) {
        std::uint64_t m = 0;
        for (std::size_t t = 0; t < nbytes; ++t) m |= table[t * 256 + ((i >> (8 * t)) & 0xFF)];
        cum[m] += state[i].norm();
    }
    for (std::size_t m = 1; m < K; ++m) cum[m] += cum[m - 1];
    const double total = cum.back();
    if (!(total > 0.0)) throw std::runtime_error("sample: the state has zero norm");
    std::size_t last_nonzero = K - 1;
    while (last_nonzero > 0 && cum[last_nonzero] == cum[last_nonzero - 1]) --last_nonzero;

    std::uniform_real_distribution<double> uniform(0.0, total);
    std::vector<unsigned long long> out(shots);
    for (auto& r : out) {
        // First outcome whose running total exceeds u: zero-probability outcomes never qualify.
        std::size_t m = static_cast<std::size_t>(std::upper_bound(cum.begin(), cum.end(), uniform(rng)) - cum.begin());
        r = m < K ? m : last_nonzero;
    }
    return out;
}

// |amplitude|^2 for every basis state, computed on the device; only the 2^n
// doubles are copied back (half the size of the state, no host loop).
template <class StateAccess>
std::vector<double> device_probabilities(sycl::queue& q, StateAccess access, std::size_t num_qubits) {
    using namespace sampling_detail;
    const std::size_t dim = std::size_t(1) << num_qubits;
    UsmArray probs(q, dim);
    double* p = probs.get();
    q.submit([&](sycl::handler& h) {
         auto st = access(h);
         h.parallel_for(sycl::range<1>(dim), [=](sycl::id<1> i) { p[i[0]] = st[i[0]].norm(); });
     }).wait();
    std::vector<double> out(dim);
    q.memcpy(out.data(), p, dim * sizeof(double)).wait();
    return out;
}

// `shots` readouts of `qubits` (empty = all qubits, in order 0..n-1) from the
// state reached through `access`. The state is not modified.
template <class StateAccess>
std::vector<unsigned long long> sample_state(sycl::queue& q, StateAccess access, std::size_t num_qubits,
                                             const std::vector<std::size_t>& qubits, std::size_t shots,
                                             std::mt19937_64& rng) {
    using namespace sampling_detail;

    // ---- which qubits, and where the others are ------------------------------
    Positions meas, rest;
    resolve_readout(num_qubits, qubits, meas, rest);
    if (shots == 0) return {};

    const std::size_t k = meas.count;
    const std::size_t K = std::size_t(1) << k;            // marginal outcomes
    const std::size_t R = std::size_t(1) << rest.count;   // amplitudes summed into each outcome
    const bool full = rest.count == 0;                    // every qubit measured

    // ---- 1. marginal probabilities (only when some qubits are not measured) ----
    UsmArray marginal(q, full ? 0 : K);
    double* marg = marginal.get();
    if (!full) {
        std::size_t C = 1; // chunks per outcome
        while (C < R && K * C < kMinMarginalWorkItems) C <<= 1;
        UsmArray partial(q, C > 1 ? K * C : 0);
        double* part = C > 1 ? partial.get() : marg;
        q.submit([&](sycl::handler& h) {
             auto st = access(h);
             h.parallel_for(sycl::range<1>(K * C), [=](sycl::id<1> id) {
                 const std::size_t w = id[0], m = w / C, c = w % C;
                 const std::size_t base = deposit(m, meas);
                 double acc = 0.0;
                 // Strided over chunks: neighbouring work-items read neighbouring
                 // "rest" indices, which are adjacent amplitudes when the low
                 // qubits are not measured.
                 for (std::size_t r = c; r < R; r += C) acc += st[base | deposit(r, rest)].norm();
                 part[w] = acc;
             });
         }).wait();
        if (C > 1) {
            q.parallel_for(sycl::range<1>(K), [=](sycl::id<1> id) {
                 const std::size_t m = id[0];
                 double acc = 0.0;
                 for (std::size_t c = 0; c < C; ++c) acc += part[m * C + c];
                 marg[m] = acc;
             }).wait();
        }
    }

    // ---- 2. block sums, copied to the host --------------------------------------
    const std::size_t B = std::min(K, kMaxBlocks);
    const std::size_t L = K / B; // outcomes per block (both are powers of two)
    UsmArray block_sums(q, B);
    double* bsum = block_sums.get();
    q.submit([&](sycl::handler& h) {
         auto st = access(h);
         h.parallel_for(sycl::range<1>(B), [=](sycl::id<1> id) {
             const std::size_t b = id[0];
             double acc = 0.0;
             for (std::size_t j = b * L; j < (b + 1) * L; ++j) acc += full ? st[deposit(j, meas)].norm() : marg[j];
             bsum[b] = acc;
         });
     }).wait();
    std::vector<double> cum(B);
    q.memcpy(cum.data(), bsum, B * sizeof(double)).wait();
    for (std::size_t b = 1; b < B; ++b) cum[b] += cum[b - 1];
    const double total = cum.back();
    if (!(total > 0.0)) throw std::runtime_error("sample: the state has zero norm");

    // ---- 3. pick a block per shot (host) ----------------------------------------
    std::size_t last_nonempty = B - 1; // fallback when rounding puts u at the very end
    while (last_nonempty > 0 && cum[last_nonempty] == cum[last_nonempty - 1]) --last_nonempty;
    std::uniform_real_distribution<double> uniform(0.0, total);
    std::vector<unsigned long long> block_of(shots);
    std::vector<double> residual(shots);
    for (std::size_t s = 0; s < shots; ++s) {
        const double u = uniform(rng);
        // First block whose running total exceeds u: an empty block never qualifies.
        std::size_t b = static_cast<std::size_t>(std::upper_bound(cum.begin(), cum.end(), u) - cum.begin());
        if (b >= B) b = last_nonempty;
        block_of[s] = b;
        residual[s] = u - (b ? cum[b - 1] : 0.0);
    }
    if (L == 1) return block_of; // one outcome per block: the block is the readout

    // ---- 4. outcome inside the block (device, one work-item per shot) -----------
    UsmTyped<unsigned long long> d_block(q, shots);
    UsmArray d_res(q, shots);
    unsigned long long* blk = d_block.get();
    double* res = d_res.get();
    q.memcpy(blk, block_of.data(), shots * sizeof(unsigned long long));
    q.memcpy(res, residual.data(), shots * sizeof(double));
    q.wait();
    q.submit([&](sycl::handler& h) {
         auto st = access(h);
         h.parallel_for(sycl::range<1>(shots), [=](sycl::id<1> id) {
             const std::size_t s = id[0];
             const std::size_t begin = static_cast<std::size_t>(blk[s]) * L;
             const double target = res[s];
             double acc = 0.0;
             std::size_t pick = begin, last_positive = begin;
             bool found = false;
             for (std::size_t j = begin; j < begin + L && !found; ++j) {
                 const double v = full ? st[deposit(j, meas)].norm() : marg[j];
                 if (v > 0.0) last_positive = j;
                 acc += v;
                 if (acc > target) { pick = j; found = true; } // a zero-probability outcome never qualifies
             }
             blk[s] = found ? pick : last_positive;
         });
     }).wait();
    std::vector<unsigned long long> out(shots);
    q.memcpy(out.data(), blk, shots * sizeof(unsigned long long)).wait();
    return out;
}

} // namespace quantum::native
