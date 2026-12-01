#ifndef SECPOLY_TYPES_H
#define SECPOLY_TYPES_H

#include <Eigen/Dense>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace secpoly {

using NT = double;
using VecX = Eigen::VectorXd;
using MatX = Eigen::MatrixXd;
using IVec = std::vector<long long>;   ///< exact ambient GKZ vector / cost vector

/// Result of a membership query.
///
/// OUTSIDE carries an unconditional proof: `cut_c` is the integral cost vector
/// actually sent to the oracle and `cut_h = max_{Sigma(A)} cut_c^T x`, both exact,
/// so `cut_c^T x <= cut_h` holds for every point of Sigma(A) while the query point
/// violates it.
///
/// INSIDE is weak in the GLS sense: the witness is an explicit convex combination
/// of GKZ vectors lying within `tol` of the query. That is the model the draft's
/// Theorem 8 already assumes.
enum class Verdict { Inside, Outside, Ambiguous };

struct SeparationResult {
    Verdict verdict = Verdict::Ambiguous;

    IVec   cut_c;      ///< OUTSIDE: separating direction (ambient, integral)
    long long cut_h = 0;  ///< OUTSIDE: max of cut_c over Sigma(A), exact

    VecX   witness;    ///< INSIDE: a point of Sigma(A) within tol of the query
    NT     distance = 0;  ///< INSIDE: ||witness - query||

    int    oracle_calls = 0;
    int    fw_iterations = 0;

    /// Set when a capped query stayed undecided after the resolve rerun
    /// (Tolerances::resolve_iters): callers must treat it as OUTSIDE, with no cut.
    bool   reject = false;
};

struct Tolerances {
    /// INSIDE is declared once Frank-Wolfe drives ||y - x|| below this.
    ///
    /// Do NOT tighten this to something like 1e-9: Frank-Wolfe is a first-order
    /// method, so demanding 9 digits costs a great many iterations, and any point
    /// that exhausts the iteration budget comes back Ambiguous. Since interior
    /// points near the boundary are exactly the slow ones, that turns into a
    /// systematic REJECTION BIAS and the sampler stops being uniform -- observed
    /// as a chi-square of ~4000 against a reference sampler.
    ///
    /// The bias from a looser tolerance is only O(tol * surface/volume), i.e.
    /// utterly negligible next to MCMC error.
    NT membership_tol = 1e-7;
    int max_fw_iters  = 500;

    /// Ablation switches (EXPERIMENTS_PLAN.md E4). Both default to on; turning
    /// either off never affects correctness, only the number of oracle calls.
    bool lazy       = true;   ///< try cached atoms before calling the oracle
    bool away_steps = true;   ///< away-step Frank-Wolfe instead of forward-only

    /// Projection algorithm behind the membership test:
    ///   1 = Wolfe's minimum-norm-point algorithm (default): exact affine
    ///       minimizers over a corral of <= n+1 atoms, finite termination; an
    ///       interior point is certified once n+1 atoms surround it;
    ///   0 = (away-step) Frank-Wolfe, kept for the ablation. Measured on the
    ///       30-gon (n = 27): it hits max_fw_iters on ~100% of queries, and
    ///       capped queries are accepted, so the chain samples an outer
    ///       approximation of Sigma(A). Do not use it for production runs.
    int method = 1;

    /// Start Wolfe's algorithm from the corral of the previous query instead of
    /// the nearest bootstrap vertex. Consecutive queries of a walk are close, so
    /// that corral nearly surrounds the new point. Any convex combination of
    /// known vertices is a valid start, so this affects cost only.
    bool warm_start = true;

    /// Capacity of the atom cache (cached GKZ vertices used by the lazy step);
    /// 0 = unbounded. The lazy step scans the whole cache once per iteration, so
    /// an unbounded cache makes a long chain slow down as it discovers vertices
    /// (measured: 52k atoms after 10 min on random-25-3-1, ~0.8 new vertices per
    /// step). When full, the least recently used atom is replaced; the bootstrap
    /// atoms and the atoms of the current corral are never evicted. Eviction only
    /// loses a shortcut, never correctness: every cached atom is a genuine vertex.
    std::size_t max_atoms = 4096;

    /// Cap audit (review of 30 Nov 2026): if > 0, every minimum-norm-point query
    /// that exhausts max_fw_iters is run again with this larger budget, and the
    /// outcome is counted (SeparationStats::audit_*). The chain still receives the
    /// ORIGINAL capped answer, so it behaves as a production run; the rerun only
    /// adds vertices and cuts to the caches, which is valid information.
    int audit_iters = 0;

    /// Resolve capped queries (decision of 1 Dec 2026, after the cap audit found 70%
    /// of accepted capped queries outside Sigma(A)): if > 0, a minimum-norm-point
    /// query that exhausts max_fw_iters is run again with this budget and the
    /// rerun's verdict is returned; if it is still undecided the query is REJECTED
    /// (SeparationResult::reject). 0 restores the old rule (capped = accepted).
    /// Takes precedence over audit_iters.
    int resolve_iters = 20000;
};

/// Counters of one SeparationOracle, cumulative over all queries.
struct SeparationStats {
    std::size_t queries     = 0;  ///< calls to separate()
    std::size_t box_outside = 0;  ///< answered OUTSIDE by the ambient box (layer 0)
    std::size_t cut_outside = 0;  ///< answered OUTSIDE by a cached cut (layer 1)
    std::size_t fw_queries  = 0;  ///< reached Frank-Wolfe (layer 2)
    std::size_t fw_iters    = 0;  ///< Frank-Wolfe iterations, summed
    std::size_t fw_iters_max = 0; ///< largest number of iterations of one query
    std::size_t fw_outside  = 0;  ///< Frank-Wolfe verdicts, by kind
    std::size_t fw_inside   = 0;
    std::size_t fw_ambiguous = 0; ///< includes iteration-cap hits
    std::size_t fw_cap_hits = 0;  ///< queries that exhausted max_fw_iters
    // reruns of capped queries (Tolerances::resolve_iters or audit_iters)
    std::size_t audit_inside = 0, audit_outside = 0, audit_unresolved = 0;
    std::size_t audit_iters = 0;  ///< iterations of the reruns, summed
    double audit_seconds = 0;     ///< wall time of the reruns
};

}  // namespace secpoly

#endif  // SECPOLY_TYPES_H
