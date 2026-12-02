// Separation from optimization: Wolfe minimum-norm point (default) or away-step
// Frank-Wolfe. See DESIGN.md 4 and 4.11.
//
// The reduction: the point of Sigma(A) nearest to y gives a separating direction
// gamma = y - x*, with margin exactly delta^2. Frank-Wolfe computes that
// projection using ONLY the linear optimization oracle -- its linear subproblem
// IS the oracle -- and the separation certificate appears long before the
// projection converges.

#ifndef SECPOLY_SEPARATION_ORACLE_H
#define SECPOLY_SEPARATION_ORACLE_H

#include <secpoly/affine_hull.h>
#include <secpoly/bootstrap.h>
#include <secpoly/opt_oracle.h>
#include <secpoly/rationalize.h>
#include <secpoly/types.h>

#include <algorithm>
#include <cstdlib>
#include <cstdio>
#include <chrono>
#include <deque>
#include <limits>
#include <memory>
#include <cstdint>
#include <unordered_map>
#include <unordered_set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace secpoly {

/// Read an explicit inequality description for set_explicit_halfspaces: one
/// inequality per line, "h c_1 ... c_m" meaning c . x <= h (integers; # starts a
/// comment). Throws on a malformed file.
inline std::vector<std::pair<IVec, long long>> read_halfspaces(const std::string& path, int m) {
    std::FILE* f = std::fopen(path.c_str(), "r");
    if (!f) throw std::runtime_error("cannot open " + path);
    std::vector<std::pair<IVec, long long>> out;
    char buf[1 << 16];
    while (std::fgets(buf, sizeof buf, f)) {
        std::string line(buf);
        const auto hash = line.find('#');
        if (hash != std::string::npos) line.erase(hash);
        std::istringstream in(line);
        long long h;
        if (!(in >> h)) continue;
        IVec c(static_cast<std::size_t>(m));
        for (int i = 0; i < m; ++i)
            if (!(in >> c[static_cast<std::size_t>(i)])) {
                std::fclose(f);
                throw std::runtime_error("short inequality line in " + path);
            }
        out.emplace_back(std::move(c), h);
    }
    std::fclose(f);
    return out;
}

class SeparationOracle {
public:
    SeparationOracle(const SecondaryOptOracle* oracle,
                     AffineHull hull,
                     BootstrapResult boot,
                     Tolerances tol = {})
        : oracle_(oracle), hull_(std::move(hull)), boot_(std::move(boot)),
          tol_(tol) {
        hull_.set_origin(boot_.x0);
        v_norm_ = oracle_->normalized_volume();
        cost_bits_ = safe_cost_bits(v_norm_, hull_.m());

        T_ = MatX::Identity(hull_.n(), hull_.n());
        Tinv_ = T_;

        // Seed the atom cache with the bootstrap vertices -- they are already
        // paid-for oracle answers.
        for (const auto& g : boot_.vertices) add_atom(g);
        n_boot_ = atoms_.size();
        update_scale();
    }

    // ------------------------------------------------------------------------
    //  Rounding
    // ------------------------------------------------------------------------
    // The oracle works in coordinates z with y = T z, where y is the orthonormal
    // chart of the affine hull. T = identity until set_transform() is called.
    //
    // Why: Sigma(A) can be extremely elongated in the orthonormal chart (for the
    // 30-gon its GKZ coordinates range over four orders of magnitude). Both the
    // Frank-Wolfe rate and the mixing of the walks degrade with that anisotropy;
    // measured: 500-iteration caps on ~100% of FW queries for the 30-gon. In
    // coordinates where the body is near-isotropic both recover.
    //
    // Correctness is untouched: the uniform distribution is preserved by any
    // affine bijection, and a certificate is valid for ANY integral cost vector,
    // so the change of metric only changes which cost vectors are queried.

    /// Replace the transform: y = T z. Cached atoms are re-expressed; cached cuts
    /// are ambient and remain valid as they are.
    void set_transform(const MatX& T) {
        T_ = T;
        Tinv_ = T.inverse();
        atoms_.clear();
        for (const auto& g : atoms_exact_) atoms_.push_back(z_of_gkz(g));
        update_scale();
    }
    const MatX& transform() const { return T_; }

    /// Maximize gamma . z over Q (current coordinates): one oracle call. The
    /// answer is cached as an atom and its halfspace as a cut, exactly as in a
    /// membership query. Returns false on unresolved degeneracy.
    bool optimize_z(const VecX& gamma, VecX& z_out) const {
        begin_query();
        const VecX gamma_ambient = hull_.U() * (Tinv_.transpose() * gamma);
        const IVec c = rationalize(gamma_ambient, hull_, cost_bits_);
        if (is_zero(c)) return false;
        IVec gkz, c_used;
        if (!oracle_->maximize_robust(c, gkz, c_used)) return false;
        remember_cut(c_used, exact_dot(c_used, gkz));
        add_atom(gkz);
        z_out = z_of_gkz(gkz);
        return true;
    }

    /// z -> ambient GKZ coordinates.
    VecX to_ambient(const VecX& z) const { return hull_.to_ambient(T_ * z); }
    /// direction in z -> ambient direction
    VecX ambient_dir(const VecX& v) const { return hull_.U() * (T_ * v); }
    /// ambient GKZ point -> z
    VecX to_z(const VecX& x) const { return Tinv_ * hull_.to_intrinsic(x); }

    int n() const { return hull_.n(); }
    const AffineHull& hull() const { return hull_; }
    NT rho_simp() const { return boot_.rho_simp; }

    /// Baseline for comparison only: decide membership by an explicitly given
    /// inequality description {x : c_k . x <= h_k} of Sigma(A) in ambient GKZ
    /// coordinates (the affine-hull equations are implicit in the chart). When
    /// set, separate() tests these inequalities and nothing else: no box, no
    /// cached cuts, no Frank-Wolfe and no oracle calls.
    void set_explicit_halfspaces(const std::vector<std::pair<IVec, long long>>& hs) {
        explicit_.clear();
        for (const auto& [c, h] : hs) explicit_.push_back({c, h});
    }
    std::size_t num_explicit_halfspaces() const { return explicit_.size(); }

    /// Decide whether the intrinsic point y lies in Q = {y : x0 + Uy in Sigma(A)}.
    SeparationResult separate(const VecX& y_intrinsic) const {
        SeparationResult res;
        ++stats_.queries;
        const VecX x = to_ambient(y_intrinsic);

        // --- explicit inequality description (baseline only) --------------------
        if (!explicit_.empty()) {
            for (const auto& hs : explicit_) {
                if (mixed_dot(hs.c, x) > static_cast<NT>(hs.h)) {
                    res.verdict = Verdict::Outside;
                    res.cut_c = hs.c;
                    res.cut_h = hs.h;
                    return res;
                }
            }
            res.verdict = Verdict::Inside;
            return res;
        }

        // --- layer 0: ambient box, free ---------------------------------------
        // Every GKZ coordinate lies in [0, V_norm] (draft Lemma 6), so a point
        // outside that box is outside Sigma(A) with no oracle call at all.
        for (Eigen::Index i = 0; i < x.size(); ++i) {
            if (x(i) < -kBoxTol || x(i) > static_cast<NT>(v_norm_) + kBoxTol) {
                res.verdict = Verdict::Outside;
                res.cut_c.assign(static_cast<std::size_t>(x.size()), 0);
                if (x(i) < 0) {
                    res.cut_c[static_cast<std::size_t>(i)] = -1;
                    res.cut_h = 0;                 // max of -x_i over Sigma(A) is 0
                } else {
                    res.cut_c[static_cast<std::size_t>(i)] = 1;
                    res.cut_h = v_norm_;           // max of x_i is V_norm
                }
                ++stats_.box_outside;
                return res;
            }
        }

        // --- layer 1: cached halfspaces, free ---------------------------------
        // Every cached (c, h) satisfies c^T z <= h for ALL z in Sigma(A), exactly.
        // Uses a POSITIVE tolerance so a near-boundary point is never declared
        // outside by cache alone; it falls through to Frank-Wolfe instead.
        for (const auto& hs : cuts_) {
            if (mixed_dot(hs.c, x) > static_cast<NT>(hs.h) + kCutTol) {
                res.verdict = Verdict::Outside;
                res.cut_c = hs.c;
                res.cut_h = hs.h;
                ++stats_.cut_outside;
                return res;
            }
        }

        // --- layer 2: Frank-Wolfe ---------------------------------------------
        ++stats_.fw_queries;
        begin_query();
        const std::size_t caps_before = stats_.fw_cap_hits;
        res = (tol_.method == 1) ? wolfe_mnp(y_intrinsic, res)
                                 : frank_wolfe(y_intrinsic, x, res);
        if (tol_.method == 1 && stats_.fw_cap_hits > caps_before) {
            if (tol_.resolve_iters > 0) {
                res = rerun_capped(y_intrinsic, tol_.resolve_iters);
                if (res.verdict == Verdict::Ambiguous) res.reject = true;
            } else if (tol_.audit_iters > 0) {
                rerun_capped(y_intrinsic, tol_.audit_iters);   // count only
            }
        }
        stats_.fw_iters += static_cast<std::size_t>(res.fw_iterations);
        stats_.fw_iters_max = std::max(stats_.fw_iters_max,
                                       static_cast<std::size_t>(res.fw_iterations));
        if (res.verdict == Verdict::Outside)     ++stats_.fw_outside;
        else if (res.verdict == Verdict::Inside) ++stats_.fw_inside;
        else                                     ++stats_.fw_ambiguous;
        return res;
    }

    /// Upper bound on max{t >= 0 : y + t v in Q}, from the ambient box and every
    /// cached cut. Each of them is a halfspace containing Sigma(A), so the bound
    /// is valid; it is +infinity only if no constraint limits the ray, which
    /// cannot happen because the box is bounded.
    NT ray_upper_bound(const VecX& y, const VecX& v) const {
        const VecX x = to_ambient(y);
        const VecX w = ambient_dir(v);           // ambient direction
        NT t = std::numeric_limits<NT>::infinity();
        const NT vn = static_cast<NT>(v_norm_);
        for (Eigen::Index i = 0; i < x.size(); ++i) {
            if (w(i) > 0)      t = std::min(t, (vn - x(i)) / w(i));
            else if (w(i) < 0) t = std::min(t, -x(i) / w(i));
        }
        for (const auto& hs : cuts_) t = std::min(t, cut_ray_bound(hs.c, hs.h, x, w));
        return std::max(t, NT(0));
    }

    /// Where the ray x + t w leaves the halfspace c^T z <= h (+infinity if never).
    static NT cut_ray_bound(const IVec& c, long long h, const VecX& x, const VecX& w) {
        const NT cw = mixed_dot(c, w);
        if (cw <= 0) return std::numeric_limits<NT>::infinity();
        return (static_cast<NT>(h) - mixed_dot(c, x)) / cw;
    }

    const SeparationStats& stats() const { return stats_; }

    /// atoms currently cached (<= max(Tolerances::max_atoms, ...))
    std::size_t num_atoms() const { return atoms_.size(); }
    /// distinct vertices returned by the oracle so far, counted by a 64-bit hash
    /// of the GKZ vector (evicted atoms are still counted once)
    std::size_t distinct_vertices() const { return seen_.size(); }
    std::size_t atom_evictions() const { return evictions_; }
    std::size_t num_cuts() const { return cuts_.size(); }
    std::size_t oracle_calls() const { return oracle_->num_calls(); }
    std::size_t lazy_hits() const { return lazy_hits_; }

private:
    struct Halfspace { IVec c; long long h; };

    static constexpr NT kBoxTol = 1e-9;
    static constexpr NT kCutTol = 1e-9;

    /// Length scale of the body in the current coordinates: the largest
    /// distance of a bootstrap vertex from the chart origin (their barycentre).
    /// Tolerances are relative to it, so they mean the same at any scale.
    void update_scale() {
        scale_ = 0;
        for (std::size_t i = 0; i < n_boot_ && i < atoms_.size(); ++i)
            scale_ = std::max(scale_, atoms_[i].norm());
        if (!(scale_ > 0)) scale_ = 1;
    }

    /// Wolfe's minimum-norm-point algorithm for the projection of y onto Sigma(A)
    /// (Wolfe 1976; Chakrabarty, Jain, Kothari 2014), with the optimization
    /// oracle as its linear minimization oracle.
    ///
    /// In coordinates translated by -y, it maintains a "corral": affinely
    /// independent atoms S with weights lam > 0 and x = sum lam_i s_i - y.
    ///   major cycle: find an atom q with x.(q - y) < |x|^2 (a cached one if the
    ///     lazy rule finds one, else the oracle's answer for direction -x, which
    ///     is also tested EXACTLY for separation, as in Frank-Wolfe), add it;
    ///   minor cycles: replace x by the affine minimizer of the corral; if it is
    ///     not a convex combination, move to the boundary of the corral's hull
    ///     and drop the atoms whose weight vanishes.
    /// Terminates finitely. Inside is declared when |x| <= tol * scale, i.e. y is
    /// within that distance of an explicit convex combination of GKZ vectors.
    SeparationResult wolfe_mnp(const VecX& y, SeparationResult res) const {
        const NT tol_abs = tol_.membership_tol * scale_;
        const int n = hull_.n();

        // start: the previous query's corral (warm start), else the bootstrap
        // atom nearest to y
        std::vector<int> S;
        std::vector<NT> lam;
        if (tol_.warm_start && !last_S_.empty()) {
            S = last_S_;
            lam = last_lam_;
        } else {
            int best = 0;
            NT bd = std::numeric_limits<NT>::infinity();
            for (std::size_t i = 0; i < n_boot_; ++i) {
                const NT dd = (atoms_[i] - y).squaredNorm();
                if (dd < bd) { bd = dd; best = static_cast<int>(i); }
            }
            S.push_back(best);
            lam.push_back(1);
        }
        VecX x = -y;
        for (std::size_t i = 0; i < S.size(); ++i)
            x += lam[i] * atoms_[static_cast<std::size_t>(S[i])];
        // Minor cycles: replace the corral's point by its affine minimizer,
        // moving back to the corral's hull and dropping atoms when needed.
        auto minor_cycles = [&]() {
            for (int minor = 0; minor <= n + 1; ++minor) {
                const int k = static_cast<int>(S.size());
                MatX B(n, k);
                for (int i = 0; i < k; ++i)
                    B.col(i) = atoms_[static_cast<std::size_t>(S[static_cast<std::size_t>(i)])] - y;
                // affine minimizer: min |B a| s.t. 1^T a = 1, via the KKT system.
                // B is normalized first: alpha does not depend on the scale of B,
                // but with GKZ coordinates in the thousands B^T B is ~1e8 next to
                // the constraint row of ones, and the pivoted QR then drops the
                // constraint (measured: alpha summing to ~1e-16, random-8-4-1).
                const NT bscale = std::max(B.colwise().norm().maxCoeff(), NT(1e-300));
                const MatX Bn = B / bscale;
                MatX K = MatX::Zero(k + 1, k + 1);
                K.topLeftCorner(k, k) = Bn.transpose() * Bn;
                K.block(0, k, k, 1).setOnes();
                K.block(k, 0, 1, k).setOnes();
                VecX rhs = VecX::Zero(k + 1);
                rhs(k) = 1;
                const VecX sol = K.colPivHouseholderQr().solve(rhs);
                const VecX alpha = sol.head(k);
                // the solve must satisfy the constraint; otherwise keep the
                // current (valid) convex combination and let the cap decide
                if (!alpha.allFinite() || std::fabs(alpha.sum() - 1) > 1e-8) break;

                if (alpha.minCoeff() > 1e-14) {
                    for (int i = 0; i < k; ++i) lam[static_cast<std::size_t>(i)] = alpha(i);
                    break;
                }
                NT theta = 1;
                for (int i = 0; i < k; ++i) {
                    const NT li = lam[static_cast<std::size_t>(i)];
                    if (alpha(i) <= 1e-14 && li - alpha(i) > 0)
                        theta = std::min(theta, li / (li - alpha(i)));
                }
                for (int i = 0; i < k; ++i) {
                    auto& li = lam[static_cast<std::size_t>(i)];
                    li = theta * alpha(i) + (1 - theta) * li;
                }
                // drop vanished weights (at least the one that hit zero)
                std::vector<int> S2;
                std::vector<NT> l2;
                for (int i = 0; i < k; ++i)
                    if (lam[static_cast<std::size_t>(i)] > 1e-14) {
                        S2.push_back(S[static_cast<std::size_t>(i)]);
                        l2.push_back(lam[static_cast<std::size_t>(i)]);
                    }
                if (S2.empty()) { S2.push_back(S.back()); l2.push_back(1); }
                NT sum = 0;
                for (NT l : l2) sum += l;
                for (NT& l : l2) l /= sum;
                S.swap(S2);
                lam.swap(l2);
            }
            x = -y;
            for (std::size_t i = 0; i < S.size(); ++i)
                x += lam[i] * atoms_[static_cast<std::size_t>(S[i])];
        };
        // a warm corral was optimal for the PREVIOUS point: re-optimize it for y
        // first, otherwise its own atoms block the lazy step (measured: oracle
        // calls 0 -> 1606 on A = {1,2,4,6} with an un-reoptimized warm start)
        if (S.size() > 1) minor_cycles();

        // remember the final corral of an INSIDE answer only: that is the corral
        // of the walk's current point, and the next query (a proposal from that
        // point, or a point on a chord through it) is near it. The corral of a
        // rejected, outside proposal sits on the boundary and is a poor start
        // (the ball walk rejects most proposals at large n).
        struct Keep {
            const SeparationOracle* self; std::vector<int>& S; std::vector<NT>& lam;
            SeparationResult& r;
            ~Keep() {
                if (r.verdict == Verdict::Inside) { self->last_S_ = S; self->last_lam_ = lam; }
            }
        } keep{this, S, lam, res};

        auto in_corral = [&](int q) {
            return std::find(S.begin(), S.end(), q) != S.end();
        };

        const int cap = cap_override_ > 0 ? cap_override_ : tol_.max_fw_iters;
        for (int major = 0; major < cap; ++major) {
            res.fw_iterations = major + 1;
            const NT xx = x.squaredNorm();
            const NT dist = std::sqrt(xx);
            if (dist <= tol_abs) {
                res.verdict = Verdict::Inside;
                res.witness = x + y;
                res.distance = dist;
                return res;
            }
            const NT improve = xx - 1e-12 * scale_ * scale_;   // need x.(q-y) < this

            // --- lazy linear minimization over the cached atoms ------------
            int q = -1;
            if (tol_.lazy) {
                const NT xy = x.dot(y);
                NT best = improve;
                for (std::size_t i = 0; i < atoms_.size(); ++i) {
                    const NT v = x.dot(atoms_[i]) - xy;
                    if (v < best && !in_corral(static_cast<int>(i))) {
                        best = v;
                        q = static_cast<int>(i);
                    }
                }
                if (q >= 0) { ++lazy_hits_; touch(q); }
            }

            // --- oracle, with the exact separation test ----------------------
            if (q < 0) {
                const VecX gamma = -x;                       // towards y
                const VecX gamma_ambient = hull_.U() * (Tinv_.transpose() * gamma);
                const IVec c = rationalize(gamma_ambient, hull_, cost_bits_);
                if (is_zero(c)) {
                    res.verdict = Verdict::Ambiguous;
                    res.distance = dist;
                    return res;
                }
                IVec gkz, c_used;
                if (!oracle_->maximize_robust(c, gkz, c_used)) {
                    res.verdict = Verdict::Ambiguous;
                    res.distance = dist;
                    return res;
                }
                ++res.oracle_calls;
                const long long cs = exact_dot(c_used, gkz);
                const IVec y_amb_int = ambient_int(y);
                const bool separated = !y_amb_int.empty()
                    ? cs < exact_dot(c_used, y_amb_int)
                    : static_cast<NT>(cs) < mixed_dot(c_used, to_ambient(y)) - kCutTol;
                remember_cut(c_used, cs);
                q = add_atom(gkz);
                if (separated) {
                    res.verdict = Verdict::Outside;
                    res.cut_c = c_used;
                    res.cut_h = cs;
                    res.distance = dist;     // ||y - x_k||: upper bound on dist(y, Q)
                    return res;
                }
                if (in_corral(q) ||
                    x.dot(atoms_[static_cast<std::size_t>(q)] - y) >= improve) {
                    // x is (numerically) the projection, and the exact test did
                    // not separate: y is on or within rounding of the boundary.
                    res.verdict = (dist <= 100 * tol_abs) ? Verdict::Inside
                                                         : Verdict::Ambiguous;
                    res.witness = x + y;
                    res.distance = dist;
                    return res;
                }
            }

            S.push_back(q);
            lam.push_back(0);
            if (static_cast<int>(S.size()) > n + 1) {
                // cannot happen in exact arithmetic (the corral stays affinely
                // independent); numerically, drop the lightest old atom
                std::size_t drop = 0;
                for (std::size_t i = 1; i + 1 < S.size(); ++i)
                    if (lam[i] < lam[drop]) drop = i;
                const NT w = lam[drop];
                S.erase(S.begin() + static_cast<std::ptrdiff_t>(drop));
                lam.erase(lam.begin() + static_cast<std::ptrdiff_t>(drop));
                for (auto& l : lam) l /= (1 - w > 0 ? 1 - w : 1);
            }

            minor_cycles();
        }
        res.verdict = Verdict::Ambiguous;
        res.distance = x.norm();
        res.witness = x + y;
        ++stats_.fw_cap_hits;
        return res;
    }

    VecX z_of_gkz(const IVec& g) const {
        VecX x(static_cast<Eigen::Index>(g.size()));
        for (std::size_t i = 0; i < g.size(); ++i)
            x(static_cast<Eigen::Index>(i)) = static_cast<NT>(g[i]);
        return Tinv_ * hull_.to_intrinsic(x);
    }

    struct IVecHash {
        std::size_t operator()(const IVec& v) const {
            std::size_t h = 1469598103934665603ull;
            for (long long x : v) {
                h ^= static_cast<std::size_t>(x) + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
            }
            return h;
        }
    };

    /// Start of a query that may call the oracle (and so may evict atoms): open
    /// a new epoch and mark the warm-start corral as used in it. Every atom an
    /// in-flight corral or active set refers to then carries a stamp >= the
    /// epoch (bootstrap atoms are protected by position), and eviction only
    /// takes atoms with an OLDER stamp, so no live index is ever invalidated.
    /// Rerun a capped query with a larger budget, count its outcome and return it.
    SeparationResult rerun_capped(const VecX& y, int iters) const {
        const auto t0 = std::chrono::steady_clock::now();
        const std::size_t caps = stats_.fw_cap_hits;
        cap_override_ = iters;
        begin_query();
        const SeparationResult a = wolfe_mnp(y, SeparationResult{});
        cap_override_ = 0;
        log_capped(y, a);
        stats_.fw_cap_hits = caps;            // the rerun is not a production query
        stats_.audit_iters += static_cast<std::size_t>(a.fw_iterations);
        if (a.verdict == Verdict::Inside)       ++stats_.audit_inside;
        else if (a.verdict == Verdict::Outside) ++stats_.audit_outside;
        else                                    ++stats_.audit_unresolved;
        stats_.audit_seconds += std::chrono::duration<double>(
            std::chrono::steady_clock::now() - t0).count();
        return a;
    }

    /// Diagnostic (env SECPOLY_CAPLOG=file): one line per capped query after its
    /// rerun, distances in the current (rounded) chart:
    ///   verdict  upper  lower  depth
    /// OUTSIDE: dist(y,Q) in [lower, upper] (lower from the separating cut, upper =
    /// distance to the last iterate, a point of Q). INSIDE: depth(y) <= depth, the
    /// distance to the nearest cached supporting halfspace. UNDECIDED: upper only.
    void log_capped(const VecX& y, const SeparationResult& a) const {
        static std::FILE* f = [] {
            const char* p = std::getenv("SECPOLY_CAPLOG");
            return p ? std::fopen(p, "w") : nullptr;
        }();
        if (!f) return;
        const VecX x = to_ambient(y);
        auto zgrad_norm = [&](const IVec& c) {
            VecX ca(static_cast<Eigen::Index>(c.size()));
            for (std::size_t i = 0; i < c.size(); ++i)
                ca(static_cast<Eigen::Index>(i)) = static_cast<NT>(c[i]);
            return (T_.transpose() * (hull_.U().transpose() * ca)).norm();
        };
        NT lower = 0, depth = std::numeric_limits<NT>::infinity();
        if (a.verdict == Verdict::Outside) {
            lower = (mixed_dot(a.cut_c, x) - static_cast<NT>(a.cut_h)) / zgrad_norm(a.cut_c);
        } else {
            for (const auto& hs : cuts_) {
                const NT g = zgrad_norm(hs.c);
                if (g > 0) depth = std::min(depth, (static_cast<NT>(hs.h) - mixed_dot(hs.c, x)) / g);
            }
        }
        std::fprintf(f, "%c %.6g %.6g %.6g\n",
                     a.verdict == Verdict::Inside ? 'I' : a.verdict == Verdict::Outside ? 'O' : 'U',
                     a.distance, lower, depth);
        std::fflush(f);
    }

    void begin_query() const {
        epoch_ = ++clock_;
        for (int i : last_S_) touch(i);
    }

    void touch(int i) const { used_[static_cast<std::size_t>(i)] = ++clock_; }

    /// Cache g (if new) and return its index. When the cache is full, the least
    /// recently used non-bootstrap atom not used in the current query is
    /// overwritten in place; if there is none, the cache grows.
    int add_atom(const IVec& g) const {
        seen_.insert(IVecHash{}(g));
        if (auto it = atom_pos_.find(g); it != atom_pos_.end()) {
            touch(it->second);
            return it->second;
        }
        const VecX z = z_of_gkz(g);
        std::size_t slot = atoms_.size();
        const std::size_t cap = tol_.max_atoms == 0
            ? std::numeric_limits<std::size_t>::max()
            : std::max(tol_.max_atoms, n_boot_ + 4 * static_cast<std::size_t>(hull_.n() + 1));
        if (atoms_.size() >= cap) {
            std::uint64_t oldest = epoch_;
            for (std::size_t i = n_boot_; i < atoms_.size(); ++i)
                if (used_[i] < oldest) { oldest = used_[i]; slot = i; }
        }
        if (slot == atoms_.size()) {
            atoms_exact_.push_back(g);
            atoms_.push_back(z);
            used_.push_back(0);
        } else {
            atom_pos_.erase(atoms_exact_[slot]);
            atoms_exact_[slot] = g;
            atoms_[slot] = z;
            ++evictions_;
        }
        atom_pos_.emplace(g, static_cast<int>(slot));
        touch(static_cast<int>(slot));
        return static_cast<int>(slot);
    }

    /// The loop of DESIGN.md 4.7.
    SeparationResult frank_wolfe(const VecX& y, const VecX& /*x_ambient*/,
                                 SeparationResult res) const {
        // Deterministic start: the bootstrap relative-interior point, i.e. the
        // chart origin. Different starts give different -- equally valid --
        // hyperplanes and call counts, so pinning it makes traces reproducible.
        VecX cur = VecX::Zero(hull_.n());

        // Active set as (atom index, weight); cur == sum w_i * atoms_[i].
        std::vector<std::pair<int, NT>> active;
        {
            // start at the barycentre of the bootstrap simplex == chart origin
            // (only the n+1 bootstrap atoms: starting from ALL cached atoms made
            // every query pay O(#atoms) and drift with the cache contents)
            const NT w = NT(1) / static_cast<NT>(n_boot_);
            for (std::size_t i = 0; i < n_boot_; ++i)
                active.emplace_back(static_cast<int>(i), w);
            cur = VecX::Zero(hull_.n());
            for (const auto& [idx, wt] : active) cur += wt * atoms_[idx];
        }

        for (int iter = 0; iter < tol_.max_fw_iters; ++iter) {
            res.fw_iterations = iter + 1;

            const VecX gamma = y - cur;                       // steepest direction
            const NT dist = gamma.norm();

            if (dist <= tol_.membership_tol) {
                res.verdict = Verdict::Inside;
                res.witness = cur;
                res.distance = dist;
                return res;
            }

            // gamma . z = (Tinv^T gamma) . y : the ambient cost of the z-functional
            const VecX gamma_ambient = hull_.U() * (Tinv_.transpose() * gamma);
            const IVec c = rationalize(gamma_ambient, hull_, cost_bits_);
            if (is_zero(c)) {
                res.verdict = Verdict::Ambiguous;
                res.distance = dist;
                return res;
            }

            // --- lazy step: try the cached atoms before paying for respol -----
            // Cached atoms are genuine vertices of Sigma(A), so the max of gamma
            // over them is a LOWER bound on the true max. If that lower bound
            // already reaches gamma^T y, no hyperplane in this direction can
            // separate, and we may take the Frank-Wolfe step toward the cached
            // atom without an oracle call. This is the lazified conditional
            // gradient pattern (Braun-Pokutta-Zink); the caching is where the
            // speedup comes from.
            //
            // It never affects correctness: an OUTSIDE verdict still requires a
            // real oracle answer, since only that establishes the TRUE maximum.
            if (tol_.lazy) {
                const NT gy = gamma.dot(y);
                int best = -1;
                NT best_val = -std::numeric_limits<NT>::infinity();
                for (std::size_t i = 0; i < atoms_.size(); ++i) {
                    const NT v = gamma.dot(atoms_[i]);
                    if (v > best_val) { best_val = v; best = static_cast<int>(i); }
                }
                if (best >= 0 && best_val >= gy) {
                    ++lazy_hits_;
                    touch(best);
                    if (!fw_step(best, gamma, cur, active)) {
                        res.verdict = (dist <= tol_.membership_tol * 100)
                                          ? Verdict::Inside : Verdict::Ambiguous;
                        res.witness = cur;
                        res.distance = dist;
                        return res;
                    }
                    continue;   // no oracle call was needed
                }
            }

            IVec gkz, c_used;
            if (!oracle_->maximize_robust(c, gkz, c_used)) {
                res.verdict = Verdict::Ambiguous;   // degeneracy retries exhausted
                res.distance = dist;
                return res;
            }
            ++res.oracle_calls;

            // --- the separation test ------------------------------------------
            // Test with c_used -- the vector the oracle ACTUALLY maximized -- not
            // with gamma. Using gamma would silently reintroduce a rounding-sized
            // tolerance into what is an unconditional proof. Both sides here are
            // exact integer arithmetic.
            const long long cs = exact_dot(c_used, gkz);
            const IVec y_amb_int = ambient_int(y);
            const bool exact_y = !y_amb_int.empty();

            bool separated;
            if (exact_y) {
                separated = cs < exact_dot(c_used, y_amb_int);
            } else {
                separated = static_cast<NT>(cs) <
                            mixed_dot(c_used, to_ambient(y)) - kCutTol;
            }

            // Every oracle answer yields an exactly valid halfspace, whatever
            // c_used turned out to be. Cache it unconditionally.
            remember_cut(c_used, cs);
            const int s_idx = add_atom(gkz);

            if (separated) {
                res.verdict = Verdict::Outside;
                res.cut_c = c_used;
                res.cut_h = cs;
                return res;
            }

            // --- Frank-Wolfe step ---------------------------------------------
            if (!fw_step(s_idx, gamma, cur, active)) {
                // Stall: the rounded direction disagrees with the true steepest
                // direction by more than the remaining gap, which can only happen
                // at numerical convergence.
                res.verdict = (dist <= tol_.membership_tol * 100)
                                  ? Verdict::Inside : Verdict::Ambiguous;
                res.witness = cur;
                res.distance = dist;
                return res;
            }
        }

        res.verdict = Verdict::Ambiguous;
        res.distance = (y - cur).norm();
        res.witness = cur;
        ++stats_.fw_cap_hits;
        return res;
    }

    /// One AWAY-STEP Frank-Wolfe iteration. Returns false on stall.
    ///
    /// Plain forward-only Frank-Wolfe has an O(1/k) rate, so separating a point at
    /// distance delta from the body needs O(D^2/delta^2) iterations. That is
    /// hopeless near the boundary -- at D ~ 10, delta ~ 0.03 it is ~1e5 iterations
    /// -- and the practical consequence is that near-boundary EXTERIOR points come
    /// back Ambiguous and get accepted, putting samples measurably outside
    /// Sigma(A). Away steps restore linear convergence, O(log(D/delta)), which is
    /// what makes the budget sufficient (Lacoste-Julien & Jaggi 2015).
    ///
    /// The idea: as well as moving TOWARD the best atom, allow moving AWAY from
    /// the worst atom currently carrying weight. Forward-only FW zigzags when the
    /// optimum lies on a face; away steps let it back off an atom it
    /// over-committed to, straightening the path.
    bool fw_step(int s_idx, const VecX& gamma, VecX& cur,
                 std::vector<std::pair<int, NT>>& active) const {
        const VecX& s = atoms_[static_cast<std::size_t>(s_idx)];

        const VecX d_fw = s - cur;
        const NT gain_fw = gamma.dot(d_fw);          // == the Frank-Wolfe gap, >= 0

        // Worst active atom: the one least aligned with gamma.
        int away_pos = -1;
        NT worst = std::numeric_limits<NT>::infinity();
        for (std::size_t i = 0; i < active.size(); ++i) {
            const NT v = gamma.dot(atoms_[static_cast<std::size_t>(active[i].first)]);
            if (v < worst) { worst = v; away_pos = static_cast<int>(i); }
        }

        bool use_away = false;
        NT alpha_max = 1;
        VecX dir = d_fw;

        if (tol_.away_steps && away_pos >= 0 && active.size() > 1) {
            const auto& av = active[static_cast<std::size_t>(away_pos)];
            const VecX d_away = cur - atoms_[static_cast<std::size_t>(av.first)];
            const NT gain_away = gamma.dot(d_away);
            if (gain_away > gain_fw) {
                use_away = true;
                dir = d_away;
                // Cannot push the away atom's weight below zero.
                alpha_max = (av.second < 1 - 1e-12)
                                ? av.second / (1 - av.second)
                                : NT(1e12);
            }
        }

        const NT dd = dir.squaredNorm();
        if (dd < 1e-300) return false;

        NT alpha = gamma.dot(dir) / dd;              // exact line search
        if (alpha < 0) alpha = 0;
        if (alpha > alpha_max) alpha = alpha_max;
        if (alpha <= 0) return false;

        if (!use_away) {
            for (auto& kv : active) kv.second *= (1 - alpha);
            bool found = false;
            for (auto& kv : active)
                if (kv.first == s_idx) { kv.second += alpha; found = true; break; }
            if (!found) active.emplace_back(s_idx, alpha);
        } else {
            for (auto& kv : active) kv.second *= (1 + alpha);
            active[static_cast<std::size_t>(away_pos)].second -= alpha;
        }

        // Drop atoms that have fallen to zero weight (a "drop step").
        active.erase(std::remove_if(active.begin(), active.end(),
                                    [](const std::pair<int, NT>& p) {
                                        return p.second < 1e-14;
                                    }),
                     active.end());

        cur += alpha * dir;
        return true;
    }

    /// Exact integer ambient image of an intrinsic point, when one exists.
    /// Returns empty when the point is not integral, which is the normal case for
    /// a sampled point -- the caller then falls back to the tolerance-guarded
    /// floating comparison.
    IVec ambient_int(const VecX& y) const {
        const VecX x = to_ambient(y);
        IVec out(static_cast<std::size_t>(x.size()));
        for (Eigen::Index i = 0; i < x.size(); ++i) {
            const NT r = std::round(x(i));
            if (std::fabs(x(i) - r) > 1e-7) return {};
            out[static_cast<std::size_t>(i)] = static_cast<long long>(r);
        }
        return out;
    }

    void remember_cut(const IVec& c, long long h) const {
        // Purging is provably SAFE: dropping a cut only loses a fast path, since
        // cuts are used exclusively to declare OUTSIDE and every one of them is
        // exactly valid. It can cost oracle calls, never correctness.
        if (cuts_.size() >= kMaxCuts) cuts_.pop_front();
        cuts_.push_back({c, h});
    }

    static constexpr std::size_t kMaxCuts = 4096;

    std::vector<Halfspace> explicit_;   ///< set_explicit_halfspaces (baseline only)

    const SecondaryOptOracle* oracle_;
    AffineHull hull_;
    BootstrapResult boot_;
    Tolerances tol_;
    long long v_norm_ = 0;
    int cost_bits_ = kDefaultCostBits;
    MatX T_, Tinv_;
    std::size_t n_boot_ = 0;
    NT scale_ = 1;
    mutable std::vector<int> last_S_;   // warm start (Tolerances::warm_start)
    mutable std::vector<NT> last_lam_;

    // mutable: is_in() must be const for volesti's BallWalk (apply takes
    // `BallPolytope const&`), but every query legitimately grows these caches.
    mutable std::vector<IVec> atoms_exact_;
    mutable std::unordered_map<IVec, int, IVecHash> atom_pos_;   // GKZ vector -> slot
    mutable std::vector<std::uint64_t> used_;                     // LRU stamp per slot
    mutable std::unordered_set<std::uint64_t> seen_;              // hashes of all vertices met
    mutable std::uint64_t clock_ = 0;
    mutable int cap_override_ = 0;                                // > 0 during a cap audit
    mutable std::uint64_t epoch_ = 0;                             // clock at query start
    mutable std::size_t evictions_ = 0;
    mutable SeparationStats stats_;
    mutable std::vector<VecX> atoms_;
    mutable std::deque<Halfspace> cuts_;
    mutable std::size_t lazy_hits_ = 0;
};

}  // namespace secpoly

#endif  // SECPOLY_SEPARATION_ORACLE_H
