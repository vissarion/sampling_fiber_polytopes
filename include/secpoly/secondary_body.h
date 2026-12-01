// The volesti-facing convex body: Sigma(A) seen through the intrinsic chart.
//
// This is the ONLY place the m <-> n boundary is crossed. volesti never sees
// R^m, because Sigma(A) has measure zero there and a ball walk in R^m would
// accept nothing (see DESIGN.md 6).
//
// Modelled on volesti/include/convex_bodies/ball.h, the minimal example of the
// body concept. BallWalk (uniform_ball_walk.hpp:17-94) touches exactly three
// methods and all must be const, because apply() takes `BallPolytope const& P`.

#ifndef SECPOLY_SECONDARY_BODY_H
#define SECPOLY_SECONDARY_BODY_H

#include <secpoly/separation_oracle.h>
#include <secpoly/types.h>

#include <memory>
#include <utility>

namespace secpoly {

/// \tparam Point a volesti point type (cartesian_geom/point.h)
template <typename Point>
class SecondaryBody {
public:
    using PointType = Point;
    using NTt = typename Point::FT;
    using VT = Eigen::Matrix<NTt, Eigen::Dynamic, 1>;
    using MT = Eigen::Matrix<NTt, Eigen::Dynamic, Eigen::Dynamic>;

    SecondaryBody() = default;

    /// Shared, not owned: is_in() is const while the oracle's caches mutate.
    SecondaryBody(std::shared_ptr<const SeparationOracle> sep, NTt inner_radius)
        : sep_(std::move(sep)), radius_(inner_radius) {}

    /// n = m - d - 1. NEVER m -- this is the whole point of the chart.
    /// Every vector volesti creates is sized by this: uniform_ball_walk.hpp:78
    /// calls GetPointInDsphere(P.dimension(), ...), which builds Point p(dim).
    unsigned int dimension() const {
        return static_cast<unsigned int>(sep_->n());
    }

    /// (centre, radius) in the chart. The chart's origin IS x0, the bootstrap
    /// relative-interior point, so the centre is the zero vector.
    /// Only consulted by BallWalk's default constructor to derive a step size;
    /// production runs pass an explicit tuned L instead.
    std::pair<Point, NTt> InnerBall() const {
        return {Point(dimension()), radius_};
    }

    /// volesti convention: -1 means INSIDE, 0 means outside.
    int is_in(Point const& p, NTt /*tol*/ = NTt(0)) const {
        VecX y(sep_->n());
        for (int i = 0; i < sep_->n(); ++i) y(i) = p[i];

        const SeparationResult r = sep_->separate(y);
        ++queries_;

        // Ambiguous counts as INSIDE, and the asymmetry is deliberate.
        //
        // OUTSIDE is the verdict that carries a proof: it is returned only when
        // the oracle exhibits a hyperplane dominating all of Sigma(A) that y
        // violates. Ambiguous means no such proof was found within the iteration
        // budget -- which, for a point the box test and the cut cache have already
        // passed, is evidence of being inside, not outside.
        //
        // Treating Ambiguous as outside instead makes the sampler NON-UNIFORM:
        // the slow-to-certify points are precisely those near the boundary, so
        // rejecting them carves a systematic bias out of the body. That is
        // measurable -- it showed up as chi-square ~4000 against an independent
        // reference sampler, versus ~30 here.
        //
        // The cost is that a point in the tol-thin shell just OUTSIDE the body may
        // be accepted. That is the GLS weak-membership slack the draft's Theorem 8
        // already assumes, and the end-to-end test asserts containment stays at
        // essentially 100%.
        if (r.verdict != Verdict::Outside && !r.reject) { ++accepted_; return -1; }
        return 0;
    }

    /// Map an intrinsic sample back to a GKZ vector in R^m.
    VecX to_gkz(Point const& p) const {
        VecX y(sep_->n());
        for (int i = 0; i < sep_->n(); ++i) y(i) = p[i];
        return sep_->to_ambient(y);
    }

    const SeparationOracle& separation() const { return *sep_; }

    // ------------------------------------------------------------------------
    //  Chords, for hit-and-run (EXPERIMENTS_PLAN.md, section 1 item 6)
    // ------------------------------------------------------------------------
    //
    // volesti's CDHR and RDHR walks need the chord {p + t v} through the current
    // point. Q is given only by the separation oracle, so each endpoint is
    // bracketed in [lo, hi]:
    //   * lo = 0 is inside, because p is the current point of the chain;
    //   * hi starts at ray_upper_bound(): the box and every cached cut, all valid
    //     halfspaces of Sigma(A), so the true endpoint is <= hi;
    //   * every OUTSIDE answer returns an exact supporting halfspace, which lowers
    //     hi to where the ray crosses it -- often exactly the facet the ray exits
    //     through, so the next test, just inside that crossing, comes back inside
    //     and the endpoint is found in two queries;
    //   * when a cut fails to halve the gap, the next test is the midpoint, so the
    //     gap at least halves every other query.
    // The walk uses lo, the certified side: the chord it samples from is a
    // subinterval of the true chord, shorter by at most eta at each end.

    /// Relative chord tolerance: eta = chord_eta * (initial bracket length).
    void set_chord_tolerance(NTt eta_rel, int max_queries = 100) {
        chord_eta_ = eta_rel;
        chord_max_queries_ = max_queries;
    }

    /// volesti's RDHR walk. Returns (t_max, t_min), t_min <= 0 <= t_max.
    template <typename VT_>
    std::pair<NTt, NTt> line_intersect(Point const& p, Point const& v,
                                       VT_& /*lamdas*/, VT_& /*Av*/) const {
        return chord(p, v);
    }
    template <typename VT_>
    std::pair<NTt, NTt> line_intersect(Point const& p, Point const& v,
                                       VT_& /*lamdas*/, VT_& /*Av*/,
                                       NTt const& /*lambda_prev*/) const {
        return chord(p, v);
    }

    /// volesti's CDHR walk, along coordinate axis `rand_coord` of the chart.
    /// Returns (t_min, t_max).
    template <typename VT_>
    std::pair<NTt, NTt> line_intersect_coord(Point const& p,
                                             unsigned int const& rand_coord,
                                             VT_& /*lamdas*/) const {
        Point e(dimension());
        e.set_coord(rand_coord, NTt(1));
        const auto c = chord(p, e);
        return {c.second, c.first};
    }
    template <typename VT_>
    std::pair<NTt, NTt> line_intersect_coord(Point const& p,
                                             Point const& /*p_prev*/,
                                             unsigned int const& rand_coord,
                                             unsigned int const& /*rand_coord_prev*/,
                                             VT_& lamdas) const {
        return line_intersect_coord(p, rand_coord, lamdas);
    }

    /// The walks size their caches by this; ours are unused.
    int num_of_hyperplanes() const { return 0; }

    std::size_t chords() const { return chords_; }
    std::size_t chord_queries() const { return chord_queries_; }
    std::size_t chord_capped() const { return chord_capped_; }

    // Free instrumentation: is_in is called exactly once per ball-walk step, so
    // this is the acceptance rate.
    std::size_t queries() const { return queries_; }
    std::size_t accepted() const { return accepted_; }
    double acceptance_rate() const {
        return queries_ ? static_cast<double>(accepted_) /
                              static_cast<double>(queries_)
                        : 0.0;
    }
    void reset_counters() const { queries_ = accepted_ = 0; }

private:
    /// (t_max, t_min) of the chord through p in direction v.
    std::pair<NTt, NTt> chord(Point const& p, Point const& v) const {
        VecX y(sep_->n()), w(sep_->n());
        for (int i = 0; i < sep_->n(); ++i) { y(i) = p[i]; w(i) = v[i]; }
        ++chords_;
        const NT up = endpoint(y, w);
        const NT down = endpoint(y, VecX(-w));
        return {up, -down};
    }

    /// max{t >= 0 : y + t w in Q}, to tolerance, from the inside.
    NT endpoint(const VecX& y, const VecX& w) const {
        NT lo = 0;
        NT hi = sep_->ray_upper_bound(y, w);
        const NT eta = chord_eta_ * hi;
        bool near = true;                     // next test: just inside hi
        for (int q = 0; hi - lo > eta; ++q) {
            if (q >= chord_max_queries_) { ++chord_capped_; break; }
            const NT t = near ? hi - NT(0.5) * eta : NT(0.5) * (lo + hi);
            const SeparationResult r = sep_->separate(y + t * w);
            ++chord_queries_;
            if (r.verdict != Verdict::Outside && !r.reject) {   // same rule as is_in()
                lo = t;
                near = true;
            } else if (r.reject) {                    // undecided: outside, no cut
                const NT gap = hi - lo;
                hi = t;
                near = (hi - lo) <= NT(0.5) * gap;
            } else {
                const NT gap = hi - lo;
                const NT xing = SeparationOracle::cut_ray_bound(
                    r.cut_c, r.cut_h, sep_->to_ambient(y), sep_->ambient_dir(w));
                hi = std::min(t, xing);
                if (hi < lo) hi = lo;                    // rounding guard
                near = (hi - lo) <= NT(0.5) * gap;       // did the cut halve it?
            }
        }
        return lo;
    }

    std::shared_ptr<const SeparationOracle> sep_;
    NTt chord_eta_ = NTt(1e-6);
    int chord_max_queries_ = 100;
    mutable std::size_t chords_ = 0, chord_queries_ = 0, chord_capped_ = 0;
    NTt radius_ = NTt(1);
    mutable std::size_t queries_ = 0;
    mutable std::size_t accepted_ = 0;
};

}  // namespace secpoly

#endif  // SECPOLY_SECONDARY_BODY_H
