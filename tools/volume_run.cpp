// volume_run: estimate the volume of Sigma(A) with volesti's cooling-balls
// algorithm (Chalkis, Emiris, Fisikopoulos 2019), using only the separation
// oracle. One process = one estimate; repeats are separate processes with
// different seeds.
//
// Usage:  volume_run config=FILE [key=value ...]
//
//   config=FILE   "d m" then m lines of d integer coordinates (# starts a comment)
//   walk=ball     ball | cdhr | rdhr   (the walk inside each ball-cut body)
//   wlen=20       walk steps between the points volesti uses
//   L=0           ball-walk radius; 0 = tune it in a pilot to acceptance 0.2-0.5
//   eps=0.1       target relative error of volesti's estimator
//   hrep=FILE     baseline only: explicit inequalities instead of the oracle (see sample_run)
//   winlen=300    volesti's convergence window (cooling_ball_parameters)
//   seed=1
//   round=1       rounding rounds (vertex covariance, as sample_run roundmode=vertices)
//   roundsamples=0  oracle answers per round (0 = 40 n)
//   centre=vertices  vertices: centre the body at the mean of 40 n oracle answers
//                 (a point of Sigma(A), far from the boundary in practice);
//                 origin: the bootstrap point x0
//   maxfw=0 tol=1e-7 maxatoms=4096   separation-oracle settings, as in sample_run
//   eta=1e-6      relative chord tolerance (hit-and-run)
//   progress=60   seconds between progress lines on stderr (0 = none)
//
// Volume conventions in the JSON output:
//   log_vol_chart    log of the n-volume in the orthonormal chart of aff Sigma(A),
//                    i.e. the Euclidean n-volume of Sigma(A) inside R^m (the
//                    convention of scripts/ground_truth.py "volume_chart")
//   log_gram_covol   0.5 log det(Ahat Ahat^T), Ahat = [1; A] the (d+1) x m matrix.
//                    The lattice Z^m cap lin(Sigma - Sigma) has covolume
//                    sqrt(det(Ahat Ahat^T)) / g, g = gcd of the maximal minors of
//                    Ahat; the lattice-normalised volume (Orevkov's convention) is
//                    vol_chart / covolume. g is left to the analysis script, which
//                    computes it exactly (g = 1 when A affinely spans Z^d).
//
// Prints one JSON object on stdout. Progress goes to stderr.

#include <secpoly/bootstrap.h>
#include <secpoly/opt_oracle.h>
#include <secpoly/secondary_body.h>
#include <secpoly/separation_oracle.h>

#include "cartesian_geom/cartesian_kernel.h"
#include "generators/boost_random_number_generator.hpp"
#include "sampling/sphere.hpp"
#include "random_walks/uniform_ball_walk.hpp"
#include "random_walks/uniform_cdhr_walk.hpp"
#include "random_walks/uniform_rdhr_walk.hpp"
// The pinned volesti (175bc96f, branch low_volatility) needs two adjustments here
// (VOLESTI_ISSUES.md B41; develop needs neither):
//  * its hpolytope.h does not compile, and volume_cooling_balls.hpp includes it only
//    for HPolytope, which we do not use: pre-define its guard, and DISABLE_LPSOLVE so
//    that the V-/Z-polytope headers (which need HPolytope and lp_solve) are skipped;
//  * volume_cooling_balls.hpp uses PushBackWalkPolicy without including its header.
#define DISABLE_LPSOLVE
#define HPOLYTOPE_H
#include "volume/sampling_policies.hpp"
#include "volume/volume_cooling_balls.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using namespace secpoly;
using Kernel = Cartesian<double>;
using Point = typename Kernel::Point;
using RNGType = BoostRandomNumberGenerator<boost::mt19937, double>;
using Body = SecondaryBody<Point>;
using Clock = std::chrono::steady_clock;

namespace {

double seconds_since(Clock::time_point t0) {
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

std::string jnum(double x) {
    if (!std::isfinite(x)) return "null";
    char buf[64];
    std::snprintf(buf, sizeof buf, "%.12g", x);
    return buf;
}

std::vector<std::vector<long long>> read_config(const std::string& path, int& d) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open config " + path);
    std::stringstream clean;
    std::string line;
    while (std::getline(in, line)) {
        const auto h = line.find('#');
        clean << (h == std::string::npos ? line : line.substr(0, h)) << '\n';
    }
    int m = 0;
    if (!(clean >> d >> m) || d < 1 || m < 1) throw std::runtime_error("bad header");
    std::vector<std::vector<long long>> pts(m, std::vector<long long>(d));
    for (auto& p : pts)
        for (auto& x : p)
            if (!(clean >> x)) throw std::runtime_error("truncated point list");
    return pts;
}

/// Mean of the oracle's answers for k random directions and their negatives, in
/// the current z-coordinates: a convex combination of vertices, hence in Sigma(A).
VecX vertex_mean(const SeparationOracle& sep, int k, unsigned seed) {
    const int n = sep.n();
    std::mt19937_64 g(seed * 15485863u + 7u);
    std::normal_distribution<double> nd(0.0, 1.0);
    VecX s = VecX::Zero(n);
    int got = 0;
    while (got < 2 * k) {
        VecX u(n);
        for (int i = 0; i < n; ++i) u(i) = nd(g);
        VecX z1, z2;
        if (!sep.optimize_z(u, z1) || !sep.optimize_z(VecX(-u), z2)) continue;
        s += z1 + z2;
        got += 2;
    }
    return s / static_cast<double>(got);
}

}  // namespace

/// The body volesti's volume code sees: Sigma(A) in the (rounded) chart, translated
/// so that `centre_` is the origin. volume_cooling_balls needs, beyond what the
/// walks use, a copy constructor, ComputeInnerBall() and shift().
///
/// Two radii, because volesti uses one InnerBall for two purposes:
///   * ComputeInnerBall() -> r_start: volesti starts its search for the first
///     ball there; it must not exceed the radius of that ball (otherwise the
///     search fails), so we give a small estimate of the distance from the
///     centre to the boundary;
///   * InnerBall() -> r_walk: BallWalk derives its step from it as
///     4 r / sqrt(n) and volume_cooling_balls cannot pass a step; r_walk is set
///     so that this equals the tuned radius L.
class VolumeBody {
public:
    using PointType = Point;
    using NT = double;
    using VT = Eigen::Matrix<NT, Eigen::Dynamic, 1>;
    using MT = Eigen::Matrix<NT, Eigen::Dynamic, Eigen::Dynamic>;

    VolumeBody(const Body* body, VT centre, NT r_start, NT r_walk, double progress_every)
        : body_(body), centre_(std::move(centre)), r_start_(r_start), r_walk_(r_walk),
          progress_every_(progress_every), t0_(Clock::now()),
          queries_(std::make_shared<std::size_t>(0)) {}

    unsigned int dimension() const { return body_->dimension(); }
    std::pair<Point, NT> InnerBall() const { return {Point(dimension()), r_walk_}; }
    std::pair<Point, NT> ComputeInnerBall() { return {Point(dimension()), r_start_}; }
    void set_walk_radius(NT r) { r_walk_ = r; }

    /// volesti translates the body by -c so that the centre of its inner ball
    /// becomes the origin; ours already is, but honour any c.
    void shift(const VT& c) { centre_ += c; }

    int is_in(Point const& p, NT tol = NT(0)) const {
        ++*queries_;
        if (progress_every_ > 0 && (*queries_ & 0x3FF) == 0) report();
        return body_->is_in(lift(p), tol);
    }

    template <typename VT_>
    std::pair<NT, NT> line_intersect(Point const& p, Point const& v, VT_& l, VT_& av) const {
        return body_->line_intersect(lift(p), v, l, av);
    }
    template <typename VT_>
    std::pair<NT, NT> line_intersect(Point const& p, Point const& v, VT_& l, VT_& av,
                                     NT const& lp) const {
        return body_->line_intersect(lift(p), v, l, av, lp);
    }
    template <typename VT_>
    std::pair<NT, NT> line_intersect_coord(Point const& p, unsigned int const& c,
                                           VT_& l) const {
        return body_->line_intersect_coord(lift(p), c, l);
    }
    template <typename VT_>
    std::pair<NT, NT> line_intersect_coord(Point const& p, Point const& /*pp*/,
                                           unsigned int const& c, unsigned int const& /*cp*/,
                                           VT_& l) const {
        return body_->line_intersect_coord(lift(p), c, l);
    }
    int num_of_hyperplanes() const { return 0; }

    std::size_t queries() const { return *queries_; }

private:
    Point lift(Point const& p) const {
        Point q(dimension());
        for (unsigned i = 0; i < dimension(); ++i) q.set_coord(i, p[i] + centre_(i));
        return q;
    }
    void report() const {
        const double t = seconds_since(t0_);
        if (t < next_report_) return;
        next_report_ = t + progress_every_;
        std::fprintf(stderr, "[volume_run] %.0f s, %zu membership queries\n", t, *queries_);
    }

    const Body* body_;
    VT centre_;
    NT r_start_, r_walk_;
    double progress_every_;
    Clock::time_point t0_;
    mutable double next_report_ = 0;
    // shared: volume_cooling_balls works on a copy of the body
    std::shared_ptr<std::size_t> queries_;
};

int main(int argc, char** argv) {
    std::map<std::string, std::string> kv;
    for (int i = 1; i < argc; ++i) {
        const std::string s = argv[i];
        const auto eq = s.find('=');
        if (eq == std::string::npos) {
            std::cerr << "volume_run: arguments are key=value, got '" << s << "'\n";
            return 2;
        }
        kv[s.substr(0, eq)] = s.substr(eq + 1);
    }
    auto get = [&](const std::string& k, const std::string& def) {
        auto it = kv.find(k);
        return it == kv.end() ? def : it->second;
    };
    auto num = [&](const std::string& k, double def) {
        auto it = kv.find(k);
        return it == kv.end() ? def : std::stod(it->second);
    };
    if (!kv.count("config")) {
        std::cerr << "usage: volume_run config=FILE [walk=ball|cdhr|rdhr] [key=value ...]\n";
        return 2;
    }

    const std::string config = get("config", "");
    const std::string walk_name = get("walk", "ball");
    const unsigned wlen = static_cast<unsigned>(num("wlen", 20));
    const double eps = num("eps", 0.1);
    const unsigned winlen = static_cast<unsigned>(num("winlen", 300));
    const unsigned seed = static_cast<unsigned>(num("seed", 1));
    const int rounds = static_cast<int>(num("round", 1));
    const std::string centre_mode = get("centre", "vertices");
    const double progress = num("progress", 60);
    if (walk_name != "ball" && walk_name != "cdhr" && walk_name != "rdhr") {
        std::cerr << "volume_run: unknown walk " << walk_name << "\n";
        return 2;
    }

    Tolerances tol;
    tol.max_fw_iters = static_cast<int>(num("maxfw", 0));
    tol.membership_tol = num("tol", 1e-7);
    tol.max_atoms = static_cast<std::size_t>(num("maxatoms", 4096));
    tol.resolve_iters = static_cast<int>(num("resolve", 20000));   // capped queries: rerun; 0 = accept

    int d = 0;
    const auto A = read_config(config, d);
    const auto t_total = Clock::now();

    // --- oracle, chart, bootstrap (as sample_run) --------------------------------
    SecondaryOptOracle oracle(d, A);
    AffineHull hull(d, A);
    const int m = oracle.m(), n = oracle.n();
    const auto t_boot = Clock::now();
    const BootstrapResult boot = bootstrap(oracle, hull);
    const double boot_seconds = seconds_since(t_boot);
    const std::size_t boot_calls = oracle.num_calls();
    if (tol.max_fw_iters <= 0) tol.max_fw_iters = std::max(500, 20 * n);
    auto sep = std::make_shared<SeparationOracle>(&oracle, hull, boot, tol);
    const std::string hrep_path = get("hrep", "");
    if (!hrep_path.empty()) sep->set_explicit_halfspaces(read_halfspaces(hrep_path, m));
    Body body(sep, boot.rho_simp);
    body.set_chord_tolerance(num("eta", 1e-6));

    // --- rounding: covariance of oracle answers (sample_run roundmode=vertices) ---
    long round_samples = static_cast<long>(num("roundsamples", 0));
    if (round_samples <= 0) round_samples = 40L * n;
    const auto t_round = Clock::now();
    const std::size_t c_round = oracle.num_calls();
    std::vector<double> round_cond;
    for (int r = 0; r < rounds; ++r) {
        std::mt19937_64 g(seed * 104729u + static_cast<unsigned>(r));
        std::normal_distribution<double> nd(0.0, 1.0);
        MatX R(n, round_samples);
        long k = 0;
        while (k + 1 < round_samples) {
            VecX u(n);
            for (int i = 0; i < n; ++i) u(i) = nd(g);
            VecX z1, z2;
            if (!sep->optimize_z(u, z1) || !sep->optimize_z(VecX(-u), z2)) continue;
            R.col(k++) = z1;
            R.col(k++) = z2;
        }
        R.conservativeResize(n, k);
        const VecX mu = R.rowwise().mean();
        const MatX Cn = R.colwise() - mu;
        const MatX C = (Cn * Cn.transpose()) / static_cast<double>(R.cols() - 1);
        Eigen::SelfAdjointEigenSolver<MatX> es(C);
        const double ev_max = es.eigenvalues().maxCoeff(), ev_min = es.eigenvalues().minCoeff();
        Eigen::LLT<MatX> llt(C);
        if (llt.info() != Eigen::Success || !(ev_min > 0)) {
            std::cerr << "[volume_run] rounding round " << r << ": singular covariance, stop\n";
            break;
        }
        round_cond.push_back(std::sqrt(ev_max / ev_min));
        sep->set_transform(sep->transform() * MatX(llt.matrixL()));
    }
    const double round_seconds = seconds_since(t_round);
    const std::size_t round_calls = oracle.num_calls() - c_round;
    // vol_y = |det T| vol_z
    const double log_det_T = std::log(std::fabs(sep->transform().determinant()));

    // --- centre and radii ------------------------------------------------------------
    const auto t_centre = Clock::now();
    const std::size_t c_centre = oracle.num_calls();
    VecX centre = VecX::Zero(n);
    if (centre_mode == "vertices") centre = vertex_mean(*sep, 20 * n, seed);
    else if (centre_mode != "origin") {
        std::cerr << "volume_run: unknown centre " << centre_mode << "\n";
        return 2;
    }
    // distance from the centre to the boundary along 2n random directions: its
    // minimum is a (non-certified) estimate of the inner radius, used only as the
    // start of volesti's first-ball search
    double r_start = std::numeric_limits<double>::infinity();
    {
        std::mt19937_64 g(seed * 31337u + 1u);
        std::normal_distribution<double> nd(0.0, 1.0);
        Point c(n), v(n);
        for (int i = 0; i < n; ++i) c.set_coord(i, centre(i));
        VecX lam, av;
        for (int k = 0; k < 2 * n; ++k) {
            double s = 0;
            for (int i = 0; i < n; ++i) { v.set_coord(i, nd(g)); s += v[i] * v[i]; }
            v *= 1.0 / std::sqrt(s);
            const auto ch = body.line_intersect(c, v, lam, av);
            r_start = std::min({r_start, ch.first, -ch.second});
        }
    }
    const double centre_seconds = seconds_since(t_centre);
    const std::size_t centre_calls = oracle.num_calls() - c_centre;
    if (!(r_start > 0)) {
        std::cerr << "volume_run: centre is not interior (r_start = " << r_start << ")\n";
        return 3;
    }

    VolumeBody vbody(&body, centre, r_start, r_start, progress);

    // --- ball-walk radius: pilot to acceptance 0.2-0.5 (as sample_run) -----------
    RNGType rng(n);
    rng.set_seed(seed);
    double L = num("L", 0);
    double tune_seconds = 0;
    std::size_t tune_calls = 0;
    if (walk_name == "ball") {
        const auto t0 = Clock::now();
        const std::size_t c0 = oracle.num_calls();
        if (L <= 0) {
            L = 1.0;   // rounded: near-isotropic, so unit scale is the right start
            for (int round = 0; round < 20; ++round) {
                BallWalk bw(L);
                BallWalk::Walk<VolumeBody, RNGType> walk(vbody, Point(n), rng, bw.param);
                const std::size_t q0 = vbody.queries();
                const std::size_t a0 = body.accepted();
                Point q(n);
                walk.apply(vbody, q, 200u, rng);
                const double acc = static_cast<double>(body.accepted() - a0) /
                                   static_cast<double>(vbody.queries() - q0);
                if (acc < 0.2) L *= 0.5;
                else if (acc > 0.5) L *= 2.0;
                else break;
            }
        }
        vbody.set_walk_radius(L * std::sqrt(static_cast<double>(n)) / 4.0);
        tune_seconds = seconds_since(t0);
        tune_calls = oracle.num_calls() - c0;
    }

    // --- volume ------------------------------------------------------------------------
    const std::size_t c_vol = oracle.num_calls();
    const std::size_t q_vol = vbody.queries();
    const SeparationStats s_before = sep->stats();
    const auto t_vol = Clock::now();
    std::pair<double, double> res;
    if (walk_name == "ball")
        res = volume_cooling_balls<BallWalk>(vbody, rng, eps, wlen, winlen);
    else if (walk_name == "cdhr")
        res = volume_cooling_balls<CDHRWalk>(vbody, rng, eps, wlen, winlen);
    else
        res = volume_cooling_balls<RDHRWalk>(vbody, rng, eps, wlen, winlen);
    const double vol_seconds = seconds_since(t_vol);
    const bool ok = res.first != -1.0 || res.second != 0.0;
    const double log_vol_z = res.first;          // volesti returns (log vol, vol)

    // --- lattice data: 0.5 log det(Ahat Ahat^T) -----------------------------------------
    MatX Ahat(d + 1, m);
    for (int i = 0; i < m; ++i) {
        Ahat(0, i) = 1.0;
        for (int k = 0; k < d; ++k) Ahat(k + 1, i) = static_cast<double>(A[i][k]);
    }
    const double log_gram_covol = 0.5 * std::log((Ahat * Ahat.transpose()).determinant());

    const SeparationStats s = sep->stats();
    auto diff = [](std::size_t a, std::size_t b) { return static_cast<double>(a - b); };
    std::ostringstream o;
    o << "{\"config\":\"" << config << "\",\"d\":" << d << ",\"m\":" << m << ",\"n\":" << n
      << ",\"v_norm\":" << jnum(static_cast<double>(oracle.normalized_volume()))
      << ",\"algo\":\"CB\",\"walk\":\"" << walk_name << "\",\"wlen\":" << wlen
      << ",\"L\":" << jnum(L) << ",\"eps\":" << jnum(eps) << ",\"winlen\":" << winlen
      << ",\"seed\":" << seed << ",\"rounds\":" << round_cond.size()
      << ",\"centre\":\"" << centre_mode << "\""
      << ",\"maxfw\":" << tol.max_fw_iters << ",\"tol\":" << jnum(tol.membership_tol)
      << ",\"hrep\":\"" << hrep_path << "\",\"hrep_rows\":" << sep->num_explicit_halfspaces()
      << ",\"ok\":" << (ok ? "true" : "false")
      << ",\"log_vol_z\":" << jnum(log_vol_z) << ",\"log_det_T\":" << jnum(log_det_T)
      << ",\"log_vol_chart\":" << jnum(ok ? log_vol_z + log_det_T : NAN)
      << ",\"log_gram_covol\":" << jnum(log_gram_covol)
      << ",\"r_start\":" << jnum(r_start) << ",\"rho_simp\":" << jnum(boot.rho_simp)
      << ",\"round_sqrt_cond\":["
      << [&] { std::string t; for (std::size_t i = 0; i < round_cond.size(); ++i)
                 t += (i ? "," : "") + jnum(round_cond[i]); return t; }() << "]"
      << ",\"boot_seconds\":" << jnum(boot_seconds) << ",\"boot_calls\":" << boot_calls
      << ",\"round_seconds\":" << jnum(round_seconds) << ",\"round_calls\":" << round_calls
      << ",\"centre_seconds\":" << jnum(centre_seconds) << ",\"centre_calls\":" << centre_calls
      << ",\"tune_seconds\":" << jnum(tune_seconds) << ",\"tune_calls\":" << tune_calls
      << ",\"vol_seconds\":" << jnum(vol_seconds)
      << ",\"vol_oracle_calls\":" << oracle.num_calls() - c_vol
      << ",\"vol_membership_queries\":" << vbody.queries() - q_vol
      << ",\"chords\":" << body.chords() << ",\"chord_queries\":" << body.chord_queries()
      << ",\"chord_capped\":" << body.chord_capped()
      << ",\"fw_queries\":" << jnum(diff(s.fw_queries, s_before.fw_queries))
      << ",\"fw_cap_hits\":" << jnum(diff(s.fw_cap_hits, s_before.fw_cap_hits))
      << ",\"resolve\":" << tol.resolve_iters
      << ",\"resolved_inside\":" << jnum(diff(s.audit_inside, s_before.audit_inside))
      << ",\"resolved_outside\":" << jnum(diff(s.audit_outside, s_before.audit_outside))
      << ",\"rejected_undecided\":" << jnum(diff(s.audit_unresolved, s_before.audit_unresolved))
      << ",\"total_seconds\":" << jnum(seconds_since(t_total))
      << ",\"total_oracle_calls\":" << oracle.num_calls() << "}";
    std::cout << o.str() << std::endl;
    return ok ? 0 : 1;
}
