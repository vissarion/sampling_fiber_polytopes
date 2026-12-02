// sample_run: one Markov chain on Sigma(A), with full instrumentation.
//
// The driver of the experiments in EXPERIMENTS_PLAN.md. One process runs one
// chain; several chains are several processes with different seeds, combined
// afterwards by scripts/analyse_runs.py (which computes the multi-chain PSRF and
// the symmetry z-tests).
//
// Usage:  sample_run config=FILE [key=value ...]
//
//   config=FILE   "d m" then m lines of d integer coordinates (# starts a comment)
//   walk=cdhr     ball | cdhr | rdhr
//   L=0           ball-walk radius; 0 = tune it in a pilot to acceptance 0.2-0.5
//   wlen=1        walk steps between stored samples
//   burn=1000     burn-in steps
//   samples=10000 stored samples (upper limit when ess>0)
//   ess=0         if > 0: stop once min ESS over the chart coordinates >= ess
//   time=0        if > 0: stop after this many seconds of walking
//   seed=1        chain seed (walk RNG and dispersed start)
//   start=random  origin | random (a random point of the bootstrap simplex)
//   round=0       rounding rounds before the chain (0 = none); each round runs
//                 roundsamples steps, then maps the body by the Cholesky factor
//                 of their covariance (y = T z), so it becomes near-isotropic
//   roundsamples=0  steps per rounding round (0 = max(500, 20 n))
//   roundmode=vertices  vertices: covariance of the oracle's answers for
//                 roundsamples/2 random directions and their negatives (no
//                 walk needed; default 0 -> 20 n directions);
//                 samples: covariance of a chain of roundsamples steps
//                 ESS is always measured in the unrounded chart, so chains with
//                 and without rounding are compared in the same coordinates
//   eta=1e-6      relative chord tolerance (hit-and-run)
//   lazy=1 away=1 ablation switches (Tolerances)
//   maxfw=0 tol=1e-7     iteration budget (0 = max(500, 20 n)) and membership tolerance; tol is
//                 relative to the body's size (SeparationOracle::scale_)
//   method=1      1 = Wolfe min-norm point (default), 0 = away-step Frank-Wolfe
//   warm=1        warm-start Wolfe from the previous query's corral
//   maxatoms=4096 atom-cache capacity for the lazy step (LRU; 0 = unbounded)
//   resolve=20000 capped queries (Wolfe cap hit) are rerun with this budget and the
//                 rerun decides; still undecided = rejected. 0 = old rule (accept)
//   hrep=FILE     baseline only: decide membership by the explicit inequalities in FILE
//                 ("h c_1 ... c_m" per line, c . x <= h in GKZ coordinates) instead of
//                 the oracle-based separation; bootstrap and rounding still use the oracle
//   audit=0       > 0: rerun capped queries with this budget but keep the capped
//                 answer (counting only; ignored when resolve > 0)
//   out=FILE      write the samples as GKZ vectors (CSV, m columns)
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
#include "diagnostics/effective_sample_size.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using namespace secpoly;
using Kernel = Cartesian<double>;
using Point = typename Kernel::Point;
using RNGType = BoostRandomNumberGenerator<boost::mt19937, double, 1>;
using Body = SecondaryBody<Point>;
using Clock = std::chrono::steady_clock;

namespace {

double seconds_since(Clock::time_point t0) {
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

struct Args {
    std::map<std::string, std::string> kv;
    std::string get(const std::string& k, const std::string& def) const {
        auto it = kv.find(k);
        return it == kv.end() ? def : it->second;
    }
    double num(const std::string& k, double def) const {
        auto it = kv.find(k);
        return it == kv.end() ? def : std::stod(it->second);
    }
};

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

std::string jnum(double x) {
    if (!std::isfinite(x)) return "null";
    char buf[64];
    std::snprintf(buf, sizeof buf, "%.9g", x);
    return buf;
}

/// Largest 2^a 3^b 5^c <= N (N >= 1).
long smooth_floor(long N) {
    long best = 1;
    for (long p2 = 1; p2 <= N; p2 *= 2)
        for (long p3 = p2; p3 <= N; p3 *= 3)
            for (long p5 = p3; p5 <= N; p5 *= 5) best = std::max(best, p5);
    return best;
}

/// min and median ESS over the rows of S (n x N), computed on the first
/// smooth_floor(N) samples. volesti's effective_sample_size runs an FFT of
/// length exactly 2N (VOLESTI_ISSUES.md P9), which is O(N p) for a large prime
/// factor p of N: measured 64 s at N = 431,500 = 500 * 863 vs 3 s at 432,000
/// (d = 48), and > 7 h at the prime N = 208,501. A 5-smooth length keeps it
/// O(N log N); the samples dropped are < 3 % of the chain at N > 1000.
std::pair<double, double> ess_summary(const MatX& S_all) {
    if (S_all.cols() < 8) return {0, 0};
    const MatX S = S_all.leftCols(smooth_floor(S_all.cols()));
    unsigned int min_ess = 0;
    const VecX ess = effective_sample_size<double, VecX, MatX>(S, min_ess);
    std::vector<double> v(ess.data(), ess.data() + ess.size());
    std::sort(v.begin(), v.end());
    return {v.front(), v[v.size() / 2]};
}

}  // namespace

int main(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        const std::string s = argv[i];
        const auto eq = s.find('=');
        if (eq == std::string::npos) {
            std::cerr << "sample_run: arguments are key=value, got '" << s << "'\n";
            return 2;
        }
        a.kv[s.substr(0, eq)] = s.substr(eq + 1);
    }
    if (!a.kv.count("config")) {
        std::cerr << "usage: sample_run config=FILE [walk=ball|cdhr|rdhr] [key=value ...]\n";
        return 2;
    }

    const std::string config = a.get("config", "");
    const std::string walk_name = a.get("walk", "cdhr");
    const unsigned wlen = static_cast<unsigned>(a.num("wlen", 1));
    const long burn = static_cast<long>(a.num("burn", 1000));
    const long max_samples = static_cast<long>(a.num("samples", 10000));
    const double target_ess = a.num("ess", 0);
    const double time_limit = a.num("time", 0);
    const unsigned seed = static_cast<unsigned>(a.num("seed", 1));
    const std::string start_mode = a.get("start", "random");
    const double eta = a.num("eta", 1e-6);
    const std::string out_path = a.get("out", "");

    Tolerances tol;
    tol.lazy = a.num("lazy", 1) != 0;
    tol.away_steps = a.num("away", 1) != 0;
    tol.max_fw_iters = static_cast<int>(a.num("maxfw", 0));   // 0: max(500, 20 n), set below
    tol.membership_tol = a.num("tol", 1e-7);
    tol.method = static_cast<int>(a.num("method", 1));
    tol.warm_start = a.num("warm", 1) != 0;
    tol.max_atoms = static_cast<std::size_t>(a.num("maxatoms", 4096));   // 0: unbounded
    tol.audit_iters = static_cast<int>(a.num("audit", 0));   // > 0: rerun capped queries, count only
    tol.resolve_iters = static_cast<int>(a.num("resolve", 20000));   // > 0: rerun and use; 0 = accept capped

    if (walk_name != "ball" && walk_name != "cdhr" && walk_name != "rdhr") {
        std::cerr << "sample_run: unknown walk " << walk_name << "\n";
        return 2;
    }

    int d = 0;
    const auto A = read_config(config, d);

    // --- oracle, chart, bootstrap ---------------------------------------------
    SecondaryOptOracle oracle(d, A);
    AffineHull hull(d, A);
    const int m = oracle.m(), n = oracle.n();

    const auto t_boot = Clock::now();
    const BootstrapResult boot = bootstrap(oracle, hull);
    const double boot_seconds = seconds_since(t_boot);
    const std::size_t boot_calls = oracle.num_calls();
    const double boot_oracle_seconds = oracle.total_seconds();

    // Wolfe's corral holds up to n+1 atoms, so the iteration budget must grow
    // with n (pilot: caps at n = 58 with 500)
    if (tol.max_fw_iters <= 0) tol.max_fw_iters = std::max(500, 20 * n);
    auto sep = std::make_shared<SeparationOracle>(&oracle, hull, boot, tol);
    const std::string hrep_path = a.get("hrep", "");
    if (!hrep_path.empty()) sep->set_explicit_halfspaces(read_halfspaces(hrep_path, m));
    Body body(sep, boot.rho_simp);
    body.set_chord_tolerance(eta);

    const double v_norm = static_cast<double>(oracle.normalized_volume());
    const double R_lemma = v_norm * std::sqrt(static_cast<double>(m));

    // --- start point ------------------------------------------------------------
    RNGType rng(n);
    rng.set_seed(seed);
    Point p(n);
    if (start_mode == "random") {
        // Dirichlet(1,...,1) weights on the n+1 bootstrap vertices: a uniform
        // point of the bootstrap simplex, which lies inside Sigma(A).
        std::mt19937_64 g(seed * 7919u + 13u);
        std::exponential_distribution<double> ex(1.0);
        std::vector<double> w(boot.vertices.size());
        double sw = 0;
        for (auto& x : w) { x = ex(g); sw += x; }
        VecX y = VecX::Zero(n);
        for (std::size_t k = 0; k < boot.vertices.size(); ++k) {
            VecX gk(m);
            for (int i = 0; i < m; ++i) gk(i) = static_cast<double>(boot.vertices[k][i]);
            y += (w[k] / sw) * sep->to_z(gk);
        }
        for (int i = 0; i < n; ++i) p.set_coord(i, y(i));
    }

    // --- ball-walk radius ---------------------------------------------------------
    const double L_given = a.num("L", 0);
    double L = L_given;
    double tune_seconds = 0;
    std::size_t tune_calls = 0;
    auto tune_L = [&](double L0) {
        // Pilot: halve or double L until 200 steps accept 20-50%. Its cost is
        // reported as tuning cost.
        const auto t0 = Clock::now();
        const std::size_t c0 = oracle.num_calls();
        L = L0;
        for (int round = 0; round < 20; ++round) {
            BallWalk bw(L);
            BallWalk::Walk<Body, RNGType> walk(body, p, rng, bw.param);
            body.reset_counters();
            Point q = p;
            walk.apply(body, q, 200u, rng);
            const double acc = body.acceptance_rate();
            if (acc < 0.2) L *= 0.5;
            else if (acc > 0.5) L *= 2.0;
            else break;
        }
        tune_seconds += seconds_since(t0);
        tune_calls += oracle.num_calls() - c0;
    };
    if (walk_name == "ball" && L_given <= 0) {
        // initial guess: spread of the bootstrap vertices
        double diam = 0;
        for (std::size_t i = 0; i < boot.vertices.size(); ++i)
            for (std::size_t j = i + 1; j < boot.vertices.size(); ++j) {
                double s2 = 0;
                for (int k = 0; k < m; ++k) {
                    const double dk = static_cast<double>(boot.vertices[i][k] - boot.vertices[j][k]);
                    s2 += dk * dk;
                }
                diam = std::max(diam, std::sqrt(s2));
            }
        tune_L(diam / std::sqrt(static_cast<double>(n)));
    }

    // --- rounding -----------------------------------------------------------------
    const int rounds = static_cast<int>(a.num("round", 0));
    long round_samples = static_cast<long>(a.num("roundsamples", 0));
    const std::string round_mode = a.get("roundmode", "vertices");
    if (round_samples <= 0)
        round_samples = (round_mode == "vertices") ? 40L * n : std::max<long>(500, 20L * n);
    double round_seconds = 0;
    std::size_t round_calls = 0;
    std::vector<double> round_cond;      // condition number of each covariance
    bool rounded = false;                // set_transform() was called
    for (int r = 0; r < rounds; ++r) {
        const auto t0 = Clock::now();
        const std::size_t c0 = oracle.num_calls();
        MatX R(n, round_samples);
        auto collect = [&](auto& walk) {
            for (long k = 0; k < round_samples; ++k) {
                walk.apply(body, p, 1u, rng);
                for (int i = 0; i < n; ++i) R(i, k) = p[i];
            }
        };
        if (round_mode == "vertices") {
            // oracle answers for +-u, u uniform on the sphere of the CURRENT
            // coordinates, so each round sees the body as the last one left it
            std::mt19937_64 g(seed * 104729u + static_cast<unsigned>(r));
            std::normal_distribution<double> nd(0.0, 1.0);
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
        } else if (walk_name == "ball") {
            BallWalk bw(L);
            BallWalk::Walk<Body, RNGType> walk(body, p, rng, bw.param);
            collect(walk);
        } else if (walk_name == "cdhr") {
            CDHRWalk::Walk<Body, RNGType> walk(body, p, rng);
            collect(walk);
        } else {
            RDHRWalk::Walk<Body, RNGType> walk(body, p, rng);
            collect(walk);
        }
        const VecX mu = R.rowwise().mean();
        const MatX Cn = R.colwise() - mu;
        const MatX C = (Cn * Cn.transpose()) / static_cast<double>(R.cols() - 1);
        Eigen::SelfAdjointEigenSolver<MatX> es(C);
        const double ev_max = es.eigenvalues().maxCoeff(), ev_min = es.eigenvalues().minCoeff();
        round_cond.push_back(ev_min > 0 ? std::sqrt(ev_max / ev_min) : 0);
        Eigen::LLT<MatX> llt(C);
        if (llt.info() != Eigen::Success || !(ev_min > 0)) {
            std::cerr << "[sample_run] rounding round " << r << ": singular covariance, stop\n";
            break;
        }
        const MatX Lc = llt.matrixL();
        // y = T z = T Lc z'  =>  z' = Lc^{-1} z
        VecX z(n);
        for (int i = 0; i < n; ++i) z(i) = p[i];
        const VecX z2 = Lc.triangularView<Eigen::Lower>().solve(z);
        sep->set_transform(sep->transform() * Lc);
        rounded = true;
        for (int i = 0; i < n; ++i) p.set_coord(i, z2(i));
        round_seconds += seconds_since(t0);
        round_calls += oracle.num_calls() - c0;
        std::fprintf(stderr, "[sample_run] rounding round %d: sqrt(cond) %.3g, %.1f s\n",
                     r, round_cond.back(), seconds_since(t0));
        if (walk_name == "ball" && L_given <= 0) tune_L(L / std::sqrt(std::max(1e-300, ev_max)));
    }

    // ESS is always measured in the unrounded chart y = T z: per-coordinate ESS
    // is not invariant under a linear map, so comparing chains with and without
    // rounding needs one common frame. T = identity without rounding.
    const MatX T_ess = sep->transform();
    auto ess_of = [&](const auto& X) {
        return rounded ? ess_summary(MatX(T_ess * X)) : ess_summary(X);
    };

    // --- the chain ------------------------------------------------------------------
    const SeparationStats s_before = sep->stats();
    const std::size_t calls_before = oracle.num_calls();
    const double oracle_sec_before = oracle.total_seconds();
    body.reset_counters();

    MatX S(n, 0);                      // stored samples, chart coordinates
    long stored = 0;
    long steps = 0;
    bool hit_time = false, hit_ess = false;
    double ess_min = 0, ess_med = 0;
    // time spent in ESS checks: excluded from walk_seconds (it is diagnostics,
    // not sampling), but counted against the time limit
    double ess_check_seconds = 0;
    long ess_checks = 0;

    const auto t_walk = Clock::now();
    auto run = [&](auto& walk) {
        // burn-in, in chunks so that the time limit is honoured
        for (long b = 0; b < burn; b += 100) {
            const unsigned k = static_cast<unsigned>(std::min<long>(100, burn - b));
            walk.apply(body, p, k, rng);
            steps += k;
            if (time_limit > 0 && seconds_since(t_walk) > time_limit) { hit_time = true; return; }
        }
        const long batch = 500;
        // ESS checks on a geometric schedule (every 5 % of growth, at least 500
        // samples apart): O(log N) checks instead of N / 500
        long next_check = batch;
        while (stored < max_samples) {
            const long target = std::min(max_samples, stored + batch);
            if (S.cols() < target) S.conservativeResize(n, std::max<long>(target, 2 * S.cols()));
            for (; stored < target; ++stored) {
                walk.apply(body, p, wlen, rng);
                steps += wlen;
                for (int i = 0; i < n; ++i) S(i, stored) = p[i];
                if (time_limit > 0 && seconds_since(t_walk) > time_limit) {
                    ++stored;
                    hit_time = true;
                    return;
                }
            }
            if (target_ess > 0 && stored >= next_check) {
                const auto t_e = Clock::now();
                const auto e = ess_of(S.leftCols(stored));
                ess_check_seconds += seconds_since(t_e);
                ++ess_checks;
                next_check = std::max(stored + batch, static_cast<long>(1.05 * static_cast<double>(stored)));
                std::fprintf(stderr, "[sample_run] %ld samples, %.1f s (ESS checks %.1f s), min ESS %.1f\n",
                             stored, seconds_since(t_walk), ess_check_seconds, e.first);
                if (e.first >= target_ess) { hit_ess = true; return; }
            }
        }
    };

    if (walk_name == "ball") {
        BallWalk bw(L);
        BallWalk::Walk<Body, RNGType> walk(body, p, rng, bw.param);
        run(walk);
    } else if (walk_name == "cdhr") {
        CDHRWalk::Walk<Body, RNGType> walk(body, p, rng);
        run(walk);
    } else {
        RDHRWalk::Walk<Body, RNGType> walk(body, p, rng);
        run(walk);
    }
    const double walk_seconds = seconds_since(t_walk) - ess_check_seconds;
    S.conservativeResize(n, stored);
    {
        const auto e = ess_of(S);
        ess_min = e.first;
        ess_med = e.second;
    }

    // --- output samples (GKZ coordinates) ------------------------------------------
    double max_hull_residual = 0;
    {
        std::FILE* f = out_path.empty() ? nullptr : std::fopen(out_path.c_str(), "w");
        if (!out_path.empty() && !f) std::cerr << "sample_run: cannot write " << out_path << "\n";
        if (f) {
            for (int i = 0; i < m; ++i) std::fprintf(f, "g%d%s", i, i + 1 < m ? "," : "\n");
        }
        for (long k = 0; k < stored; ++k) {
            const VecX x = sep->to_ambient(S.col(k));
            double total = x.sum();
            max_hull_residual = std::max(max_hull_residual,
                                         std::fabs(total - (d + 1) * v_norm) / ((d + 1) * v_norm));
            if (f)
                for (int i = 0; i < m; ++i)
                    std::fprintf(f, "%.10g%s", x(i), i + 1 < m ? "," : "\n");
        }
        if (f) std::fclose(f);
    }

    // --- statistics -------------------------------------------------------------------
    const SeparationStats s = sep->stats();
    auto diff = [](std::size_t a2, std::size_t b2) { return static_cast<double>(a2 - b2); };
    const double walk_calls = static_cast<double>(oracle.num_calls() - calls_before);

    std::ostringstream o;
    o << "{\"config\":\"" << config << "\",\"d\":" << d << ",\"m\":" << m << ",\"n\":" << n
      << ",\"v_norm\":" << jnum(v_norm)
      << ",\"walk\":\"" << walk_name << "\",\"L\":" << jnum(L) << ",\"wlen\":" << wlen
      << ",\"eta\":" << jnum(eta) << ",\"lazy\":" << tol.lazy << ",\"away\":" << tol.away_steps
      << ",\"method\":" << tol.method << ",\"warm\":" << tol.warm_start << ",\"maxatoms\":" << tol.max_atoms << ",\"maxfw\":" << tol.max_fw_iters << ",\"tol\":" << jnum(tol.membership_tol)
      << ",\"hrep\":\"" << hrep_path << "\",\"hrep_rows\":" << sep->num_explicit_halfspaces()
      << ",\"seed\":" << seed << ",\"start\":\"" << start_mode << "\""
      << ",\"boot_seconds\":" << jnum(boot_seconds) << ",\"boot_calls\":" << boot_calls
      << ",\"boot_oracle_seconds\":" << jnum(boot_oracle_seconds)
      << ",\"rho_simp\":" << jnum(boot.rho_simp) << ",\"R_lemma\":" << jnum(R_lemma)
      << ",\"log_R_over_rho\":" << jnum(std::log(R_lemma / boot.rho_simp))
      << ",\"tune_seconds\":" << jnum(tune_seconds) << ",\"tune_calls\":" << tune_calls
      << ",\"roundmode\":\"" << round_mode << "\",\"rounds\":" << round_cond.size() << ",\"round_seconds\":" << jnum(round_seconds)
      << ",\"round_calls\":" << round_calls << ",\"round_sqrt_cond\":["
      << [&] { std::string t; for (std::size_t i = 0; i < round_cond.size(); ++i)
                 t += (i ? "," : "") + jnum(round_cond[i]); return t; }() << "]"
      << ",\"burn\":" << burn << ",\"steps\":" << steps << ",\"samples\":" << stored
      << ",\"stop\":\"" << (hit_ess ? "ess" : hit_time ? "time" : "samples") << "\""
      << ",\"walk_seconds\":" << jnum(walk_seconds)
      << ",\"ess_check_seconds\":" << jnum(ess_check_seconds) << ",\"ess_checks\":" << ess_checks
      << ",\"walk_oracle_calls\":" << jnum(walk_calls)
      << ",\"walk_oracle_seconds\":" << jnum(oracle.total_seconds() - oracle_sec_before)
      << ",\"calls_per_step\":" << jnum(steps ? walk_calls / static_cast<double>(steps) : 0)
      << ",\"acceptance\":" << jnum(body.acceptance_rate())
      << ",\"membership_queries\":" << body.queries()
      << ",\"chords\":" << body.chords() << ",\"chord_queries\":" << body.chord_queries()
      << ",\"chord_capped\":" << body.chord_capped()
      << ",\"sep_queries\":" << jnum(diff(s.queries, s_before.queries))
      << ",\"box_outside\":" << jnum(diff(s.box_outside, s_before.box_outside))
      << ",\"cut_outside\":" << jnum(diff(s.cut_outside, s_before.cut_outside))
      << ",\"fw_queries\":" << jnum(diff(s.fw_queries, s_before.fw_queries))
      << ",\"fw_iters\":" << jnum(diff(s.fw_iters, s_before.fw_iters))
      << ",\"fw_iters_max\":" << s.fw_iters_max
      << ",\"fw_outside\":" << jnum(diff(s.fw_outside, s_before.fw_outside))
      << ",\"fw_inside\":" << jnum(diff(s.fw_inside, s_before.fw_inside))
      << ",\"fw_ambiguous\":" << jnum(diff(s.fw_ambiguous, s_before.fw_ambiguous))
      << ",\"fw_cap_hits\":" << jnum(diff(s.fw_cap_hits, s_before.fw_cap_hits))
      << ",\"resolve\":" << tol.resolve_iters << ",\"audit\":" << tol.audit_iters
      << ",\"audit_inside\":" << jnum(diff(s.audit_inside, s_before.audit_inside))
      << ",\"audit_outside\":" << jnum(diff(s.audit_outside, s_before.audit_outside))
      << ",\"audit_unresolved\":" << jnum(diff(s.audit_unresolved, s_before.audit_unresolved))
      << ",\"audit_iters\":" << jnum(diff(s.audit_iters, s_before.audit_iters))
      << ",\"audit_seconds\":" << jnum(s.audit_seconds - s_before.audit_seconds)
      << ",\"lazy_hits\":" << sep->lazy_hits()
      << ",\"distinct_vertices\":" << sep->distinct_vertices() << ",\"atoms_cached\":" << sep->num_atoms() << ",\"atom_evictions\":" << sep->atom_evictions() << ",\"cuts\":" << sep->num_cuts()
      << ",\"degenerate\":" << oracle.num_degenerate()
      << ",\"ess_min\":" << jnum(ess_min) << ",\"ess_median\":" << jnum(ess_med)
      << ",\"ess_samples\":" << (stored >= 8 ? smooth_floor(stored) : stored)
      // ESS is measured on the first ess_samples samples: rate over their share of the walk
      << ",\"ess_min_per_sec\":" << jnum(walk_seconds > 0 && stored > 0
             ? ess_min / (walk_seconds * static_cast<double>(stored >= 8 ? smooth_floor(stored) : stored)
                          / static_cast<double>(stored)) : 0)
      << ",\"max_hull_residual\":" << jnum(max_hull_residual)
      << ",\"out\":\"" << out_path << "\"}";
    std::cout << o.str() << std::endl;
    return 0;
}
