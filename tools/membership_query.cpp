// membership_query: batch membership queries against Sigma(A) via the separation
// oracle (Wolfe minimum-norm point over the optimization oracle).
//
// Usage:   membership_query CONFIG.txt < points
// CONFIG:  "d m" and m integer points (as for sample_run / gkz_query)
// stdin:   one query per line: m reals, a point of R^m in GKZ units (the same
//          units as gkz_query's output). Points off the affine hull of Sigma(A)
//          are projected onto it, and the residual is reported.
// stdout:  one line per query: "I"|"O"|"A" (inside / outside / ambiguous),
//          the oracle calls of the query, and the off-hull residual.
// stderr:  setup and total statistics.

#include <secpoly/affine_hull.h>
#include <secpoly/bootstrap.h>
#include <secpoly/opt_oracle.h>
#include <secpoly/separation_oracle.h>
#include <secpoly/types.h>

#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using namespace secpoly;

static std::vector<std::vector<long long>> read_config(const std::string& path, int& d) {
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

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "usage: membership_query CONFIG.txt < points\n";
        return 2;
    }
    int d = 0;
    const auto A = read_config(argv[1], d);
    SecondaryOptOracle oracle(d, A);
    AffineHull hull(d, A);
    const int m = oracle.m(), n = oracle.n();
    const auto t0 = std::chrono::steady_clock::now();
    const BootstrapResult boot = bootstrap(oracle, hull);
    Tolerances tol;
    tol.max_fw_iters = std::max(500, 20 * n);
    SeparationOracle sep(&oracle, hull, boot, tol);
    hull.set_origin(boot.x0);          // same chart as the oracle's copy
    std::cerr << "membership_query: m=" << m << " n=" << n
              << " bootstrap_calls=" << boot.oracle_calls << "\n";

    std::string line;
    long long nq = 0, ni = 0, no = 0, na = 0;
    while (std::getline(std::cin, line)) {
        std::istringstream ss(line);
        VecX x(m);
        int k = 0;
        for (; k < m && (ss >> x[k]); ++k) {}
        if (k == 0) continue;
        if (k != m) throw std::runtime_error("query with wrong length");
        const VecX y = hull.to_intrinsic(x);
        const double resid = (hull.to_ambient(y) - x).norm();
        const SeparationResult r = sep.separate(y);
        const char v = r.verdict == Verdict::Inside ? 'I'
                     : r.verdict == Verdict::Outside ? 'O' : 'A';
        ++nq;
        (v == 'I' ? ni : v == 'O' ? no : na)++;
        std::cout << v << ' ' << r.oracle_calls << ' ' << resid << '\n';
    }
    const double secs = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - t0).count();
    std::cerr << "membership_query: queries=" << nq << " inside=" << ni << " outside=" << no
              << " ambiguous=" << na << " oracle_calls=" << oracle.num_calls()
              << " seconds=" << secs << "\n";
    return 0;
}
