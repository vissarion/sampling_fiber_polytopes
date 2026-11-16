// gkz_query: answer batches of optimization-oracle queries over Sigma(A).
//
// Used by scripts/validate_topcom.py to check the oracle against TOPCOM.
//
// stdin:   d m
//          m lines with the d integer coordinates of each point of A
//          K
//          K lines with an integer cost vector c of length m
// stdout:  one line per query, "OK g_1 ... g_m" with the GKZ vector maximizing c
//          (un-normalized volumes, as returned by maximize()), or "DEG" if c
//          induces a regular subdivision that is not a triangulation.
// stderr:  oracle statistics (calls, degenerate, seconds).
//
// Deliberately calls maximize(), not maximize_robust(): a validation run must
// see degeneracies instead of having them perturbed away.

#include <secpoly/opt_oracle.h>

#include <cstdio>
#include <iostream>
#include <vector>

int main() {
    int d = 0, m = 0;
    if (!(std::cin >> d >> m) || d < 1 || m < 1) {
        std::cerr << "gkz_query: bad header, expected 'd m'\n";
        return 2;
    }
    std::vector<std::vector<long long>> points(m, std::vector<long long>(d));
    for (auto& p : points)
        for (auto& x : p)
            if (!(std::cin >> x)) {
                std::cerr << "gkz_query: truncated point list\n";
                return 2;
            }

    secpoly::SecondaryOptOracle oracle(d, points);

    int k = 0;
    if (!(std::cin >> k) || k < 0) {
        std::cerr << "gkz_query: bad query count\n";
        return 2;
    }
    std::vector<long long> c(m), gkz;
    for (int q = 0; q < k; ++q) {
        for (auto& x : c)
            if (!(std::cin >> x)) {
                std::cerr << "gkz_query: truncated cost vector " << q << "\n";
                return 2;
            }
        if (oracle.maximize(c, gkz)) {
            std::cout << "OK";
            for (long long g : gkz) std::cout << ' ' << g;
            std::cout << '\n';
        } else {
            std::cout << "DEG\n";
        }
    }
    std::fprintf(stderr, "calls=%zu degenerate=%zu seconds=%.6f\n",
                 oracle.num_calls(), oracle.num_degenerate(),
                 oracle.total_seconds());
    return 0;
}
